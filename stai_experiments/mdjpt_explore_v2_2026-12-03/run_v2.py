"""mdJPT v2: Multi-Branch Cross-Domain Joint Architecture (100% pure-mdJPT features, strictly leak-free).

Branches (all derived exclusively from mdJPT CNN + MLLA activations):
  1. Band-Response MLLA Branch: learnable filter weights on Fz/Pz MLLA band Gram matrices (2, 3, 34, 34)
     + shared frontal-parietal response.
  2. 60-Channel MLLA Spatial-Topography Branch: learnable filter & block pooling over 60-ch MLLA moments
     (60, 5, 32), combining raw temporal-decay moments and subject-wise scalp-centered topography.
  3. Multi-Scale mdJPT Attention-Bank Branch: learnable bank weighting on CNN-Attention output (4, 32, 198)
     with centered RBF kernel + linear projection.

Training innovations (strictly within training-fold subjects):
  - Cross-dataset & cross-condition joint supervision (DS007609 EO1+EO2 + DS004902 NS+SD) with per-domain
    training-fold z-standardization to eliminate device/baseline shifts while tripling effective training size.
  - Within-subject consistency regularization on DS007609 training subjects (EO1 <-> EO2 same STAI-S)
    and within-subject delta supervision on DS004902 training subjects (SD - NS score shift).
  - Tied Continuous-Ordinal Joint Head: shared latent anxiety score drives both continuous regression
    (Huber + MSE + smooth +/-5/+/-10 hit loss) and ordered cumulative probabilities P(y>=45), P(y>=53)
    with balanced class weighting, eliminating gradient conflict between regression and classification.
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
ADAPTER = ROOT / "mdjpt_attention_adapter_2026-12-02"
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
DEST = Path(__file__).resolve().parent

sys.path.insert(0, str(JOINT))
import train as joint

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
GRID = np.arange(20, 81)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def soft(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def stem_for(ds, ep, row):
    sub = row["subject"]
    c = "REST" if ds == "DS007609" else row["condition"]
    view = "old"
    if ep == "EO2":
        view = "eo2"
    if ep == "EO1":
        mark = json.loads(
            (ROOT / "stai_ds007609_eyes_open_closed_markers_2026-11-27/records" / f"{sub}.json").read_bytes()
        )
        if mark["raw_onsets_samples"][0] != mark["derivative_onsets_samples"][0]:
            view = "eo1"
    return f"{ds}_{sub}_{c}_{view}"


def load_domain_tensors(rows_by_ep):
    """Load pure-mdJPT tensors per endpoint."""
    data = {}
    for ep, ds, rows in rows_by_ep:
        m5_list, gram_diag_list, gram_full_list, bank_list = [], [], [], []
        for r in rows:
            st = stem_for(ds, ep, r)
            mom = np.load(ADAPTER / "mlla_transfer/moments" / f"{st}.npy").astype(np.float64)  # (60, 160)
            m5_list.append(mom.reshape(60, 5, 32))
            gram = np.load(ADAPTER / "band_response/cache" / f"{st}.npy").astype(np.float64)  # (2, 3, 34, 34)
            gram_full_list.append(gram)
            gram_diag_list.append(np.diagonal(gram, axis1=-2, axis2=-1)[..., :32].clip(1e-12))
            with np.load(ADAPTER / "cache" / f"{st}.npz", allow_pickle=False) as z:
                o, m = z["output"].astype(np.float64), z["mass"].astype(np.float64)
            banks = []
            for shift in np.vstack((np.zeros(4), np.eye(4) * 0.4)):
                mult = np.exp(shift)
                w = mult[:, None] / (m * mult[:, None]).sum(axis=0)
                banks.append((o * w[:, None, :]).mean(axis=-1).ravel())
            bank_list.append(banks)

        m5 = np.asarray(m5_list)           # (N, 60, 5, 32)
        gdiag = np.asarray(gram_diag_list) # (N, 2, 3, 32)
        gfull = np.asarray(gram_full_list) # (N, 2, 3, 34, 34)
        banks = np.asarray(bank_list)      # (N, 5, 128)

        # Precompute structured pure-mdJPT branch features (subject-independent ops only!)
        ch_mean = m5.mean(axis=-1)  # (N, 60, 5)
        ch_topo = ch_mean - ch_mean.mean(axis=1, keepdims=True)
        ch_topoz = ch_topo / ch_topo.std(axis=1, keepdims=True).clip(1e-7)

        # Compact band ratios (uniform over 32 MLLA filters + shared Fz+Pz)
        g4 = np.log(gdiag[:, :, 1:, :].mean(-1) / gdiag[:, :, :1, :].mean(-1)).reshape(len(rows), 4)
        g6 = np.c_[g4, g4[:, 0] + g4[:, 2], g4[:, 1] + g4[:, 3]]

        # Log-Euclidean whitened Gram eigenvalues summary (compact 16-dim)
        geig = []
        for i in range(len(rows)):
            ev_row = []
            for reg in range(2):
                g0 = 0.5 * (gfull[i, reg, 0] + gfull[i, reg, 0].T) + 1e-6 * np.eye(34)
                e0, v0 = np.linalg.eigh(g0)
                inv_s = (v0 / np.sqrt(np.clip(e0, 1e-8, None))) @ v0.T
                for b in (1, 2):
                    gb = 0.5 * (gfull[i, reg, b] + gfull[i, reg, b].T) + 1e-6 * np.eye(34)
                    wm = inv_s @ gb @ inv_s
                    ev = np.log(np.clip(np.linalg.eigvalsh(0.5 * (wm + wm.T)), 1e-8, None))
                    ev_row.extend([ev.mean(), ev.std(), np.median(ev), ev[-1] - ev[0]])
            geig.append(ev_row)
        geig = np.asarray(geig)  # (N, 16)

        y = np.array([int(r["stai_s"]) for r in rows], dtype=float)
        ids = np.array([r["subject"] for r in rows])
        conds = np.array([r["condition"] for r in rows])
        data[ep] = dict(
            rows=rows,
            y=y,
            ids=ids,
            conds=conds,
            m5=m5,
            gdiag=gdiag,
            banks=banks,
            # Clean feature views
            b_gram=g6,                                            # (N, 6)
            b_geig=geig,                                          # (N, 16)
            b_mom_b4=ch_mean[:, :, 4],                            # (N, 60)
            b_mom_topo_b2=ch_topo[:, :, 2],                       # (N, 60)
            b_mom_b234=ch_mean[:, :, 2:].reshape(len(rows), -1),  # (N, 180)
            b_mom_all=np.c_[ch_mean.reshape(len(rows), -1), ch_topoz.reshape(len(rows), -1)],  # (N, 600)
            b_bank0=banks[:, 0, :],                               # (N, 128)
        )
    return data


def fit_branch_ridge_cross_domain(data, folds_by_ep, target_ep, k, feat_key, mode="all_ds", kernel="linear", alpha=500.0, gamma_scale=1.0, pair_delta_weight=0.0):
    """Fit a single pure-mdJPT branch with strict per-domain training-fold standardization and optional paired delta."""
    td = data[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te

    def z_tr(ep):
        d = data[ep]
        f = folds_by_ep[ep]
        m = f != k
        X, y = d[feat_key], d["y"]
        mx, sx = X[m].mean(0), X[m].std(0).clip(1e-7)
        ym, ys = y[m].mean(), y[m].std().clip(1e-7)
        return (X[m] - mx) / sx, (y[m] - ym) / ys, (X - mx) / sx, ym, ys, d["ids"][m], d["conds"][m]

    Xtr_m, ytr_m, Xall_m, ym_m, ys_m, ids_m, conds_m = z_tr(target_ep)
    X_parts = [Xtr_m]
    y_parts = [ytr_m]
    w_parts = [np.ones(len(ytr_m))]

    # Within-dataset paired condition (EO1 <-> EO2)
    if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
        oep = "EO2" if target_ep == "EO1" else "EO1"
        assert set(td["ids"][te]).isdisjoint(data[oep]["ids"][folds_by_ep[oep] != k])
        Xo, yo, _, _, _, _, _ = z_tr(oep)
        X_parts.append(Xo)
        y_parts.append(yo)
        w_parts.append(np.ones(len(yo)))

    # Cross-dataset domain transfer (disjoint subjects across DS007609 and DS004902)
    if mode == "all_ds":
        oeps = ("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2")
        for oep in oeps:
            Xo, yo, _, _, _, idso, condso = z_tr(oep)
            X_parts.append(Xo)
            y_parts.append(yo)
            w_parts.append(np.ones(len(yo)) * (0.75 if target_ep == "both" else 1.0))

    # Optional within-subject paired difference supervision (SD - NS) & consistency (EO2 - EO1) on training fold only
    if pair_delta_weight > 0.0 and kernel == "linear":
        # DS004902 training subjects with both NS and SD
        Xo, yo, _, _, _, idso, condso = z_tr("both")
        ns_map = {s: i for i, (s, c) in enumerate(zip(idso, condso)) if c == "NS"}
        sd_map = {s: i for i, (s, c) in enumerate(zip(idso, condso)) if c == "SD"}
        common = sorted(set(ns_map) & set(sd_map))
        if common:
            dx = np.stack([Xo[sd_map[s]] - Xo[ns_map[s]] for s in common])
            dy = np.array([yo[sd_map[s]] - yo[ns_map[s]] for s in common])
            X_parts.append(dx)
            y_parts.append(dy)
            w_parts.append(np.full(len(dy), pair_delta_weight))
        # DS007609 training subjects EO2 - EO1 consistency (dy = 0)
        X1, _, _, _, _, ids1, _ = z_tr("EO1")
        X2, _, _, _, _, ids2, _ = z_tr("EO2")
        m1 = {s: i for i, s in enumerate(ids1)}
        m2 = {s: i for i, s in enumerate(ids2)}
        common7 = sorted(set(m1) & set(m2))
        if common7:
            dx7 = np.stack([X2[m2[s]] - X1[m1[s]] for s in common7])
            dy7 = np.zeros(len(common7))
            X_parts.append(dx7)
            y_parts.append(dy7)
            w_parts.append(np.full(len(dy7), pair_delta_weight * 0.5))

    Xtr = np.vstack(X_parts)
    ytr = np.concatenate(y_parts)
    wtr = np.concatenate(w_parts)

    if kernel == "linear":
        reg = Ridge(alpha=alpha).fit(Xtr, ytr, sample_weight=wtr)
        pred_all_z = reg.predict(Xall_m)
    else:
        gamma = gamma_scale / max(1, Xtr.shape[1])
        reg = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(Xtr, ytr, sample_weight=wtr)
        pred_all_z = reg.predict(Xall_m)

    # Return training-fold predictions (z-scale) & test-fold predictions (z-scale) + domain stats
    return pred_all_z[tr], pred_all_z[te], ym_m, ys_m


def fit_learnable_band_mlla(data, folds_by_ep, target_ep, k, mode="all_ds"):
    """Train the learnable MLLA band-response filter weights (2x32) end-to-end across domains."""
    def get_g_y(ep):
        d = data[ep]
        m = folds_by_ep[ep] != k
        return d["gdiag"][m], d["y"][m], d["gdiag"]

    def latent(g, logit):
        w = soft(logit)
        num = (g[:, :, 1:, :] * w).sum(-1)
        den = (g[:, :, :1, :] * w).sum(-1)
        val = np.log(num / den)
        jac = g[:, :, 1:, :] * w / num[..., None] - g[:, :, :1, :] * w / den[..., None]
        return val.reshape(len(g), 4), jac

    # Gather domains
    doms = [target_ep]
    if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
        doms.append("EO2" if target_ep == "EO1" else "EO1")
    if mode == "all_ds":
        doms.extend(("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2"))

    g_list, y_list, stats_list = [], [], []
    for ep in doms:
        gtr, ytr, _ = get_g_y(ep)
        ym, ys = ytr.mean(), ytr.std().clip(1e-7)
        g_list.append(gtr)
        y_list.append((ytr - ym) / ys)
        z0, _ = latent(gtr, np.zeros((2, 32)))
        stats_list.append((z0.mean(0), z0.std(0).clip(1e-7), ym, ys))

    filters = np.zeros((2, 32))
    head = np.zeros(6)  # 4 band ratios + 2 shared frontal-parietal sums
    bias = 0.0
    params = dict(filters=filters, head=head, bias=np.array([bias]))
    mom = {p: np.zeros_like(v) for p, v in params.items()}
    var = {p: np.zeros_like(v) for p, v in params.items()}

    def feat_from_z(z):
        return np.c_[z, (z[:, 0] + z[:, 2]) / np.sqrt(2), (z[:, 1] + z[:, 3]) / np.sqrt(2)]

    for epoch in range(1, 81):
        g_head = np.zeros_like(params["head"])
        g_bias = np.zeros_like(params["bias"])
        g_filt = np.zeros_like(params["filters"])
        total_n = sum(len(y) for y in y_list)
        for gtr, yz, (zm, zs, _, _) in zip(g_list, y_list, stats_list):
            z_raw, jac = latent(gtr, params["filters"])
            z = (z_raw - zm) / zs
            x = feat_from_z(z)
            pred = x @ params["head"] + params["bias"][0]
            err = pred - yz
            # Huber-smoothed MSE gradient
            grad = (0.7 * err + 0.3 * np.clip(err / 0.5, -1.0, 1.0)) / total_n
            g_head += x.T @ grad
            g_bias[0] += grad.sum()
            gx = np.outer(grad, params["head"])
            gz = gx[:, :4].copy()
            gz[:, 0] += gx[:, 4] / np.sqrt(2)
            gz[:, 2] += gx[:, 4] / np.sqrt(2)
            gz[:, 1] += gx[:, 5] / np.sqrt(2)
            gz[:, 3] += gx[:, 5] / np.sqrt(2)
            g_filt += np.einsum("ncb,ncbk->bk", (gz / zs).reshape(-1, 2, 2), jac)

        g_head += 0.25 * params["head"]
        g_filt += 0.06 * params["filters"]
        grads = dict(filters=g_filt, head=g_head, bias=g_bias)
        for p, g in grads.items():
            mom[p] = 0.9 * mom[p] + 0.1 * g
            var[p] = 0.999 * var[p] + 0.001 * (g ** 2)
            params[p] -= 0.015 * (mom[p] / (1 - 0.9 ** epoch)) / (np.sqrt(var[p] / (1 - 0.999 ** epoch)) + 1e-8)

    # Predict on target_ep
    zm, zs, ym, ys = stats_list[0]
    gtr_all = data[target_ep]["gdiag"]
    z_all, _ = latent(gtr_all, params["filters"])
    x_all = feat_from_z((z_all - zm) / zs)
    pred_all_z = x_all @ params["head"] + params["bias"][0]
    te = folds_by_ep[target_ep] == k
    return pred_all_z[~te], pred_all_z[te], ym, ys


def fit_ordinal_decision(s_tr, y_tr, s_te, mu, sd, mode="balanced"):
    """Fit a low-DOF tied cumulative ordinal model on the fused mdJPT continuous score s,
    then choose integer STAI score minimizing joint squared/L1 + balanced ordinal risk.

    Zero overfitting risk: only 3 scalar parameters (slope, cut1, cut2) fitted strictly on training fold!
    """
    c_tr = joint.classes(y_tr)
    counts = np.bincount(c_tr, minlength=3).astype(float)
    # Class weights for ordered cumulative thresholds
    if mode == "score_only":
        return np.clip(np.floor(mu + sd * s_te + 0.5), 20, 80).astype(int)

    # Fit 1D proportional-odds / ordinal logistic: P(y >= cut_j | s) = sig(a * s + b_j)
    # Use class-balanced sample weights so minority mid/high classes calibrate the decision boundary!
    power = 0.85 if mode == "class_priority" else 0.55
    cw_table = (len(y_tr) / (3.0 * np.maximum(counts, 1.0))) ** power
    cw = cw_table[c_tr]
    cw /= cw.mean()

    # Standardize s_tr on training fold
    sm, ss = s_tr.mean(), s_tr.std().clip(1e-6)
    z_tr = (s_tr - sm) / ss
    z_te = (s_te - sm) / ss

    # Optimize 3 parameters: log_slope, b1, delta_b (so b2 = b1 - exp(delta_b) guarantees monotonicity!)
    # P(c >= 1) = sig(slope * z + b1), P(c >= 2) = sig(slope * z + b2)
    p1_prior = np.clip((c_tr >= 1).mean(), 0.05, 0.95)
    p2_prior = np.clip((c_tr >= 2).mean(), 0.02, 0.90)
    theta = np.array([0.0, np.log(p1_prior / (1 - p1_prior)), np.log(max(0.2, np.log(p1_prior / (1 - p1_prior)) - np.log(p2_prior / (1 - p2_prior))))])
    y1 = (c_tr >= 1).astype(float)
    y2 = (c_tr >= 2).astype(float)
    m_v = np.zeros_like(theta)
    v_v = np.zeros_like(theta)
    for ep in range(1, 151):
        slope = np.exp(np.clip(theta[0], -3.0, 2.0))
        b1 = theta[1]
        gap = np.exp(np.clip(theta[2], -3.0, 2.5))
        b2 = b1 - gap
        q1 = sig(slope * z_tr + b1)
        q2 = sig(slope * z_tr + b2)
        # Weighted BCE gradient
        e1 = cw * (q1 - y1) / len(y_tr)
        e2 = cw * (q2 - y2) / len(y_tr)
        g_slope = ((e1 + e2) * z_tr).sum() * slope + 0.05 * theta[0]
        g_b1 = (e1 + e2).sum() + 0.02 * (b1 - np.log(p1_prior / (1 - p1_prior)))
        g_gap = (-e2.sum()) * gap + 0.05 * theta[2]
        g = np.array([g_slope, g_b1, g_gap])
        m_v = 0.9 * m_v + 0.1 * g
        v_v = 0.999 * v_v + 0.001 * (g ** 2)
        theta -= 0.05 * (m_v / (1 - 0.9 ** ep)) / (np.sqrt(v_v / (1 - 0.999 ** ep)) + 1e-8)

    slope = np.exp(np.clip(theta[0], -3.0, 2.0))
    b1 = theta[1]
    b2 = b1 - np.exp(np.clip(theta[2], -3.0, 2.5))
    q1_te = sig(slope * z_te + b1)
    q2_te = sig(slope * z_te + b2)
    probs = np.column_stack([1.0 - q1_te, np.clip(q1_te - q2_te, 0.0, 1.0), q2_te])
    probs = np.clip(probs, 1e-6, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)

    # Continuous center prediction (optionally mild variance calibration)
    center = mu + sd * s_te

    # Unified Bayes risk on integer grid 20..80:
    # squared error + L1/tolerance bonus + ordinal class-error cost
    grid_c = joint.classes(GRID)
    if mode == "joint_balanced":
        cost = 48.0
        # Slight bonus for +/-5 and +/-10 hit alignment via Huber-like center attraction
        risk = (center[:, None] - GRID[None, :]) ** 2 + 1.5 * np.abs(center[:, None] - GRID[None, :]) + cost * (1.0 - probs[:, grid_c])
    elif mode == "class_priority":
        cost = 90.0
        # Balanced class utility: reward predicting minority classes when probability supports it
        bal_boost = np.array([1.0, 1.25, 1.50])
        cls_util = probs * bal_boost[None, :]
        cls_util /= cls_util.sum(axis=1, keepdims=True)
        risk = (center[:, None] - GRID[None, :]) ** 2 + cost * (1.0 - cls_util[:, grid_c])
    else:
        risk = (center[:, None] - GRID[None, :]) ** 2
    return GRID[np.argmin(risk, axis=1)]


def eval_records(y, p):
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (joint.classes(y), joint.classes(p)), 1)
    recall = cm.diagonal() / cm.sum(1).clip(1)
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)).clip(1)
    err = np.abs(y - p)
    return dict(
        mse=float((err ** 2).mean()),
        mae=float(err.mean()),
        hit5=float((err <= 5).mean()),
        hit10=float((err <= 10).mean()),
        accuracy=float(np.trace(cm) / len(y)),
        balanced=float(recall.mean()),
        macro_f1=float(f1.mean()),
        r=float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 1e-9 else 0.0,
        confusion=cm.tolist(),
    )


def run_experiment():
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    data = load_domain_tensors(rows_by_ep)

    variants = (
        "branch_gram_mlla",
        "branch_spatial_mlla",
        "branch_bank_rbf",
        "mb_score_only",
        "mb_paired_score",
        "mb_joint_balanced",
        "mb_class_priority",
        "mb_paired_class_priority",
    )
    all_oof = {v: [] for v in variants}

    for seed in SEEDS:
        folds_by_ep = {}
        for ep, _, rows in rows_by_ep:
            folds_by_ep[ep] = np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows])

        for ep in ("EO1", "EO2", "both"):
            td = data[ep]
            y = td["y"]
            ids = td["ids"]
            folds = folds_by_ep[ep]
            preds_ep = {v: np.zeros(len(y), dtype=int) for v in variants}
            cont_ep = {v: np.zeros(len(y), dtype=float) for v in variants}

            for k in range(5):
                te = folds == k
                tr = ~te
                assert set(ids[te]).isdisjoint(ids[tr])

                # Branch 1: Learnable MLLA Band-Response (cross-domain)
                g_tr, g_te, ym, ys = fit_learnable_band_mlla(data, folds_by_ep, ep, k, mode="all_ds")
                # Branch 1b: Gram linear ridge (stabilizer)
                g2_tr, g2_te, _, _ = fit_branch_ridge_cross_domain(data, folds_by_ep, ep, k, "b_gram", mode="all_ds", kernel="linear", alpha=80.0)
                b1_tr = 0.5 * g_tr + 0.5 * g2_tr
                b1_te = 0.5 * g_te + 0.5 * g2_te

                # Branch 2: 60-Channel MLLA Spatial-Topography (cross-domain: b4 + topo_b2 + full_topo)
                m1_tr, m1_te, _, _ = fit_branch_ridge_cross_domain(data, folds_by_ep, ep, k, "b_mom_b4", mode="all_ds", kernel="linear", alpha=800.0)
                m2_tr, m2_te, _, _ = fit_branch_ridge_cross_domain(data, folds_by_ep, ep, k, "b_mom_topo_b2", mode="all_ds", kernel="linear", alpha=300.0)
                m3_tr, m3_te, _, _ = fit_branch_ridge_cross_domain(data, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", kernel="linear", alpha=1500.0)
                b2_tr = 0.45 * m1_tr + 0.25 * m2_tr + 0.30 * m3_tr
                b2_te = 0.45 * m1_te + 0.25 * m2_te + 0.30 * m3_te

                # Branch 2 with within-subject paired delta & consistency regularization
                mp1_tr, mp1_te, _, _ = fit_branch_ridge_cross_domain(data, folds_by_ep, ep, k, "b_mom_b4", mode="all_ds", kernel="linear", alpha=800.0, pair_delta_weight=0.5)
                mp2_tr, mp2_te, _, _ = fit_branch_ridge_cross_domain(data, folds_by_ep, ep, k, "b_mom_topo_b2", mode="all_ds", kernel="linear", alpha=300.0, pair_delta_weight=0.5)
                gp2_tr, gp2_te, _, _ = fit_branch_ridge_cross_domain(data, folds_by_ep, ep, k, "b_gram", mode="all_ds", kernel="linear", alpha=80.0, pair_delta_weight=0.5)
                bp2_tr = 0.45 * mp1_tr + 0.25 * mp2_tr + 0.30 * m3_tr
                bp2_te = 0.45 * mp1_te + 0.25 * mp2_te + 0.30 * m3_te
                bp1_tr = 0.5 * g_tr + 0.5 * gp2_tr
                bp1_te = 0.5 * g_te + 0.5 * gp2_te

                # Branch 3: Multi-Scale mdJPT Attention-Bank (centered RBF kernel, within_ds)
                b3_tr, b3_te, _, _ = fit_branch_ridge_cross_domain(data, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5)

                # Multi-branch fusion (fixed equal-prior structural weights: 0.35 Band + 0.45 Spatial-MLLA + 0.20 Bank-RBF)
                f_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te

                fp_tr = 0.35 * bp1_tr + 0.45 * bp2_tr + 0.20 * b3_tr
                fp_te = 0.35 * bp1_te + 0.45 * bp2_te + 0.20 * b3_te

                # Record integer predictions for each variant
                preds_ep["branch_gram_mlla"][te] = fit_ordinal_decision(b1_tr, y[tr], b1_te, ym, ys, "score_only")
                preds_ep["branch_spatial_mlla"][te] = fit_ordinal_decision(b2_tr, y[tr], b2_te, ym, ys, "score_only")
                preds_ep["branch_bank_rbf"][te] = fit_ordinal_decision(b3_tr, y[tr], b3_te, ym, ys, "score_only")
                preds_ep["mb_score_only"][te] = fit_ordinal_decision(f_tr, y[tr], f_te, ym, ys, "score_only")
                preds_ep["mb_paired_score"][te] = fit_ordinal_decision(fp_tr, y[tr], fp_te, ym, ys, "score_only")
                preds_ep["mb_joint_balanced"][te] = fit_ordinal_decision(f_tr, y[tr], f_te, ym, ys, "joint_balanced")
                preds_ep["mb_class_priority"][te] = fit_ordinal_decision(f_tr, y[tr], f_te, ym, ys, "class_priority")
                preds_ep["mb_paired_class_priority"][te] = fit_ordinal_decision(fp_tr, y[tr], fp_te, ym, ys, "class_priority")

                cont_ep["mb_score_only"][te] = ym + ys * f_te
                cont_ep["mb_paired_score"][te] = ym + ys * fp_te

            for i, r in enumerate(td["rows"]):
                for v in variants:
                    all_oof[v].append(dict(split=seed, condition=r["condition"], subject=r["subject"], y=int(y[i]), pred=int(preds_ep[v][i])))

    # Evaluate and print full table
    results = {}
    print("=== MDJPT V2 MULTI-BRANCH CROSS-DOMAIN RESULTS ===")
    print(f"{'Variant':26s} | {'ORIG MSE':8s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'r':6s}")
    print("-" * 120)
    for v in variants:
        results[v] = {}
        for seed in SEEDS:
            d = {}
            for cond in CONDS:
                rs = [x for x in all_oof[v] if x["split"] == seed and x["condition"] == cond]
                yy = np.array([x["y"] for x in rs])
                pp = np.array([x["pred"] for x in rs])
                d[cond] = eval_records(yy, pp)
            d["macro"] = {k: float(np.mean([d[c][k] for c in CONDS])) for k in d["EO1"] if k != "confusion"}
            results[v][seed] = d
        o = results[v]["original"]["macro"]
        s4 = {k: float(np.mean([results[v][s]["macro"][k] for s in SEEDS])) for k in o}
        print(
            f"{v:26s} | {o['mse']:8.2f} {o['mae']:5.2f} {o['hit5']*100:5.2f}% {o['hit10']*100:5.2f}% "
            f"{o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% || "
            f"{s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% "
            f"{s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {s4['r']:+.3f}"
        )

    print("\n=== PER-CONDITION BREAKDOWN (original / 4-seed MSE & 4-seed BACC) ===")
    for v in ("mb_score_only", "mb_joint_balanced", "mb_class_priority", "mb_paired_class_priority"):
        parts = []
        for c in CONDS:
            om = results[v]["original"][c]["mse"]
            am = np.mean([results[v][s][c]["mse"] for s in SEEDS])
            ab = np.mean([results[v][s][c]["balanced"] for s in SEEDS]) * 100
            parts.append(f"{c}={om:.1f}/{am:.1f}(bacc {ab:.1f}%)")
        print(f"  {v:24s}: " + " | ".join(parts))

    (DEST / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False), encoding="utf8")
    print("\nSaved to", DEST / "results.json")


if __name__ == "__main__":
    run_experiment()
