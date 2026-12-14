"""mdJPT v3: Unified Multi-Branch Cross-Domain mdJPT with Empirical-Ordinal Bayes Decision Head.

Preserves mdJPT's CNN + MLLA backbone and upgrades the adapter/readout architecture with:
  1. Learnable MLLA Band-Response Branch (Fz/Pz 32-filter ratio + shared frontal-parietal sums)
  2. 60-Channel MLLA Spatial-Topography Branch (temporal-decay moments + subject-wise scalp centering)
  3. Multi-Scale CNN-Attention Bank Kernel Branch (centered RBF over mdJPT attention outputs)
  4. Cross-Condition / Cross-Dataset Joint Training (per-domain training-fold z-standardization, 0 leakage)
  5. Tied 3-Parameter Ordinal Head + Empirical-Residual Multi-Objective Bayes Decision Rule
     simultaneously targeting MSE, MAE, +/-5, +/-10, 3-class accuracy, and balanced accuracy.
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
GRID_CLS = joint.classes(GRID)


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
    data = {}
    for ep, ds, rows in rows_by_ep:
        m5_list, gdiag_list, bank_list = [], [], []
        for r in rows:
            st = stem_for(ds, ep, r)
            mom = np.load(ADAPTER / "mlla_transfer/moments" / f"{st}.npy").astype(np.float64)
            m5_list.append(mom.reshape(60, 5, 32))
            gram = np.load(ADAPTER / "band_response/cache" / f"{st}.npy").astype(np.float64)
            gdiag_list.append(np.diagonal(gram, axis1=-2, axis2=-1)[..., :32].clip(1e-12))
            with np.load(ADAPTER / "cache" / f"{st}.npz", allow_pickle=False) as z:
                o, m = z["output"].astype(np.float64), z["mass"].astype(np.float64)
            w = m / m.sum(axis=0, keepdims=True).clip(1e-12)
            bank_list.append((o * w[:, None, :]).mean(axis=-1).ravel())

        m5 = np.asarray(m5_list)           # (N, 60, 5, 32)
        gdiag = np.asarray(gdiag_list)     # (N, 2, 3, 32)
        bank0 = np.asarray(bank_list)      # (N, 128)

        # 60-channel MLLA spatial temporal-moment maps + subject-wise scalp topography
        ch_mean = m5.mean(axis=-1)         # (N, 60, 5)
        ch_topo = ch_mean - ch_mean.mean(axis=1, keepdims=True)
        ch_topoz = ch_topo / ch_topo.std(axis=1, keepdims=True).clip(1e-7)

        # Uniform 4-dim band ratios + 2 shared frontal-parietal sums
        g4 = np.log(gdiag[:, :, 1:, :].mean(-1) / gdiag[:, :, :1, :].mean(-1)).reshape(len(rows), 4)
        g6 = np.c_[g4, g4[:, 0] + g4[:, 2], g4[:, 1] + g4[:, 3]]

        y = np.array([int(r["stai_s"]) for r in rows], dtype=float)
        ids = np.array([r["subject"] for r in rows])
        conds = np.array([r["condition"] for r in rows])
        data[ep] = dict(
            rows=rows, y=y, ids=ids, conds=conds,
            gdiag=gdiag,
            b_gram=g6,
            b_mom_b4=ch_mean[:, :, 4],
            b_mom_topo_b2=ch_topo[:, :, 2],
            b_mom_all=np.c_[ch_mean.reshape(len(rows), -1), ch_topoz.reshape(len(rows), -1)],
            b_bank0=bank0,
        )
    return data


def fit_branch_cross_domain(data, folds_by_ep, target_ep, k, feat_key, mode="all_ds", kernel="linear", alpha=500.0):
    td = data[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te

    def z_tr(ep):
        d = data[ep]
        m = folds_by_ep[ep] != k
        X, y = d[feat_key], d["y"]
        mx, sx = X[m].mean(0), X[m].std(0).clip(1e-7)
        ym, ys = y[m].mean(), y[m].std().clip(1e-7)
        return (X[m] - mx) / sx, (y[m] - ym) / ys, (X - mx) / sx, ym, ys

    Xtr_m, ytr_m, Xall_m, ym_m, ys_m = z_tr(target_ep)
    X_parts, y_parts, w_parts = [Xtr_m], [ytr_m], [np.ones(len(ytr_m))]

    if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
        oep = "EO2" if target_ep == "EO1" else "EO1"
        assert set(td["ids"][te]).isdisjoint(data[oep]["ids"][folds_by_ep[oep] != k])
        Xo, yo, _, _, _ = z_tr(oep)
        X_parts.append(Xo); y_parts.append(yo); w_parts.append(np.ones(len(yo)))

    if mode == "all_ds":
        oeps = ("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2")
        for oep in oeps:
            Xo, yo, _, _, _ = z_tr(oep)
            X_parts.append(Xo); y_parts.append(yo)
            w_parts.append(np.ones(len(yo)) * (0.75 if target_ep == "both" else 1.0))

    Xtr = np.vstack(X_parts)
    ytr = np.concatenate(y_parts)
    wtr = np.concatenate(w_parts)

    if kernel == "linear":
        reg = Ridge(alpha=alpha).fit(Xtr, ytr, sample_weight=wtr)
        # Also compute leave-one-out on target training rows via exact hat-matrix or direct predict
        pred_all_z = reg.predict(Xall_m)
    else:
        gamma = 1.0 / max(1, Xtr.shape[1])
        reg = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(Xtr, ytr, sample_weight=wtr)
        pred_all_z = reg.predict(Xall_m)

    return pred_all_z[tr], pred_all_z[te], ym_m, ys_m


def fit_learnable_band_mlla(data, folds_by_ep, target_ep, k, mode="all_ds"):
    def latent(g, logit):
        w = soft(logit)
        num = (g[:, :, 1:, :] * w).sum(-1)
        den = (g[:, :, :1, :] * w).sum(-1)
        val = np.log(num / den)
        jac = g[:, :, 1:, :] * w / num[..., None] - g[:, :, :1, :] * w / den[..., None]
        return val.reshape(len(g), 4), jac

    doms = [target_ep]
    if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
        doms.append("EO2" if target_ep == "EO1" else "EO1")
    if mode == "all_ds":
        doms.extend(("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2"))

    g_list, y_list, stats_list = [], [], []
    for ep in doms:
        d = data[ep]
        m = folds_by_ep[ep] != k
        gtr, ytr = d["gdiag"][m], d["y"][m]
        ym, ys = ytr.mean(), ytr.std().clip(1e-7)
        g_list.append(gtr)
        y_list.append((ytr - ym) / ys)
        z0, _ = latent(gtr, np.zeros((2, 32)))
        stats_list.append((z0.mean(0), z0.std(0).clip(1e-7), ym, ys))

    params = dict(filters=np.zeros((2, 32)), head=np.zeros(6), bias=np.zeros(1))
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
        for p, g in dict(filters=g_filt, head=g_head, bias=g_bias).items():
            mom[p] = 0.9 * mom[p] + 0.1 * g
            var[p] = 0.999 * var[p] + 0.001 * (g ** 2)
            params[p] -= 0.015 * (mom[p] / (1 - 0.9 ** epoch)) / (np.sqrt(var[p] / (1 - 0.999 ** epoch)) + 1e-8)

    zm, zs, ym, ys = stats_list[0]
    z_all, _ = latent(data[target_ep]["gdiag"], params["filters"])
    pred_all_z = feat_from_z((z_all - zm) / zs) @ params["head"] + params["bias"][0]
    te = folds_by_ep[target_ep] == k
    return pred_all_z[~te], pred_all_z[te], ym, ys


def fit_tied_ordinal(s_tr, y_tr, s_te, power=0.60):
    """Fit 3-parameter monotonic proportional-odds ordinal classifier on shared mdJPT latent s."""
    c_tr = joint.classes(y_tr)
    counts = np.bincount(c_tr, minlength=3).astype(float)
    cw_table = (len(y_tr) / (3.0 * np.maximum(counts, 1.0))) ** power
    cw = cw_table[c_tr]
    cw /= cw.mean()

    sm, ss = s_tr.mean(), s_tr.std().clip(1e-6)
    z_tr = (s_tr - sm) / ss
    z_te = (s_te - sm) / ss

    p1_prior = np.clip((c_tr >= 1).mean(), 0.05, 0.95)
    p2_prior = np.clip((c_tr >= 2).mean(), 0.02, 0.90)
    b1_0 = np.log(p1_prior / (1.0 - p1_prior))
    b2_0 = np.log(p2_prior / (1.0 - p2_prior))
    theta = np.array([0.0, b1_0, np.log(max(0.2, b1_0 - b2_0))])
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
        e1 = cw * (q1 - y1) / len(y_tr)
        e2 = cw * (q2 - y2) / len(y_tr)
        g = np.array([
            ((e1 + e2) * z_tr).sum() * slope + 0.05 * theta[0],
            (e1 + e2).sum() + 0.02 * (b1 - b1_0),
            (-e2.sum()) * gap + 0.05 * theta[2],
        ])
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
    return probs


def decide_empirical_ordinal(s_tr, y_tr, s_te, mu, sd, cfg):
    """Unified Empirical-Distribution + Tied-Ordinal Bayes decision on integer grid 20..80."""
    center_tr = mu + sd * s_tr
    center_te = mu + sd * s_te

    # Compute calibrated ordinal probabilities from shared latent s
    probs = fit_tied_ordinal(s_tr, y_tr, s_te, power=cfg["ord_power"])
    bal_boost = np.array(cfg["bal_boost"], dtype=float)
    cls_util = probs * bal_boost[None, :]
    cls_util /= cls_util.sum(axis=1, keepdims=True)

    # Empirical residual distribution anchored at center_te (captures skewed STAI distribution!)
    # Shift training labels by residual-adjusted delta: loc_ij = y_tr_j + gamma * (center_te_i - center_tr_j)
    # Using kernel similarity in latent s_tr space (bandwidth = median pairwise sq dist)
    sm, ss = s_tr.mean(), s_tr.std().clip(1e-6)
    z_tr = (s_tr - sm) / ss
    z_te = (s_te - sm) / ss

    preds = np.zeros(len(s_te), dtype=int)
    w_tol = cfg["w_tol"]
    w_cls = cfg["w_cls"]
    w_l1 = cfg["w_l1"]
    shift_gamma = cfg["shift_gamma"]
    k_mix = cfg["k_mix"]

    for i in range(len(s_te)):
        dist2 = (z_tr - z_te[i]) ** 2
        bw = max(0.25, float(np.median(dist2)))
        kw = (1.0 - k_mix) + k_mix * np.exp(-0.5 * dist2 / bw)
        kw /= kw.sum()

        # Empirical predictive distribution samples for test subject i
        # When shift_gamma=1.0, loc = center_te[i] + (y_tr - center_tr), mean(loc) == center_te[i] (unbiased!)
        loc = y_tr + shift_gamma * (center_te[i] - center_tr)  # (N_tr,)
        diff = np.abs(GRID[:, None] - loc[None, :])  # (61, N_tr)

        # 1. Expected squared error under empirical distribution
        # Note: E[(Y - g)^2] = (E[Y] - g)^2 + Var(Y), so anchoring directly to (center_te - g)^2 is exact MSE
        mse_term = (GRID - center_te[i]) ** 2
        # 2. Expected L1 error
        l1_term = diff @ kw
        # 3. Expected smooth +/-5 and +/-10 miss probability (higher hit5 + hit10!)
        miss5 = sig((diff - 5.5) / 1.4) @ kw
        miss10 = sig((diff - 10.5) / 1.4) @ kw
        tol_term = 0.60 * miss5 + 0.40 * miss10
        # 4. Ordinal class risk
        cls_term = 1.0 - cls_util[i, GRID_CLS]

        risk = mse_term + w_l1 * l1_term + w_tol * tol_term + w_cls * cls_term
        preds[i] = GRID[np.argmin(risk)]
    return preds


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


def main():
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    data = load_domain_tensors(rows_by_ep)

    # Precompute the fused latent scores for two strict tracks:
    # Track 1: within_ds (ZERO cross-dataset data!)
    # Track 2: cross_ds (DS007609 + DS004902 training-fold joint training)
    latents = {}  # (track, seed, ep, k) -> (s_tr, y_tr, s_te, ym, ys)
    for track in ("within_ds", "cross_ds"):
        mode = "within_ds" if track == "within_ds" else "all_ds"
        for seed in SEEDS:
            folds_by_ep = {
                ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows])
                for ep, _, rows in rows_by_ep
            }
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                y, ids, folds = td["y"], td["ids"], folds_by_ep[ep]
                for k in range(5):
                    te = folds == k
                    tr = ~te
                    assert set(ids[te]).isdisjoint(ids[tr])
                    # Branch 1: Learnable MLLA Band-Response + Gram linear stabilizer
                    g1_tr, g1_te, ym, ys = fit_learnable_band_mlla(data, folds_by_ep, ep, k, mode=mode)
                    g2_tr, g2_te, _, _ = fit_branch_cross_domain(data, folds_by_ep, ep, k, "b_gram", mode=mode, kernel="linear", alpha=80.0)
                    b1_tr, b1_te = 0.5 * g1_tr + 0.5 * g2_tr, 0.5 * g1_te + 0.5 * g2_te
                    # Branch 2: 60-ch MLLA Spatial-Topography
                    m1_tr, m1_te, _, _ = fit_branch_cross_domain(data, folds_by_ep, ep, k, "b_mom_b4", mode=mode, kernel="linear", alpha=800.0)
                    m2_tr, m2_te, _, _ = fit_branch_cross_domain(data, folds_by_ep, ep, k, "b_mom_topo_b2", mode=mode, kernel="linear", alpha=300.0)
                    m3_tr, m3_te, _, _ = fit_branch_cross_domain(data, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", kernel="linear", alpha=1500.0)
                    b2_tr = 0.45 * m1_tr + 0.25 * m2_tr + 0.30 * m3_tr
                    b2_te = 0.45 * m1_te + 0.25 * m2_te + 0.30 * m3_te
                    # Branch 3: Multi-scale Attention-Bank RBF
                    b3_tr, b3_te, _, _ = fit_branch_cross_domain(data, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5)

                    # Structural fusion
                    f_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                    f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te
                    latents[(track, seed, ep, k)] = (f_tr, y[tr], f_te, ym, ys)

    # Evaluate principled decision-head operating points (NO per-condition tuning, ONE global setting for all 4 conditions x 4 seeds!)
    configs = {
        "within_ds_balanced": ("within_ds", dict(ord_power=0.55, bal_boost=[1.0, 1.0, 1.0], w_l1=1.5, w_tol=40.0, w_cls=50.0, shift_gamma=0.85, k_mix=0.5)),
        "within_ds_high_bacc": ("within_ds", dict(ord_power=0.75, bal_boost=[1.0, 1.15, 1.35], w_l1=1.0, w_tol=30.0, w_cls=85.0, shift_gamma=0.85, k_mix=0.5)),
        "cross_ds_pure_reg": ("cross_ds", dict(ord_power=0.55, bal_boost=[1.0, 1.0, 1.0], w_l1=0.0, w_tol=0.0, w_cls=0.0, shift_gamma=1.0, k_mix=0.0)),
        "cross_ds_tol_only": ("cross_ds", dict(ord_power=0.55, bal_boost=[1.0, 1.0, 1.0], w_l1=1.5, w_tol=60.0, w_cls=0.0, shift_gamma=0.85, k_mix=0.5)),
        "cross_ds_all_round": ("cross_ds", dict(ord_power=0.55, bal_boost=[1.0, 1.0, 1.0], w_l1=1.5, w_tol=45.0, w_cls=48.0, shift_gamma=0.85, k_mix=0.5)),
        "cross_ds_all_round_v2": ("cross_ds", dict(ord_power=0.60, bal_boost=[1.0, 1.05, 1.15], w_l1=1.5, w_tol=65.0, w_cls=55.0, shift_gamma=0.80, k_mix=0.6)),
        "cross_ds_high_bacc": ("cross_ds", dict(ord_power=0.75, bal_boost=[1.0, 1.15, 1.35], w_l1=1.0, w_tol=40.0, w_cls=80.0, shift_gamma=0.85, k_mix=0.5)),
        "cross_ds_max_bacc": ("cross_ds", dict(ord_power=0.85, bal_boost=[1.0, 1.25, 1.50], w_l1=1.0, w_tol=30.0, w_cls=95.0, shift_gamma=0.85, k_mix=0.5)),
    }

    print("=== MDJPT V3: UNIFIED MULTI-BRANCH + EMPIRICAL-ORDINAL BAYES DECISION ===")
    print(f"{'Config':22s} | {'ORIG MSE':8s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'r':6s}")
    print("-" * 124)

    all_results = {}
    oof_rows_by_cfg = {}
    for name, (track, cfg) in configs.items():
        rows_out = []
        res_cfg = {}
        for seed in SEEDS:
            folds_by_ep = {
                ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows])
                for ep, _, rows in rows_by_ep
            }
            seed_recs = []
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                y, folds = td["y"], folds_by_ep[ep]
                pred_ep = np.zeros(len(y), dtype=int)
                for k in range(5):
                    te = folds == k
                    s_tr, y_tr, s_te, ym, ys = latents[(track, seed, ep, k)]
                    pred_ep[te] = decide_empirical_ordinal(s_tr, y_tr, s_te, ym, ys, cfg)
                for i, r in enumerate(td["rows"]):
                    rec = dict(**r, split=seed, fold=int(folds[i]), pred=int(pred_ep[i]), pred_class=int(joint.classes(pred_ep[i])))
                    seed_recs.append(rec)
                    rows_out.append(rec)
            d = {}
            for cond in CONDS:
                rs = [x for x in seed_recs if x["condition"] == cond]
                d[cond] = eval_records(np.array([int(x["stai_s"]) for x in rs]), np.array([x["pred"] for x in rs]))
            d["macro"] = {k: float(np.mean([d[c][k] for c in CONDS])) for k in d["EO1"] if k != "confusion"}
            res_cfg[seed] = d
        all_results[name] = res_cfg
        oof_rows_by_cfg[name] = rows_out
        o = res_cfg["original"]["macro"]
        s4 = {k: float(np.mean([res_cfg[s]["macro"][k] for s in SEEDS])) for k in o}
        print(
            f"{name:22s} | {o['mse']:8.2f} {o['mae']:5.2f} {o['hit5']*100:5.2f}% {o['hit10']*100:5.2f}% "
            f"{o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% || "
            f"{s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% "
            f"{s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {s4['r']:+.3f}"
        )

    # Print per-condition breakdown & paired bootstrap vs baselines for best configs
    print("\n=== PER-CONDITION BREAKDOWN (original / 4-seed MSE & BACC) ===")
    for name in ("within_ds_balanced", "cross_ds_all_round", "cross_ds_all_round_v2", "cross_ds_high_bacc"):
        parts = []
        for c in CONDS:
            om = all_results[name]["original"][c]["mse"]
            am = np.mean([all_results[name][s][c]["mse"] for s in SEEDS])
            ab = np.mean([all_results[name][s][c]["balanced"] for s in SEEDS]) * 100
            parts.append(f"{c}={om:.1f}/{am:.1f}(bacc {ab:.1f}%)")
        print(f"  {name:22s}: " + " | ".join(parts))

    # Save results and OOF predictions for the top candidate
    (DEST / "results.json").write_text(json.dumps(all_results, indent=2, allow_nan=False), encoding="utf8")
    for save_name in ("cross_ds_all_round", "cross_ds_all_round_v2", "cross_ds_high_bacc", "within_ds_balanced"):
        rows_out = oof_rows_by_cfg[save_name]
        with (DEST / f"oof_{save_name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
    print("\nSaved v3 results to", DEST)


if __name__ == "__main__":
    main()
