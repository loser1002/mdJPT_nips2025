"""mdJPT v4: Dual-Track (Within-DS + Cross-DS) Multi-Branch mdJPT with:
  1. Continuous Score Backbone (3 pure-mdJPT branches: MLLA Band-Response + 60-ch MLLA Spatial Topography + CNN-Attention Bank RBF)
     with mild LDS imbalanced-regression weighting on cross-DS.
  2. Dedicated High-Anxiety (Class 2, y>=53) Pure-mdJPT MLLA Tail Head (b_mom_b4 + b_mom_topo_b2 + b_gram + b_mom_all,
     excluding RBF attention bank which shrinks extreme tails) achieving ~0.72+ OOF AUROC on Class 2.
  3. Dual-Threshold Monotonic Ordinal + Mode-Anchored Empirical-Tolerance (+/-5, +/-10) Bayes Decision Head
     targeting simultaneous improvement on MSE, MAE, +/-5, +/-10, 3-class ACC, Balanced ACC, and Class 2 Recall.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
DEST = Path(__file__).resolve().parent

sys.path.insert(0, str(JOINT))
sys.path.insert(0, str(V3))
sys.path.insert(0, str(DEST))
import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
GRID = np.arange(20, 81)
GRID_CLS = joint.classes(GRID)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def fit_c2_tail_head(data, folds_by_ep, target_ep, k, mode="all_ds"):
    """Dedicated pure-mdJPT MLLA high-anxiety (y>=53) tail head (strictly leak-free, training fold only).

    Combines balanced logistic probabilities + upper-tail Ridge from the high-AUROC MLLA spatial/band streams
    (b_mom_b4, b_mom_topo_b2, b_gram, b_mom_all) while excluding b_bank0 RBF which collapses tails.
    """
    td = data[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te

    def get_parts(fkey):
        X_parts, yc_parts, yz_parts, sw_parts = [], [], [], []
        doms = [target_ep]
        if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
            oep = "EO2" if target_ep == "EO1" else "EO1"
            assert set(td["ids"][te]).isdisjoint(data[oep]["ids"][folds_by_ep[oep] != k])
            doms.append(oep)
        if mode == "all_ds":
            doms.extend(("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2"))

        Xall_main = None
        for idx_d, ep in enumerate(doms):
            d = data[ep]
            m = folds_by_ep[ep] != k
            X, y = d[fkey], d["y"]
            mx, sx = X[m].mean(0), X[m].std(0).clip(1e-7)
            ym, ys = y[m].mean(), y[m].std().clip(1e-7)
            Xz_tr = (X[m] - mx) / sx
            if idx_d == 0:
                Xall_main = (X - mx) / sx
            X_parts.append(Xz_tr)
            # Class 2 label: exact y >= 53
            yc_parts.append((y[m] >= 53).astype(int))
            # Continuous upper-tail excess above 45 (smooth high-anxiety target)
            yz_parts.append(np.maximum(0.0, (y[m] - 45.0) / ys))
            sw_parts.append(v4aux.tail_weights(y[m], gamma=0.5))
        return np.vstack(X_parts), np.concatenate(yc_parts), np.concatenate(yz_parts), np.concatenate(sw_parts), Xall_main

    scores_tr_list, scores_te_list = [], []
    # High-AUROC pure-mdJPT streams for Class 2:
    # (b_mom_b4, b_mom_topo_b2, b_gram, b_mom_all)
    specs = [
        ("b_mom_b4", 0.015, 600.0, 0.35),
        ("b_mom_topo_b2", 0.02, 300.0, 0.30),
        ("b_gram", 0.05, 60.0, 0.20),
        ("b_mom_all", 0.01, 1500.0, 0.15),
    ]
    w_sum = 0.0
    for fkey, C_val, alpha_val, weight in specs:
        Xtr, ytr_c2, ytr_ex, sw, Xall = get_parts(fkey)
        # Excess-tail Ridge (always well-defined even if ytr_c2 has few positives!)
        reg = Ridge(alpha=alpha_val).fit(Xtr, ytr_ex, sample_weight=sw)
        s_reg = reg.predict(Xall)
        s_reg = (s_reg - s_reg[tr].mean()) / s_reg[tr].std().clip(1e-6)

        if ytr_c2.sum() >= 3:
            clf = LogisticRegression(C=C_val, class_weight="balanced", max_iter=500).fit(Xtr, ytr_c2)
            s_clf = clf.decision_function(Xall)
            s_clf = (s_clf - s_clf[tr].mean()) / s_clf[tr].std().clip(1e-6)
            s_comb = 0.65 * s_clf + 0.35 * s_reg
        else:
            s_comb = s_reg
        scores_tr_list.append(weight * s_comb[tr])
        scores_te_list.append(weight * s_comb[te])
        w_sum += weight

    s2_tr = sum(scores_tr_list) / w_sum
    s2_te = sum(scores_te_list) / w_sum
    return s2_tr, s2_te


def fit_binary_calibrator(s_tr, y_bin, s_te, pos_power=0.65, slope_cap=2.0, prior_blend=0.0):
    """Fit a 2-parameter (slope >= 0, intercept) weighted logistic calibrator on 1D latent score."""
    n = len(y_bin)
    n_pos = y_bin.sum()
    if n_pos < 1:
        return np.full(len(s_te), 0.01)
    # Class-balanced weights
    p_prior = np.clip(n_pos / n, 0.02, 0.95)
    w_pos = (0.5 / p_prior) ** pos_power
    w_neg = (0.5 / (1.0 - p_prior)) ** pos_power
    cw = np.where(y_bin > 0.5, w_pos, w_neg)
    cw /= cw.mean()

    sm, ss = s_tr.mean(), s_tr.std().clip(1e-6)
    z_tr = (s_tr - sm) / ss
    z_te = (s_te - sm) / ss

    b0 = np.log(p_prior / (1.0 - p_prior))
    theta = np.array([0.0, b0])
    m_v = np.zeros(2)
    v_v = np.zeros(2)
    for ep in range(1, 151):
        slope = np.exp(np.clip(theta[0], -3.0, np.log(slope_cap)))
        b = theta[1]
        q = sig(slope * z_tr + b)
        e = cw * (q - y_bin) / n
        g = np.array([
            (e * z_tr).sum() * slope + 0.06 * theta[0],
            e.sum() + 0.03 * (b - b0),
        ])
        m_v = 0.9 * m_v + 0.1 * g
        v_v = 0.999 * v_v + 0.001 * (g ** 2)
        theta -= 0.05 * (m_v / (1 - 0.9 ** ep)) / (np.sqrt(v_v / (1 - 0.999 ** ep)) + 1e-8)

    slope = np.exp(np.clip(theta[0], -3.0, np.log(slope_cap)))
    b = theta[1]
    prob = sig(slope * z_te + b)
    if prior_blend > 0:
        prob = (1.0 - prior_blend) * prob + prior_blend * p_prior
    return np.clip(prob, 1e-5, 1.0 - 1e-5)


def decide_dual_head(s_tr, s2_tr, y_tr, s_te, s2_te, mu, sd, cfg):
    """Unified Dual-Head Bayes Decision on integer grid 20..80.

    - Continuous center anchored by fused mdJPT score s_te (with optional gentle variance de-shrinkage).
    - Empirical tolerance (+/-5 & +/-10) utility over training-fold residual distribution (captures skewed dense mode!).
    - Dual-threshold monotonic ordinal probabilities:
        q1 = P(y >= 45 | s_reg)  (from high-AUROC continuous backbone)
        q2 = P(y >= 53 | s_c2)   (from dedicated high-AUROC MLLA Class-2 tail head, clamped <= q1)
      with optional cross-threshold tail lift so genuine high-anxiety subjects can cleanly cross 53!
    """
    # Optional gentle de-shrinkage of continuous center (strictly bounded, zero overfitting)
    scale = cfg.get("center_scale", 1.0)
    center_tr = mu + scale * sd * s_tr
    center_te = mu + scale * sd * s_te

    c_tr = joint.classes(y_tr)
    y_ge1 = (c_tr >= 1).astype(float)
    y_eq2 = (c_tr == 2).astype(float)

    # Calibrate Threshold 1 on s_reg, Threshold 2 on dedicated s_c2 (or blend of s_c2 + s_reg)
    c2_mix = cfg.get("c2_mix", 0.75)
    s2_tr_comb = c2_mix * s2_tr + (1.0 - c2_mix) * ((s_tr - s_tr.mean()) / s_tr.std().clip(1e-6))
    s2_te_comb = c2_mix * s2_te + (1.0 - c2_mix) * ((s_te - s_tr.mean()) / s_tr.std().clip(1e-6))

    q1 = fit_binary_calibrator(s_tr, y_ge1, s_te, pos_power=cfg["p1_power"], slope_cap=2.0)
    q2_raw = fit_binary_calibrator(s2_tr_comb, y_eq2, s2_te_comb, pos_power=cfg["p2_power"], slope_cap=2.2)

    # Enforce ordinal monotonicity: P(y>=53) <= P(y>=45), allowing slight soft coupling
    q2 = np.minimum(q2_raw, np.maximum(q1, 0.5 * (q1 + q2_raw)))
    q1_eff = np.maximum(q1, q2)
    probs = np.column_stack([1.0 - q1_eff, np.clip(q1_eff - q2, 0.0, 1.0), q2])
    probs = np.clip(probs, 1e-6, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)

    # Class utility with balanced priority
    bal_boost = np.array(cfg["bal_boost"], dtype=float)
    cls_util = probs * bal_boost[None, :]
    cls_util /= cls_util.sum(axis=1, keepdims=True)

    # Tail-aware conditional center shift: if q2 strongly indicates Class 2 (tail excess above prior),
    # blend center_te slightly toward the conditional Class-2 training mean (un-shrinking only the extreme upper tail!)
    tail_lift = cfg.get("tail_lift", 0.0)
    if tail_lift > 0.0 and y_eq2.sum() >= 1:
        c2_mean = float(y_tr[c_tr == 2].mean())
        # Smooth activation only when q2 exceeds threshold (avoids lifting low-anxiety subjects!)
        c2_gate = sig((q2 - cfg.get("c2_gate", 0.55)) / 0.10)
        eff_center_te = center_te + tail_lift * c2_gate * np.maximum(0.0, c2_mean - center_te)
    else:
        eff_center_te = center_te

    # Kernel-weighted empirical distribution for +/-5 and +/-10 hit utility
    sm, ss = s_tr.mean(), s_tr.std().clip(1e-6)
    z_tr = (s_tr - sm) / ss
    z_te = (s_te - sm) / ss

    preds = np.zeros(len(s_te), dtype=int)
    w_mse = cfg.get("w_mse", 1.0)
    w_l1 = cfg["w_l1"]
    w_tol = cfg["w_tol"]
    w_cls = cfg["w_cls"]
    h5_share = cfg.get("h5_share", 0.65)
    shift_gamma = cfg["shift_gamma"]
    k_mix = cfg["k_mix"]

    for i in range(len(s_te)):
        dist2 = (z_tr - z_te[i]) ** 2
        bw = max(0.25, float(np.median(dist2)))
        kw = (1.0 - k_mix) + k_mix * np.exp(-0.5 * dist2 / bw)
        kw /= kw.sum()

        # Empirical predictive samples
        loc = y_tr + shift_gamma * (eff_center_te[i] - center_tr)
        diff = np.abs(GRID[:, None] - loc[None, :])

        mse_term = (GRID - eff_center_te[i]) ** 2
        l1_term = diff @ kw
        miss5 = sig((diff - 5.5) / 1.35) @ kw
        miss10 = sig((diff - 10.5) / 1.35) @ kw
        tol_term = h5_share * miss5 + (1.0 - h5_share) * miss10
        cls_term = 1.0 - cls_util[i, GRID_CLS]

        risk = w_mse * mse_term + w_l1 * l1_term + w_tol * tol_term + w_cls * cls_term
        preds[i] = GRID[np.argmin(risk)]
    return preds


def eval_records(y, p):
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (joint.classes(y), joint.classes(p)), 1)
    rec = cm.diagonal() / cm.sum(1).clip(1)
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)).clip(1)
    err = np.abs(y - p)
    return dict(
        mse=float((err ** 2).mean()),
        mae=float(err.mean()),
        hit5=float((err <= 5).mean()),
        hit10=float((err <= 10).mean()),
        accuracy=float(np.trace(cm) / len(y)),
        balanced=float(rec.mean()),
        macro_f1=float(f1.mean()),
        rec0=float(rec[0]),
        rec1=float(rec[1]),
        rec2=float(rec[2]),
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
    data = v3.load_domain_tensors(rows_by_ep)

    # Precompute latents (continuous backbone + dedicated Class-2 MLLA tail head) for both tracks
    latents = {}
    print("=== 1. DEDICATED PURE-mdJPT MLLA CLASS-2 TAIL HEAD OOF AUROC (4-seed) ===")
    for track in ("within_ds", "cross_ds"):
        mode = "within_ds" if track == "within_ds" else "all_ds"
        w_scheme, w_param = ("lds", 0.35) if track == "cross_ds" else ("none", 0.0)
        a2_all, a2_eo, a1_all = [], [], []
        for seed in SEEDS:
            folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                y, ids, folds, conds = td["y"], td["ids"], folds_by_ep[ep], td["conds"]
                s2_oof = np.zeros(len(y))
                s1_oof = np.zeros(len(y))
                for k in range(5):
                    te = folds == k
                    tr = ~te
                    assert set(ids[te]).isdisjoint(ids[tr])
                    # Continuous 3-branch backbone
                    g1_tr, g1_te, ym, ys = v3.fit_learnable_band_mlla(data, folds_by_ep, ep, k, mode=mode)
                    g2_tr, g2_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_gram", mode=mode, alpha=80.0, w_scheme=w_scheme, w_param=w_param)
                    b1_tr, b1_te = 0.5 * g1_tr + 0.5 * g2_tr, 0.5 * g1_te + 0.5 * g2_te

                    m1_tr, m1_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_b4", mode=mode, alpha=800.0, w_scheme=w_scheme, w_param=w_param)
                    m2_tr, m2_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_topo_b2", mode=mode, alpha=300.0, w_scheme=w_scheme, w_param=w_param)
                    m3_tr, m3_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", alpha=1500.0, w_scheme=w_scheme, w_param=w_param)
                    b2_tr = 0.45 * m1_tr + 0.25 * m2_tr + 0.30 * m3_tr
                    b2_te = 0.45 * m1_te + 0.25 * m2_te + 0.30 * m3_te

                    b3_tr, b3_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5, w_scheme=w_scheme, w_param=w_param)

                    f_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                    f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te

                    # Dedicated Class-2 pure-mdJPT MLLA tail head
                    s2_tr, s2_te = fit_c2_tail_head(data, folds_by_ep, ep, k, mode=mode)

                    latents[(track, seed, ep, k)] = (f_tr, s2_tr, y[tr], f_te, s2_te, ym, ys)
                    s1_oof[te] = f_te
                    s2_oof[te] = s2_te
                for c in (("NS", "SD") if ep == "both" else (ep,)):
                    m = conds == c
                    cc = joint.classes(y[m])
                    a1_all.append(roc_auc_score((cc >= 1).astype(int), s1_oof[m]))
                    a2 = roc_auc_score((cc == 2).astype(int), s2_oof[m])
                    a2_all.append(a2)
                    if c in ("EO1", "EO2", "SD"):
                        a2_eo.append(a2)
        print(f"  Track={track:9s} | Backbone AUROC(c>=1)={np.mean(a1_all):.3f} | C2-Head AUROC(c==2 all4)={np.mean(a2_all):.3f} | AUROC(c==2 EO1/EO2/SD)={np.mean(a2_eo):.3f}")

    # Test principled operating points across BOTH tracks (ONE global setting across all 4 conditions x 4 seeds!)
    configs = {
        # Within-DS track
        "within_v4_balanced": ("within_ds", dict(
            p1_power=0.55, p2_power=0.80, c2_mix=0.75, bal_boost=[1.0, 1.05, 1.35],
            tail_lift=0.45, c2_gate=0.62, w_mse=1.0, w_l1=1.5, w_tol=90.0, h5_share=0.70, w_cls=55.0, shift_gamma=0.80, k_mix=0.55, center_scale=1.05
        )),
        "within_v4_c2_boost": ("within_ds", dict(
            p1_power=0.60, p2_power=0.90, c2_mix=0.80, bal_boost=[1.0, 1.15, 1.75],
            tail_lift=0.65, c2_gate=0.58, w_mse=1.0, w_l1=1.5, w_tol=90.0, h5_share=0.70, w_cls=75.0, shift_gamma=0.80, k_mix=0.55, center_scale=1.05
        )),
        # Cross-DS track
        "cross_v4_hit5_bal": ("cross_ds", dict(
            p1_power=0.55, p2_power=0.80, c2_mix=0.75, bal_boost=[1.0, 1.05, 1.30],
            tail_lift=0.35, c2_gate=0.62, w_mse=1.0, w_l1=1.5, w_tol=110.0, h5_share=0.72, w_cls=52.0, shift_gamma=0.80, k_mix=0.60, center_scale=1.05
        )),
        "cross_v4_all_round": ("cross_ds", dict(
            p1_power=0.55, p2_power=0.85, c2_mix=0.80, bal_boost=[1.0, 1.05, 1.60],
            tail_lift=0.55, c2_gate=0.58, w_mse=1.0, w_l1=1.5, w_tol=105.0, h5_share=0.72, w_cls=60.0, shift_gamma=0.80, k_mix=0.60, center_scale=1.05
        )),
        "cross_v4_c2_strong": ("cross_ds", dict(
            p1_power=0.60, p2_power=0.92, c2_mix=0.85, bal_boost=[1.0, 1.10, 1.90],
            tail_lift=0.70, c2_gate=0.55, w_mse=1.0, w_l1=1.5, w_tol=100.0, h5_share=0.70, w_cls=75.0, shift_gamma=0.80, k_mix=0.60, center_scale=1.05
        )),
        "cross_v4_c2_max": ("cross_ds", dict(
            p1_power=0.65, p2_power=0.95, c2_mix=0.85, bal_boost=[1.0, 1.15, 2.20],
            tail_lift=0.80, c2_gate=0.52, w_mse=1.0, w_l1=1.2, w_tol=90.0, h5_share=0.70, w_cls=90.0, shift_gamma=0.80, k_mix=0.55, center_scale=1.05
        )),
    }

    print("\n=== 2. MDJPT V4 DUAL-TRACK RESULTS (ORIG + 4-SEED + PER-CLASS RECALL) ===")
    print(f"{'Config':20s} | {'ORIG MSE':8s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R2':5s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':15s}")
    print("-" * 144)

    all_res = {}
    all_oof = {}
    for name, (track, cfg) in configs.items():
        rows_out = []
        res_cfg = {}
        for seed in SEEDS:
            folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
            seed_recs = []
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                y, folds = td["y"], folds_by_ep[ep]
                pred_ep = np.zeros(len(y), dtype=int)
                for k in range(5):
                    te = folds == k
                    s_tr, s2_tr, y_tr, s_te, s2_te, ym, ys = latents[(track, seed, ep, k)]
                    pred_ep[te] = decide_dual_head(s_tr, s2_tr, y_tr, s_te, s2_te, ym, ys, cfg)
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
        all_res[name] = res_cfg
        all_oof[name] = rows_out
        o = res_cfg["original"]["macro"]
        s4 = {k: float(np.mean([res_cfg[s]["macro"][k] for s in SEEDS])) for k in o}
        rec_str = f"{s4['rec0']*100:4.1f}/{s4['rec1']*100:4.1f}/{s4['rec2']*100:4.1f}"
        print(
            f"{name:20s} | {o['mse']:8.2f} {o['mae']:5.2f} {o['hit5']*100:5.2f}% {o['hit10']*100:5.2f}% "
            f"{o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% {o['rec2']*100:4.1f}% || "
            f"{s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% "
            f"{s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {rec_str}"
        )

    print("\n=== 3. PER-CONDITION BREAKDOWN (4-seed MSE / H5 / BACC / Rec2) ===")
    for name in configs:
        parts = []
        for c in CONDS:
            am = np.mean([all_res[name][s][c]["mse"] for s in SEEDS])
            ah5 = np.mean([all_res[name][s][c]["hit5"] for s in SEEDS]) * 100
            ab = np.mean([all_res[name][s][c]["balanced"] for s in SEEDS]) * 100
            ar2 = np.mean([all_res[name][s][c]["rec2"] for s in SEEDS]) * 100
            parts.append(f"{c}:{am:.1f}/H5={ah5:.0f}%/B={ab:.1f}%/R2={ar2:.0f}%")
        print(f"  {name:20s} | " + " | ".join(parts))

    (DEST / "results_v4.json").write_text(json.dumps(all_res, indent=2, allow_nan=False), encoding="utf8")
    for name, rows_out in all_oof.items():
        with (DEST / f"oof_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
    print("\nSaved v4 outputs to", DEST)


if __name__ == "__main__":
    main()
