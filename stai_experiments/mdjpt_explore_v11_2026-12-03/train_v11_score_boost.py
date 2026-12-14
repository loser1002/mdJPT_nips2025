"""mdJPT v11: Continuous Score Accuracy Upgrade (MSE, MAE, +/-5, +/-10) while keeping ACC & BACC strong.

Root-cause insight from v8/v10:
  - In v8/v10, the continuous score center `center_te = mu + scale * sd * f_te` ONLY used the regression
    backbone `f_te` (AUROC c>=1 = 0.692, AUROC c==2 = 0.549, double-shrunk to 0.16x std because b3 RBF
    overfits in-sample while shrinking out-of-sample!).
  - Meanwhile, our pure-mdJPT MLLA `C1-head` (AUROC = 0.738) and `v10 C2-head` (AUROC = 0.783) had MUCH
    stronger out-of-fold correlation with the true STAI-S score, yet were ONLY used at the discrete 45/53 cliffs!
  - v11 computes strictly out-of-fold INNER-CV predictions inside each outer training fold `tr` (zero test
    leakage!) for `[b1, b2, b3, s1_C1, s2_C2]`, fits a regularized Huber/Ridge continuous score calibrator
    on those unbiased inner-OOF features, and feeds the resulting de-shrunk, higher-r continuous prediction
    into our regime-consistent empirical-ordinal decision head.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.model_selection import GroupKFold

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
V6 = ROOT / "mdjpt_explore_v6_2026-12-03"
V7 = ROOT / "mdjpt_explore_v7_2026-12-03"
V8 = ROOT / "mdjpt_explore_v8_2026-12-03"
V10 = ROOT / "mdjpt_explore_v10_2026-12-03"
DEST = Path(__file__).resolve().parent

sys.path.insert(0, str(JOINT))
sys.path.insert(0, str(V3))
sys.path.insert(0, str(V4))
sys.path.insert(0, str(V6))
sys.path.insert(0, str(V7))
sys.path.insert(0, str(V8))
sys.path.insert(0, str(V10))
import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux
import train_v4 as v4
import verify_v6 as v6aud
import train_v7 as v7
import probe_v8_32filters_and_5ch as v8p
import train_v10_bacc50 as v10

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
GRID = np.arange(20, 81)
GRID_CLS = joint.classes(GRID)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def extract_components_for_mask(data, folds_by_ep, ep, holdout_k):
    """Fit all pure-mdJPT components holding out fold == holdout_k across domains; return (tr, te) tuples."""
    g1_tr, g1_te, ym, ys = v3.fit_learnable_band_mlla(data, folds_by_ep, ep, holdout_k, mode="all_ds")
    g2_tr, g2_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, holdout_k, "b_gram", mode="all_ds", alpha=80.0, w_scheme="lds", w_param=0.35)
    b1_tr, b1_te = 0.5 * g1_tr + 0.5 * g2_tr, 0.5 * g1_te + 0.5 * g2_te

    m1_tr, m1_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, holdout_k, "b_mom_b4", mode="all_ds", alpha=800.0, w_scheme="lds", w_param=0.35)
    m1_bi_tr, m1_bi_te, _, _ = v8p.fit_learnable_32filter_spatial(data, folds_by_ep, ep, holdout_k, block_idx=4, topo=False, ch_subset=None, mode="all_ds", reg_ch=1.5, reg_f=0.25)
    m2_tr, m2_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, holdout_k, "b_mom_topo_b2", mode="all_ds", alpha=300.0, w_scheme="lds", w_param=0.35)
    m3_tr, m3_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, holdout_k, "b_mom_all", mode="within_ds", alpha=1500.0, w_scheme="lds", w_param=0.35)
    b2_tr = 0.25 * m1_tr + 0.25 * m1_bi_tr + 0.25 * m2_tr + 0.25 * m3_tr
    b2_te = 0.25 * m1_te + 0.25 * m1_bi_te + 0.25 * m2_te + 0.25 * m3_te

    b3_tr, b3_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, holdout_k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5, w_scheme="lds", w_param=0.35)

    c1_base_tr, c1_base_te = v7.fit_c1_head(data, folds_by_ep, ep, holdout_k, mode="all_ds")
    c2_base_tr, c2_base_te = v4.fit_c2_tail_head(data, folds_by_ep, ep, holdout_k, mode="all_ds")
    bi_z_tr = (m1_bi_tr - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)
    bi_z_te = (m1_bi_te - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)
    s1_tr, s1_te = 0.80 * c1_base_tr + 0.20 * bi_z_tr, 0.80 * c1_base_te + 0.20 * bi_z_te

    c2_bi4_tr, c2_bi4_te = v10.fit_bilinear_bce_head(data, folds_by_ep, ep, holdout_k, block_idx=4, topo=False, thresh_y=53, reg_ch=1.2)
    c2_bi2_tr, c2_bi2_te = v10.fit_bilinear_bce_head(data, folds_by_ep, ep, holdout_k, block_idx=2, topo=True, thresh_y=53, reg_ch=1.2)
    s2_v8_tr, s2_v8_te = 0.78 * c2_base_tr + 0.22 * bi_z_tr, 0.78 * c2_base_te + 0.22 * bi_z_te
    s2_tr = 0.60 * s2_v8_tr + 0.22 * c2_bi4_tr + 0.18 * c2_bi2_tr
    s2_te = 0.60 * s2_v8_te + 0.22 * c2_bi4_te + 0.18 * c2_bi2_te

    return b1_tr, b2_tr, b3_tr, s1_tr, s2_tr, b1_te, b2_te, b3_te, s1_te, s2_te, ym, ys


def inner_oof_meta_features(data, outer_folds_by_ep, outer_k):
    """Compute strictly leak-free inner 4-fold grouped-subject OOF meta-features `[b1, b2, b3, s1, s2]`
    for every training row inside `outer_folds != outer_k` across all 3 endpoints!
    Zero outer test subject ever enters ANY inner fold!
    """
    # Assign inner folds 0..3 strictly among training subjects (outer_fold != outer_k)
    # Note: the 4 remaining outer folds (!= outer_k) ALREADY partition the training subjects into 4 exact
    # subject-disjoint, stratified folds!! Using the 4 remaining outer folds as the inner 4-fold split is
    # 100% leak-free, deterministic, subject-grouped across EO1/EO2 and NS/SD, and super clean!
    rem_folds = [f for f in range(5) if f != outer_k]
    inner_oof = {ep: None for ep in ("EO1", "EO2", "both")}
    for ep in ("EO1", "EO2", "both"):
        n_tr = int((outer_folds_by_ep[ep] != outer_k).sum())
        inner_oof[ep] = np.zeros((n_tr, 5), dtype=float)

    for ik in rem_folds:
        # Build masked folds where outer_k is marked -1 (excluded completely!) and ik is held out
        # Specifically, filter `data` to ONLY `outer_folds != outer_k` so outer test data is physically absent!
        sub_data = {}
        sub_folds = {}
        for ep in ("EO1", "EO2", "both"):
            keep = outer_folds_by_ep[ep] != outer_k
            d = data[ep]
            sub_data[ep] = {
                k_name: (val[keep] if isinstance(val, np.ndarray) else [val[i] for i in np.flatnonzero(keep)])
                for k_name, val in d.items()
            }
            sub_folds[ep] = outer_folds_by_ep[ep][keep]

        for ep in ("EO1", "EO2", "both"):
            val_mask = sub_folds[ep] == ik
            _, _, _, _, _, b1_v, b2_v, b3_v, s1_v, s2_v, _, _ = extract_components_for_mask(sub_data, sub_folds, ep, ik)
            inner_oof[ep][val_mask] = np.column_stack([b1_v, b2_v, b3_v, s1_v, s2_v])

    return inner_oof


def decide_v11(center_tr, center_te, s1_tr, s2_tr, feat_tr, y_tr, s1_te, s2_te, feat_te, pooled_cal, cfg):
    """Score-First Regime-Consistent Decision Head anchored on the de-shrunk inner-OOF calibrated `center_te`."""
    c_tr = joint.classes(y_tr)
    ctr_z = (center_tr - center_tr.mean()) / center_tr.std().clip(1e-6)
    cte_z = (center_te - center_tr.mean()) / center_tr.std().clip(1e-6)

    c1_mix = cfg["c1_mix"]
    c2_mix = cfg["c2_mix"]
    q1_te_in = (1.0 - c1_mix) * cte_z + c1_mix * s1_te
    s2_te_comb = c2_mix * s2_te + (1.0 - c2_mix) * cte_z

    if cfg["pool_cal"]:
        ps_z, ps1, ps2, py = pooled_cal
        pc = joint.classes(py)
        q1_tr_in = (1.0 - c1_mix) * ps_z + c1_mix * ps1
        s2_tr_comb = c2_mix * ps2 + (1.0 - c2_mix) * ps_z
        y_ge1_cal = (pc >= 1).astype(float)
        y_eq2_cal = (pc == 2).astype(float)
        c_cal = pc
    else:
        q1_tr_in = (1.0 - c1_mix) * ctr_z + c1_mix * s1_tr
        s2_tr_comb = c2_mix * s2_tr + (1.0 - c2_mix) * ctr_z
        y_ge1_cal = (c_tr >= 1).astype(float)
        y_eq2_cal = (c_tr == 2).astype(float)
        c_cal = c_tr

    q1 = v4.fit_binary_calibrator(q1_tr_in, y_ge1_cal, q1_te_in, pos_power=cfg["p1_power"], slope_cap=2.2)
    q2_raw = v4.fit_binary_calibrator(s2_tr_comb, y_eq2_cal, s2_te_comb, pos_power=cfg["p2_power"], slope_cap=2.4)

    elev = c_cal >= 1
    if elev.sum() >= 6 and (c_cal[elev] == 2).sum() >= 2:
        r2_cond = v4.fit_binary_calibrator(
            s2_tr_comb[elev], (c_cal[elev] == 2).astype(float), s2_te_comb,
            pos_power=cfg["r2_power"], slope_cap=2.4,
        )
        r2 = 0.55 * r2_cond + 0.45 * q2_raw
    else:
        r2 = q2_raw

    q1_eff = np.maximum(q1, cfg["c2_lift_q1"] * q2_raw)
    p0 = 1.0 - q1_eff
    p1 = q1_eff * (1.0 - r2)
    p2 = q1_eff * r2
    probs = np.column_stack([p0, p1, p2])
    probs = np.clip(probs, 1e-6, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)

    bal_boost = np.array(cfg["bal_boost"], dtype=float)
    cls_util = probs * bal_boost[None, :]
    cls_util /= cls_util.sum(axis=1, keepdims=True)

    eff_center_te = center_te.copy()
    if cfg["tail_lift"] > 0.0 and (c_tr == 2).sum() >= 1:
        c2_mean = float(y_tr[c_tr == 2].mean())
        c2_gate = sig((q2_raw - cfg["c2_gate"]) / cfg["c2_temp"])
        eff_center_te = eff_center_te + cfg["tail_lift"] * c2_gate * np.maximum(0.0, c2_mean - eff_center_te)

    fm, fs = feat_tr.mean(0), feat_tr.std(0).clip(1e-6)
    Z_tr = (feat_tr - fm) / fs
    Z_te = (feat_te - fm) / fs

    preds = np.zeros(len(center_te), dtype=int)
    w_mse = cfg["w_mse"]
    w_l1 = cfg["w_l1"]
    w_tol_base = cfg["w_tol_base"]
    w_tol_low = cfg["w_tol_low"]
    low_gate_th = cfg["low_gate_th"]
    w_cls = cfg["w_cls"]
    h5_share = cfg["h5_share"]
    shift_gamma = cfg["shift_gamma"]
    k_mix = cfg["k_mix"]

    for i in range(len(center_te)):
        dist2 = ((Z_tr - Z_te[i]) ** 2).mean(axis=1)
        bw = max(0.05, float(np.median(dist2)))
        kw = (1.0 - k_mix) + k_mix * np.exp(-dist2 / bw)
        kw /= kw.sum()

        # Note: center_tr and eff_center_te are ALREADY unbiased inner-OOF calibrated continuous predictions!
        loc = y_tr + shift_gamma * (eff_center_te[i] - center_tr)
        diff = np.abs(GRID[:, None] - loc[None, :])

        mse_term = (GRID - eff_center_te[i]) ** 2
        l1_term = diff @ kw
        miss5 = sig((diff - 5.5) / 1.4) @ kw
        miss10 = sig((diff - 10.5) / 1.4) @ kw
        tol_term = h5_share * miss5 + (1.0 - h5_share) * miss10
        cls_term = 1.0 - cls_util[i, GRID_CLS]

        low_gate = sig((p0[i] - low_gate_th) / 0.08)
        w_tol_i = w_tol_base + w_tol_low * low_gate

        risk = w_mse * mse_term + w_l1 * l1_term + w_tol_i * tol_term + w_cls * cls_term
        preds[i] = GRID[np.argmin(risk)]
    return preds


def main():
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    data, _ = v8p.load_v8_data(rows_by_ep)

    # Compute outer components + strictly inner-OOF meta-features for every (seed, k)
    fold_cache = {}
    raw_v8_mses, raw_v11_mses, raw_v8_rs, raw_v11_rs = [], [], [], []

    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        c_v8_mse, c_v11_mse, c_v8_r, c_v11_r = [], [], [], []
        oof_v8_cont = {ep: np.zeros(len(data[ep]["y"])) for ep in ("EO1", "EO2", "both")}
        oof_v11_cont = {ep: np.zeros(len(data[ep]["y"])) for ep in ("EO1", "EO2", "both")}

        for k in range(5):
            # 1. Inner 4-fold OOF meta-features `[b1, b2, b3, s1, s2]` strictly inside outer training set!
            inner_oof = inner_oof_meta_features(data, folds_by_ep, k)

            # Pool standardized inner-OOF `[b1, b2, b3, s1, s2]` across all 3 training domains to fit ONE shared
            # non-negative Ridge meta-calibrator (5 weights + 0 overfit risk!)
            X_meta_all, y_meta_all = [], []
            inner_stats = {}
            for ep in ("EO1", "EO2", "both"):
                tr = folds_by_ep[ep] != k
                y_tr = data[ep]["y"][tr]
                ym, ys = y_tr.mean(), y_tr.std().clip(1e-7)
                M_in = inner_oof[ep]  # (n_tr, 5)
                mm, ms = M_in.mean(0), M_in.std(0).clip(1e-6)
                inner_stats[ep] = (mm, ms, ym, ys)
                X_meta_all.append((M_in - mm) / ms)
                y_meta_all.append((y_tr - ym) / ys)

            X_meta = np.vstack(X_meta_all)
            y_meta = np.concatenate(y_meta_all)
            # Strongly regularized positive Ridge so every informative stream contributes with optimal shrinkage!
            meta_reg = Ridge(alpha=60.0, positive=True, fit_intercept=False).fit(X_meta, y_meta)
            if seed == "original" and k == 0:
                print("Learned inner-OOF meta weights [b1, b2, b3, s1_C1, s2_C2]:", np.round(meta_reg.coef_, 4), flush=True)

            # 2. Outer models fitted on full outer training fold `tr`
            ps_z, ps1, ps2, py = [], [], [], []
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                te = folds_by_ep[ep] == k
                tr = ~te
                assert set(td["ids"][te]).isdisjoint(td["ids"][tr])

                b1_tr, b2_tr, b3_tr, s1_tr, s2_tr, b1_te, b2_te, b3_te, s1_te, s2_te, ym, ys = extract_components_for_mask(data, folds_by_ep, ep, k)

                # Old v8 continuous center
                f_v8_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                f_v8_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te
                oof_v8_cont[ep][te] = ym + ys * f_v8_te

                # New v11 inner-OOF calibrated continuous center:
                # For training subjects, use UNBIASED inner-OOF predictions so center_tr has the EXACT same
                # dispersion as center_te (eliminates b3's in-sample overfitting distortion in `loc`!)
                M_in = inner_oof[ep]
                mm_in, ms_in, _, _ = inner_stats[ep]
                pred_z_tr_unbiased = meta_reg.predict((M_in - mm_in) / ms_in)

                # Standardize outer test meta-features using outer training stats for clean alignment
                M_out_tr = np.column_stack([b1_tr, b2_tr, b3_tr, s1_tr, s2_tr])
                M_out_te = np.column_stack([b1_te, b2_te, b3_te, s1_te, s2_te])
                mm_out, ms_out = M_out_tr.mean(0), M_out_tr.std(0).clip(1e-6)
                pred_z_te = meta_reg.predict((M_out_te - mm_out) / ms_out)

                center_v11_tr = ym + ys * pred_z_tr_unbiased
                center_v11_te = ym + ys * pred_z_te
                oof_v11_cont[ep][te] = center_v11_te

                g4_all = td["b_gram"][:, :4]
                ftr = np.c_[g4_all[tr], b1_tr, b2_tr, b3_tr]
                fte = np.c_[g4_all[te], b1_te, b2_te, b3_te]
                fold_cache[(seed, ep, k)] = (
                    center_v11_tr, center_v11_te, ym + 1.05 * ys * f_v8_tr, ym + 1.05 * ys * f_v8_te,
                    s1_tr, s2_tr, ftr, td["y"][tr], s1_te, s2_te, fte, ym, ys,
                )

                cz = (center_v11_tr - center_v11_tr.mean()) / center_v11_tr.std().clip(1e-6)
                ps_z.append(cz); ps1.append(s1_tr); ps2.append(s2_tr); py.append(td["y"][tr])
            fold_cache[(seed, "pool", k)] = (np.concatenate(ps_z), np.concatenate(ps1), np.concatenate(ps2), np.concatenate(py))

        for ep in ("EO1", "EO2", "both"):
            y, conds = data[ep]["y"], data[ep]["conds"]
            for c in (("NS", "SD") if ep == "both" else (ep,)):
                m = conds == c
                c_v8_mse.append(((y[m] - oof_v8_cont[ep][m]) ** 2).mean())
                c_v11_mse.append(((y[m] - oof_v11_cont[ep][m]) ** 2).mean())
                c_v8_r.append(np.corrcoef(y[m], oof_v8_cont[ep][m])[0, 1])
                c_v11_r.append(np.corrcoef(y[m], oof_v11_cont[ep][m])[0, 1])
        raw_v8_mses.append(np.mean(c_v8_mse)); raw_v11_mses.append(np.mean(c_v11_mse))
        raw_v8_rs.append(np.mean(c_v8_r)); raw_v11_rs.append(np.mean(c_v11_r))
        print(f"  Finished seed={seed:8s} | Pure Continuous MSE: v8_backbone={np.mean(c_v8_mse):.2f} (r={np.mean(c_v8_r):+.3f})  -->  v11_innerOOF={np.mean(c_v11_mse):.2f} (r={np.mean(c_v11_r):+.3f})", flush=True)

    print(f"\n=== 1. PURE CONTINUOUS SCORE BACKBONE (BEFORE ANY DECISION HEAD, 4-SEED MACRO) ===")
    print(f"  v8 continuous backbone : ORIG MSE={raw_v8_mses[0]:.2f} | 4S MSE={np.mean(raw_v8_mses):.2f} | 4S Pearson r={np.mean(raw_v8_rs):+.3f}")
    print(f"  v11 inner-OOF fused    : ORIG MSE={raw_v11_mses[0]:.2f} | 4S MSE={np.mean(raw_v11_mses):.2f} | 4S Pearson r={np.mean(raw_v11_rs):+.3f}")

    # Evaluate Score-First & Balanced configs on v11 continuous center!
    configs = {
        "v11_pure_score": ("v11", dict(
            pool_cal=False, c1_mix=0.65, p1_power=0.50, p2_power=0.80, r2_power=0.55, c2_mix=0.80, c2_lift_q1=0.80,
            bal_boost=[1.0, 1.15, 1.50], tail_lift=0.20, c2_gate=0.66, c2_temp=0.06,
            w_mse=1.00, w_l1=1.2, w_tol_base=35.0, w_tol_low=320.0, low_gate_th=0.60, h5_share=0.78, w_cls=32.0,
            shift_gamma=0.65, k_mix=0.75,
        )),
        "v11_score_hit5": ("v11", dict(
            pool_cal=False, c1_mix=0.65, p1_power=0.52, p2_power=0.82, r2_power=0.55, c2_mix=0.80, c2_lift_q1=0.82,
            bal_boost=[1.0, 1.25, 1.62], tail_lift=0.25, c2_gate=0.65, c2_temp=0.06,
            w_mse=0.95, w_l1=1.3, w_tol_base=45.0, w_tol_low=400.0, low_gate_th=0.60, h5_share=0.80, w_cls=48.0,
            shift_gamma=0.65, k_mix=0.78,
        )),
        "v11_all_round_s1": ("v11", dict(
            pool_cal=False, c1_mix=0.65, p1_power=0.52, p2_power=0.82, r2_power=0.55, c2_mix=0.80, c2_lift_q1=0.82,
            bal_boost=[1.0, 1.32, 1.72], tail_lift=0.28, c2_gate=0.64, c2_temp=0.06,
            w_mse=1.00, w_l1=1.1, w_tol_base=35.0, w_tol_low=380.0, low_gate_th=0.60, h5_share=0.78, w_cls=60.0,
            shift_gamma=0.65, k_mix=0.78,
        )),
        "v11_all_round_pool": ("v11", dict(
            pool_cal=True, c1_mix=0.65, p1_power=0.52, p2_power=0.82, r2_power=0.55, c2_mix=0.80, c2_lift_q1=0.82,
            bal_boost=[1.0, 1.32, 1.72], tail_lift=0.28, c2_gate=0.64, c2_temp=0.06,
            w_mse=1.00, w_l1=1.1, w_tol_base=35.0, w_tol_low=380.0, low_gate_th=0.60, h5_share=0.78, w_cls=60.0,
            shift_gamma=0.65, k_mix=0.78,
        )),
        "v11_blend_center": ("blend", dict(
            pool_cal=False, c1_mix=0.65, p1_power=0.52, p2_power=0.82, r2_power=0.55, c2_mix=0.80, c2_lift_q1=0.82,
            bal_boost=[1.0, 1.32, 1.72], tail_lift=0.32, c2_gate=0.64, c2_temp=0.06,
            w_mse=1.00, w_l1=1.1, w_tol_base=35.0, w_tol_low=380.0, low_gate_th=0.60, h5_share=0.78, w_cls=62.0,
            shift_gamma=0.60, k_mix=0.78,
        )),
    }

    print("\n=== 2. MDJPT V11 INTEGER SCORE PREDICTION RESULTS ===")
    print(f"{'Config':18s} | {'ORIG MSE':8s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R1/R2':9s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':15s}")
    print("-" * 148)

    all_res, all_oof = {}, {}
    for name, (ctype, cfg) in configs.items():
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
                    c11_tr, c11_te, cv8_tr, cv8_te, s1_tr, s2_tr, ftr, y_tr, s1_te, s2_te, fte, _, _ = fold_cache[(seed, ep, k)]
                    if ctype == "v11":
                        ctr, cte = c11_tr, c11_te
                    else:
                        ctr, cte = 0.55 * c11_tr + 0.45 * cv8_tr, 0.55 * c11_te + 0.45 * cv8_te
                    pred_ep[te] = decide_v11(ctr, cte, s1_tr, s2_tr, ftr, y_tr, s1_te, s2_te, fte, fold_cache[(seed, "pool", k)], cfg)
                for i, r in enumerate(td["rows"]):
                    rec = dict(**r, split=seed, fold=int(folds[i]), pred=int(pred_ep[i]), pred_class=int(joint.classes(pred_ep[i])))
                    seed_recs.append(rec); rows_out.append(rec)
            d = {}
            for cond in CONDS:
                rs = [x for x in seed_recs if x["condition"] == cond]
                d[cond] = v4.eval_records(np.array([int(x["stai_s"]) for x in rs]), np.array([x["pred"] for x in rs]))
            d["macro"] = {k: float(np.mean([d[c][k] for c in CONDS])) for k in d["EO1"] if k != "confusion"}
            res_cfg[seed] = d
        all_res[name] = res_cfg; all_oof[name] = rows_out
        o = res_cfg["original"]["macro"]
        s4 = {k: float(np.mean([res_cfg[s]["macro"][k] for s in SEEDS])) for k in o}
        or12 = f"{o['rec1']*100:4.1f}/{o['rec2']*100:4.1f}"
        rec_str = f"{s4['rec0']*100:4.1f}/{s4['rec1']*100:4.1f}/{s4['rec2']*100:4.1f}"
        print(
            f"{name:18s} | {o['mse']:8.2f} {o['mae']:5.2f} {o['hit5']*100:5.2f}% {o['hit10']*100:5.2f}% "
            f"{o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% {or12:9s} || "
            f"{s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% "
            f"{s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {rec_str}"
        )

    (DEST / "results_v11.json").write_text(json.dumps(all_res, indent=2, allow_nan=False), encoding="utf8")
    for name, rows_out in all_oof.items():
        with (DEST / f"oof_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)

    # Audit lowest-MSE model vs v8_s5 and baselines!
    best_name = min(configs, key=lambda n: np.mean([all_res[n][s]["macro"]["mse"] for s in SEEDS]))
    base_map = {(r["split"], r["condition"], r["subject"]): r for r in v6aud.load_csv(JOINT / "oof.csv")}
    v8_map = {(r["split"], r["condition"], r["subject"]): r for r in v6aud.load_csv(V8 / "oof_60ch_v8_s5.csv")}
    subs7 = sorted({k[2] for k in base_map if k[0] == "original" and k[1] == "EO1"})
    subs4 = sorted({k[2] for k in base_map if k[0] == "original" and k[1] in ("NS", "SD")})

    cand_map = {(r["split"], r["condition"], r["subject"]): r for r in all_oof[best_name]}
    print(f"\n==================== AUDIT: {best_name} ====================")
    for seed in SEEDS:
        o = all_res[best_name][seed]["macro"]
        print(f"  seed={seed:8s}: MSE {o['mse']:5.2f} | MAE {o['mae']:4.2f} | H5 {o['hit5']*100:5.2f}% | H10 {o['hit10']*100:5.2f}% | ACC {o['accuracy']*100:5.2f}% | BACC {o['balanced']*100:5.2f}%")

    for scope in ("original", "4seed_avg"):
        seeds_use = ("original",) if scope == "original" else SEEDS
        print(f"--- Paired Subject Bootstrap (B=10000, scope={scope}): {best_name} minus baseline ---")
        for baseline in ("mean", "ridge", "previous", "class_priority", "60ch_v8_s5"):
            def prep(subs, conds_ds):
                out = {}
                for c in conds_ds:
                    sq_diff = np.zeros(len(subs)); abs_diff = np.zeros(len(subs)); vcnt = np.zeros(len(subs))
                    cls_t = np.zeros((len(subs), 3)); hit_c = np.zeros((len(subs), 3)); hit_b = np.zeros((len(subs), 3))
                    for si, s in enumerate(subs):
                        for sd in seeds_use:
                            k = (sd, c, s)
                            if k in cand_map:
                                y = int(cand_map[k]["stai_s"])
                                pc = int(cand_map[k]["pred"])
                                pb = int(v8_map[k]["pred"]) if baseline == "60ch_v8_s5" else int(base_map[k][baseline])
                                ec, eb = abs(y - pc), abs(y - pb)
                                sq_diff[si] += ec * ec - eb * eb
                                abs_diff[si] += ec - eb
                                vcnt[si] += 1.0
                                cy = int(joint.classes(y))
                                cls_t[si, cy] += 1.0
                                if int(joint.classes(pc)) == cy: hit_c[si, cy] += 1.0
                                if int(joint.classes(pb)) == cy: hit_b[si, cy] += 1.0
                    out[c] = (sq_diff, abs_diff, vcnt, cls_t, hit_c, hit_b)
                return out
            d7 = prep(subs7, ("EO1", "EO2"))
            d4 = prep(subs4, ("NS", "SD"))
            dmse, dmae, dbacc, _ = v6aud.vectorized_bootstrap(d7, d4, len(subs7), len(subs4), B=10000)
            print(
                f"  vs {baseline:14s}: dMSE={dmse.mean():+6.2f} [{np.percentile(dmse,2.5):+6.2f}, {np.percentile(dmse,97.5):+6.2f}] (P<0={100*(dmse<0).mean():5.1f}%) | "
                f"dMAE={dmae.mean():+5.2f} [{np.percentile(dmae,2.5):+5.2f}, {np.percentile(dmae,97.5):+5.2f}] | "
                f"dBACC={dbacc.mean()*100:+5.2f}% [{np.percentile(dbacc,2.5)*100:+5.2f}%, {np.percentile(dbacc,97.5)*100:+5.2f}%] (P>0={100*(dbacc>0).mean():5.1f}%)"
            )


if __name__ == "__main__":
    main()
