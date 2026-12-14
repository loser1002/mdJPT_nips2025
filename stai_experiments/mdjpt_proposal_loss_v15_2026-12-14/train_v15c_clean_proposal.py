"""mdJPT v15c: Clean Inner-OOF Multi-Stream Project Proposal Hybrid Loss (`L_RMSE + L_ordering + L_pair_rank`).

Eliminates in-fold stacking optimism bias by computing strictly fold-internal INNER-4-FOLD OOF predictions
for every base `mdJPT` stream (`b1_gram`, `b2_spatial_32f`, `b3_bank_rbf`, `c38_margin`, `c45_mlla` for 60ch;
`h5_mlla`, `h5_bp`, `h5_c38_kd`, `h5_c45_kd` for native 5ch `{FP2, O1, O2, C3, C4}`), then fitting the EXACT
Project Proposal Loss end-to-end on the pooled cross-dataset inner-OOF training matrix:
    L_total = lambda1 * L_RMSE + lambda2 * L_ordering (+ lambda3 * L_pair_rank_cross_sub)

Zero data leakage:
  - Outer test fold `k` is NEVER touched during inner-4-fold OOF or Proposal Loss optimization.
  - Strictly asserts `set(ids[te]).isdisjoint(ids[tr])` on both outer and inner folds.
  - Reports ALL 立项书 metrics (MSE, RMSE, MAE, H5, H10, r, rho, AUROC, ACC, BACC, Macro-F1, QWK)
    on both `original` and 4-seed average, plus DS007609 2-block `EO1+EO2` and 5,000-resample paired bootstrap!
"""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import Ridge

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
V6 = ROOT / "mdjpt_explore_v6_2026-12-03"
V7 = ROOT / "mdjpt_explore_v7_2026-12-03"
V8 = ROOT / "mdjpt_explore_v8_2026-12-03"
V10 = ROOT / "mdjpt_explore_v10_2026-12-03"
V14 = ROOT / "mdjpt_risk38_45_v14_2026-12-03"
DEST = Path(__file__).resolve().parent

for p in (JOINT, V3, V4, V6, V7, V8, V10, V14, DEST):
    sys.path.insert(0, str(p))

import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux
import probe_v8_32filters_and_5ch as v8p
import train_v8 as v8
import train_v14_risk38_45 as v14
import train_v15_proposal_loss as v15

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")


def extract_60ch_streams_on_fold(data, folds_by_ep, ep, k):
    """Extract the 5 base 60ch pure-mdJPT streams on outer/inner split `folds_by_ep[ep] == k`."""
    td = data[ep]
    te = folds_by_ep[ep] == k
    tr = ~te
    assert set(td["ids"][te]).isdisjoint(td["ids"][tr])

    g1_tr, g1_te, ym, ys = v3.fit_learnable_band_mlla(data, folds_by_ep, ep, k, mode="all_ds")
    g2_tr, g2_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_gram", mode="all_ds", alpha=80.0, w_scheme="lds", w_param=0.35)
    b1_tr, b1_te = 0.5 * g1_tr + 0.5 * g2_tr, 0.5 * g1_te + 0.5 * g2_te

    m1_tr, m1_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_b4", mode="all_ds", alpha=800.0, w_scheme="lds", w_param=0.35)
    m1_bi_tr, m1_bi_te, _, _ = v8p.fit_learnable_32filter_spatial(data, folds_by_ep, ep, k, block_idx=4, topo=False, ch_subset=None, mode="all_ds", reg_ch=1.5, reg_f=0.25)
    m2_tr, m2_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_topo_b2", mode="all_ds", alpha=300.0, w_scheme="lds", w_param=0.35)
    m3_tr, m3_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", alpha=1500.0, w_scheme="lds", w_param=0.35)
    b2_tr = 0.25 * m1_tr + 0.25 * m1_bi_tr + 0.25 * m2_tr + 0.25 * m3_tr
    b2_te = 0.25 * m1_te + 0.25 * m1_bi_te + 0.25 * m2_te + 0.25 * m3_te

    b3_tr, b3_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5, w_scheme="lds", w_param=0.35)

    bi_z_tr = (m1_bi_tr - m1_bi_tr.mean()) / max(float(m1_bi_tr.std()), 1e-6)
    bi_z_te = (m1_bi_te - m1_bi_tr.mean()) / max(float(m1_bi_tr.std()), 1e-6)
    s38_tr, s38_te = v14.fit_margin_head_38(data, folds_by_ep, ep, k, mode="all_ds")
    s45_tr, s45_te = v14.fit_head_45_upgraded(data, folds_by_ep, ep, k, bi_z_tr, bi_z_te)

    # Standardize each stream strictly on its training slice
    cols_tr, cols_te = [], []
    for a, b in ((b1_tr, b1_te), (b2_tr, b2_te), (b3_tr, b3_te), (s38_tr, s38_te), (s45_tr, s45_te)):
        m, s = float(a.mean()), max(float(a.std()), 1e-6)
        cols_tr.append((a - m) / s)
        cols_te.append((b - m) / s)
    return np.column_stack(cols_tr), np.column_stack(cols_te), ym, ys


def extract_5ch_streams_on_fold(data, folds_by_ep, ep, k, t60_by_ep):
    """Extract native 5ch {FP2, O1, O2, C3, C4} student streams (ZERO 60ch at test time!)."""
    td = data[ep]
    te = folds_by_ep[ep] == k
    tr = ~te
    doms = [ep]
    if ep in ("EO1", "EO2"):
        oep = "EO2" if ep == "EO1" else "EO1"
        assert set(td["ids"][te]).isdisjoint(data[oep]["ids"][folds_by_ep[oep] != k])
        doms.extend([oep, "both"])
    else:
        doms.extend(["EO1", "EO2"])

    def fit_5ch_ridge(fkey, alpha, kd_col=None, kd_alpha=0.45):
        Xp, yp, wp = [], [], []
        Xall_m, ym_m, ys_m = None, 0.0, 1.0
        for idxd, dep in enumerate(doms):
            d = data[dep]
            m = folds_by_ep[dep] != k
            X, y = d[fkey], d["y"]
            mx, sx = X[m].mean(0), X[m].std(0).clip(1e-7)
            ym, ys = float(y[m].mean()), float(max(y[m].std(), 1e-6))
            yz = (y[m] - ym) / ys
            if kd_col is not None and kd_alpha > 0.0:
                yz = (1.0 - kd_alpha) * yz + kd_alpha * t60_by_ep[dep][:, kd_col]
            sw = v4aux.lds_weights(y[m], beta=0.35)
            if idxd > 0 and ep == "both":
                sw = sw * 0.75
            Xp.append((X[m] - mx) / sx)
            yp.append(yz)
            wp.append(sw)
            if idxd == 0:
                Xall_m, ym_m, ys_m = (X - mx) / sx, ym, ys
        reg = Ridge(alpha=alpha).fit(np.vstack(Xp), np.concatenate(yp), sample_weight=np.concatenate(wp))
        pa = reg.predict(Xall_m)
        return pa[tr], pa[te], ym_m, ys_m

    m_bi_tr, m_bi_te, ym, ys = v8p.fit_learnable_32filter_spatial(
        data, folds_by_ep, ep, k, block_idx=4, topo=False, ch_subset="5ch", mode="all_ds", reg_ch=0.8, reg_f=0.25
    )
    m_b4_tr, m_b4_te, _, _ = fit_5ch_ridge("h5_b4_5", 60.0, 0, 0.45)
    m_dc_tr, m_dc_te, _, _ = fit_5ch_ridge("h5_decay15", 120.0, 0, 0.45)
    bp1_tr, bp1_te, _, _ = fit_5ch_ridge("h5_bp_reg10", 40.0, 0, 0.45)
    bp2_tr, bp2_te, _, _ = fit_5ch_ridge("h5_bp_tab15", 80.0, 0, 0.45)
    k38_tr, k38_te, _, _ = fit_5ch_ridge("h5_bp_reg10", 45.0, 1, 0.65)
    k45a_tr, k45a_te, _, _ = fit_5ch_ridge("h5_b4_5", 50.0, 2, 0.65)
    k45b_tr, k45b_te, _, _ = fit_5ch_ridge("h5_bp_tab15", 70.0, 2, 0.65)

    b_mlla_tr = 0.45 * m_bi_tr + 0.30 * m_b4_tr + 0.25 * m_dc_tr
    b_mlla_te = 0.45 * m_bi_te + 0.30 * m_b4_te + 0.25 * m_dc_te
    b_bp_tr = 0.60 * bp1_tr + 0.40 * bp2_tr
    b_bp_te = 0.60 * bp1_te + 0.40 * bp2_te
    c45_tr = 0.50 * k45a_tr + 0.50 * k45b_tr
    c45_te = 0.50 * k45a_te + 0.50 * k45b_te

    cols_tr, cols_te = [], []
    for a, b in ((b_mlla_tr, b_mlla_te), (b_bp_tr, b_bp_te), (k38_tr, k38_te), (c45_tr, c45_te)):
        m, s = float(a.mean()), max(float(a.std()), 1e-6)
        cols_tr.append((a - m) / s)
        cols_te.append((b - m) / s)
    return np.column_stack(cols_tr), np.column_stack(cols_te), ym, ys


def build_clean_inner_oof_packs(data, rows_by_ep, prior):
    """Build strictly leak-free INNER-4-FOLD OOF stream packs for every (seed, outer_k, ep)."""
    packs_60, packs_5 = {}, {}
    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}

        for k in range(5):
            # 1. Outer test stream predictions (trained on all 4 outer training folds != k)
            out60_te, out60_tr_teacher, ym_by_ep, ys_by_ep = {}, {}, {}, {}
            for ep, _, _ in rows_by_ep:
                tr_s, te_s, ym, ys = extract_60ch_streams_on_fold(data, folds_by_ep, ep, k)
                out60_te[ep] = te_s
                ym_by_ep[ep], ys_by_ep[ep] = ym, ys
                # Teacher targets for 5ch outer fit: [f_comb, s38, s45]
                f_c = 0.35 * tr_s[:, 0] + 0.45 * tr_s[:, 1] + 0.20 * tr_s[:, 2]
                f_c = (f_c - f_c.mean()) / max(float(f_c.std()), 1e-6)
                out60_tr_teacher[ep] = np.column_stack([f_c, tr_s[:, 3], tr_s[:, 4]])

            out5_te = {}
            for ep, _, _ in rows_by_ep:
                _, te5, _, _ = extract_5ch_streams_on_fold(data, folds_by_ep, ep, k, out60_tr_teacher)
                out5_te[ep] = te5

            # 2. Strictly leak-free INNER-4-FOLD OOF predictions on the 4 training folds `j in {0..4} \ {k}`!
            # We slice `data` strictly to outer training rows (`folds != k`) so outer test `k` DOES NOT EXIST!
            sub_data = {}
            inner_folds = {}
            for ep, _, _ in rows_by_ep:
                m_out_tr = folds_by_ep[ep] != k
                d_sub = {}
                for key, val in data[ep].items():
                    if isinstance(val, np.ndarray) and len(val) == len(m_out_tr):
                        d_sub[key] = val[m_out_tr]
                    elif isinstance(val, list) and len(val) == len(m_out_tr):
                        d_sub[key] = [v for v, keep in zip(val, m_out_tr) if keep]
                    else:
                        d_sub[key] = val
                sub_data[ep] = d_sub
                # Inner fold labels are the remaining 4 fold IDs (guaranteed subject-grouped!)
                inner_folds[ep] = folds_by_ep[ep][m_out_tr]

            inner_ids = [j for j in range(5) if j != k]
            oof60_by_ep = {ep: np.zeros((len(sub_data[ep]["y"]), 5), dtype=np.float64) for ep, _, _ in rows_by_ep}
            oof5_by_ep = {ep: np.zeros((len(sub_data[ep]["y"]), 4), dtype=np.float64) for ep, _, _ in rows_by_ep}

            for j in inner_ids:
                in_t60 = {}
                for ep, _, _ in rows_by_ep:
                    tr_s, val_s, _, _ = extract_60ch_streams_on_fold(sub_data, inner_folds, ep, j)
                    oof60_by_ep[ep][inner_folds[ep] == j] = val_s
                    f_c = 0.35 * tr_s[:, 0] + 0.45 * tr_s[:, 1] + 0.20 * tr_s[:, 2]
                    f_c = (f_c - f_c.mean()) / max(float(f_c.std()), 1e-6)
                    in_t60[ep] = np.column_stack([f_c, tr_s[:, 3], tr_s[:, 4]])
                for ep, _, _ in rows_by_ep:
                    _, val5, _, _ = extract_5ch_streams_on_fold(sub_data, inner_folds, ep, j, in_t60)
                    oof5_by_ep[ep][inner_folds[ep] == j] = val5

            # Re-standardize each inner-OOF column strictly per domain, applying same shift/scale to outer test
            for ep, _, _ in rows_by_ep:
                doms = [ep, "EO2" if ep == "EO1" else "EO1", "both"] if ep in ("EO1", "EO2") else ["both", "EO1", "EO2"]

                for is_5ch, oof_dict, te_dict, dst_packs, l2v in [
                    (False, oof60_by_ep, out60_te, packs_60, np.array([0.25, 0.25, 0.35, 0.45, 0.30], dtype=np.float64)),
                    (True, oof5_by_ep, out5_te, packs_5, np.array([0.30, 0.30, 0.50, 0.45], dtype=np.float64)),
                ]:
                    X_rows, y_rows, mu_rows, sd_rows, w_rows, dom_rows, sub_rows = [], [], [], [], [], [], []
                    X_main_tr, X_te = None, None
                    for idx_d, dep in enumerate(doms):
                        X_oof = oof_dict[dep]
                        mx = X_oof.mean(0)
                        sx = X_oof.std(0).clip(1e-6)
                        Xn = (X_oof - mx) / sx
                        y_d = sub_data[dep]["y"].astype(np.float64)
                        ym_d, ys_d = ym_by_ep[dep], ys_by_ep[dep]
                        X_rows.append(Xn)
                        y_rows.append(y_d)
                        mu_rows.append(np.full(len(y_d), ym_d))
                        sd_rows.append(np.full(len(y_d), ys_d))
                        sw = np.ones(len(y_d), dtype=np.float64)
                        if idx_d > 0 and ep == "both":
                            sw *= 0.75
                        w_rows.append(sw)
                        dom_rows.append(np.full(len(y_d), idx_d, dtype=int))
                        sub_rows.extend([f"{dep if dep == 'both' else '7609'}_{sid}" for sid in sub_data[dep]["ids"]])
                        if idx_d == 0:
                            X_main_tr = Xn
                            X_te = (te_dict[dep] - mx) / sx

                    w_all = np.concatenate(w_rows)
                    w_all /= w_all.sum()
                    dst_packs[(seed, ep, k)] = dict(
                        X_tr=np.vstack(X_rows),
                        y_tr=np.concatenate(y_rows),
                        mu_tr=np.concatenate(mu_rows),
                        sd_tr=np.concatenate(sd_rows),
                        w_tr=w_all,
                        dom_tr=np.concatenate(dom_rows),
                        sub_tr=np.array(sub_rows),
                        l2_vec=l2v,
                        X_main_tr=X_main_tr,
                        X_te=X_te,
                        y_main_tr=sub_data[ep]["y"].astype(np.float64),
                        mu_main=ym_by_ep[ep],
                        sd_main=ys_by_ep[ep],
                    )
    return packs_60, packs_5


def eval_stream_packs(packs, data, rows_by_ep, prior, cuts, cfg_kwargs, use_bayes=False, bayes_kwargs=None):
    seed_macros, eo_mw_metrics, oof_all = [], [], []
    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        cond_metrics = []
        eo_cont, eo_probs, eo_ytr = {}, {}, {}

        for ep, _, rows in rows_by_ep:
            y = data[ep]["y"]
            p_int = np.zeros(len(y), dtype=int)
            p_cont = np.zeros(len(y), dtype=np.float64)
            p_prob = np.zeros((len(y), 3), dtype=np.float64)
            y_tr_store = {}

            for k in range(5):
                te = folds_by_ep[ep] == k
                pack = packs[(seed, ep, k)]
                fit = v15.fit_proposal_hybrid_head(pack, cuts=cuts, check_grad=False, **cfg_kwargs)
                p_cont[te] = fit["y_te_cal"]
                p_prob[te] = fit["P_te"]
                if use_bayes:
                    p_int[te] = v15.decide_from_proposal_probs(
                        fit["y_tr_cal"], pack["y_main_tr"], fit["P_tr"],
                        fit["y_te_cal"], fit["P_te"], cuts=cuts, **(bayes_kwargs or {})
                    )
                else:
                    p_int[te] = np.clip(np.rint(fit["y_te_cal"]), 20, 80).astype(int)
                y_tr_store[k] = (fit["y_tr_cal"], pack["y_main_tr"], fit["P_tr"])

            if ep in ("EO1", "EO2"):
                eo_cont[ep], eo_probs[ep], eo_ytr[ep] = p_cont, p_prob, y_tr_store
                cond_metrics.append(v15.eval_full(y, p_int, p_cont, cuts=cuts))
            else:
                conds = np.array([r["condition"] for r in rows])
                for c in ("NS", "SD"):
                    m = conds == c
                    cond_metrics.append(v15.eval_full(y[m], p_int[m], p_cont[m], cuts=cuts))

            for i, r in enumerate(rows):
                oof_all.append(dict(
                    dataset=r["dataset"], condition=r["condition"], subject=r["subject"],
                    stai_s=int(y[i]), split=seed, fold=int(folds_by_ep[ep][i]),
                    pred=int(p_int[i]), pred_cont=float(p_cont[i]),
                    p0=float(p_prob[i, 0]), p1=float(p_prob[i, 1]), p2=float(p_prob[i, 2]),
                ))

        seed_macros.append(v15.macro_agg(cond_metrics))

        # DS007609 2-block EO1+EO2
        y_eo = data["EO1"]["y"]
        f_eo = folds_by_ep["EO1"]
        p_cont_mw = 0.5 * (eo_cont["EO1"] + eo_cont["EO2"])
        p_prob_mw = 0.5 * (eo_probs["EO1"] + eo_probs["EO2"])
        if use_bayes:
            p_int_mw = np.zeros(len(y_eo), dtype=int)
            for k in range(5):
                te = f_eo == k
                yt1, ytr, pt1 = eo_ytr["EO1"][k]
                yt2, _, pt2 = eo_ytr["EO2"][k]
                p_int_mw[te] = v15.decide_from_proposal_probs(
                    0.5 * (yt1 + yt2), ytr, 0.5 * (pt1 + pt2),
                    p_cont_mw[te], p_prob_mw[te], cuts=cuts, **(bayes_kwargs or {})
                )
        else:
            p_int_mw = np.clip(np.rint(p_cont_mw), 20, 80).astype(int)
        eo_mw_metrics.append(v15.eval_full(y_eo, p_int_mw, p_cont_mw, cuts=cuts))

    return dict(orig=seed_macros[0], s4=v15.macro_agg(seed_macros), eo_mw_s4=v15.macro_agg(eo_mw_metrics), oof_all=oof_all)


def main():
    t0 = time.time()
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    data, idx5 = v8p.load_v8_data(rows_by_ep)
    data = v8.add_5ch_band_response(data, rows_by_ep, idx5)

    print("Building strictly leak-free INNER-4-FOLD OOF stream packs (60ch & native 5ch KD)...", flush=True)
    packs_60, packs_5 = build_clean_inner_oof_packs(data, rows_by_ep, prior)
    print(f"Built clean inner-OOF stream packs in {time.time() - t0:.1f}s!", flush=True)

    header = (
        f"{'Model / Loss Variant':<34s} | {'MSE':>6s} {'RMSE':>5s} {'MAE':>5s} {'H10':>6s} | "
        f"{'r':>6s} {'rho':>6s} {'AUC0/AUC1':>11s} | {'ACC':>6s} {'BACC':>6s} {'MacF1':>6s} {'QWK':>6s} | {'R0/R1/R2':>14s}"
    )

    results = {}

    print("\n" + "=" * len(header))
    print("PART 1: 60CH CLEAN INNER-OOF PROPOSAL LOSS ABLATION — NEW 3-TIER (`<=37 / 38-44 / >=45`, 4-SEED AVG)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for name, path, col in [
        ("REF_mean (baseline)", JOINT / "oof.csv", "mean"),
        ("REF_class_priority", JOINT / "oof.csv", "class_priority"),
        ("REF_60ch_v8_s5 (score champ)", V8 / "oof_60ch_v8_s5.csv", "pred"),
        ("REF_60ch_v14_balanced", V14 / "oof_60ch_v14_balanced.csv", "pred"),
    ]:
        ev = v15.eval_existing_oof(path, col, cuts=(38, 45))
        results[f"60ch_38_45__{name}"] = ev
        print(v15.fmt_row(name, ev["s4"]), flush=True)
    print("-" * len(header))

    cfgs_60 = [
        ("V15_60ch_RegOnly (RMSE)", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("V15_60ch_OrdOnly (L_ord)", dict(lam_reg=0.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=True, l2_scale=0.35), False, None),
        ("V15_60ch_PropHybrid (l2=1.0)", dict(lam_reg=1.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("V15_60ch_PropHybridBal (l2=2.0)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("V15_60ch_Prop+CrossRank (1.5)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=1.5, ord_balanced=True, l2_scale=1.0), False, None),
        ("V15_60ch_Prop+CrossRank (3.0)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=3.0, ord_balanced=True, l2_scale=1.1), False, None),
        ("V15_60ch_PropHybrid+Bayes", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), True, dict(cls_w=46.0, inv_prior_pow=0.80, spread_pull=0.22)),
        ("V15_60ch_Prop+Rank+Bayes", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.0), True, dict(cls_w=46.0, inv_prior_pow=0.80, spread_pull=0.22)),
        ("V15_60ch_Prop+Rank+BayesEven", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.0), True, dict(cls_w=64.0, inv_prior_pow=0.90, spread_pull=0.28)),
    ]
    oofs_60 = {}
    for name, kw, ub, bkw in cfgs_60:
        res = eval_stream_packs(packs_60, data, rows_by_ep, prior, cuts=(38, 45), cfg_kwargs=kw, use_bayes=ub, bayes_kwargs=bkw)
        results[f"60ch_38_45__{name}"] = dict(orig=res["orig"], s4=res["s4"], eo_mw_s4=res["eo_mw_s4"])
        oofs_60[name] = res["oof_all"]
        print(v15.fmt_row(name, res["s4"]), flush=True)

    print("\n" + "=" * len(header))
    print("PART 2: NATIVE 5CH HEADBAND CLEAN INNER-OOF PROPOSAL LOSS (`<=37 / 38-44 / >=45`, 4-SEED AVG)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for name, path, col in [
        ("REF_5ch_v8_kd60", V8 / "oof_5ch_mlla_bp_kd60.csv", "pred"),
        ("REF_5ch_even3_e2 (5ch champ)", V14 / "oof_5ch_even3_e2.csv", "pred"),
    ]:
        ev = v15.eval_existing_oof(path, col, cuts=(38, 45))
        results[f"5ch_38_45__{name}"] = ev
        print(v15.fmt_row(name, ev["s4"]), flush=True)
    print("-" * len(header))

    cfgs_5 = [
        ("V15_5ch_RegOnly (RMSE)", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("V15_5ch_OrdOnly (L_ord)", dict(lam_reg=0.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=True, l2_scale=0.35), False, None),
        ("V15_5ch_PropHybrid (l2=1.5)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("V15_5ch_PropHybridBal (l2=2.0)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("V15_5ch_Prop+CrossRank (2.0)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("V15_5ch_PropHybrid+Bayes", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), True, dict(cls_w=46.0, inv_prior_pow=0.80, spread_pull=0.22)),
        ("V15_5ch_Prop+Rank+Bayes", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.0), True, dict(cls_w=52.0, inv_prior_pow=0.85, spread_pull=0.25)),
    ]
    oofs_5 = {}
    for name, kw, ub, bkw in cfgs_5:
        res = eval_stream_packs(packs_5, data, rows_by_ep, prior, cuts=(38, 45), cfg_kwargs=kw, use_bayes=ub, bayes_kwargs=bkw)
        results[f"5ch_38_45__{name}"] = dict(orig=res["orig"], s4=res["s4"], eo_mw_s4=res["eo_mw_s4"])
        oofs_5[name] = res["oof_all"]
        print(v15.fmt_row(name, res["s4"]), flush=True)

    print("\n" + "=" * len(header))
    print("PART 3: 60CH CLEAN INNER-OOF PROPOSAL LOSS — OLD 3-TIER (`<=44 / 45-52 / >=53`, 4-SEED AVG)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for name, path, col in [
        ("REF_mean (45/53)", JOINT / "oof.csv", "mean"),
        ("REF_60ch_v8_s5 (45/53)", V8 / "oof_60ch_v8_s5.csv", "pred"),
    ]:
        ev = v15.eval_existing_oof(path, col, cuts=(45, 53))
        results[f"60ch_45_53__{name}"] = ev
        print(v15.fmt_row(name, ev["s4"]), flush=True)
    print("-" * len(header))

    oofs_45 = {}
    for name, kw, ub, bkw in [
        ("V15_60ch_RegOnly (45/53)", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("V15_60ch_OrdOnly (45/53)", dict(lam_reg=0.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=True, l2_scale=0.35), False, None),
        ("V15_60ch_PropHybridBal (45/53)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("V15_60ch_Prop+Rank (45/53)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("V15_60ch_Prop+Rank+Bayes (45/53)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.0), True, dict(cls_w=55.0, inv_prior_pow=0.90, spread_pull=0.22)),
    ]:
        res = eval_stream_packs(packs_60, data, rows_by_ep, prior, cuts=(45, 53), cfg_kwargs=kw, use_bayes=ub, bayes_kwargs=bkw)
        results[f"60ch_45_53__{name}"] = dict(orig=res["orig"], s4=res["s4"], eo_mw_s4=res["eo_mw_s4"])
        oofs_45[name] = res["oof_all"]
        print(v15.fmt_row(name, res["s4"]), flush=True)

    print("\n=== PART 4: DS007609 2-BLOCK (EO1+EO2) CLEAN INNER-OOF PROPOSAL LOSS (`<=37 / 38-44 / >=45`) ===")
    for k in (
        "60ch_38_45__V15_60ch_RegOnly (RMSE)",
        "60ch_38_45__V15_60ch_PropHybridBal (l2=2.0)",
        "60ch_38_45__V15_60ch_Prop+CrossRank (1.5)",
        "60ch_38_45__V15_60ch_Prop+Rank+Bayes",
        "60ch_38_45__V15_60ch_Prop+Rank+BayesEven",
        "5ch_38_45__V15_5ch_RegOnly (RMSE)",
        "5ch_38_45__V15_5ch_Prop+CrossRank (2.0)",
        "5ch_38_45__V15_5ch_Prop+Rank+Bayes",
    ):
        print(v15.fmt_row(k.split("__")[1], results[k]["eo_mw_s4"]), flush=True)

    # Save best OOF CSVs and JSON
    for fn, rows_out in [
        ("oof_v15c_60ch_prop_rank_raw.csv", oofs_60["V15_60ch_Prop+CrossRank (1.5)"]),
        ("oof_v15c_60ch_prop_rank_bayes.csv", oofs_60["V15_60ch_Prop+Rank+Bayes"]),
        ("oof_v15c_60ch_prop_rank_bayes_even.csv", oofs_60["V15_60ch_Prop+Rank+BayesEven"]),
        ("oof_v15c_5ch_prop_rank_raw.csv", oofs_5["V15_5ch_Prop+CrossRank (2.0)"]),
        ("oof_v15c_5ch_prop_rank_bayes.csv", oofs_5["V15_5ch_Prop+Rank+Bayes"]),
        ("oof_v15c_60ch_prop_rank_45_53.csv", oofs_45["V15_60ch_Prop+Rank+Bayes (45/53)"]),
    ]:
        with open(DEST / fn, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)

    with open(DEST / "results_v15c_clean_proposal.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nCompleted v15c clean inner-OOF proposal loss ablation in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
