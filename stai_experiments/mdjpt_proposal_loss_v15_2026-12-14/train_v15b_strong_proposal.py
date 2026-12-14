"""mdJPT v15b: Proposal Continuous-Ordinal Hybrid Loss + Cross-Subject Pairwise Ranking
on FULL-STRENGTH `mdJPT` Multi-Stream Architecture (32-Filter MLLA + Band-Response + CNN-RBF + 5ch KD).

Fixes the 10x L2 scale mismatch from v15a (where normalized RMSE already divides by N) and evaluates:
  1. Properly scaled 1-stage End-to-End Proposal Head on raw frozen mdJPT features (60ch & 5ch).
  2. Full Multi-Stream Proposal Head (fusing fold-internal inner-OOF / cross-domain mdJPT streams:
     b1_gram, b2_spatial_32f, b3_bank_rbf, c38_margin, c45_mlla) trained end-to-end with the EXACT
     Project Proposal Loss:
         L_total = lambda1 * L_RMSE + lambda2 * L_ordering (+ lambda3 * L_pair_rank_cross_sub)
     and tested both directly and with unified ordinal-Bayes decision on NEW `<=37/38-44/>=45` & OLD `45/53`!

Zero leakage: strict `assert set(ids[te]).isdisjoint(ids[tr])`, fold-internal standardization & inner-OOF only.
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
import train_v7 as v7
import probe_v8_32filters_and_5ch as v8p
import train_v8 as v8
import train_v14_risk38_45 as v14
import train_v15_proposal_loss as v15

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")


def build_sota_stream_packs(data, rows_by_ep, prior):
    """Extract strictly fold-internal 60ch & native 5ch multi-branch mdJPT stream predictions
    (using ONLY training fold `folds != k`, zero test leakage) for every (seed, ep, k)."""
    packs_60 = {}
    packs_5 = {}
    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}

        # Precompute 60ch teacher streams on each fold for 5ch KD (strictly train-fold only)
        t60_cache = {}
        for ep, _, _ in rows_by_ep:
            for k in range(5):
                te = folds_by_ep[ep] == k
                tr = ~te
                assert set(data[ep]["ids"][te]).isdisjoint(data[ep]["ids"][tr])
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

                # Standardize each stream strictly on train fold
                def znorm(a, b):
                    m, s = float(a.mean()), max(float(a.std()), 1e-6)
                    return (a - m) / s, (b - m) / s

                # Also include clean v8 fused score f = 0.35*b1 + 0.45*b2 + 0.20*b3
                f_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te
                st_tr = np.column_stack([
                    znorm(f_tr, f_te)[0],
                    znorm(b1_tr, b1_te)[0],
                    znorm(b2_tr, b2_te)[0],
                    znorm(s38_tr, s38_te)[0],
                    znorm(s45_tr, s45_te)[0],
                ])
                st_te = np.column_stack([
                    znorm(f_tr, f_te)[1],
                    znorm(b1_tr, b1_te)[1],
                    znorm(b2_tr, b2_te)[1],
                    znorm(s38_tr, s38_te)[1],
                    znorm(s45_tr, s45_te)[1],
                ])
                y_tr = data[ep]["y"][tr].astype(np.float64)
                sub_tr = np.array([f"{ep if ep == 'both' else '7609'}_{sid}" for sid in data[ep]["ids"][tr]])
                w_tr = np.ones(len(y_tr), dtype=np.float64) / len(y_tr)
                packs_60[(seed, ep, k)] = dict(
                    X_tr=st_tr, y_tr=y_tr,
                    mu_tr=np.full(len(y_tr), ym), sd_tr=np.full(len(y_tr), ys),
                    w_tr=w_tr, dom_tr=np.zeros(len(y_tr), dtype=int), sub_tr=sub_tr,
                    l2_vec=np.array([0.40, 0.80, 0.80, 1.20, 0.80], dtype=np.float64),
                    X_main_tr=st_tr, X_te=st_te, y_main_tr=y_tr,
                    mu_main=ym, sd_main=ys,
                )
                # Teacher targets for 5ch KD (strictly train fold!)
                t60_cache[(ep, k, "reg")] = znorm(f_tr, f_te)[0]
                t60_cache[(ep, k, "c38")] = znorm(s38_tr, s38_te)[0]
                t60_cache[(ep, k, "c45")] = znorm(s45_tr, s45_te)[0]

        # Build native 5ch {FP2, O1, O2, C3, C4} student stream packs (ZERO 60ch at test time!)
        for ep, _, _ in rows_by_ep:
            for k in range(5):
                te = folds_by_ep[ep] == k
                tr = ~te
                td = data[ep]
                doms = [ep]
                if ep in ("EO1", "EO2"):
                    oep = "EO2" if ep == "EO1" else "EO1"
                    assert set(td["ids"][te]).isdisjoint(data[oep]["ids"][folds_by_ep[oep] != k])
                    doms.extend([oep, "both"])
                else:
                    doms.extend(["EO1", "EO2"])

                def fit_5ch_stream(fkey, alpha, kd_key=None, kd_alpha=0.45):
                    Xp, yp, wp = [], [], []
                    Xall_m, ym_m, ys_m = None, 0.0, 1.0
                    for idxd, dep in enumerate(doms):
                        d = data[dep]
                        m = folds_by_ep[dep] != k
                        X, y = d[fkey], d["y"]
                        mx, sx = X[m].mean(0), X[m].std(0).clip(1e-7)
                        ym, ys = float(y[m].mean()), float(max(y[m].std(), 1e-6))
                        yz = (y[m] - ym) / ys
                        if kd_key is not None and kd_alpha > 0.0:
                            yz = (1.0 - kd_alpha) * yz + kd_alpha * t60_cache[(dep, k, kd_key)]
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
                m_b4_tr, m_b4_te, _, _ = fit_5ch_stream("h5_b4_5", 60.0, "reg", 0.45)
                m_dc_tr, m_dc_te, _, _ = fit_5ch_stream("h5_decay15", 120.0, "reg", 0.45)
                bp1_tr, bp1_te, _, _ = fit_5ch_stream("h5_bp_reg10", 40.0, "reg", 0.45)
                bp2_tr, bp2_te, _, _ = fit_5ch_stream("h5_bp_tab15", 80.0, "reg", 0.45)
                # KD distilled 5ch C38 & C45 streams
                k38_tr, k38_te, _, _ = fit_5ch_stream("h5_bp_reg10", 45.0, "c38", 0.65)
                k45_tr, k45_te, _, _ = fit_5ch_stream("h5_b4_5", 50.0, "c45", 0.65)
                k45b_tr, k45b_te, _, _ = fit_5ch_stream("h5_bp_tab15", 70.0, "c45", 0.65)

                b_mlla_tr = 0.45 * m_bi_tr + 0.30 * m_b4_tr + 0.25 * m_dc_tr
                b_mlla_te = 0.45 * m_bi_te + 0.30 * m_b4_te + 0.25 * m_dc_te
                b_bp_tr = 0.60 * bp1_tr + 0.40 * bp2_tr
                b_bp_te = 0.60 * bp1_te + 0.40 * bp2_te
                c45_5_tr = 0.50 * k45_tr + 0.50 * k45b_tr
                c45_5_te = 0.50 * k45_te + 0.50 * k45b_te

                def znorm(a, b):
                    m, s = float(a.mean()), max(float(a.std()), 1e-6)
                    return (a - m) / s, (b - m) / s

                st_tr = np.column_stack([
                    znorm(b_mlla_tr, b_mlla_te)[0],
                    znorm(b_bp_tr, b_bp_te)[0],
                    znorm(k38_tr, k38_te)[0],
                    znorm(c45_5_tr, c45_5_te)[0],
                ])
                st_te = np.column_stack([
                    znorm(b_mlla_tr, b_mlla_te)[1],
                    znorm(b_bp_tr, b_bp_te)[1],
                    znorm(k38_tr, k38_te)[1],
                    znorm(c45_5_tr, c45_5_te)[1],
                ])
                y_tr = td["y"][tr].astype(np.float64)
                sub_tr = np.array([f"{ep if ep == 'both' else '7609'}_{sid}" for sid in td["ids"][tr]])
                w_tr = np.ones(len(y_tr), dtype=np.float64) / len(y_tr)
                packs_5[(seed, ep, k)] = dict(
                    X_tr=st_tr, y_tr=y_tr,
                    mu_tr=np.full(len(y_tr), ym), sd_tr=np.full(len(y_tr), ys),
                    w_tr=w_tr, dom_tr=np.zeros(len(y_tr), dtype=int), sub_tr=sub_tr,
                    l2_vec=np.array([0.15, 0.15, 0.25, 0.20], dtype=np.float64),
                    X_main_tr=st_tr, X_te=st_te, y_main_tr=y_tr,
                    mu_main=ym, sd_main=ys,
                )
    return packs_60, packs_5


def eval_stream_packs(packs, data, rows_by_ep, prior, cuts, cfg_kwargs, use_bayes=False, bayes_kwargs=None):
    seed_macros = []
    eo_mw_metrics = []
    oof_all = []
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

        # DS007609 EO1+EO2 2-block average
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

    print("Building leak-free multi-branch mdJPT stream packs (60ch & native 5ch KD)...", flush=True)
    packs_60, packs_5 = build_sota_stream_packs(data, rows_by_ep, prior)
    print(f"Built stream packs in {time.time() - t0:.1f}s!", flush=True)

    header = (
        f"{'Model / Loss Variant':<34s} | {'MSE':>6s} {'RMSE':>5s} {'MAE':>5s} {'H10':>6s} | "
        f"{'r':>6s} {'rho':>6s} {'AUC0/AUC1':>11s} | {'ACC':>6s} {'BACC':>6s} {'MacF1':>6s} {'QWK':>6s} | {'R0/R1/R2':>14s}"
    )

    # Also test properly scaled 1-stage raw features (L2 scaled down 10x to match normalized RMSE!)
    blocks_60_fixed = [("b_gram", 0.04), ("b_mom_b4", 1.8), ("b_mom_topo_b2", 1.8), ("b_bank0", 6.5)]
    blocks_5_fixed = [("h5_b4_5", 0.25), ("h5_decay15", 0.70), ("h5_bp_reg10", 0.25), ("h5_bp_tab15", 0.60)]

    results = {}

    print("\n" + "=" * len(header))
    print("PART A: 60CH FULL-STRENGTH MULTI-STREAM PROPOSAL LOSS ABLATION (`<=37 / 38-44 / >=45`, 4-SEED AVG)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for name, path, col in [
        ("REF_mean (baseline)", JOINT / "oof.csv", "mean"),
        ("REF_60ch_v8_s5 (score champ)", V8 / "oof_60ch_v8_s5.csv", "pred"),
        ("REF_60ch_v14_balanced", V14 / "oof_60ch_v14_balanced.csv", "pred"),
    ]:
        ev = v15.eval_existing_oof(path, col, cuts=(38, 45))
        results[f"60ch__{name}"] = ev
        print(v15.fmt_row(name, ev["s4"]), flush=True)
    print("-" * len(header))

    # 1-stage raw check with fixed L2 scale
    for name, kw in [
        ("Raw60_RegOnly (fixed L2)", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0)),
        ("Raw60_PropHybrid (fixed L2)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=0.0, ord_balanced=True, l2_scale=1.0)),
        ("Raw60_Prop+Rank (fixed L2)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=1.5, ord_balanced=True, l2_scale=1.0)),
    ]:
        res = v15.eval_config_across_seeds(data, rows_by_ep, prior, blocks_60_fixed, cuts=(38, 45), cfg_kwargs=kw)
        results[f"60ch__{name}"] = dict(orig=res["orig"], s4=res["s4"], eo_mw_s4=res["eo_mw_s4"])
        print(v15.fmt_row(name, res["s4"]), flush=True)
    print("-" * len(header))

    # Full-strength Multi-Stream mdJPT with Proposal Loss
    stream_cfgs_60 = [
        ("S1_60ch_RegOnly (RMSE)", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("S2_60ch_OrdOnly (L_ord)", dict(lam_reg=0.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=True, l2_scale=0.35), False, None),
        ("S3a_60ch_PropHybrid (l2=1.0)", dict(lam_reg=1.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("S3b_60ch_PropHybridBal (l2=2.0)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("S4a_60ch_Prop+CrossRank (1.5)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=1.5, ord_balanced=True, l2_scale=1.1), False, None),
        ("S4b_60ch_Prop+CrossRank (3.0)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=3.0, ord_balanced=True, l2_scale=1.2), False, None),
        ("S5a_60ch_PropHybrid+Bayes", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), True, dict(cls_w=42.0, inv_prior_pow=0.75, spread_pull=0.22)),
        ("S5b_60ch_Prop+Rank+Bayes", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.1), True, dict(cls_w=42.0, inv_prior_pow=0.75, spread_pull=0.22)),
        ("S5c_60ch_Prop+Rank+BayesBal", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.1), True, dict(cls_w=58.0, inv_prior_pow=0.85, spread_pull=0.28)),
    ]
    oofs_s60 = {}
    for name, kw, ub, bkw in stream_cfgs_60:
        res = eval_stream_packs(packs_60, data, rows_by_ep, prior, cuts=(38, 45), cfg_kwargs=kw, use_bayes=ub, bayes_kwargs=bkw)
        results[f"60ch__{name}"] = dict(orig=res["orig"], s4=res["s4"], eo_mw_s4=res["eo_mw_s4"])
        oofs_s60[name] = res["oof_all"]
        print(v15.fmt_row(name, res["s4"]), flush=True)

    print("\n" + "=" * len(header))
    print("PART B: NATIVE 5CH HEADBAND FULL-STRENGTH PROPOSAL LOSS ABLATION (`<=37 / 38-44 / >=45`, 4-SEED AVG)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for name, path, col in [
        ("REF_5ch_v8_kd60", V8 / "oof_5ch_mlla_bp_kd60.csv", "pred"),
        ("REF_5ch_even3_e2 (5ch champ)", V14 / "oof_5ch_even3_e2.csv", "pred"),
    ]:
        ev = v15.eval_existing_oof(path, col, cuts=(38, 45))
        results[f"5ch__{name}"] = ev
        print(v15.fmt_row(name, ev["s4"]), flush=True)
    print("-" * len(header))

    stream_cfgs_5 = [
        ("T1_5ch_RegOnly (RMSE)", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("T2_5ch_OrdOnly (L_ord)", dict(lam_reg=0.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=True, l2_scale=0.35), False, None),
        ("T3a_5ch_PropHybrid (l2=1.5)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("T3b_5ch_PropHybridBal (l2=2.0)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("T4a_5ch_Prop+CrossRank (2.0)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.1), False, None),
        ("T5a_5ch_PropHybrid+Bayes", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), True, dict(cls_w=42.0, inv_prior_pow=0.75, spread_pull=0.22)),
        ("T5b_5ch_Prop+Rank+Bayes", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.1), True, dict(cls_w=48.0, inv_prior_pow=0.80, spread_pull=0.25)),
        ("T5c_5ch_Prop+Rank+BayesEven", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.1), True, dict(cls_w=60.0, inv_prior_pow=0.90, spread_pull=0.28)),
    ]
    oofs_s5 = {}
    for name, kw, ub, bkw in stream_cfgs_5:
        res = eval_stream_packs(packs_5, data, rows_by_ep, prior, cuts=(38, 45), cfg_kwargs=kw, use_bayes=ub, bayes_kwargs=bkw)
        results[f"5ch__{name}"] = dict(orig=res["orig"], s4=res["s4"], eo_mw_s4=res["eo_mw_s4"])
        oofs_s5[name] = res["oof_all"]
        print(v15.fmt_row(name, res["s4"]), flush=True)

    print("\n=== PART C: DS007609 2-BLOCK (EO1+EO2) FULL-STRENGTH PROPOSAL LOSS (`<=37 / 38-44 / >=45`) ===")
    for k in (
        "60ch__S1_60ch_RegOnly (RMSE)",
        "60ch__S3b_60ch_PropHybridBal (l2=2.0)",
        "60ch__S4a_60ch_Prop+CrossRank (1.5)",
        "60ch__S5b_60ch_Prop+Rank+Bayes",
        "60ch__S5c_60ch_Prop+Rank+BayesBal",
        "5ch__T1_5ch_RegOnly (RMSE)",
        "5ch__T4a_5ch_Prop+CrossRank (2.0)",
        "5ch__T5b_5ch_Prop+Rank+Bayes",
    ):
        print(v15.fmt_row(k.split("__")[1], results[k]["eo_mw_s4"]), flush=True)

    # Also check OLD 45/53 tiers on S1..S5
    print("\n=== PART D: 60CH FULL-STRENGTH PROPOSAL LOSS ON OLD 45/53 TIERS (4-SEED AVG) ===")
    for name, kw, ub, bkw in [
        ("O1_60ch_RegOnly (45/53)", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("O2_60ch_OrdOnly (45/53)", dict(lam_reg=0.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=True, l2_scale=0.35), False, None),
        ("O3_60ch_PropHybridBal (45/53)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("O4_60ch_Prop+Rank (45/53)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.1), False, None),
        ("O5_60ch_Prop+Rank+Bayes (45/53)", dict(lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.1), True, dict(cls_w=55.0, inv_prior_pow=0.90, spread_pull=0.22)),
    ]:
        res = eval_stream_packs(packs_60, data, rows_by_ep, prior, cuts=(45, 53), cfg_kwargs=kw, use_bayes=ub, bayes_kwargs=bkw)
        results[f"45_53__{name}"] = dict(orig=res["orig"], s4=res["s4"], eo_mw_s4=res["eo_mw_s4"])
        print(v15.fmt_row(name, res["s4"]), flush=True)

    # Save best OOF CSVs and JSON
    for fn, rows_out in [
        ("oof_v15b_60ch_prop_rank_raw.csv", oofs_s60["S4a_60ch_Prop+CrossRank (1.5)"]),
        ("oof_v15b_60ch_prop_rank_bayes.csv", oofs_s60["S5b_60ch_Prop+Rank+Bayes"]),
        ("oof_v15b_60ch_prop_rank_bayes_bal.csv", oofs_s60["S5c_60ch_Prop+Rank+BayesBal"]),
        ("oof_v15b_5ch_prop_rank_raw.csv", oofs_s5["T4a_5ch_Prop+CrossRank (2.0)"]),
        ("oof_v15b_5ch_prop_rank_bayes.csv", oofs_s5["T5b_5ch_Prop+Rank+Bayes"]),
    ]:
        with open(DEST / fn, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)

    with open(DEST / "results_v15b_strong_proposal.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nCompleted v15b in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
