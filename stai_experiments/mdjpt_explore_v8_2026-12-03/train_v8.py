"""mdJPT v8:
  Track A (60ch): Upgrades v7 with Factorized Bilinear 32-Filter MLLA Attention in backbone + C1/C2 heads.
  Track B (Native 5ch Headband {FP2, O1, O2, C3, C4}): Zero 60ch test-time dependency; combines
    5ch MLLA Bilinear 32f-Att + 5ch lag-decay + 5ch theta/alpha/beta band-response + 60ch->5ch Knowledge Distillation.
  Track C (Multi-Window Aggregation Benchmark on DS007609 EO1+EO2): Quantifies single-10s vs multi-window gain
    for both 60ch and 5ch headband deployment.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
ADAPTER = ROOT / "mdjpt_attention_adapter_2026-12-02"
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
V6 = ROOT / "mdjpt_explore_v6_2026-12-03"
V7 = ROOT / "mdjpt_explore_v7_2026-12-03"
DEST = Path(__file__).resolve().parent

sys.path.insert(0, str(JOINT))
sys.path.insert(0, str(V3))
sys.path.insert(0, str(V4))
sys.path.insert(0, str(V6))
sys.path.insert(0, str(V7))
sys.path.insert(0, str(DEST))
import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux
import train_v4 as v4
import verify_v6 as v6aud
import train_v7 as v7
import probe_v8_32filters_and_5ch as v8p

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
HEADBAND_5CH = ("FP2", "O1", "O2", "C3", "C4")
# 88 bins = 1.0..44.5 Hz at 0.5 Hz step (freqs[2:90] of rfftfreq(250, 1/125))
BAND_SLICES = (
    slice(0, 6),    # delta 1-4 Hz
    slice(6, 14),   # theta 4-8 Hz
    slice(14, 24),  # alpha 8-13 Hz
    slice(24, 38),  # low_beta 13-20 Hz
    slice(38, 58),  # high_beta 20-30 Hz
    slice(58, 88),  # gamma 30-45 Hz
)


def add_5ch_band_response(data, rows_by_ep, idx5):
    """Extract compact relative log-band power strictly from the 5 headband electrodes {FP2, O1, O2, C3, C4}."""
    for ep, ds, rows in rows_by_ep:
        bp_5ch_ta, bp_5ch_tab, bp_5ch_reg = [], [], []
        for r in rows:
            st = v3.stem_for(ds, ep, r)
            with np.load(ADAPTER / "cache" / f"{st}.npz", allow_pickle=False) as z:
                pwr = z["power"].astype(np.float64)[idx5]  # (5, 88): FP2, O1, O2, C3, C4
            b_sums = np.stack([pwr[:, sl].sum(axis=-1) for sl in BAND_SLICES], axis=-1)  # (5, 6)
            tot = b_sums.sum(axis=-1, keepdims=True).clip(1e-20)
            rel = np.log10((b_sums / tot).clip(1e-20))  # (5, 6)
            # Theta (1) & Alpha (2) across 5 ch = 10 dims
            bp_5ch_ta.append(rel[:, 1:3].ravel())
            # Theta (1), Alpha (2), Low-Beta (3) across 5 ch = 15 dims
            bp_5ch_tab.append(rel[:, 1:4].ravel())
            # Low-DOF regional summary mirroring Fz/Pz: FP2 (0), Central avg (C3+C4), Occipital avg (O1+O2) x (theta, alpha)
            # plus global theta+alpha sums + LR alpha asymmetry (O2-O1, C4-C3) = 10 dims
            fp2_ta = rel[0, 1:3]
            cen_ta = 0.5 * (rel[3, 1:3] + rel[4, 1:3])
            occ_ta = 0.5 * (rel[1, 1:3] + rel[2, 1:3])
            glob_ta = rel[:, 1:3].mean(axis=0)
            lr_a = np.array([rel[2, 2] - rel[1, 2], rel[4, 2] - rel[3, 2]])
            bp_5ch_reg.append(np.r_[fp2_ta, cen_ta, occ_ta, glob_ta, lr_a])
        data[ep]["h5_bp_ta10"] = np.asarray(bp_5ch_ta)
        data[ep]["h5_bp_tab15"] = np.asarray(bp_5ch_tab)
        data[ep]["h5_bp_reg10"] = np.asarray(bp_5ch_reg)
    return data


def fit_5ch_student_kd(data, folds_by_ep, target_ep, k, teacher_targets_by_ep, mode="all_ds", kd_alpha=0.0):
    """Native 5-channel headband {FP2, O1, O2, C3, C4} Student model with optional 60ch->5ch Knowledge Distillation.

    STRICT TEST-TIME GUARANTEE: Uses ONLY features from {FP2, O1, O2, C3, C4} (h5_*).
    ZERO 60ch features, ZERO Fz/Pz, ZERO CNN-Attention Bank at inference time!
    KD teacher soft targets are used ONLY inside training folds (folds != k).
    """
    td = data[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te

    def get_doms():
        doms = [target_ep]
        if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
            oep = "EO2" if target_ep == "EO1" else "EO1"
            assert set(td["ids"][te]).isdisjoint(data[oep]["ids"][folds_by_ep[oep] != k])
            doms.append(oep)
        if mode == "all_ds":
            doms.extend(("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2"))
        return doms

    doms = get_doms()

    def fit_5ch_ridge(fkey, alpha, use_kd_key=None):
        X_parts, y_parts, w_parts = [], [], []
        Xall_main, ym_main, ys_main = None, 0.0, 1.0
        for idx_d, ep in enumerate(doms):
            d = data[ep]
            m = folds_by_ep[ep] != k
            X, y = d[fkey], d["y"]
            mx, sx = X[m].mean(0), X[m].std(0).clip(1e-7)
            ym, ys = y[m].mean(), y[m].std().clip(1e-7)
            yz = (y[m] - ym) / ys
            if use_kd_key is not None and kd_alpha > 0.0:
                t_soft = teacher_targets_by_ep[(ep, use_kd_key)]  # standardized teacher soft target on ep training rows!
                yz = (1.0 - kd_alpha) * yz + kd_alpha * t_soft
            sw = v4aux.lds_weights(y[m], beta=0.35) if mode == "all_ds" else np.ones(m.sum())
            if idx_d > 0 and target_ep == "both":
                sw = sw * 0.75
            X_parts.append((X[m] - mx) / sx)
            y_parts.append(yz)
            w_parts.append(sw)
            if idx_d == 0:
                Xall_main, ym_main, ys_main = (X - mx) / sx, ym, ys
        reg = Ridge(alpha=alpha).fit(np.vstack(X_parts), np.concatenate(y_parts), sample_weight=np.concatenate(w_parts))
        p_all = reg.predict(Xall_main)
        return p_all[tr], p_all[te], ym_main, ys_main

    # 1. 5ch MLLA Bilinear 32-Filter Attention (b4) + 5ch b4 mean + 5ch lag-decay
    m_bi_tr, m_bi_te, ym, ys = v8p.fit_learnable_32filter_spatial(
        data, folds_by_ep, target_ep, k, block_idx=4, topo=False, ch_subset="5ch", mode=mode, reg_ch=0.8, reg_f=0.25
    )
    m_b4_tr, m_b4_te, _, _ = fit_5ch_ridge("h5_b4_5", alpha=60.0, use_kd_key="reg")
    m_dec_tr, m_dec_te, _, _ = fit_5ch_ridge("h5_decay15", alpha=120.0, use_kd_key="reg")
    b_mlla_tr = 0.45 * m_bi_tr + 0.30 * m_b4_tr + 0.25 * m_dec_tr
    b_mlla_te = 0.45 * m_bi_te + 0.30 * m_b4_te + 0.25 * m_dec_te

    # 2. 5ch Band-Response (theta/alpha/beta strictly from FP2, O1, O2, C3, C4)
    bp1_tr, bp1_te, _, _ = fit_5ch_ridge("h5_bp_reg10", alpha=40.0, use_kd_key="reg")
    bp2_tr, bp2_te, _, _ = fit_5ch_ridge("h5_bp_tab15", alpha=80.0, use_kd_key="reg")
    b_bp_tr = 0.60 * bp1_tr + 0.40 * bp2_tr
    b_bp_te = 0.60 * bp1_te + 0.40 * bp2_te

    # Fused 5ch continuous backbone
    s_tr = 0.55 * b_mlla_tr + 0.45 * b_bp_tr
    s_te = 0.55 * b_mlla_te + 0.45 * b_bp_te

    # 3. 5ch C1-Head (y >= 45) & C2-Head (y >= 53) with optional Teacher soft-logit distillation!
    def fit_5ch_head(thresh_y, kd_key):
        specs = [("h5_bp_reg10", 0.08, 0.35), ("h5_b4_5", 0.08, 0.35), ("h5_decay15", 0.05, 0.15), ("h5_bp_tab15", 0.05, 0.15)]
        tr_acc, te_acc, w_tot = 0.0, 0.0, 0.0
        for fkey, C_val, w in specs:
            X_parts, y_parts, ysoft_parts = [], [], []
            Xall_main = None
            for idx_d, ep in enumerate(doms):
                d = data[ep]
                m = folds_by_ep[ep] != k
                X, y = d[fkey], d["y"]
                mx, sx = X[m].mean(0), X[m].std(0).clip(1e-7)
                X_parts.append((X[m] - mx) / sx)
                y_parts.append((y[m] >= thresh_y).astype(int))
                if kd_alpha > 0.0:
                    ysoft_parts.append(teacher_targets_by_ep[(ep, kd_key)])
                if idx_d == 0:
                    Xall_main = (X - mx) / sx
            Xtr_c = np.vstack(X_parts)
            ytr_c = np.concatenate(y_parts)
            if ytr_c.sum() >= 3:
                clf = LogisticRegression(C=C_val, class_weight="balanced", max_iter=500).fit(Xtr_c, ytr_c)
                sc = clf.decision_function(Xall_main)
                sc = (sc - sc[tr].mean()) / sc[tr].std().clip(1e-6)
            else:
                sc = np.zeros(len(Xall_main))
            # If KD enabled, also regress directly on 60ch Teacher's soft C1/C2 logits!
            if kd_alpha > 0.0:
                ysoft = np.concatenate(ysoft_parts)
                r_kd = Ridge(alpha=1.0 / max(C_val, 1e-3)).fit(Xtr_c, ysoft)
                sc_kd = r_kd.predict(Xall_main)
                sc_kd = (sc_kd - sc_kd[tr].mean()) / sc_kd[tr].std().clip(1e-6)
                sc = (1.0 - kd_alpha) * sc + kd_alpha * sc_kd
            tr_acc = tr_acc + w * sc[tr]
            te_acc = te_acc + w * sc[te]
            w_tot += w
        return tr_acc / w_tot, te_acc / w_tot

    s1_tr, s1_te = fit_5ch_head(45, "c1")
    s2_tr, s2_te = fit_5ch_head(53, "c2")

    # 5ch EEG latent for empirical kernel (strictly from the 5 headband electrodes!)
    feat_tr = np.c_[td["h5_bp_reg10"][tr, :6], b_mlla_tr, b_bp_tr]
    feat_te = np.c_[td["h5_bp_reg10"][te, :6], b_mlla_te, b_bp_te]
    return s_tr, s1_tr, s2_tr, feat_tr, s_te, s1_te, s2_te, feat_te, ym, ys


def eval_multi_window_ds007609(latents_dict, track_key, data, prior, cfg):
    """Evaluate 2-window (EO1 + EO2 averaged latent) prediction on DS007609 across all 4 seeds.
    Strictly leak-free: EO1 and EO2 share identical subject folds k, so test subjects are 100% held out!
    """
    mses, maes, h5s, h10s, accs, baccs, r1s, r2s = [], [], [], [], [], [], [], []
    single_mses, single_baccs = [], []
    for seed in SEEDS:
        f_eo1 = np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in data["EO1"]["rows"]])
        f_eo2 = np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in data["EO2"]["rows"]])
        np.testing.assert_array_equal(f_eo1, f_eo2)
        y = data["EO1"]["y"]
        p_mw = np.zeros(len(y), dtype=int)
        p_e1 = np.zeros(len(y), dtype=int)
        p_e2 = np.zeros(len(y), dtype=int)
        for k in range(5):
            te = f_eo1 == k
            s1_tr, c1_1_tr, c2_1_tr, f1_tr, y_tr, s1_te, c1_1_te, c2_1_te, f1_te, ym, ys = latents_dict[(track_key, seed, "EO1", k)]
            s2_tr, c1_2_tr, c2_2_tr, f2_tr, _, s2_te, c1_2_te, c2_2_te, f2_te, _, _ = latents_dict[(track_key, seed, "EO2", k)]
            # Single-window predictions
            p_e1[te] = v7.decide_v7(s1_tr, c1_1_tr, c2_1_tr, f1_tr, y_tr, s1_te, c1_1_te, c2_1_te, f1_te, ym, ys, cfg)
            p_e2[te] = v7.decide_v7(s2_tr, c1_2_tr, c2_2_tr, f2_tr, y_tr, s2_te, c1_2_te, c2_2_te, f2_te, ym, ys, cfg)
            # Multi-window averaged latent representation (simulating 2-window headband recording!)
            s_tr_mw = 0.5 * (s1_tr + s2_tr)
            s_te_mw = 0.5 * (s1_te + s2_te)
            c1_tr_mw = 0.5 * (c1_1_tr + c1_2_tr)
            c1_te_mw = 0.5 * (c1_1_te + c1_2_te)
            c2_tr_mw = 0.5 * (c2_1_tr + c2_2_tr)
            c2_te_mw = 0.5 * (c2_1_te + c2_2_te)
            f_tr_mw = 0.5 * (f1_tr + f2_tr)
            f_te_mw = 0.5 * (f1_te + f2_te)
            p_mw[te] = v7.decide_v7(s_tr_mw, c1_tr_mw, c2_tr_mw, f_tr_mw, y_tr, s_te_mw, c1_te_mw, c2_te_mw, f_te_mw, ym, ys, cfg)
        m_mw = v4.eval_records(y, p_mw)
        m_e1 = v4.eval_records(y, p_e1)
        m_e2 = v4.eval_records(y, p_e2)
        single_mses.append(0.5 * (m_e1["mse"] + m_e2["mse"]))
        single_baccs.append(0.5 * (m_e1["balanced"] + m_e2["balanced"]))
        mses.append(m_mw["mse"]); maes.append(m_mw["mae"]); h5s.append(m_mw["hit5"]); h10s.append(m_mw["hit10"])
        accs.append(m_mw["accuracy"]); baccs.append(m_mw["balanced"]); r1s.append(m_mw["rec1"]); r2s.append(m_mw["rec2"])
    return dict(
        single_mse=float(np.mean(single_mses)), single_bacc=float(np.mean(single_baccs)),
        mw_mse=float(np.mean(mses)), mw_mae=float(np.mean(maes)), mw_h5=float(np.mean(h5s)),
        mw_h10=float(np.mean(h10s)), mw_acc=float(np.mean(accs)), mw_bacc=float(np.mean(baccs)),
        mw_r1=float(np.mean(r1s)), mw_r2=float(np.mean(r2s)), orig_mw_mse=float(mses[0]), orig_mw_bacc=float(baccs[0]),
    )


def main():
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    data, idx5 = v8p.load_v8_data(rows_by_ep)
    data = add_5ch_band_response(data, rows_by_ep, idx5)

    # First quick check of 5ch band-response standalone signal
    print("\n=== 1. 5-CHANNEL {FP2, O1, O2, C3, C4} BAND-RESPONSE STANDALONE PROBE ===")
    v8p.probe_feature(data, rows_by_ep, prior, "h5_bp_reg10", alpha=40.0, label="5ch BP regional (10d a=40)")
    v8p.probe_feature(data, rows_by_ep, prior, "h5_bp_ta10", alpha=60.0, label="5ch BP theta+alpha (10d a=60)")
    v8p.probe_feature(data, rows_by_ep, prior, "h5_bp_tab15", alpha=80.0, label="5ch BP th+al+be (15d a=80)")

    # Build latents for:
    #   - 60ch_v8 (v7 + Bilinear 32-Filter MLLA Attention)
    #   - 5ch_no_kd (native 5ch {FP2, O1, O2, C3, C4}, no distillation)
    #   - 5ch_kd35 (native 5ch with 35% 60ch->5ch Knowledge Distillation)
    #   - 5ch_kd55 (native 5ch with 55% 60ch->5ch Knowledge Distillation)
    latents = {}
    auroc_stats = {k: dict(a1=[], a2=[], a2eo=[]) for k in ("60ch_v8", "5ch_no_kd", "5ch_kd35", "5ch_kd55")}

    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}

        # Step 1: Fit 60ch_v8 (with Bilinear 32-filter MLLA Attention) and store its training-fold teacher targets
        teacher_by_k = {k: {} for k in range(5)}
        for ep in ("EO1", "EO2", "both"):
            td = data[ep]
            y, ids, folds, conds = td["y"], td["ids"], folds_by_ep[ep], td["conds"]
            g4_all = td["b_gram"][:, :4]
            s1_oof, s2_oof = np.zeros(len(y)), np.zeros(len(y))
            for k in range(5):
                te = folds == k
                tr = ~te
                assert set(ids[te]).isdisjoint(ids[tr])

                # Branch 1: Learnable Band-Response MLLA + Gram Ridge
                g1_tr, g1_te, ym, ys = v3.fit_learnable_band_mlla(data, folds_by_ep, ep, k, mode="all_ds")
                g2_tr, g2_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_gram", mode="all_ds", alpha=80.0, w_scheme="lds", w_param=0.35)
                b1_tr, b1_te = 0.5 * g1_tr + 0.5 * g2_tr, 0.5 * g1_te + 0.5 * g2_te

                # Branch 2: 60ch MLLA Spatial + NEW Bilinear 32-Filter Attention (b4)!
                m1_tr, m1_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_b4", mode="all_ds", alpha=800.0, w_scheme="lds", w_param=0.35)
                m1_bi_tr, m1_bi_te, _, _ = v8p.fit_learnable_32filter_spatial(data, folds_by_ep, ep, k, block_idx=4, topo=False, ch_subset=None, mode="all_ds", reg_ch=1.5, reg_f=0.25)
                m2_tr, m2_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_topo_b2", mode="all_ds", alpha=300.0, w_scheme="lds", w_param=0.35)
                m3_tr, m3_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", alpha=1500.0, w_scheme="lds", w_param=0.35)
                # Blend uniform b4 (0.25) + Bilinear 32-filter b4 (0.25) + topo b2 (0.25) + mom_all (0.25)
                b2_tr = 0.25 * m1_tr + 0.25 * m1_bi_tr + 0.25 * m2_tr + 0.25 * m3_tr
                b2_te = 0.25 * m1_te + 0.25 * m1_bi_te + 0.25 * m2_te + 0.25 * m3_te

                # Branch 3: CNN-Attention Bank RBF
                b3_tr, b3_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5, w_scheme="lds", w_param=0.35)

                f_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te

                # C1 & C2 heads augmented with Bilinear 32-Filter MLLA b4 signal!
                c1_base_tr, c1_base_te = v7.fit_c1_head(data, folds_by_ep, ep, k, mode="all_ds")
                c2_base_tr, c2_base_te = v4.fit_c2_tail_head(data, folds_by_ep, ep, k, mode="all_ds")
                bi_z_tr = (m1_bi_tr - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)
                bi_z_te = (m1_bi_te - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)
                s1_tr = 0.80 * c1_base_tr + 0.20 * bi_z_tr
                s1_te = 0.80 * c1_base_te + 0.20 * bi_z_te
                s2_tr = 0.78 * c2_base_tr + 0.22 * bi_z_tr
                s2_te = 0.78 * c2_base_te + 0.22 * bi_z_te

                feat_tr = np.c_[g4_all[tr], b1_tr, b2_tr, b3_tr]
                feat_te = np.c_[g4_all[te], b1_te, b2_te, b3_te]
                latents[("60ch_v8", seed, ep, k)] = (f_tr, s1_tr, s2_tr, feat_tr, y[tr], f_te, s1_te, s2_te, feat_te, ym, ys)

                # Store strictly training-fold standardized Teacher soft targets for 60ch->5ch KD!
                teacher_by_k[k][(ep, "reg")] = (f_tr - f_tr.mean()) / f_tr.std().clip(1e-6)
                teacher_by_k[k][(ep, "c1")] = (s1_tr - s1_tr.mean()) / s1_tr.std().clip(1e-6)
                teacher_by_k[k][(ep, "c2")] = (s2_tr - s2_tr.mean()) / s2_tr.std().clip(1e-6)

                s1_oof[te] = s1_te
                s2_oof[te] = s2_te
            for c in (("NS", "SD") if ep == "both" else (ep,)):
                m = conds == c
                cc = joint.classes(y[m])
                auroc_stats["60ch_v8"]["a1"].append(roc_auc_score((cc >= 1).astype(int), s1_oof[m]))
                a2 = roc_auc_score((cc == 2).astype(int), s2_oof[m])
                auroc_stats["60ch_v8"]["a2"].append(a2)
                if c in ("EO1", "EO2", "SD"):
                    auroc_stats["60ch_v8"]["a2eo"].append(a2)

        # Step 2: Fit Native 5-Channel Headband {FP2, O1, O2, C3, C4} Student models (no KD, KD=0.35, KD=0.55)
        for tkey, kd_a in (("5ch_no_kd", 0.0), ("5ch_kd35", 0.35), ("5ch_kd55", 0.55)):
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                y, folds, conds = td["y"], folds_by_ep[ep], td["conds"]
                s1_oof, s2_oof = np.zeros(len(y)), np.zeros(len(y))
                for k in range(5):
                    te = folds == k
                    tr = ~te
                    s_tr, s1_tr, s2_tr, ftr, s_te, s1_te, s2_te, fte, ym, ys = fit_5ch_student_kd(
                        data, folds_by_ep, ep, k, teacher_by_k[k], mode="all_ds", kd_alpha=kd_a
                    )
                    latents[(tkey, seed, ep, k)] = (s_tr, s1_tr, s2_tr, ftr, y[tr], s_te, s1_te, s2_te, fte, ym, ys)
                    s1_oof[te] = s1_te
                    s2_oof[te] = s2_te
                for c in (("NS", "SD") if ep == "both" else (ep,)):
                    m = conds == c
                    cc = joint.classes(y[m])
                    auroc_stats[tkey]["a1"].append(roc_auc_score((cc >= 1).astype(int), s1_oof[m]))
                    a2 = roc_auc_score((cc == 2).astype(int), s2_oof[m])
                    auroc_stats[tkey]["a2"].append(a2)
                    if c in ("EO1", "EO2", "SD"):
                        auroc_stats[tkey]["a2eo"].append(a2)

    print("\n=== 2. HEAD AUROC COMPARISON (60ch v8 vs Native 5ch {FP2,O1,O2,C3,C4} with/without KD) ===")
    for k, st in auroc_stats.items():
        print(f"  {k:12s} | AUROC(c>=1)={np.mean(st['a1']):.3f} | AUROC(c==2 all4)={np.mean(st['a2']):.3f} | AUROC(c==2 EO1/EO2/SD)={np.mean(st['a2eo']):.3f}")

    # Evaluate using the EXACT v7r_s5 & v7r_s4 decision configs (ZERO post-hoc retuning!)
    cfg_s5 = dict(
        c1_mix=0.65, p1_power=0.52, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.82,
        bal_boost=[1.0, 1.32, 1.72], tail_lift=0.38, c2_gate=0.64, c2_temp=0.06,
        w_mse=1.00, w_l1=1.1, w_tol_base=35.0, w_tol_low=380.0, low_gate_th=0.60, h5_share=0.78, w_cls=64.0,
        shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
    )
    cfg_s4 = dict(
        c1_mix=0.75, p1_power=0.55, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.82,
        bal_boost=[1.0, 1.40, 1.78], tail_lift=0.40, c2_gate=0.64, c2_temp=0.06,
        w_mse=1.00, w_l1=1.1, w_tol_base=25.0, w_tol_low=360.0, low_gate_th=0.62, h5_share=0.78, w_cls=66.0,
        shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
    )
    # Clean conservative config for 5ch (lower tail_lift so 5ch never over-jumps false positives!)
    cfg_5ch = dict(
        c1_mix=0.55, p1_power=0.55, p2_power=0.78, r2_power=0.55, c2_mix=0.72, c2_lift_q1=0.78,
        bal_boost=[1.0, 1.35, 1.65], tail_lift=0.32, c2_gate=0.66, c2_temp=0.06,
        w_mse=1.00, w_l1=1.1, w_tol_base=35.0, w_tol_low=360.0, low_gate_th=0.60, h5_share=0.78, w_cls=60.0,
        shift_gamma=0.52, k_mix=0.75, center_scale=1.00,
    )

    runs = [
        ("60ch_v8_s5", "60ch_v8", cfg_s5),
        ("60ch_v8_s4", "60ch_v8", cfg_s4),
        ("5ch_no_kd", "5ch_no_kd", cfg_5ch),
        ("5ch_kd35", "5ch_kd35", cfg_5ch),
        ("5ch_kd55", "5ch_kd55", cfg_5ch),
        ("5ch_kd35_s5", "5ch_kd35", cfg_s5),
    ]

    print("\n=== 3. MDJPT V8 SINGLE-WINDOW RESULTS (60ch v8 vs Native 5ch {FP2,O1,O2,C3,C4}) ===")
    print(f"{'Model':15s} | {'ORIG MSE':8s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R1/R2':9s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':15s}")
    print("-" * 145)

    all_res, all_oof = {}, {}
    for name, tkey, cfg in runs:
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
                    s_tr, s1_tr, s2_tr, ftr, y_tr, s_te, s1_te, s2_te, fte, ym, ys = latents[(tkey, seed, ep, k)]
                    pred_ep[te] = v7.decide_v7(s_tr, s1_tr, s2_tr, ftr, y_tr, s_te, s1_te, s2_te, fte, ym, ys, cfg)
                for i, r in enumerate(td["rows"]):
                    rec = dict(**r, split=seed, fold=int(folds[i]), pred=int(pred_ep[i]), pred_class=int(joint.classes(pred_ep[i])))
                    seed_recs.append(rec)
                    rows_out.append(rec)
            d = {}
            for cond in CONDS:
                rs = [x for x in seed_recs if x["condition"] == cond]
                d[cond] = v4.eval_records(np.array([int(x["stai_s"]) for x in rs]), np.array([x["pred"] for x in rs]))
            d["macro"] = {k: float(np.mean([d[c][k] for c in CONDS])) for k in d["EO1"] if k != "confusion"}
            res_cfg[seed] = d
        all_res[name] = res_cfg
        all_oof[name] = rows_out
        o = res_cfg["original"]["macro"]
        s4 = {k: float(np.mean([res_cfg[s]["macro"][k] for s in SEEDS])) for k in o}
        or12 = f"{o['rec1']*100:4.1f}/{o['rec2']*100:4.1f}"
        rec_str = f"{s4['rec0']*100:4.1f}/{s4['rec1']*100:4.1f}/{s4['rec2']*100:4.1f}"
        print(
            f"{name:15s} | {o['mse']:8.2f} {o['mae']:5.2f} {o['hit5']*100:5.2f}% {o['hit10']*100:5.2f}% "
            f"{o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% {or12:9s} || "
            f"{s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% "
            f"{s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {rec_str}"
        )

    print("\n=== 4. MULTI-WINDOW AGGREGATION BENCHMARK ON DS007609 (1x10s vs 2x10s EO1+EO2, 4-seed) ===")
    for name, tkey, cfg in [("60ch_v8_s5", "60ch_v8", cfg_s5), ("5ch_no_kd", "5ch_no_kd", cfg_5ch), ("5ch_kd35", "5ch_kd35", cfg_5ch)]:
        mw = eval_multi_window_ds007609(latents, tkey, data, prior, cfg)
        print(
            f"  {name:12s} | Single-10s EO MSE={mw['single_mse']:5.1f} BACC={mw['single_bacc']*100:5.1f}%  -->  "
            f"2-Window MW EO MSE={mw['mw_mse']:5.1f} (ORIG={mw['orig_mw_mse']:5.1f}) MAE={mw['mw_mae']:4.2f} "
            f"H5={mw['mw_h5']*100:4.1f}% H10={mw['mw_h10']*100:4.1f}% ACC={mw['mw_acc']*100:4.1f}% "
            f"BACC={mw['mw_bacc']*100:5.1f}% (R1={mw['mw_r1']*100:4.1f}% R2={mw['mw_r2']*100:4.1f}%)"
        )

    (DEST / "results_v8.json").write_text(json.dumps(all_res, indent=2, allow_nan=False), encoding="utf8")
    for name, rows_out in all_oof.items():
        with (DEST / f"oof_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
    print("\nSaved v8 outputs to", DEST)


if __name__ == "__main__":
    main()
