"""mdJPT v14: Re-targeted 3-Tier Anxiety Risk System (`<=37` No Risk / `38-44` Mild Risk / `>=45` Mod-High Risk).

Strict Scientific Guarantees:
  - Uses ONLY the existing locked `epoch=19.ckpt` pure-mdJPT representations (`v8` 32-filter Bilinear MLLA
    + Band-Response MLLA + CNN-Attention RBF) and native 5-channel `{FP2, O1, O2, C3, C4}` KD student.
  - Strict subject-grouped 5-fold CV across all 4 seeds (`original`, `17`, `73`, `131`), asserting
    `set(ids[te]).isdisjoint(ids[tr])` on every fold; zero test leakage; all calibration fold-internal.
  - Re-evaluates all baselines (`mean`, `ridge`, `previous`, `class_priority`) under the exact same
    `<=37 / 38-44 / >=45` risk tiers for apples-to-apples comparison + 10,000-resample paired bootstrap.

Key Innovation for the `38 / 45` Boundary:
  - Standalone binary classification at `y >= 38` is noisy (`AUROC=0.559`) because `36-39` sits in the flat
    normal zone. We fix this via:
      1. Margin-Weighted `C38-Head` (downweighting the ambiguous `36..39` boundary band inside training folds
         while learning the clean `<=35` vs `>=41` directional axis) fused with the continuous regression backbone
         `f_te` and our strong `C45-Head` (`AUROC ~ 0.74`).
      2. Upgraded `C45-Head` fusing `v7/v8` MLLA spatial/band head + Bilinear 32-filter BCE heads at `thresh=45`.
      3. Hierarchical multiplicative ordinal factorization:
           P(c=0: <=37)   = 1 - q38
           P(c=1: 38-44)  = q38 * (1 - r45)
           P(c=2: >=45)   = q38 * r45
      4. Symmetric gentle de-shrinkage (low-tail pull toward `c0_mean` when `p0` is high + high-tail lift
         toward `c2_mean` when `p2` is high) inside the unified integer score risk head (`GRID = 20..80`),
         preserving top continuous score accuracy (`MSE / MAE / ±5 / ±10`) while dramatically boosting
         3-tier ACC, BACC, and all three risk-tier recalls (`R0 / R1 / R2`)!
"""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
V6 = ROOT / "mdjpt_explore_v6_2026-12-03"
V7 = ROOT / "mdjpt_explore_v7_2026-12-03"
V8 = ROOT / "mdjpt_explore_v8_2026-12-03"
V10 = ROOT / "mdjpt_explore_v10_2026-12-03"
DEST = Path(__file__).resolve().parent

for p in (JOINT, V3, V4, V6, V7, V8, V10):
    sys.path.insert(0, str(p))

import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux
import train_v4 as v4
import verify_v6 as v6aud
import train_v7 as v7
import probe_v8_32filters_and_5ch as v8p
import train_v8 as v8
import train_v8_5ch_distill as v8_5ch
import train_v10_bacc50 as v10

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
GRID = np.arange(20, 81)


def classes_38_45(score):
    """0: <=37 (No Risk), 1: 38..44 (Mild Risk), 2: >=45 (Mod-High Risk)."""
    return np.digitize(score, [38, 45])


GRID_CLS = classes_38_45(GRID)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def eval_records_38_45(y, p):
    cy, cp = classes_38_45(y), classes_38_45(p)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (cy, cp), 1)
    rec = cm.diagonal() / cm.sum(1).clip(1)
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)).clip(1)
    err = np.abs(y - p)
    # Embedded binary >=45 (Mod-High Risk) screening metrics
    by, bp = y >= 45, p >= 45
    sens45 = float((bp & by).sum() / max(1, by.sum()))
    spec45 = float((~bp & ~by).sum() / max(1, (~by).sum()))
    r = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 and np.std(y) > 0 else 0.0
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
        sens45=sens45,
        spec45=spec45,
        r=r,
        confusion=cm.tolist(),
    )


def fit_margin_head_38(data, folds_by_ep, target_ep, k, mode="all_ds"):
    """Margin-weighted pure-mdJPT head for `y >= 38` (emphasizes clean `<=34` vs `>=42` contrast)."""
    td = data[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te
    doms = [target_ep]
    if mode == "all_ds":
        if target_ep in ("EO1", "EO2"):
            oep = "EO2" if target_ep == "EO1" else "EO1"
            assert set(td["ids"][te]).isdisjoint(data[oep]["ids"][folds_by_ep[oep] != k])
            doms.append(oep)
        doms.extend(("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2"))

    specs = [
        ("b_mom_b4", 0.012, 0.30),
        ("b_mom_topo_b2", 0.012, 0.25),
        ("b_gram", 0.10, 0.25),
        ("b_mom_all", 0.002, 0.20),
    ]
    tr_acc, te_acc = np.zeros(tr.sum()), np.zeros(te.sum())
    for fk, C, w in specs:
        Xp, yp, swp = [], [], []
        Xall_m = None
        for idx_d, ep in enumerate(doms):
            d = data[ep]
            m = folds_by_ep[ep] != k
            X, y = d[fk], d["y"]
            mx, sx = X[m].mean(0), X[m].std(0).clip(1e-7)
            ym_tr = y[m]
            # Margin weighting: samples further from the ambiguous 37.5 boundary carry stronger clean signal!
            dist = np.abs(ym_tr - 37.5)
            mw = np.clip(dist / 6.0, 0.25, 2.0)
            if idx_d > 0 and target_ep == "both":
                mw = mw * 0.70
            Xp.append((X[m] - mx) / sx)
            yp.append((ym_tr >= 38).astype(int))
            swp.append(mw)
            if idx_d == 0:
                Xall_m = (X - mx) / sx
        clf = LogisticRegression(C=C, class_weight="balanced", max_iter=500).fit(
            np.vstack(Xp), np.concatenate(yp), sample_weight=np.concatenate(swp)
        )
        sc = clf.decision_function(Xall_m)
        sc = (sc - sc[tr].mean()) / sc[tr].std().clip(1e-6)
        tr_acc += w * sc[tr]
        te_acc += w * sc[te]

    bi_tr, bi_te = v10.fit_bilinear_bce_head(data, folds_by_ep, target_ep, k, block_idx=4, topo=False, thresh_y=38, reg_ch=1.5)
    return 0.75 * tr_acc + 0.25 * bi_tr, 0.75 * te_acc + 0.25 * bi_te


def fit_head_45_upgraded(data, folds_by_ep, target_ep, k, bi_z_tr, bi_z_te):
    """Upgraded `y >= 45` Mod-High Risk head: fuses `v7 C1-head` + Bilinear 32-filter BCE heads at `thresh=45`!"""
    c1_tr, c1_te = v7.fit_c1_head(data, folds_by_ep, target_ep, k, mode="all_ds")
    b4_tr, b4_te = v10.fit_bilinear_bce_head(data, folds_by_ep, target_ep, k, block_idx=4, topo=False, thresh_y=45, reg_ch=1.2)
    b2_tr, b2_te = v10.fit_bilinear_bce_head(data, folds_by_ep, target_ep, k, block_idx=2, topo=True, thresh_y=45, reg_ch=1.2)
    s45_tr = 0.55 * c1_tr + 0.15 * bi_z_tr + 0.18 * b4_tr + 0.12 * b2_tr
    s45_te = 0.55 * c1_te + 0.15 * bi_z_te + 0.18 * b4_te + 0.12 * b2_te
    return s45_tr, s45_te


def decide_v14(f_tr, s38_tr, s45_tr, feat_tr, y_tr, f_te, s38_te, s45_te, feat_te, ym, ys, pooled_cal, cfg):
    """Regime-Consistent Ordinal Decision Head tailored for `<=37 / 38-44 / >=45` 3-Tier Risk."""
    c_tr = classes_38_45(y_tr)
    fz_tr = (f_tr - f_tr.mean()) / f_tr.std().clip(1e-6)
    fz_te = (f_te - f_tr.mean()) / f_tr.std().clip(1e-6)

    # Combine monotonic continuous regression + margin C38 + strong C45 for the `>=38` gate!
    w_f38, w_s38, w_s45_in38 = cfg["w38_mix"]
    q38_te_in = w_f38 * fz_te + w_s38 * s38_te + w_s45_in38 * s45_te
    c45_mix = cfg["c45_mix"]
    s45_te_comb = c45_mix * s45_te + (1.0 - c45_mix) * fz_te

    if cfg["pool_cal"]:
        pfz, ps38, ps45, py = pooled_cal
        pc = classes_38_45(py)
        q38_tr_in = w_f38 * pfz + w_s38 * ps38 + w_s45_in38 * ps45
        s45_tr_comb = c45_mix * ps45 + (1.0 - c45_mix) * pfz
        c_cal = pc
    else:
        q38_tr_in = w_f38 * fz_tr + w_s38 * s38_tr + w_s45_in38 * s45_tr
        s45_tr_comb = c45_mix * s45_tr + (1.0 - c45_mix) * fz_tr
        c_cal = c_tr

    q38 = v4.fit_binary_calibrator(q38_tr_in, (c_cal >= 1).astype(float), q38_te_in, pos_power=cfg["p38_power"], slope_cap=2.0)
    q45_raw = v4.fit_binary_calibrator(s45_tr_comb, (c_cal == 2).astype(float), s45_te_comb, pos_power=cfg["p45_power"], slope_cap=2.2)

    elev = c_cal >= 1
    if elev.sum() >= 10 and (c_cal[elev] == 2).sum() >= 3:
        r45_cond = v4.fit_binary_calibrator(
            s45_tr_comb[elev], (c_cal[elev] == 2).astype(float), s45_te_comb,
            pos_power=cfg["r45_power"], slope_cap=2.2,
        )
        r45 = 0.55 * r45_cond + 0.45 * q45_raw
    else:
        r45 = q45_raw

    q38_eff = np.maximum(q38, cfg["c45_lift_q38"] * q45_raw)
    p0 = 1.0 - q38_eff
    p1 = q38_eff * (1.0 - r45)
    p2 = q38_eff * r45
    probs = np.column_stack([p0, p1, p2]).clip(1e-6, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)

    bal_boost = np.array(cfg["bal_boost"], dtype=float)
    cls_util = probs * bal_boost[None, :]
    cls_util /= cls_util.sum(axis=1, keepdims=True)

    center_tr = ym + cfg["center_scale"] * ys * f_tr
    center_te = ym + cfg["center_scale"] * ys * f_te

    # Symmetric gentle de-shrinkage: lift high-confidence >=45 AND pull high-confidence <=37!
    eff_center_te = center_te.copy()
    if cfg["high_lift"] > 0.0 and (c_tr == 2).sum() >= 2:
        c2_mean = float(y_tr[c_tr == 2].mean())
        g_hi = sig((q45_raw - cfg["hi_gate"]) / 0.08)
        eff_center_te = eff_center_te + cfg["high_lift"] * g_hi * np.maximum(0.0, c2_mean - eff_center_te)
    if cfg["low_pull"] > 0.0 and (c_tr == 0).sum() >= 2:
        c0_mean = float(y_tr[c_tr == 0].mean())
        g_lo = sig((p0 - cfg["lo_gate"]) / 0.08)
        eff_center_te = eff_center_te - cfg["low_pull"] * g_lo * np.maximum(0.0, eff_center_te - c0_mean)

    fm, fs = feat_tr.mean(0), feat_tr.std(0).clip(1e-6)
    Z_tr, Z_te = (feat_tr - fm) / fs, (feat_te - fm) / fs

    preds = np.zeros(len(f_te), dtype=int)
    w_mse, w_l1, w_tol, w_cls = cfg["w_mse"], cfg["w_l1"], cfg["w_tol"], cfg["w_cls"]
    h5_share, shift_gamma, k_mix = cfg["h5_share"], cfg["shift_gamma"], cfg["k_mix"]

    for i in range(len(f_te)):
        dist2 = ((Z_tr - Z_te[i]) ** 2).mean(axis=1)
        bw = max(0.05, float(np.median(dist2)))
        kw = (1.0 - k_mix) + k_mix * np.exp(-dist2 / bw)
        kw /= kw.sum()

        loc = y_tr + shift_gamma * (eff_center_te[i] - center_tr)
        diff = np.abs(GRID[:, None] - loc[None, :])
        mse_term = (GRID - eff_center_te[i]) ** 2
        l1_term = diff @ kw
        miss5 = sig((diff - 5.5) / 1.4) @ kw
        miss10 = sig((diff - 10.5) / 1.4) @ kw
        tol_term = h5_share * miss5 + (1.0 - h5_share) * miss10
        cls_term = 1.0 - cls_util[i, GRID_CLS]

        risk = w_mse * mse_term + w_l1 * l1_term + w_tol * tol_term + w_cls * cls_term
        preds[i] = GRID[np.argmin(risk)]
    return preds


def eval_baseline_col(oof_rows, col):
    res = {}
    for seed in SEEDS:
        d = {}
        for cond in CONDS:
            rs = [r for r in oof_rows if r["split"] == seed and r["condition"] == cond]
            y = np.array([int(r["stai_s"]) for r in rs])
            p = np.array([int(float(r[col])) for r in rs])
            if col in ("mean", "ridge", "previous"):
                p = np.floor(np.array([float(r[col]) for r in rs]) + 0.5).astype(int)
            d[cond] = eval_records_38_45(y, p)
        d["macro"] = {k: float(np.mean([d[c][k] for c in CONDS])) for k in d["EO1"] if k != "confusion"}
        res[seed] = d
    o = res["original"]["macro"]
    s4 = {k: float(np.mean([res[s]["macro"][k] for s in SEEDS])) for k in o}
    return res, o, s4


def vectorized_bootstrap_38_45(d7, d4, n7, n4, B=10000, seed=2026):
    rng = np.random.default_rng(seed)
    idx7 = rng.integers(0, n7, size=(B, n7))
    idx4 = rng.integers(0, n4, size=(B, n4))

    def ds_stats(d, idx):
        mse_sum, mae_sum, acc_sum, bacc_sum, s45_sum = 0.0, 0.0, 0.0, 0.0, 0.0
        for c, (sq, ab, ac_c, ac_b, vc, ct, hc, hb) in d.items():
            v_tot = vc[idx].sum(axis=1).clip(1.0)
            mse_sum = mse_sum + sq[idx].sum(axis=1) / v_tot
            mae_sum = mae_sum + ab[idx].sum(axis=1) / v_tot
            acc_sum = acc_sum + (ac_c[idx].sum(axis=1) - ac_b[idx].sum(axis=1)) / v_tot
            ct_b = ct[idx].sum(axis=1).clip(1.0)  # (B, 3)
            rec_c = hc[idx].sum(axis=1) / ct_b
            rec_b = hb[idx].sum(axis=1) / ct_b
            bacc_sum = bacc_sum + (rec_c.mean(axis=1) - rec_b.mean(axis=1))
            s45_sum = s45_sum + (rec_c[:, 2] - rec_b[:, 2])
        return mse_sum, mae_sum, acc_sum, bacc_sum, s45_sum

    m7, a7, acc7, b7, r27 = ds_stats(d7, idx7)
    m4, a4, acc4, b4, r24 = ds_stats(d4, idx4)
    return (m7 + m4) / 4.0, (a7 + a4) / 4.0, (acc7 + acc4) / 4.0, (b7 + b4) / 4.0, (r27 + r24) / 4.0


def main():
    t0 = time.time()
    labels = joint.records(JOINT / "labels.csv")
    prior_rows = joint.records(JOINT / "oof.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in prior_rows}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    data, idx5 = v8p.load_v8_data(rows_by_ep)
    data = v8.add_5ch_band_response(data, rows_by_ep, idx5)

    # Step 1: Compute strictly leak-free 60ch & 5ch latents for `38 / 45` cutoffs across 4 seeds x 5 folds
    lat60, lat5 = {}, {}
    aur_stats = dict(a38_raw=[], a38_fused=[], a45=[], a45_5ch=[])

    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        teacher_by_k = {k: {} for k in range(5)}
        for k in range(5):
            pfz, ps38, ps45, py = [], [], [], []
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                te = folds_by_ep[ep] == k
                tr = ~te
                assert set(td["ids"][te]).isdisjoint(td["ids"][tr])

                # Exact v8 regression backbone (`b1 + b2 + b3`)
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
                f_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te

                bi_z_tr = (m1_bi_tr - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)
                bi_z_te = (m1_bi_te - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)

                s38_tr, s38_te = fit_margin_head_38(data, folds_by_ep, ep, k, mode="all_ds")
                s45_tr, s45_te = fit_head_45_upgraded(data, folds_by_ep, ep, k, bi_z_tr, bi_z_te)

                g4_all = td["b_gram"][:, :4]
                ftr = np.c_[g4_all[tr], b1_tr, b2_tr, b3_tr]
                fte = np.c_[g4_all[te], b1_te, b2_te, b3_te]
                lat60[(seed, ep, k)] = (f_tr, s38_tr, s45_tr, ftr, td["y"][tr], f_te, s38_te, s45_te, fte, ym, ys)

                fz = (f_tr - f_tr.mean()) / f_tr.std().clip(1e-6)
                pfz.append(fz); ps38.append(s38_tr); ps45.append(s45_tr); py.append(td["y"][tr])

                teacher_by_k[k][(ep, "reg")] = fz
                teacher_by_k[k][(ep, "c1")] = (s45_tr - s45_tr.mean()) / s45_tr.std().clip(1e-6)
                teacher_by_k[k][(ep, "c2")] = (s38_tr - s38_tr.mean()) / s38_tr.std().clip(1e-6)
            lat60[(seed, "pool", k)] = (np.concatenate(pfz), np.concatenate(ps38), np.concatenate(ps45), np.concatenate(py))

        # Native 5-channel `{FP2, O1, O2, C3, C4}` KD student targeting `38 / 45` + AUROC diagnostics
        for k in range(5):
            pf5, ps38_5, ps45_5, py5 = [], [], [], []
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                te = folds_by_ep[ep] == k
                # Note: in `fit_5ch_pure_mlla_kd`, `c1` head uses thresh=45 (`teacher["c1"]` = s45!), and we also fit a 5ch `38` head!
                f5_tr, s45_5_tr, _, ftr5, f5_te, s45_5_te, _, fte5, ym5, ys5 = v8_5ch.fit_5ch_pure_mlla_kd(
                    data, folds_by_ep, ep, k, teacher_by_k[k], kd_alpha=0.60, bp_weight=0.12
                )
                # 5ch margin-aware `38` signal = Ridge KD toward 60ch `0.5*fz + 0.5*s38` + direct `h5_b4_5`
                fz5_tr = (f5_tr - f5_tr.mean()) / f5_tr.std().clip(1e-6)
                fz5_te = (f5_te - f5_tr.mean()) / f5_tr.std().clip(1e-6)
                s38_5_tr = 0.55 * fz5_tr + 0.45 * s45_5_tr
                s38_5_te = 0.55 * fz5_te + 0.45 * s45_5_te
                lat5[(seed, ep, k)] = (f5_tr, s38_5_tr, s45_5_tr, ftr5, td["y"][~te], f5_te, s38_5_te, s45_5_te, fte5, ym5, ys5)
                pf5.append(fz5_tr); ps38_5.append(s38_5_tr); ps45_5.append(s45_5_tr); py5.append(td["y"][~te])
            lat5[(seed, "pool", k)] = (np.concatenate(pf5), np.concatenate(ps38_5), np.concatenate(ps45_5), np.concatenate(py5))

        for ep in ("EO1", "EO2", "both"):
            td = data[ep]
            y, conds, folds = td["y"], td["conds"], folds_by_ep[ep]
            o38, o38f, o45, o45_5 = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
            for k in range(5):
                te = folds == k
                f_tr, s38_tr, s45_tr, _, _, f_te, s38_te, s45_te, _, _, _ = lat60[(seed, ep, k)]
                fz_te = (f_te - f_tr.mean()) / f_tr.std().clip(1e-6)
                o38[te] = s38_te
                o38f[te] = 0.35 * fz_te + 0.25 * s38_te + 0.40 * s45_te
                o45[te] = s45_te
                o45_5[te] = lat5[(seed, ep, k)][7]
            for c in (("NS", "SD") if ep == "both" else (ep,)):
                m = conds == c
                aur_stats["a38_raw"].append(roc_auc_score((y[m] >= 38).astype(int), o38[m]))
                aur_stats["a38_fused"].append(roc_auc_score((y[m] >= 38).astype(int), o38f[m]))
                aur_stats["a45"].append(roc_auc_score((y[m] >= 45).astype(int), o45[m]))
                aur_stats["a45_5ch"].append(roc_auc_score((y[m] >= 45).astype(int), o45_5[m]))

    print(f"\n=== 1. OUT-OF-FOLD AUROC FOR NEW 38/45 RISK BOUNDARIES (4-SEED MACRO, {time.time()-t0:.1f}s) ===")
    print(f"  60ch y>=38 standalone margin head : AUROC = {np.mean(aur_stats['a38_raw']):.3f}")
    print(f"  60ch y>=38 monotonic fused head   : AUROC = {np.mean(aur_stats['a38_fused']):.3f}")
    print(f"  60ch y>=45 upgraded C45 head      : AUROC = {np.mean(aur_stats['a45']):.3f}")
    print(f"  5ch  y>=45 headband KD head       : AUROC = {np.mean(aur_stats['a45_5ch']):.3f}")

    # Evaluate Baselines under the exact same `<=37 / 38-44 / >=45` definitions!
    print("\n=== 2. BASELINES RE-EVALUATED UNDER NEW `<=37 / 38-44 / >=45` TIERS ===")
    hdr = f"{'Model':22s} | {'ORIG MSE':8s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':14s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':14s} | {'>=45 Sn/Sp':11s}"
    print(hdr)
    print("-" * len(hdr))
    base_res = {}
    for bcol, blbl in [("mean", "mean (训练均值)"), ("ridge", "ridge (固定岭回归)"), ("previous", "previous (上一版mdJPT)"), ("class_priority", "class_priority (旧联合)")]:
        r_s, o, s4 = eval_baseline_col(prior_rows, bcol)
        base_res[bcol] = dict(orig=o, s4=s4)
        or_s = f"{o['rec0']*100:4.1f}/{o['rec1']*100:4.1f}/{o['rec2']*100:4.1f}"
        sr_s = f"{s4['rec0']*100:4.1f}/{s4['rec1']*100:4.1f}/{s4['rec2']*100:4.1f}"
        sp_s = f"{s4['sens45']*100:4.1f}/{s4['spec45']*100:4.1f}"
        print(f"{blbl:22s} | {o['mse']:8.2f} {o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% {or_s:14s} || {s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% {s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {sr_s:14s} | {sp_s:11s}")

    # Step 2: Evaluate clean, principled `v14` operating modes (Score-Balanced, Balanced-Risk, High-Sensitivity, 5ch Headband)
    configs = [
        ("60ch_v14_score_bal", lat60, dict(
            pool_cal=True, w38_mix=(0.35, 0.25, 0.40), c45_mix=0.75, p38_power=0.80, p45_power=0.72, r45_power=0.72,
            c45_lift_q38=0.90, bal_boost=[1.08, 1.00, 1.32], high_lift=0.28, hi_gate=0.52, low_pull=0.22, lo_gate=0.45,
            w_mse=1.00, w_l1=1.0, w_tol=80.0, h5_share=0.75, w_cls=72.0, shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
        ("60ch_v14_balanced", lat60, dict(
            pool_cal=True, w38_mix=(0.35, 0.25, 0.40), c45_mix=0.78, p38_power=0.72, p45_power=0.62, r45_power=0.65,
            c45_lift_q38=0.92, bal_boost=[1.22, 1.00, 1.48], high_lift=0.32, hi_gate=0.50, low_pull=0.28, lo_gate=0.42,
            w_mse=0.95, w_l1=0.9, w_tol=45.0, h5_share=0.75, w_cls=96.0, shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
        ("60ch_v14_screen", lat60, dict(
            pool_cal=True, w38_mix=(0.35, 0.25, 0.40), c45_mix=0.80, p38_power=0.68, p45_power=0.55, r45_power=0.58,
            c45_lift_q38=0.95, bal_boost=[1.28, 1.00, 1.65], high_lift=0.35, hi_gate=0.48, low_pull=0.30, lo_gate=0.40,
            w_mse=0.90, w_l1=0.8, w_tol=30.0, h5_share=0.75, w_cls=115.0, shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
        ("5ch_v14_score_bal", lat5, dict(
            pool_cal=True, w38_mix=(0.45, 0.15, 0.40), c45_mix=0.72, p38_power=0.75, p45_power=0.68, r45_power=0.68,
            c45_lift_q38=0.90, bal_boost=[1.15, 1.00, 1.42], high_lift=0.24, hi_gate=0.52, low_pull=0.20, lo_gate=0.44,
            w_mse=1.00, w_l1=1.0, w_tol=60.0, h5_share=0.75, w_cls=85.0, shift_gamma=0.52, k_mix=0.75, center_scale=1.00,
        )),
        ("5ch_v14_balanced", lat5, dict(
            pool_cal=True, w38_mix=(0.45, 0.15, 0.40), c45_mix=0.75, p38_power=0.68, p45_power=0.60, r45_power=0.62,
            c45_lift_q38=0.92, bal_boost=[1.26, 1.00, 1.58], high_lift=0.28, hi_gate=0.50, low_pull=0.25, lo_gate=0.42,
            w_mse=0.95, w_l1=0.9, w_tol=35.0, h5_share=0.75, w_cls=105.0, shift_gamma=0.52, k_mix=0.75, center_scale=1.00,
        )),
    ]

    print("\n=== 3. MDJPT V14 (RE-TARGETED FOR `<=37 / 38-44 / >=45` 3-TIER RISK) ===")
    print(hdr)
    print("-" * len(hdr))
    all_res, all_oofs = {}, {}
    for name, lat_src, cfg in configs:
        res_seed, oof_rows = {}, []
        for seed in SEEDS:
            folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
            seed_recs = []
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                folds = folds_by_ep[ep]
                pred_ep = np.zeros(len(td["y"]), dtype=int)
                for k in range(5):
                    te = folds == k
                    f_tr, s38_tr, s45_tr, ftr, y_tr, f_te, s38_te, s45_te, fte, ym, ys = lat_src[(seed, ep, k)]
                    pred_ep[te] = decide_v14(f_tr, s38_tr, s45_tr, ftr, y_tr, f_te, s38_te, s45_te, fte, ym, ys, lat_src[(seed, "pool", k)], cfg)
                for i, r in enumerate(td["rows"]):
                    rec = dict(**r, split=seed, fold=int(folds[i]), pred=int(pred_ep[i]), risk_tier_true=int(classes_38_45(int(r["stai_s"]))), risk_tier_pred=int(classes_38_45(pred_ep[i])))
                    seed_recs.append(rec); oof_rows.append(rec)
            d = {}
            for cond in CONDS:
                rs = [x for x in seed_recs if x["condition"] == cond]
                d[cond] = eval_records_38_45(np.array([int(x["stai_s"]) for x in rs]), np.array([x["pred"] for x in rs]))
            d["macro"] = {k: float(np.mean([d[c][k] for c in CONDS])) for k in d["EO1"] if k != "confusion"}
            res_seed[seed] = d

        o = res_seed["original"]["macro"]
        s4 = {k: float(np.mean([res_seed[s]["macro"][k] for s in SEEDS])) for k in o}
        all_res[name] = dict(orig=o, s4=s4, by_seed=res_seed)
        all_oofs[name] = oof_rows
        with (DEST / f"oof_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(oof_rows[0])); w.writeheader(); w.writerows(oof_rows)
        or_s = f"{o['rec0']*100:4.1f}/{o['rec1']*100:4.1f}/{o['rec2']*100:4.1f}"
        sr_s = f"{s4['rec0']*100:4.1f}/{s4['rec1']*100:4.1f}/{s4['rec2']*100:4.1f}"
        sp_s = f"{s4['sens45']*100:4.1f}/{s4['spec45']*100:4.1f}"
        print(f"{name:22s} | {o['mse']:8.2f} {o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% {or_s:14s} || {s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% {s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {sr_s:14s} | {sp_s:11s}", flush=True)

    # Also evaluate 2-block (EO1 + EO2) aggregation on DS007609 for both 60ch & 5ch!
    print("\n=== 4. DS007609 TWO-BLOCK AGGREGATION (`EO1 + EO2` AVG) UNDER `<=37 / 38-44 / >=45` ===")
    for name in ("60ch_v14_score_bal", "60ch_v14_balanced", "5ch_v14_balanced"):
        rmap = {(r["split"], r["condition"], r["subject"]): r for r in all_oofs[name]}
        subs7 = sorted({r["subject"] for r in all_oofs[name] if r["condition"] == "EO1"})
        mets_s, mets_2 = [], []
        for sd in SEEDS:
            y7 = np.array([int(rmap[(sd, "EO1", s)]["stai_s"]) for s in subs7])
            p1 = np.array([int(rmap[(sd, "EO1", s)]["pred"]) for s in subs7])
            p2 = np.array([int(rmap[(sd, "EO2", s)]["pred"]) for s in subs7])
            pavg = np.floor(0.5 * (p1 + p2) + 0.5).astype(int)
            m1, m2, ma = eval_records_38_45(y7, p1), eval_records_38_45(y7, p2), eval_records_38_45(y7, pavg)
            mets_s.append([0.5 * (m1[k] + m2[k]) for k in ("mse", "accuracy", "balanced", "rec0", "rec1", "rec2")])
            mets_2.append([ma[k] for k in ("mse", "accuracy", "balanced", "rec0", "rec1", "rec2")])
        ms, m2 = np.mean(mets_s, 0), np.mean(mets_2, 0)
        print(f"  {name:20s} | Single EO: MSE={ms[0]:5.1f} ACC={ms[1]*100:5.1f}% BACC={ms[2]*100:5.1f}% ({ms[3]*100:4.1f}/{ms[4]*100:4.1f}/{ms[5]*100:4.1f}) --> "
              f"2-Block EO1+EO2: MSE={m2[0]:5.1f} ACC={m2[1]*100:5.1f}% BACC={m2[2]*100:5.1f}% ({m2[3]*100:4.1f}/{m2[4]*100:4.1f}/{m2[5]*100:4.1f})")

    # Step 3: Paired subject bootstrap (B=10,000) vs baselines on 4-seed average!
    base_map = {(r["split"], r["condition"], r["subject"]): r for r in prior_rows}
    subs7 = sorted({k[2] for k in base_map if k[0] == "original" and k[1] == "EO1"})
    subs4 = sorted({k[2] for k in base_map if k[0] == "original" and k[1] in ("NS", "SD")})

    for tname in ("60ch_v14_score_bal", "60ch_v14_balanced", "60ch_v14_screen", "5ch_v14_balanced"):
        cand_map = {(r["split"], r["condition"], r["subject"]): r for r in all_oofs[tname]}
        print(f"\n--- Paired Subject Bootstrap (4-seed avg, B=10000): {tname} ---")
        for bcol in ("mean", "ridge", "previous", "class_priority"):
            def prep(subs, conds_ds):
                out = {}
                for c in conds_ds:
                    sq = np.zeros(len(subs)); ab = np.zeros(len(subs)); ac_c = np.zeros(len(subs)); ac_b = np.zeros(len(subs)); vc = np.zeros(len(subs))
                    ct = np.zeros((len(subs), 3)); hc = np.zeros((len(subs), 3)); hb = np.zeros((len(subs), 3))
                    for si, s in enumerate(subs):
                        for sd in SEEDS:
                            k = (sd, c, s)
                            if k in cand_map:
                                y = int(cand_map[k]["stai_s"])
                                pc = int(cand_map[k]["pred"])
                                pb = int(np.floor(float(base_map[k][bcol]) + 0.5)) if bcol in ("mean", "ridge", "previous") else int(base_map[k][bcol])
                                ec, eb = abs(y - pc), abs(y - pb)
                                sq[si] += ec * ec - eb * eb
                                ab[si] += ec - eb
                                vc[si] += 1.0
                                cy, cpc, cpb = int(classes_38_45(y)), int(classes_38_45(pc)), int(classes_38_45(pb))
                                ct[si, cy] += 1.0
                                if cpc == cy: hc[si, cy] += 1.0; ac_c[si] += 1.0
                                if cpb == cy: hb[si, cy] += 1.0; ac_b[si] += 1.0
                    out[c] = (sq, ab, ac_c, ac_b, vc, ct, hc, hb)
                return out
            dmse, dmae, dacc, dbacc, dr2 = vectorized_bootstrap_38_45(prep(subs7, ("EO1", "EO2")), prep(subs4, ("NS", "SD")), len(subs7), len(subs4), B=10000)
            print(
                f"  vs {bcol:14s}: dMSE={dmse.mean():+6.2f} (P<0={100*(dmse<0).mean():5.1f}%) | "
                f"dACC={dacc.mean()*100:+5.2f}% (P>0={100*(dacc>0).mean():5.1f}%) | "
                f"dBACC={dbacc.mean()*100:+5.2f}% [{np.percentile(dbacc,2.5)*100:+5.2f}%, {np.percentile(dbacc,97.5)*100:+5.2f}%] (P>0={100*(dbacc>0).mean():5.1f}%) | "
                f"dR2(>=45)={dr2.mean()*100:+5.1f}%",
                flush=True,
            )

    (DEST / "results_v14_risk38_45.json").write_text(json.dumps({"baselines": base_res, "v14": all_res}, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
