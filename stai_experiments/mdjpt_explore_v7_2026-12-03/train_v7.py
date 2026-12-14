"""mdJPT v7: Dual-Track Multi-Branch mdJPT with Hierarchical Multiplicative Ordinal Head.

Key mathematical upgrade over v6:
  - In v6, computing P(c=1) = max(q1, q2) - q2 caused heavily upweighted q2 (p2_power=0.82) to cancel out
    q1 (p1_power=0.60) on mid-anxiety subjects, collapsing R1 from 30.8% (v3) to 11.9% (v6).
  - v7 replaces subtraction with exact hierarchical multiplicative factorization:
        P(c = 0 | x) = 1 - q1(x)                  [Low vs Elevated, y >= 45]
        P(c = 1 | x) = q1(x) * (1 - r2(x))        [Mid given Elevated, 45 <= y <= 52]
        P(c = 2 | x) = q1(x) * r2(x)              [High given Elevated, y >= 53]
    where:
      * q1(x) is calibrated from the high-AUROC elevated-anxiety signal (backbone + optional MLLA C1-head),
      * r2(x) is calibrated from the dedicated 0.773-AUROC pure-mdJPT MLLA Class-2 tail head,
    guaranteeing zero Class-1 cancellation!
  - Also sharpens the low-anxiety +/-5 mode gate so empirical mode attraction boosts +/-5 on confident low-anxiety
    subjects without pulling borderline mid-anxiety subjects back below 45.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
DEST = Path(__file__).resolve().parent

sys.path.insert(0, str(JOINT))
sys.path.insert(0, str(V3))
sys.path.insert(0, str(V4))
import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux
import train_v4 as v4

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
GRID = np.arange(20, 81)
GRID_CLS = joint.classes(GRID)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def fit_c1_head(data, folds_by_ep, target_ep, k, mode="all_ds"):
    """Pure-mdJPT MLLA elevated-anxiety (y >= 45) classifier head strictly on training folds."""
    td = data[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te

    def get_parts(fkey):
        X_parts, yc_parts = [], []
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
            Xz_tr = (X[m] - mx) / sx
            if idx_d == 0:
                Xall_main = (X - mx) / sx
            X_parts.append(Xz_tr)
            yc_parts.append((y[m] >= 45).astype(int))
        return np.vstack(X_parts), np.concatenate(yc_parts), Xall_main

    specs = [
        ("b_gram", 0.05, 0.35),
        ("b_mom_b4", 0.015, 0.40),
        ("b_mom_all", 0.01, 0.25),
    ]
    tr_s, te_s, w_sum = 0.0, 0.0, 0.0
    for fkey, C_val, w in specs:
        Xtr, ytr_c1, Xall = get_parts(fkey)
        clf = LogisticRegression(C=C_val, class_weight="balanced", max_iter=500).fit(Xtr, ytr_c1)
        sc = clf.decision_function(Xall)
        sc = (sc - sc[tr].mean()) / sc[tr].std().clip(1e-6)
        tr_s = tr_s + w * sc[tr]
        te_s = te_s + w * sc[te]
        w_sum += w
    return tr_s / w_sum, te_s / w_sum


def decide_v7(s_tr, s1_tr, s2_tr, feat_tr, y_tr, s_te, s1_te, s2_te, feat_te, mu, sd, cfg):
    """Hierarchical Multiplicative Dual-Head Empirical-Ordinal Bayes Decision."""
    scale = cfg["center_scale"]
    center_tr = mu + scale * sd * s_tr
    center_te = mu + scale * sd * s_te

    c_tr = joint.classes(y_tr)
    y_ge1 = (c_tr >= 1).astype(float)
    y_eq2 = (c_tr == 2).astype(float)

    s_tr_z = (s_tr - s_tr.mean()) / s_tr.std().clip(1e-6)
    s_te_z = (s_te - s_tr.mean()) / s_tr.std().clip(1e-6)

    # 1. Stage-1 probability: q1 = P(y >= 45 | x) from backbone + optional C1-head
    c1_mix = cfg["c1_mix"]
    q1_tr_in = (1.0 - c1_mix) * s_tr_z + c1_mix * s1_tr
    q1_te_in = (1.0 - c1_mix) * s_te_z + c1_mix * s1_te
    q1 = v4.fit_binary_calibrator(q1_tr_in, y_ge1, q1_te_in, pos_power=cfg["p1_power"], slope_cap=2.0)

    # 2. Stage-2 conditional / tail probability from dedicated 0.773-AUROC C2-head
    c2_mix = cfg["c2_mix"]
    s2_tr_comb = c2_mix * s2_tr + (1.0 - c2_mix) * s_tr_z
    s2_te_comb = c2_mix * s2_te + (1.0 - c2_mix) * s_te_z
    q2_raw = v4.fit_binary_calibrator(s2_tr_comb, y_eq2, s2_te_comb, pos_power=cfg["p2_power"], slope_cap=2.2)

    # Conditional r2 = P(c=2 | c>=1, x): fit directly on elevated subset if enough positives,
    # blended with sharp-gated q2_raw so low/mid subjects keep r2 small and preserve P(c=1)!
    elev = c_tr >= 1
    if elev.sum() >= 6 and (c_tr[elev] == 2).sum() >= 2:
        r2_cond = v4.fit_binary_calibrator(
            s2_tr_comb[elev], (c_tr[elev] == 2).astype(float), s2_te_comb,
            pos_power=cfg["r2_power"], slope_cap=2.2,
        )
        r2 = 0.55 * r2_cond + 0.45 * q2_raw
    else:
        r2 = q2_raw

    # Exact hierarchical multiplicative probabilities (ZERO Class-1 cancellation!):
    # Allow very strong q2_raw to also lift q1_eff slightly so high-confidence Class 2 isn't suppressed by q1
    q1_eff = np.maximum(q1, cfg["c2_lift_q1"] * q2_raw)
    p0 = 1.0 - q1_eff
    p1 = q1_eff * (1.0 - r2)
    p2 = q1_eff * r2
    probs = np.column_stack([p0, p1, p2])
    probs = np.clip(probs, 1e-6, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)

    # Balanced class utility
    bal_boost = np.array(cfg["bal_boost"], dtype=float)
    cls_util = probs * bal_boost[None, :]
    cls_util /= cls_util.sum(axis=1, keepdims=True)

    # Sharp upper-tail center lift ONLY when dedicated C2 head strongly fires (protects MSE & R1!)
    eff_center_te = center_te.copy()
    if cfg["tail_lift"] > 0.0 and y_eq2.sum() >= 1:
        c2_mean = float(y_tr[c_tr == 2].mean())
        c2_gate = sig((q2_raw - cfg["c2_gate"]) / cfg["c2_temp"])
        eff_center_te = eff_center_te + cfg["tail_lift"] * c2_gate * np.maximum(0.0, c2_mean - eff_center_te)

    # Multi-dimensional pure-mdJPT EEG latent kernel
    fm, fs = feat_tr.mean(0), feat_tr.std(0).clip(1e-6)
    Z_tr = (feat_tr - fm) / fs
    Z_te = (feat_te - fm) / fs

    preds = np.zeros(len(s_te), dtype=int)
    w_mse = cfg["w_mse"]
    w_l1 = cfg["w_l1"]
    w_tol_base = cfg["w_tol_base"]
    w_tol_low = cfg["w_tol_low"]
    low_gate_th = cfg["low_gate_th"]
    w_cls = cfg["w_cls"]
    h5_share = cfg["h5_share"]
    shift_gamma = cfg["shift_gamma"]
    k_mix = cfg["k_mix"]

    for i in range(len(s_te)):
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

        # Sharp low-anxiety gate: boost empirical +/-5 mode utility ONLY when confident low-anxiety (p0 > low_gate_th)
        # so borderline mid-anxiety (Class 1) subjects are NOT pulled below 45!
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
    data = v3.load_domain_tensors(rows_by_ep)

    latents = {}
    print("=== 1. AUROC CHECK: BACKBONE vs C1-HEAD vs BLEND (4-seed macro) ===")
    for track in ("within_ds", "cross_ds"):
        mode = "within_ds" if track == "within_ds" else "all_ds"
        w_scheme, w_param = ("lds", 0.35) if track == "cross_ds" else ("none", 0.0)
        a_bb, a_c1, a_bl, a_c2 = [], [], [], []
        for seed in SEEDS:
            folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                y, ids, folds, conds = td["y"], td["ids"], folds_by_ep[ep], td["conds"]
                g4_all = td["b_gram"][:, :4]
                bb_oof, c1_oof, bl_oof, c2_oof = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
                for k in range(5):
                    te = folds == k
                    tr = ~te
                    assert set(ids[te]).isdisjoint(ids[tr])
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

                    s1_tr, s1_te = fit_c1_head(data, folds_by_ep, ep, k, mode=mode)
                    s2_tr, s2_te = v4.fit_c2_tail_head(data, folds_by_ep, ep, k, mode=mode)

                    feat_tr = np.c_[g4_all[tr], b1_tr, b2_tr, b3_tr]
                    feat_te = np.c_[g4_all[te], b1_te, b2_te, b3_te]
                    latents[(track, seed, ep, k)] = (f_tr, s1_tr, s2_tr, feat_tr, y[tr], f_te, s1_te, s2_te, feat_te, ym, ys)

                    fz_te = (f_te - f_tr.mean()) / f_tr.std().clip(1e-6)
                    bb_oof[te] = fz_te
                    c1_oof[te] = s1_te
                    bl_oof[te] = 0.65 * fz_te + 0.35 * s1_te
                    c2_oof[te] = s2_te
                for c in (("NS", "SD") if ep == "both" else (ep,)):
                    m = conds == c
                    cc = joint.classes(y[m])
                    a_bb.append(roc_auc_score((cc >= 1).astype(int), bb_oof[m]))
                    a_c1.append(roc_auc_score((cc >= 1).astype(int), c1_oof[m]))
                    a_bl.append(roc_auc_score((cc >= 1).astype(int), bl_oof[m]))
                    a_c2.append(roc_auc_score((cc == 2).astype(int), c2_oof[m]))
        print(f"  {track:9s} | AUROC(c>=1): backbone={np.mean(a_bb):.3f}, C1-head={np.mean(a_c1):.3f}, blend={np.mean(a_bl):.3f} | AUROC(c==2)={np.mean(a_c2):.3f}")

    # Evaluate clean global operating points targeting: R1 in 22-25%+, R2 >= 25%, 4S-MSE <= 74, BACC -> 46-48%+
    configs = {
        # Within-DS track (dual-track reference)
        "within_v7_balanced": ("within_ds", dict(
            c1_mix=0.25, p1_power=0.62, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.80,
            bal_boost=[1.0, 1.55, 1.85], tail_lift=0.48, c2_gate=0.64, c2_temp=0.06,
            w_mse=0.85, w_l1=1.2, w_tol_base=20.0, w_tol_low=260.0, low_gate_th=0.62, h5_share=0.76, w_cls=75.0,
            shift_gamma=0.55, k_mix=0.75, center_scale=1.05,
        )),
        # Cross-DS track (primary focus)
        "cross_v7_m1": ("cross_ds", dict(
            c1_mix=0.0, p1_power=0.62, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.82,
            bal_boost=[1.0, 1.50, 1.75], tail_lift=0.45, c2_gate=0.64, c2_temp=0.06,
            w_mse=0.75, w_l1=1.1, w_tol_base=20.0, w_tol_low=320.0, low_gate_th=0.62, h5_share=0.78, w_cls=72.0,
            shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
        "cross_v7_m2": ("cross_ds", dict(
            c1_mix=0.25, p1_power=0.62, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.82,
            bal_boost=[1.0, 1.55, 1.80], tail_lift=0.45, c2_gate=0.64, c2_temp=0.06,
            w_mse=0.75, w_l1=1.1, w_tol_base=18.0, w_tol_low=320.0, low_gate_th=0.62, h5_share=0.78, w_cls=76.0,
            shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
        "cross_v7_m3": ("cross_ds", dict(
            c1_mix=0.25, p1_power=0.65, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.85,
            bal_boost=[1.0, 1.75, 1.95], tail_lift=0.45, c2_gate=0.64, c2_temp=0.06,
            w_mse=0.75, w_l1=1.1, w_tol_base=15.0, w_tol_low=340.0, low_gate_th=0.60, h5_share=0.78, w_cls=84.0,
            shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
        "cross_v7_m4": ("cross_ds", dict(
            c1_mix=0.0, p1_power=0.68, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.85,
            bal_boost=[1.0, 1.85, 2.05], tail_lift=0.45, c2_gate=0.64, c2_temp=0.06,
            w_mse=0.70, w_l1=1.1, w_tol_base=12.0, w_tol_low=350.0, low_gate_th=0.60, h5_share=0.78, w_cls=90.0,
            shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
        "cross_v7_m5": ("cross_ds", dict(
            c1_mix=0.35, p1_power=0.68, p2_power=0.82, r2_power=0.50, c2_mix=0.78, c2_lift_q1=0.85,
            bal_boost=[1.0, 1.90, 2.10], tail_lift=0.45, c2_gate=0.64, c2_temp=0.06,
            w_mse=0.70, w_l1=1.1, w_tol_base=12.0, w_tol_low=350.0, low_gate_th=0.60, h5_share=0.78, w_cls=92.0,
            shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
    }

    print("\n=== 2. MDJPT V7 HIERARCHICAL MULTIPLICATIVE ORDINAL RESULTS ===")
    print(f"{'Config':20s} | {'ORIG MSE':8s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R1/R2':9s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':15s}")
    print("-" * 150)

    all_res, all_oof = {}, {}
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
                    s_tr, s1_tr, s2_tr, ftr, y_tr, s_te, s1_te, s2_te, fte, ym, ys = latents[(track, seed, ep, k)]
                    pred_ep[te] = decide_v7(s_tr, s1_tr, s2_tr, ftr, y_tr, s_te, s1_te, s2_te, fte, ym, ys, cfg)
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
            f"{name:20s} | {o['mse']:8.2f} {o['mae']:5.2f} {o['hit5']*100:5.2f}% {o['hit10']*100:5.2f}% "
            f"{o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% {or12:9s} || "
            f"{s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% "
            f"{s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {rec_str}"
        )

    print("\n=== 3. PER-CONDITION BREAKDOWN (4-seed MSE / H5 / BACC / R1 / R2) ===")
    for name in configs:
        parts = []
        for c in CONDS:
            am = np.mean([all_res[name][s][c]["mse"] for s in SEEDS])
            ah5 = np.mean([all_res[name][s][c]["hit5"] for s in SEEDS]) * 100
            ab = np.mean([all_res[name][s][c]["balanced"] for s in SEEDS]) * 100
            ar1 = np.mean([all_res[name][s][c]["rec1"] for s in SEEDS]) * 100
            ar2 = np.mean([all_res[name][s][c]["rec2"] for s in SEEDS]) * 100
            parts.append(f"{c}:{am:.1f}/H5={ah5:.0f}%/B={ab:.1f}%({ar1:.0f}/{ar2:.0f})")
        print(f"  {name:20s} | " + " | ".join(parts))

    (DEST / "results_v7.json").write_text(json.dumps(all_res, indent=2, allow_nan=False), encoding="utf8")
    for name, rows_out in all_oof.items():
        with (DEST / f"oof_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
    print("\nSaved v7 outputs to", DEST)


if __name__ == "__main__":
    main()
