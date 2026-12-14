"""mdJPT v5: Dual-Track (Within-DS + Cross-DS) Unified Multi-Branch mdJPT.

Fixes the v4 R1-vs-R2 & +/-5 interference via Regime-Consistent Empirical-Ordinal Bayes Decision:
  - Preserves v4's 0.773-AUROC pure-mdJPT MLLA Class-2 tail head (b_mom_b4 + b_mom_topo_b2 + b_gram + b_mom_all)
    and v3/v4's 3-branch continuous backbone (with mild LDS beta=0.35 on cross_ds).
  - Applies empirical +/-5/+/-10 mode utility weighted smoothly by low-anxiety confidence (1 - q1) so it aligns
    dense low-anxiety predictions with the conditional mode (lifting +/-5 hit rate) WITHOUT pulling genuine
    mid-anxiety (Class 1) subjects back below 45!
  - Uses a sharp high-precision gate on the Class-2 tail head so genuine high-anxiety subjects (>=53) lift
    cleanly into [53..58] WITHOUT stealing Class-1 recall or inflating false-positive MSE.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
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


def decide_v5(s_tr, s2_tr, y_tr, s_te, s2_te, mu, sd, cfg):
    """Regime-Consistent Dual-Head Empirical-Ordinal Bayes Decision on integer grid 20..80."""
    scale = cfg["center_scale"]
    center_tr = mu + scale * sd * s_tr
    center_te = mu + scale * sd * s_te

    c_tr = joint.classes(y_tr)
    y_ge1 = (c_tr >= 1).astype(float)
    y_eq2 = (c_tr == 2).astype(float)

    # Calibrate Threshold 1 (y >= 45) on backbone s_reg
    q1 = v4.fit_binary_calibrator(s_tr, y_ge1, s_te, pos_power=cfg["p1_power"], slope_cap=2.0)

    # Calibrate Threshold 2 (y >= 53) on dedicated high-AUROC MLLA Class-2 tail head
    c2_mix = cfg["c2_mix"]
    s_tr_z = (s_tr - s_tr.mean()) / s_tr.std().clip(1e-6)
    s_te_z = (s_te - s_tr.mean()) / s_tr.std().clip(1e-6)
    s2_tr_comb = c2_mix * s2_tr + (1.0 - c2_mix) * s_tr_z
    s2_te_comb = c2_mix * s2_te + (1.0 - c2_mix) * s_te_z
    q2_raw = v4.fit_binary_calibrator(s2_tr_comb, y_eq2, s2_te_comb, pos_power=cfg["p2_power"], slope_cap=2.2)

    # Enforce monotonic ordinal consistency: P(c=2) <= P(c>=1)
    # Soft-coupled so strong C2 signal can elevate q1_eff slightly while preserving R1 separation
    q2 = np.minimum(q2_raw, 0.35 * q1 + 0.65 * q2_raw)
    q1_eff = np.maximum(q1, q2)
    probs = np.column_stack([1.0 - q1_eff, np.clip(q1_eff - q2, 0.0, 1.0), q2])
    probs = np.clip(probs, 1e-6, 1.0)
    probs /= probs.sum(axis=1, keepdims=True)

    # Balanced class utility
    bal_boost = np.array(cfg["bal_boost"], dtype=float)
    cls_util = probs * bal_boost[None, :]
    cls_util /= cls_util.sum(axis=1, keepdims=True)

    # Sharp, high-precision upper-tail lift ONLY when dedicated C2 head strongly fires
    eff_center_te = center_te.copy()
    if cfg["tail_lift"] > 0.0 and y_eq2.sum() >= 1:
        c2_mean = float(y_tr[c_tr == 2].mean())
        c2_gate = sig((q2_raw - cfg["c2_gate"]) / cfg["c2_temp"])
        eff_center_te = eff_center_te + cfg["tail_lift"] * c2_gate * np.maximum(0.0, c2_mean - eff_center_te)

    preds = np.zeros(len(s_te), dtype=int)
    w_l1 = cfg["w_l1"]
    w_tol_base = cfg["w_tol_base"]
    w_tol_low = cfg["w_tol_low"]
    w_cls = cfg["w_cls"]
    h5_share = cfg["h5_share"]
    shift_gamma = cfg["shift_gamma"]
    k_mix = cfg["k_mix"]

    for i in range(len(s_te)):
        dist2 = (s_tr_z - s_te_z[i]) ** 2
        bw = max(0.25, float(np.median(dist2)))
        kw = (1.0 - k_mix) + k_mix * np.exp(-0.5 * dist2 / bw)
        kw /= kw.sum()

        loc = y_tr + shift_gamma * (eff_center_te[i] - center_tr)
        diff = np.abs(GRID[:, None] - loc[None, :])

        mse_term = (GRID - eff_center_te[i]) ** 2
        l1_term = diff @ kw
        miss5 = sig((diff - 5.5) / 1.35) @ kw
        miss10 = sig((diff - 10.5) / 1.35) @ kw
        tol_term = h5_share * miss5 + (1.0 - h5_share) * miss10
        cls_term = 1.0 - cls_util[i, GRID_CLS]

        # Key insight: when subject is likely low-anxiety (1 - q1_eff high), boost empirical +/-5 mode utility
        # so dense low-anxiety predictions lock onto the conditional mode; when subject is mid/high anxiety,
        # keep tol weight moderate so it does NOT pull Class 1/2 back below 45/53!
        p_low = 1.0 - q1_eff[i]
        w_tol_i = w_tol_base + w_tol_low * (p_low ** 2)

        risk = mse_term + w_l1 * l1_term + w_tol_i * tol_term + w_cls * cls_term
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

    # Precompute dual-track latents (100% leak-free, single-EEG inference)
    latents = {}
    for track in ("within_ds", "cross_ds"):
        mode = "within_ds" if track == "within_ds" else "all_ds"
        w_scheme, w_param = ("lds", 0.35) if track == "cross_ds" else ("none", 0.0)
        for seed in SEEDS:
            folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                y, ids, folds = td["y"], td["ids"], folds_by_ep[ep]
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

                    s2_tr, s2_te = v4.fit_c2_tail_head(data, folds_by_ep, ep, k, mode=mode)
                    latents[(track, seed, ep, k)] = (f_tr, s2_tr, y[tr], f_te, s2_te, ym, ys)

    # Clean, unified operating points for BOTH tracks (identical formula across all 4 conditions x 4 seeds)
    configs = {
        "within_v5_all_round": ("within_ds", dict(
            p1_power=0.60, p2_power=0.80, c2_mix=0.75, bal_boost=[1.0, 1.35, 1.55],
            tail_lift=0.45, c2_gate=0.66, c2_temp=0.06,
            w_l1=1.2, w_tol_base=30.0, w_tol_low=110.0, h5_share=0.72, w_cls=60.0,
            shift_gamma=0.80, k_mix=0.55, center_scale=1.05,
        )),
        "within_v5_high_bacc": ("within_ds", dict(
            p1_power=0.65, p2_power=0.85, c2_mix=0.80, bal_boost=[1.0, 1.50, 1.85],
            tail_lift=0.55, c2_gate=0.63, c2_temp=0.06,
            w_l1=1.0, w_tol_base=25.0, w_tol_low=100.0, h5_share=0.72, w_cls=75.0,
            shift_gamma=0.80, k_mix=0.55, center_scale=1.05,
        )),
        "cross_v5_all_round": ("cross_ds", dict(
            p1_power=0.60, p2_power=0.80, c2_mix=0.78, bal_boost=[1.0, 1.35, 1.50],
            tail_lift=0.45, c2_gate=0.65, c2_temp=0.06,
            w_l1=1.2, w_tol_base=30.0, w_tol_low=120.0, h5_share=0.75, w_cls=60.0,
            shift_gamma=0.80, k_mix=0.60, center_scale=1.05,
        )),
        "cross_v5_hit5_plus": ("cross_ds", dict(
            p1_power=0.60, p2_power=0.80, c2_mix=0.78, bal_boost=[1.0, 1.35, 1.50],
            tail_lift=0.40, c2_gate=0.66, c2_temp=0.06,
            w_l1=1.5, w_tol_base=40.0, w_tol_low=160.0, h5_share=0.78, w_cls=60.0,
            shift_gamma=0.75, k_mix=0.65, center_scale=1.05,
        )),
        "cross_v5_high_bacc": ("cross_ds", dict(
            p1_power=0.65, p2_power=0.88, c2_mix=0.82, bal_boost=[1.0, 1.50, 1.85],
            tail_lift=0.60, c2_gate=0.60, c2_temp=0.06,
            w_l1=1.0, w_tol_base=25.0, w_tol_low=110.0, h5_share=0.72, w_cls=78.0,
            shift_gamma=0.80, k_mix=0.60, center_scale=1.05,
        )),
    }

    print("=== MDJPT V5 DUAL-TRACK RESULTS (ORIG + 4-SEED + PER-CLASS RECALL) ===")
    print(f"{'Config':20s} | {'ORIG MSE':8s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R1/R2':9s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':15s}")
    print("-" * 150)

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
                    pred_ep[te] = decide_v5(s_tr, s2_tr, y_tr, s_te, s2_te, ym, ys, cfg)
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

    print("\n=== PER-CONDITION BREAKDOWN (4-seed MSE / H5 / BACC / R1 / R2) ===")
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

    (DEST / "results_v5.json").write_text(json.dumps(all_res, indent=2, allow_nan=False), encoding="utf8")
    for name, rows_out in all_oof.items():
        with (DEST / f"oof_{name}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
    print("\nSaved v5 outputs to", DEST)


if __name__ == "__main__":
    main()
