"""Option 2: Longitudinal Personal Baseline Calibration (`NS -> SD`) on DS004902 (30 Paired Subjects).

Tests TWO realistic consumer-headband personalization scenarios under strict subject-grouped 5-fold CV
across all 4 seeds (`original`, `17`, `73`, `131`), for BOTH 60-channel mdJPT AND Native 5-channel
`{FP2, O1, O2, C3, C4}` headband mdJPT:
  - Mode 2A (EEG-Only Personal Baseline, NO `y_NS` questionnaire):
      Uses `x_SD - x_NS` + `x_SD` to cancel skull/impedance/trait EEG variance and predict `y_SD`.
  - Mode 2B (Full Onboarding Calibration: `x_NS` + `y_NS` -> Track Follow-Up `y_SD` & Anxiety Shift `Delta y`):
      Predicts `Delta y = y_SD - y_NS` from `x_SD - x_NS` (+ `x_SD`), yielding `y_SD_hat = y_NS + Delta_y_hat`,
      evaluated against `Zero-Change (y_NS)`, `Train Mean Shift (y_NS + mean_tr(Delta y))`, and unpersonalized
      `v8_s5` / `v14_balanced` on BOTH continuous score (`MSE / MAE / ±5 / ±10`) AND `<=37 / 38-44 / >=45` risk!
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
V8 = ROOT / "mdjpt_explore_v8_2026-12-03"
V14 = ROOT / "mdjpt_risk38_45_v14_2026-12-03"
DEST = Path(__file__).resolve().parent

for p in (JOINT, V3, V4, V8, V14):
    sys.path.insert(0, str(p))

import train as joint
import explore_v4_tail_and_hit5 as v4aux
import probe_v8_32filters_and_5ch as v8p
import train_v8 as v8
import train_v14_risk38_45 as v14

SEEDS = ("original", "17", "73", "131")


def eval_pair_preds(y_true, y_pred_float, y_ns=None):
    p_int = np.clip(np.floor(y_pred_float + 0.5).astype(int), 20, 80)
    m = v14.eval_records_38_45(y_true, p_int)
    m["mse_cont"] = float(np.mean((y_true - y_pred_float) ** 2))
    m["mae_cont"] = float(np.mean(np.abs(y_true - y_pred_float)))
    if y_ns is not None:
        dy_t = y_true - y_ns
        dy_p = y_pred_float - y_ns
        m["r_delta"] = float(np.corrcoef(dy_t, dy_p)[0, 1]) if np.std(dy_p) > 1e-8 else 0.0
        # Binary worsening detection: did anxiety rise >= +5 points after sleep deprivation?
        worsen = (dy_t >= 5).astype(int)
        m["auroc_worsen5"] = float(roc_auc_score(worsen, dy_p)) if len(np.unique(worsen)) == 2 else 0.5
    return m


def fit_ridge_z(X_tr, y_tr, X_te, alpha=100.0):
    mx, sx = X_tr.mean(0), X_tr.std(0).clip(1e-7)
    ym, ys = y_tr.mean(), y_tr.std().clip(1e-7)
    reg = Ridge(alpha=alpha).fit((X_tr - mx) / sx, (y_tr - ym) / ys)
    return ym + ys * reg.predict((X_te - mx) / sx)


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

    # Pair all 30 subjects who have BOTH NS and SD in DS004902
    td = data["both"]
    ns_idx_map = {td["ids"][i]: i for i in range(len(td["ids"])) if td["conds"][i] == "NS"}
    sd_idx_map = {td["ids"][i]: i for i in range(len(td["ids"])) if td["conds"][i] == "SD"}
    paired_subs = sorted(set(ns_idx_map) & set(sd_idx_map))
    assert len(paired_subs) == 30
    idx_ns = np.array([ns_idx_map[s] for s in paired_subs])
    idx_sd = np.array([sd_idx_map[s] for s in paired_subs])
    y_ns = td["y"][idx_ns]
    y_sd = td["y"][idx_sd]
    dy = y_sd - y_ns

    print(f"=== DS004902 PAIRED NS -> SD SUMMARY (n={len(paired_subs)} subjects) ===")
    print(f"  y_NS mean={y_ns.mean():.2f} (std={y_ns.std():.2f}) | y_SD mean={y_sd.mean():.2f} (std={y_sd.std():.2f})")
    print(f"  Delta (SD - NS): mean={dy.mean():+.2f}, std={dy.std():.2f}, min={dy.min():+.0f}, max={dy.max():+.0f}, >=+5 pts: {(dy>=5).sum()}/30")
    print(f"  Pearson r(y_NS, y_SD) = {np.corrcoef(y_ns, y_sd)[0, 1]:+.3f}")

    # Load unpersonalized v8_s5 & v14_balanced SD predictions for direct apples-to-apples baseline!
    v8_sd_map = {(r["split"], r["subject"]): int(r["pred"]) for r in joint.records(V8 / "oof_60ch_v8_s5.csv") if r["condition"] == "SD"}
    v8_5ch_map = {(r["split"], r["subject"]): int(r["pred"]) for r in joint.records(V8 / "oof_5ch_mlla_bp_kd60.csv") if r["condition"] == "SD"}
    v14_sd_map = {(r["split"], r["subject"]): int(r["pred"]) for r in joint.records(V14 / "oof_60ch_v14_balanced.csv") if r["condition"] == "SD"}

    # Build rich 60ch & 5ch pure-mdJPT feature pairs (x_sd and delta_x = x_sd - x_ns)
    feats_60 = [
        ("b_gram", 30.0, 0.30),
        ("b_mom_b4", 350.0, 0.30),
        ("b_mom_topo_b2", 250.0, 0.25),
        ("b_bank0", 300.0, 0.15),
    ]
    feats_5ch = [
        ("h5_b4_5", 40.0, 0.35),
        ("h5_decay15", 80.0, 0.25),
        ("h5_bp_ta10", 120.0, 0.20),
        ("h5_b4_160", 1500.0, 0.20),
    ]

    methods = [
        "unpers_train_mean_SD",
        "unpers_60ch_v8_s5",
        "unpers_60ch_v14_bal",
        "unpers_5ch_v8_kd60",
        "mode2A_60ch_eeg_diff",
        "mode2A_5ch_eeg_diff",
        "base_zero_change_yNS",
        "base_mean_shift_yNS",
        "mode2B_60ch_cal_track",
        "mode2B_5ch_cal_track",
    ]
    res_by_method = {m: [] for m in methods}
    oof_save = []

    for seed in SEEDS:
        folds = np.array([int(prior[(seed, "SD", s)]["fold"]) for s in paired_subs])
        preds = {m: np.zeros(len(paired_subs), dtype=float) for m in methods}

        for k in range(5):
            te = folds == k
            tr = ~te
            # Unpersonalized references
            preds["unpers_train_mean_SD"][te] = y_sd[tr].mean()
            preds["unpers_60ch_v8_s5"][te] = [v8_sd_map[(seed, paired_subs[i])] for i in np.flatnonzero(te)]
            preds["unpers_60ch_v14_bal"][te] = [v14_sd_map[(seed, paired_subs[i])] for i in np.flatnonzero(te)]
            preds["unpers_5ch_v8_kd60"][te] = [v8_5ch_map[(seed, paired_subs[i])] for i in np.flatnonzero(te)]

            # Mode 2A: Zero-label EEG-only personal baseline (`x_SD` + `x_SD - x_NS`, NO `y_NS`!)
            for mname, fspec, blend_unpers in [
                ("mode2A_60ch_eeg_diff", feats_60, "unpers_60ch_v8_s5"),
                ("mode2A_5ch_eeg_diff", feats_5ch, "unpers_5ch_v8_kd60"),
            ]:
                acc_dx = np.zeros(te.sum())
                for fk, alpha, w in fspec:
                    X_sd = td[fk][idx_sd]
                    X_dx = X_sd - td[fk][idx_ns]
                    X_comb = np.c_[X_sd, X_dx]
                    acc_dx += w * fit_ridge_z(X_comb[tr], y_sd[tr], X_comb[te], alpha=alpha)
                preds[mname][te] = 0.55 * acc_dx + 0.45 * preds[blend_unpers][te]

            # Mode 2B: Full onboarding calibration (`y_NS` + `x_SD - x_NS` -> predict `Delta y` & `y_SD`)
            preds["base_zero_change_yNS"][te] = y_ns[te]
            # Shrunk linear calibration of y_SD from y_NS alone (accounts for regression-to-the-mean!)
            preds["base_mean_shift_yNS"][te] = y_ns[te] + dy[tr].mean()

            for mname, fspec in [("mode2B_60ch_cal_track", feats_60), ("mode2B_5ch_cal_track", feats_5ch)]:
                # Predict residual `dy = y_SD - y_NS` from `x_SD - x_NS` (+ mild regression-to-mean on `y_NS`)
                dy_eeg = np.zeros(te.sum())
                for fk, alpha, w in fspec:
                    X_dx = td[fk][idx_sd] - td[fk][idx_ns]
                    # Include EEG change + current SD state; strongly regularized for N_tr=24!
                    X_both = np.c_[X_dx, 0.5 * td[fk][idx_sd]]
                    dy_eeg += w * fit_ridge_z(X_both[tr], dy[tr], X_both[te], alpha=alpha * 1.5)
                # Fit regression-to-mean slope on `y_NS` strictly inside training fold: y_SD ~ a * y_NS + b
                slope_y = Ridge(alpha=5.0).fit(y_ns[tr, None], y_sd[tr])
                base_y_te = slope_y.predict(y_ns[te, None])
                # Predict residual `y_SD - base_y` from EEG change `X_dx`
                res_tr = y_sd[tr] - slope_y.predict(y_ns[tr, None])
                res_eeg = np.zeros(te.sum())
                for fk, alpha, w in fspec:
                    X_dx = td[fk][idx_sd] - td[fk][idx_ns]
                    res_eeg += w * fit_ridge_z(X_dx[tr], res_tr, X_dx[te], alpha=alpha * 2.0)
                preds[mname][te] = 0.50 * (y_ns[te] + dy_eeg) + 0.50 * (base_y_te + res_eeg)

        for m in methods:
            res_by_method[m].append(eval_pair_preds(y_sd, preds[m], y_ns=y_ns))
        for i, s in enumerate(paired_subs):
            row = dict(split=seed, subject=s, fold=int(folds[i]), y_ns=int(y_ns[i]), y_sd=int(y_sd[i]), dy=int(dy[i]))
            for m in methods:
                row[m] = round(float(preds[m][i]), 2)
            oof_save.append(row)

    print("\n=== OPTION 2: DS004902 `NS -> SD` PERSONAL BASELINE CALIBRATION (4-SEED AVG, n=30) ===")
    hdr = f"{'Method':24s} | {'MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'r(SD)':6s} {'r(dy)':6s} {'AUC+5':6s} | {'ACC(38/45)':10s} {'BACC':6s} {'R0/R1/R2':14s}"
    print(hdr)
    print("-" * len(hdr))
    summary = {}
    for m in methods:
        avg = {k: float(np.mean([r[k] for r in res_by_method[m]])) for k in res_by_method[m][0] if k != "confusion"}
        summary[m] = avg
        rs = f"{avg['rec0']*100:4.1f}/{avg['rec1']*100:4.1f}/{avg['rec2']*100:4.1f}"
        print(
            f"{m:24s} | {avg['mse']:6.2f} {avg['mae']:5.2f} {avg['hit5']*100:5.1f}% {avg['hit10']*100:5.1f}% "
            f"{avg['r']:+6.3f} {avg['r_delta']:+6.3f} {avg['auroc_worsen5']:6.3f} | "
            f"{avg['accuracy']*100:9.2f}% {avg['balanced']*100:5.2f}% {rs:14s}"
        )

    with (DEST / "oof_op2_personal_baseline.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(oof_save[0])); w.writeheader(); w.writerows(oof_save)
    (DEST / "results_op2_personal_baseline.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    print(f"\nCompleted Option 2 in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
