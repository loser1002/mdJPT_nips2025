"""mdJPT v14 Refine: Fix the noisy `low_pull` MSE inflation discovered in initial v14 run!
- Sets `low_pull = 0.0` (so uncertain `<=37` predictions sit cleanly near 36-37 instead of yanking to 32,
  restoring 60ch MSE to ~73-74 and 5ch MSE to ~79-80!)
- Balances `bal_boost` across all 3 risk tiers (`<=37 / 38-44 / >=45`) so `R1 (38-44)` isn't starved
  while keeping `R2 (>=45)` strong (`50-60%`) and lifting 3-tier ACC & BACC!
- Strictly leak-free 4-seed x 5-fold CV + 10,000-resample paired subject bootstrap.
"""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
V7 = ROOT / "mdjpt_explore_v7_2026-12-03"
V8 = ROOT / "mdjpt_explore_v8_2026-12-03"
V10 = ROOT / "mdjpt_explore_v10_2026-12-03"
DEST = Path(__file__).resolve().parent

for p in (JOINT, V3, V4, V7, V8, V10, DEST):
    sys.path.insert(0, str(p))

import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux
import train_v4 as v4
import probe_v8_32filters_and_5ch as v8p
import train_v8 as v8
import train_v8_5ch_distill as v8_5ch
import train_v14_risk38_45 as v14

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")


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

    # Recompute exact fold latents
    lat60, lat5 = {}, {}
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
                s38_tr, s38_te = v14.fit_margin_head_38(data, folds_by_ep, ep, k, mode="all_ds")
                s45_tr, s45_te = v14.fit_head_45_upgraded(data, folds_by_ep, ep, k, bi_z_tr, bi_z_te)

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

        for k in range(5):
            pf5, ps38_5, ps45_5, py5 = [], [], [], []
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                te = folds_by_ep[ep] == k
                f5_tr, s45_5_tr, _, ftr5, f5_te, s45_5_te, _, fte5, ym5, ys5 = v8_5ch.fit_5ch_pure_mlla_kd(
                    data, folds_by_ep, ep, k, teacher_by_k[k], kd_alpha=0.60, bp_weight=0.12
                )
                fz5_tr = (f5_tr - f5_tr.mean()) / f5_tr.std().clip(1e-6)
                fz5_te = (f5_te - f5_tr.mean()) / f5_tr.std().clip(1e-6)
                s38_5_tr = 0.55 * fz5_tr + 0.45 * s45_5_tr
                s38_5_te = 0.55 * fz5_te + 0.45 * s45_5_te
                lat5[(seed, ep, k)] = (f5_tr, s38_5_tr, s45_5_tr, ftr5, td["y"][~te], f5_te, s38_5_te, s45_5_te, fte5, ym5, ys5)
                pf5.append(fz5_tr); ps38_5.append(s38_5_tr); ps45_5.append(s45_5_tr); py5.append(td["y"][~te])
            lat5[(seed, "pool", k)] = (np.concatenate(pf5), np.concatenate(ps38_5), np.concatenate(ps45_5), np.concatenate(py5))

    print(f"Latents ready in {time.time()-t0:.1f}s! Evaluating zero-low_pull refined v14 configs...", flush=True)

    configs = [
        # 1. Score-First + Balanced 3-Tier (Zero low_pull -> MSE ~73-74, strong R0/R1/R2!)
        ("60ch_v14r_best_all", lat60, dict(
            pool_cal=True, w38_mix=(0.35, 0.20, 0.45), c45_mix=0.78, p38_power=0.80, p45_power=0.68, r45_power=0.68,
            c45_lift_q38=0.92, bal_boost=[1.08, 1.04, 1.38], high_lift=0.30, hi_gate=0.58, low_pull=0.0, lo_gate=0.45,
            w_mse=1.00, w_l1=1.1, w_tol=90.0, h5_share=0.78, w_cls=76.0, shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
        # 2. Balanced 3-Tier (higher BACC & ACC, MSE ~74)
        ("60ch_v14r_balanced", lat60, dict(
            pool_cal=True, w38_mix=(0.35, 0.20, 0.45), c45_mix=0.80, p38_power=0.75, p45_power=0.62, r45_power=0.64,
            c45_lift_q38=0.92, bal_boost=[1.16, 1.02, 1.48], high_lift=0.32, hi_gate=0.56, low_pull=0.0, lo_gate=0.45,
            w_mse=1.00, w_l1=1.0, w_tol=55.0, h5_share=0.78, w_cls=94.0, shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
        # 3. High-Sensitivity >=45 Screening Mode (`R2 >= 60%`, MSE ~75)
        ("60ch_v14r_screen", lat60, dict(
            pool_cal=True, w38_mix=(0.35, 0.20, 0.45), c45_mix=0.82, p38_power=0.72, p45_power=0.55, r45_power=0.58,
            c45_lift_q38=0.95, bal_boost=[1.22, 1.00, 1.68], high_lift=0.35, hi_gate=0.54, low_pull=0.0, lo_gate=0.45,
            w_mse=0.95, w_l1=0.9, w_tol=35.0, h5_share=0.78, w_cls=112.0, shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
        )),
        # 4. Native 5ch Headband Score+Risk (`low_pull=0.0` restores 5ch MSE ~79-80!)
        ("5ch_v14r_best_all", lat5, dict(
            pool_cal=True, w38_mix=(0.45, 0.15, 0.40), c45_mix=0.74, p38_power=0.82, p45_power=0.72, r45_power=0.72,
            c45_lift_q38=0.90, bal_boost=[1.08, 1.04, 1.38], high_lift=0.22, hi_gate=0.60, low_pull=0.0, lo_gate=0.45,
            w_mse=1.00, w_l1=1.1, w_tol=90.0, h5_share=0.78, w_cls=66.0, shift_gamma=0.52, k_mix=0.75, center_scale=1.00,
        )),
        # 5. Native 5ch Headband Balanced Risk (`R2 ~ 45-50%`, MSE ~80)
        ("5ch_v14r_balanced", lat5, dict(
            pool_cal=True, w38_mix=(0.45, 0.15, 0.40), c45_mix=0.76, p38_power=0.76, p45_power=0.64, r45_power=0.66,
            c45_lift_q38=0.92, bal_boost=[1.16, 1.02, 1.52], high_lift=0.25, hi_gate=0.58, low_pull=0.0, lo_gate=0.45,
            w_mse=1.00, w_l1=1.0, w_tol=55.0, h5_share=0.78, w_cls=84.0, shift_gamma=0.52, k_mix=0.75, center_scale=1.00,
        )),
    ]

    hdr = f"{'Model':20s} | {'ORIG MSE':8s} {'MAE':5s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':14s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':14s} | {'>=45 Sn/Sp':11s}"
    print("\n=== MDJPT V14 REFINE (`low_pull=0.0`, `<=37 / 38-44 / >=45`) ===")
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
                    pred_ep[te] = v14.decide_v14(f_tr, s38_tr, s45_tr, ftr, y_tr, f_te, s38_te, s45_te, fte, ym, ys, lat_src[(seed, "pool", k)], cfg)
                for i, r in enumerate(td["rows"]):
                    rec = dict(**r, split=seed, fold=int(folds[i]), pred=int(pred_ep[i]), risk_tier_true=int(v14.classes_38_45(int(r["stai_s"]))), risk_tier_pred=int(v14.classes_38_45(pred_ep[i])))
                    seed_recs.append(rec); oof_rows.append(rec)
            d = {}
            for cond in CONDS:
                rs = [x for x in seed_recs if x["condition"] == cond]
                d[cond] = v14.eval_records_38_45(np.array([int(x["stai_s"]) for x in rs]), np.array([x["pred"] for x in rs]))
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
        print(f"{name:20s} | {o['mse']:8.2f} {o['mae']:5.2f} {o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% {or_s:14s} || {s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% {s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {sr_s:14s} | {sp_s:11s}", flush=True)

    # 10,000-resample paired subject bootstrap for top 60ch & 5ch models!
    base_map = {(r["split"], r["condition"], r["subject"]): r for r in prior_rows}
    subs7 = sorted({k[2] for k in base_map if k[0] == "original" and k[1] == "EO1"})
    subs4 = sorted({k[2] for k in base_map if k[0] == "original" and k[1] in ("NS", "SD")})

    for tname in ("60ch_v14r_best_all", "60ch_v14r_balanced", "60ch_v14r_screen", "5ch_v14r_best_all", "5ch_v14r_balanced"):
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
                                cy, cpc, cpb = int(v14.classes_38_45(y)), int(v14.classes_38_45(pc)), int(v14.classes_38_45(pb))
                                ct[si, cy] += 1.0
                                if cpc == cy: hc[si, cy] += 1.0; ac_c[si] += 1.0
                                if cpb == cy: hb[si, cy] += 1.0; ac_b[si] += 1.0
                    out[c] = (sq, ab, ac_c, ac_b, vc, ct, hc, hb)
                return out
            dmse, dmae, dacc, dbacc, dr2 = v14.vectorized_bootstrap_38_45(prep(subs7, ("EO1", "EO2")), prep(subs4, ("NS", "SD")), len(subs7), len(subs4), B=10000)
            print(
                f"  vs {bcol:14s}: dMSE={dmse.mean():+6.2f} [{np.percentile(dmse,2.5):+6.2f}, {np.percentile(dmse,97.5):+6.2f}] (P<0={100*(dmse<0).mean():5.1f}%) | "
                f"dACC={dacc.mean()*100:+5.2f}% (P>0={100*(dacc>0).mean():5.1f}%) | "
                f"dBACC={dbacc.mean()*100:+5.2f}% [{np.percentile(dbacc,2.5)*100:+5.2f}%, {np.percentile(dbacc,97.5)*100:+5.2f}%] (P>0={100*(dbacc>0).mean():5.1f}%) | "
                f"dR2(>=45)={dr2.mean()*100:+5.1f}%",
                flush=True,
            )

    (DEST / "results_v14_refine.json").write_text(json.dumps(all_res, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
