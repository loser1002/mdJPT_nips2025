"""Diagnose why Class 2 recall is ~0% and +/-5 is 55.6% in mdJPT v3, and check OOF AUROC(c>=1, c==2) across mdJPT features."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"

sys.path.insert(0, str(JOINT))
sys.path.insert(0, str(V3))
import train as joint
import train_v3 as v3

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")


def main():
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]

    print("=== 1. EXACT CLASS COUNTS & SCORE DISTRIBUTION PER CONDITION ===")
    for cond in CONDS:
        ys = np.array([int(r["stai_s"]) for r in labels if r["condition"] == cond])
        cs = joint.classes(ys)
        bc = np.bincount(cs, minlength=3)
        print(
            f"  {cond:4s}: N={len(ys):2d} | c0(<45)={bc[0]:2d} c1(45-52)={bc[1]:2d} c2(>=53)={bc[2]:2d} | "
            f"mean={ys.mean():5.2f} med={np.median(ys):4.1f} sd={ys.std():5.2f} | "
            f"c2 scores={sorted(ys[cs==2].tolist())}"
        )

    # Recompute v3 continuous latent scores on original + 4-seed to inspect ranking & shrinkage!
    data = v3.load_domain_tensors(rows_by_ep)
    print("\n=== 2. V3 CONTINUOUS LATENT SCORE RANKING (AUROC c>=1, AUROC c==2) & SHRINKAGE ===")
    for track in ("within_ds", "cross_ds"):
        mode = "within_ds" if track == "within_ds" else "all_ds"
        auc1_list, auc2_list = {c: [] for c in CONDS}, {c: [] for c in CONDS}
        pred_stats = {c: [] for c in CONDS}
        c2_ranks = {c: [] for c in CONDS}
        for seed in SEEDS:
            folds_by_ep = {
                ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows])
                for ep, _, rows in rows_by_ep
            }
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                y, folds, conds = td["y"], folds_by_ep[ep], td["conds"]
                center_oof = np.zeros(len(y))
                s_oof = np.zeros(len(y))
                for k in range(5):
                    te = folds == k
                    g1_tr, g1_te, ym, ys = v3.fit_learnable_band_mlla(data, folds_by_ep, ep, k, mode=mode)
                    g2_tr, g2_te, _, _ = v3.fit_branch_cross_domain(data, folds_by_ep, ep, k, "b_gram", mode=mode, kernel="linear", alpha=80.0)
                    b1_te = 0.5 * g1_te + 0.5 * g2_te
                    m1_tr, m1_te, _, _ = v3.fit_branch_cross_domain(data, folds_by_ep, ep, k, "b_mom_b4", mode=mode, kernel="linear", alpha=800.0)
                    m2_tr, m2_te, _, _ = v3.fit_branch_cross_domain(data, folds_by_ep, ep, k, "b_mom_topo_b2", mode=mode, kernel="linear", alpha=300.0)
                    m3_tr, m3_te, _, _ = v3.fit_branch_cross_domain(data, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", kernel="linear", alpha=1500.0)
                    b2_te = 0.45 * m1_te + 0.25 * m2_te + 0.30 * m3_te
                    b3_tr, b3_te, _, _ = v3.fit_branch_cross_domain(data, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5)
                    f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te
                    s_oof[te] = f_te
                    center_oof[te] = ym + ys * f_te

                sub_conds = ("NS", "SD") if ep == "both" else (ep,)
                for c in sub_conds:
                    m = conds == c
                    yc, pc = y[m], center_oof[m]
                    cc = joint.classes(yc)
                    auc1_list[c].append(roc_auc_score((cc >= 1).astype(int), pc))
                    if (cc == 2).sum() > 0:
                        auc2_list[c].append(roc_auc_score((cc == 2).astype(int), pc))
                    pred_stats[c].append((pc.min(), pc.mean(), pc.max(), pc.std(), yc.std()))
                    # Percentile ranks of true Class 2 subjects within pc
                    ranks = np.argsort(np.argsort(pc)) / max(1, len(pc) - 1)
                    c2_ranks[c].append(ranks[cc == 2].mean())

        print(f"  Track = {track}:")
        for c in CONDS:
            ps = np.mean(pred_stats[c], axis=0)
            print(
                f"    {c:4s}: AUROC(c>=1)={np.mean(auc1_list[c]):.3f} | AUROC(c==2)={np.mean(auc2_list[c]):.3f} | "
                f"c2 mean pct-rank={np.mean(c2_ranks[c])*100:5.1f}% | "
                f"pred range=[{ps[0]:4.1f}, {ps[2]:4.1f}], pred_sd={ps[3]:4.2f} vs true_sd={ps[4]:4.2f} (shrinkage={ps[3]/ps[4]:.2f}x)"
            )

    # Compare +/-5 error distribution of v3 vs previous on original split
    print("\n=== 3. +/-5 ERROR DIAGNOSTIC (v3 cross_ds_all_round vs previous, original split) ===")
    base_rows = list(csv.DictReader((JOINT / "oof.csv").open(encoding="utf-8-sig")))
    v3_rows = list(csv.DictReader((V3 / "oof_cross_ds_all_round.csv").open(encoding="utf-8-sig")))
    bmap = {(r["split"], r["condition"], r["subject"]): r for r in base_rows}
    for cond in CONDS:
        vr = [r for r in v3_rows if r["split"] == "original" and r["condition"] == cond]
        y = np.array([int(r["stai_s"]) for r in vr])
        pv = np.array([int(r["pred"]) for r in vr])
        pp = np.array([int(bmap[(r["split"], r["condition"], r["subject"])]["previous"]) for r in vr])
        ev = pv - y
        ep_ = pp - y
        print(
            f"  {cond:4s}: v3 H5={(np.abs(ev)<=5).mean()*100:5.1f}% (bias={ev.mean():+5.2f}, med_err={np.median(ev):+4.1f}, pred_range=[{pv.min()},{pv.max()}]) | "
            f"prev H5={(np.abs(ep_)<=5).mean()*100:5.1f}% (bias={ep_.mean():+5.2f}, med_err={np.median(ep_):+4.1f}, pred_range=[{pp.min()},{pp.max()}])"
        )


if __name__ == "__main__":
    main()
