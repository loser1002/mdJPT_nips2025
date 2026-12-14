"""Independent audit of mdJPT v3: leakage checks, per-seed consistency, per-class recall, and paired subject bootstrap."""
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = Path(__file__).resolve().parent

sys.path.insert(0, str(JOINT))
import train as joint

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def metrics_from_arrays(y, p):
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (joint.classes(y), joint.classes(p)), 1)
    rec = cm.diagonal() / cm.sum(1).clip(1)
    err = np.abs(y - p)
    return dict(
        mse=float((err ** 2).mean()),
        mae=float(err.mean()),
        hit5=float((err <= 5).mean()),
        hit10=float((err <= 10).mean()),
        acc=float(np.trace(cm) / len(y)),
        bacc=float(rec.mean()),
        rec0=float(rec[0]),
        rec1=float(rec[1]),
        rec2=float(rec[2]),
        cm=cm.tolist(),
    )


def audit_model(name):
    base_rows = load_csv(JOINT / "oof.csv")
    cand_rows = load_csv(V3 / f"oof_{name}.csv")
    assert len(base_rows) == len(cand_rows), f"Row count mismatch: {len(base_rows)} vs {len(cand_rows)}"

    base_map = {(r["split"], r["condition"], r["subject"]): r for r in base_rows}
    cand_map = {(r["split"], r["condition"], r["subject"]): r for r in cand_rows}
    assert set(base_map.keys()) == set(cand_map.keys()), "Key set mismatch!"

    # Verify exact fold & label alignment and subject disjointness per fold
    for seed in SEEDS:
        for cond in CONDS:
            keys = [k for k in cand_map if k[0] == seed and k[1] == cond]
            for k in keys:
                assert int(base_map[k]["fold"]) == int(cand_map[k]["fold"])
                assert int(base_map[k]["stai_s"]) == int(cand_map[k]["stai_s"])
            # Check folds are subject-disjoint
            by_fold = {}
            for k in keys:
                by_fold.setdefault(int(cand_map[k]["fold"]), set()).add(k[2])
            for f1 in by_fold:
                for f2 in by_fold:
                    if f1 < f2:
                        assert by_fold[f1].isdisjoint(by_fold[f2])

    print(f"\n==================== AUDIT: {name} ====================")
    print("Leakage & alignment assertions: ALL PASSED (652 rows x exact folds & subject-disjointness)")

    # Per-seed macro comparison vs baselines
    print("\n--- Per-Seed Macro MSE / MAE / BACC (candidate vs class_priority / previous / ridge / mean) ---")
    for seed in SEEDS:
        res_s = {}
        for mname in ("cand", "class_priority", "previous", "ridge", "mean"):
            ms = []
            for cond in CONDS:
                ks = sorted([k for k in cand_map if k[0] == seed and k[1] == cond])
                y = np.array([int(cand_map[k]["stai_s"]) for k in ks])
                p = np.array([int(cand_map[k]["pred"] if mname == "cand" else base_map[k][mname]) for k in ks])
                ms.append(metrics_from_arrays(y, p))
            res_s[mname] = {x: float(np.mean([d[x] for d in ms])) for x in ("mse", "mae", "hit5", "hit10", "acc", "bacc", "rec0", "rec1", "rec2")}
        c = res_s["cand"]
        cp = res_s["class_priority"]
        pr = res_s["previous"]
        rg = res_s["ridge"]
        mn = res_s["mean"]
        print(
            f"  seed={seed:8s}: MSE {c['mse']:5.2f} (vs cp {cp['mse']:5.2f}, prev {pr['mse']:5.2f}, ridge {rg['mse']:5.2f}, mean {mn['mse']:5.2f}) | "
            f"MAE {c['mae']:4.2f} (cp {cp['mae']:4.2f}) | ACC {c['acc']*100:5.1f}% | BACC {c['bacc']*100:5.2f}% (cp {cp['bacc']*100:5.2f}%) | "
            f"Rec=[{c['rec0']*100:4.1f}%, {c['rec1']*100:4.1f}%, {c['rec2']*100:4.1f}%]"
        )

    # Paired subject-level bootstrap (10,000 resamples) on original split AND pooled across 4 seeds
    rng = np.random.default_rng(20261203)
    B = 10000
    for eval_scope in ("original", "4seed_avg"):
        print(f"\n--- Paired Subject Bootstrap (B={B}, scope={eval_scope}): {name} minus baseline ---")
        # Collect per-subject mean squared/abs error averaged over seeds (and conditions within dataset)
        # Keep exact macro-over-4-conditions weighting: 0.25 each for EO1, EO2, NS, SD
        for baseline in ("mean", "ridge", "previous", "class_priority"):
            # Build per-dataset subject arrays so resampling respects subject clustering (EO1&EO2 share DS007609 subjects, NS&SD share DS004902 subjects!)
            subs7 = sorted({k[2] for k in cand_map if k[0] == "original" and k[1] == "EO1"})
            subs4 = sorted({k[2] for k in cand_map if k[0] == "original" and k[1] in ("NS", "SD")})
            seeds_use = ("original",) if eval_scope == "original" else SEEDS

            def subj_arrays(subs, conds_ds):
                # Returns dict[cond] -> (len(subs), len(seeds_use)) arrays of y, p_cand, p_base, mask
                out = {}
                for c in conds_ds:
                    y_a = np.full((len(subs), len(seeds_use)), np.nan)
                    pc_a = np.full_like(y_a, np.nan)
                    pb_a = np.full_like(y_a, np.nan)
                    for si, s in enumerate(subs):
                        for ti, sd in enumerate(seeds_use):
                            k = (sd, c, s)
                            if k in cand_map:
                                y_a[si, ti] = int(cand_map[k]["stai_s"])
                                pc_a[si, ti] = int(cand_map[k]["pred"])
                                pb_a[si, ti] = int(base_map[k][baseline])
                    out[c] = (y_a, pc_a, pb_a)
                return out

            d7 = subj_arrays(subs7, ("EO1", "EO2"))
            d4 = subj_arrays(subs4, ("NS", "SD"))

            dmse, dmae, dbacc = np.zeros(B), np.zeros(B), np.zeros(B)
            for b in range(B):
                i7 = rng.integers(0, len(subs7), size=len(subs7))
                i4 = rng.integers(0, len(subs4), size=len(subs4))
                c_mse_diff, c_mae_diff, c_bacc_diff = [], [], []
                for dd, idx in ((d7, i7), (d4, i4)):
                    for c, (ya, pca, pba) in dd.items():
                        y_s = ya[idx]
                        pc_s = pca[idx]
                        pb_s = pba[idx]
                        valid = ~np.isnan(y_s)
                        yv, pcv, pbv = y_s[valid], pc_s[valid], pb_s[valid]
                        e_c = np.abs(yv - pcv)
                        e_b = np.abs(yv - pbv)
                        c_mse_diff.append((e_c ** 2).mean() - (e_b ** 2).mean())
                        c_mae_diff.append(e_c.mean() - e_b.mean())
                        # BACC
                        cy = joint.classes(yv)
                        cc = joint.classes(pcv)
                        cb = joint.classes(pbv)
                        bc, bb = [], []
                        for cls in (0, 1, 2):
                            m = cy == cls
                            if m.any():
                                bc.append((cc[m] == cls).mean())
                                bb.append((cb[m] == cls).mean())
                        c_bacc_diff.append(np.mean(bc) - np.mean(bb))
                dmse[b] = np.mean(c_mse_diff)
                dmae[b] = np.mean(c_mae_diff)
                dbacc[b] = np.mean(c_bacc_diff)
            print(
                f"  vs {baseline:14s}: dMSE={dmse.mean():+6.2f} [{np.percentile(dmse,2.5):+6.2f}, {np.percentile(dmse,97.5):+6.2f}] (P<0={100*(dmse<0).mean():5.1f}%) | "
                f"dMAE={dmae.mean():+5.2f} [{np.percentile(dmae,2.5):+5.2f}, {np.percentile(dmae,97.5):+5.2f}] | "
                f"dBACC={dbacc.mean()*100:+5.2f}% [{np.percentile(dbacc,2.5)*100:+5.2f}%, {np.percentile(dbacc,97.5)*100:+5.2f}%] (P>0={100*(dbacc>0).mean():5.1f}%)"
            )


def main():
    for name in ("cross_ds_all_round", "within_ds_balanced", "cross_ds_high_bacc"):
        audit_model(name)


if __name__ == "__main__":
    main()
