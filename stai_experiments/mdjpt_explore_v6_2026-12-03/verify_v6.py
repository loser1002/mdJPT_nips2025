"""Fast vectorized independent audit of mdJPT v6 (dual-track: cross_ds & within_ds):
leakage assertions, per-seed consistency, per-class recall, and 10,000-resample paired subject bootstrap."""
import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V6 = Path(__file__).resolve().parent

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
    )


def vectorized_bootstrap(d7, d4, n7, n4, B=10000, seed=20261203):
    """Fully vectorized subject-clustered bootstrap (B=10,000 in <0.2s)."""
    rng = np.random.default_rng(seed)
    i7 = rng.integers(0, n7, size=(B, n7))
    i4 = rng.integers(0, n4, size=(B, n4))

    dmse_sum = np.zeros(B)
    dmae_sum = np.zeros(B)
    dbacc_sum = np.zeros(B)
    drec2_sum = np.zeros(B)
    drec2_cnt = np.zeros(B)

    for dd, idx in ((d7, i7), (d4, i4)):
        for c, (sq_diff, abs_diff, valid_cnt, cls_true, hit_c, hit_b) in dd.items():
            # sq_diff, abs_diff: (N_sub,) sum over valid seeds; valid_cnt: (N_sub,)
            tot_v = valid_cnt[idx].sum(axis=1).clip(1)
            dmse_sum += sq_diff[idx].sum(axis=1) / tot_v
            dmae_sum += abs_diff[idx].sum(axis=1) / tot_v
            # Per-class recall: cls_true (N_sub, 3) counts of true class per subject across seeds
            # hit_c, hit_b: (N_sub, 3) counts of correct predictions per subject across seeds
            t_sum = cls_true[idx].sum(axis=1)  # (B, 3)
            hc_sum = hit_c[idx].sum(axis=1)    # (B, 3)
            hb_sum = hit_b[idx].sum(axis=1)    # (B, 3)
            present = t_sum > 0
            rec_diff = np.where(present, (hc_sum - hb_sum) / np.maximum(t_sum, 1), 0.0)
            dbacc_sum += rec_diff.sum(axis=1) / np.maximum(present.sum(axis=1), 1)
            m2 = t_sum[:, 2] > 0
            drec2_sum += np.where(m2, rec_diff[:, 2], 0.0)
            drec2_cnt += m2.astype(float)

    return dmse_sum / 4.0, dmae_sum / 4.0, dbacc_sum / 4.0, drec2_sum / np.maximum(drec2_cnt, 1.0)


def audit_model(name):
    base_rows = load_csv(JOINT / "oof.csv")
    v3_rows = load_csv(V3 / "oof_cross_ds_all_round.csv")
    cand_rows = load_csv(V6 / f"oof_{name}.csv")
    assert len(base_rows) == len(cand_rows) == 652

    base_map = {(r["split"], r["condition"], r["subject"]): r for r in base_rows}
    v3_map = {(r["split"], r["condition"], r["subject"]): r for r in v3_rows}
    cand_map = {(r["split"], r["condition"], r["subject"]): r for r in cand_rows}
    assert set(base_map.keys()) == set(cand_map.keys())

    for seed in SEEDS:
        for cond in CONDS:
            ks = [k for k in cand_map if k[0] == seed and k[1] == cond]
            by_fold = {}
            for k in ks:
                assert int(base_map[k]["fold"]) == int(cand_map[k]["fold"])
                assert int(base_map[k]["stai_s"]) == int(cand_map[k]["stai_s"])
                by_fold.setdefault(int(cand_map[k]["fold"]), set()).add(k[2])
            for f1 in by_fold:
                for f2 in by_fold:
                    if f1 < f2:
                        assert by_fold[f1].isdisjoint(by_fold[f2])

    print(f"\n==================== AUDIT: {name} ====================", flush=True)
    print("Leakage & fold-alignment assertions: ALL PASSED (652 rows, strict subject-disjointness)", flush=True)

    print("\n--- Per-Seed Macro Metrics ---", flush=True)
    for seed in SEEDS:
        ms, ms_cp = [], []
        for cond in CONDS:
            ks = sorted([k for k in cand_map if k[0] == seed and k[1] == cond])
            y = np.array([int(cand_map[k]["stai_s"]) for k in ks])
            p = np.array([int(cand_map[k]["pred"]) for k in ks])
            p_cp = np.array([int(base_map[k]["class_priority"]) for k in ks])
            ms.append(metrics_from_arrays(y, p))
            ms_cp.append(metrics_from_arrays(y, p_cp))
        c = {x: float(np.mean([d[x] for d in ms])) for x in ms[0]}
        cp = {x: float(np.mean([d[x] for d in ms_cp])) for x in ms_cp[0]}
        print(
            f"  seed={seed:8s}: MSE {c['mse']:5.2f} (vs cp {cp['mse']:5.2f}) | MAE {c['mae']:4.2f} (cp {cp['mae']:4.2f}) | "
            f"H5 {c['hit5']*100:5.2f}% | H10 {c['hit10']*100:5.2f}% | ACC {c['acc']*100:5.2f}% | "
            f"BACC {c['bacc']*100:5.2f}% (cp {cp['bacc']*100:5.2f}%) | Rec=[{c['rec0']*100:4.1f}%, {c['rec1']*100:4.1f}%, {c['rec2']*100:4.1f}%]",
            flush=True,
        )

    subs7 = sorted({k[2] for k in cand_map if k[0] == "original" and k[1] == "EO1"})
    subs4 = sorted({k[2] for k in cand_map if k[0] == "original" and k[1] in ("NS", "SD")})

    for eval_scope in ("original", "4seed_avg"):
        print(f"\n--- Paired Subject Bootstrap (B=10000, scope={eval_scope}): {name} minus baseline ---", flush=True)
        seeds_use = ("original",) if eval_scope == "original" else SEEDS
        for baseline in ("mean", "ridge", "previous", "class_priority", "v3_all_round"):
            def prep(subs, conds_ds):
                out = {}
                for c in conds_ds:
                    sq_diff = np.zeros(len(subs))
                    abs_diff = np.zeros(len(subs))
                    vcnt = np.zeros(len(subs))
                    cls_t = np.zeros((len(subs), 3))
                    hit_c = np.zeros((len(subs), 3))
                    hit_b = np.zeros((len(subs), 3))
                    for si, s in enumerate(subs):
                        for sd in seeds_use:
                            k = (sd, c, s)
                            if k in cand_map:
                                y = int(cand_map[k]["stai_s"])
                                pc = int(cand_map[k]["pred"])
                                pb = int(v3_map[k]["pred"]) if baseline == "v3_all_round" else int(base_map[k][baseline])
                                ec, eb = abs(y - pc), abs(y - pb)
                                sq_diff[si] += ec * ec - eb * eb
                                abs_diff[si] += ec - eb
                                vcnt[si] += 1.0
                                cy = int(joint.classes(y))
                                cls_t[si, cy] += 1.0
                                if int(joint.classes(pc)) == cy:
                                    hit_c[si, cy] += 1.0
                                if int(joint.classes(pb)) == cy:
                                    hit_b[si, cy] += 1.0
                    out[c] = (sq_diff, abs_diff, vcnt, cls_t, hit_c, hit_b)
                return out

            d7 = prep(subs7, ("EO1", "EO2"))
            d4 = prep(subs4, ("NS", "SD"))
            dmse, dmae, dbacc, drec2 = vectorized_bootstrap(d7, d4, len(subs7), len(subs4), B=10000)
            print(
                f"  vs {baseline:14s}: dMSE={dmse.mean():+6.2f} [{np.percentile(dmse,2.5):+6.2f}, {np.percentile(dmse,97.5):+6.2f}] (P<0={100*(dmse<0).mean():5.1f}%) | "
                f"dMAE={dmae.mean():+5.2f} [{np.percentile(dmae,2.5):+5.2f}, {np.percentile(dmae,97.5):+5.2f}] | "
                f"dBACC={dbacc.mean()*100:+5.2f}% [{np.percentile(dbacc,2.5)*100:+5.2f}%, {np.percentile(dbacc,97.5)*100:+5.2f}%] (P>0={100*(dbacc>0).mean():5.1f}%) | "
                f"dRec2={drec2.mean()*100:+5.1f}%",
                flush=True,
            )


def main():
    for name in ("cross_v6_hit5_max", "cross_v6_hit5_sweet", "within_v6_balanced"):
        audit_model(name)


if __name__ == "__main__":
    main()
