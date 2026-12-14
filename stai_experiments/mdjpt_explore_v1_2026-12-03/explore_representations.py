"""Deep dive into pure-mdJPT representations (mlla_moments, band_response Gram, bank output, native_mlla)
and systematic leak-free OOF evaluation across all 4 seeds x 4 conditions."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
ADAPTER = ROOT / "mdjpt_attention_adapter_2026-12-02"
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"

sys.path.insert(0, str(JOINT))
import train as joint

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")


def stem_for(ds, ep, row):
    sub = row["subject"]
    c = "REST" if ds == "DS007609" else row["condition"]
    view = "old"
    if ep == "EO2":
        view = "eo2"
    if ep == "EO1":
        mark = json.loads(
            (ROOT / "stai_ds007609_eyes_open_closed_markers_2026-11-27/records" / f"{sub}.json").read_bytes()
        )
        if mark["raw_onsets_samples"][0] != mark["derivative_onsets_samples"][0]:
            view = "eo1"
    return f"{ds}_{sub}_{c}_{view}"


def inspect_structure(rows_by_ep):
    # Inspect channels and mlla_moments structure on first record
    ep, ds, rows = rows_by_ep[0]
    st = stem_for(ds, ep, rows[0])
    z = np.load(ADAPTER / "cache" / f"{st}.npz", allow_pickle=False)
    ch = [str(x) for x in z["channels"]]
    print("60 channels:", ch)
    mom = np.load(ADAPTER / "mlla_transfer/moments" / f"{st}.npy")
    print("mlla_moments shape:", mom.shape, "min/max/mean/std:", mom.min(), mom.max(), mom.mean(), mom.std())
    # Check block structure across 160 dims (e.g. 5 blocks of 32? or 4x40?)
    col_means = mom.mean(0)
    col_stds = mom.std(0)
    for b in range(5):
        sl = slice(b * 32, (b + 1) * 32)
        print(f"  block {b} [{b*32}:{(b+1)*32}]: min={mom[:, sl].min():.4f}, max={mom[:, sl].max():.4f}, mean={col_means[sl].mean():.4f}, std={col_stds[sl].mean():.4f}")
    # Check gram (2, 3, 34, 34)
    g = np.load(ADAPTER / "band_response/cache" / f"{st}.npy")
    diag = np.diagonal(g, axis1=-2, axis2=-1)
    print("gram diag [0, :, 30:]:\n", diag[0, :, 30:])
    return ch


def build_channel_groups(ch):
    # Neuroscientific spatial groups on standard 60-ch 10-10 montage
    ch_u = [c.upper() for c in ch]
    idx = {c: i for i, c in enumerate(ch_u)}

    def get(names):
        return [idx[n] for n in names if n in idx]

    groups = {
        "frontal": [i for i, c in enumerate(ch_u) if c.startswith(("FP", "AF", "F")) and not c.startswith("FT") and not c.startswith("FC")],
        "frontocentral": [i for i, c in enumerate(ch_u) if c.startswith(("FC", "FT"))],
        "central": [i for i, c in enumerate(ch_u) if c.startswith(("C", "T")) and not c.startswith(("CP", "TP"))],
        "parietal": [i for i, c in enumerate(ch_u) if c.startswith(("CP", "TP", "P")) and not c.startswith("PO")],
        "occipital": [i for i, c in enumerate(ch_u) if c.startswith(("PO", "O", "CB"))],
        "midline": [i for i, c in enumerate(ch_u) if c.endswith("Z")],
        "fz_pz": get(["FZ", "PZ"]),
        "frontal_mid": get(["FPZ", "FZ", "FCZ", "AF3", "AF4", "F1", "F2", "F3", "F4"]),
        "parietal_mid": get(["CPZ", "PZ", "POZ", "P1", "P2", "P3", "P4"]),
    }
    # Left-right homologous pairs (odd = left, even = right)
    lr_pairs = []
    for i, c in enumerate(ch_u):
        if c[-1].isdigit():
            num = int(c[-1])
            if num % 2 == 1:
                mate = c[:-1] + str(num + 1)
                if mate in idx:
                    lr_pairs.append((i, idx[mate], c))
    print("Channel groups sizes:", {k: len(v) for k, v in groups.items()}, "LR pairs:", len(lr_pairs))
    return groups, lr_pairs, idx


def eval_oof(y, p_cont):
    p = np.clip(np.floor(p_cont + 0.5), 20, 80).astype(int)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (joint.classes(y), joint.classes(p)), 1)
    recall = cm.diagonal() / cm.sum(1).clip(1)
    err = np.abs(y - p)
    return dict(
        mse=float((err ** 2).mean()),
        mae=float(err.mean()),
        hit5=float((err <= 5).mean()),
        hit10=float((err <= 10).mean()),
        acc=float(np.trace(cm) / len(y)),
        bacc=float(recall.mean()),
        r=float(np.corrcoef(y, p_cont)[0, 1]) if np.std(p_cont) > 1e-9 else 0.0,
    )


def build_feature_sets(rows_by_ep, groups, lr_pairs, idx):
    fsets = {}
    for ep, ds, rows in rows_by_ep:
        # Collect raw tensors
        moms, grams, banks, z_base = [], [], [], []
        for r in rows:
            st = stem_for(ds, ep, r)
            mom = np.load(ADAPTER / "mlla_transfer/moments" / f"{st}.npy").astype(np.float64)  # (60, 160)
            moms.append(mom)
            gram = np.load(ADAPTER / "band_response/cache" / f"{st}.npy").astype(np.float64)  # (2, 3, 34, 34)
            grams.append(gram)
            with np.load(ADAPTER / "cache" / f"{st}.npz", allow_pickle=False) as z:
                o = z["output"].astype(np.float64)
                m = z["mass"].astype(np.float64)
            w = m / m.sum(axis=0, keepdims=True).clip(1e-12)
            banks.append((o * w[:, None, :]).mean(axis=-1).ravel())

        moms = np.asarray(moms)  # (N, 60, 160)
        grams = np.asarray(grams)  # (N, 2, 3, 34, 34)
        banks = np.asarray(banks)  # (N, 128)

        # Inspect each 32-dim block of mlla_moments separately!
        # Wait: let's also compute log-energy ratios or spatial summaries per block
        d = {}
        # Global mean across 60 ch for each of the 5 blocks of 32 dims
        for b in range(5):
            sl = slice(b * 32, (b + 1) * 32)
            d[f"mom_b{b}_glob"] = moms[:, :, sl].mean(axis=1)  # (N, 32)
            # Regional (5 regions) mean
            reg_feats = [moms[:, groups[g], sl].mean(axis=1) for g in ("frontal", "frontocentral", "central", "parietal", "occipital") if groups[g]]
            d[f"mom_b{b}_reg"] = np.hstack(reg_feats)  # (N, 160)
            # Fz/Pz only
            if groups["fz_pz"]:
                d[f"mom_b{b}_fzpz"] = moms[:, groups["fz_pz"], sl].reshape(len(rows), -1)

        # Full global mean of all 160 dims
        d["mom_all_glob"] = moms.mean(axis=1)  # (N, 160)
        d["mom_all_fzpz"] = moms[:, groups["fz_pz"], :].reshape(len(rows), -1)  # (N, 320)
        # Frontal vs Posterior contrast across 160 dims
        d["mom_fp_diff"] = moms[:, groups["frontal"], :].mean(1) - moms[:, groups["parietal"], :].mean(1)
        # Left-Right frontal asymmetry
        f_pairs = [(l, r_) for l, r_, name in lr_pairs if name.startswith(("FP", "AF", "F")) and not name.startswith(("FT", "FC"))]
        if f_pairs:
            l_idx = [p[0] for p in f_pairs]
            r_idx = [p[1] for p in f_pairs]
            d["mom_frontal_asym"] = moms[:, r_idx, :].mean(1) - moms[:, l_idx, :].mean(1)
        # All 5 regions concatenated
        reg_all = [moms[:, groups[g], :].mean(1) for g in ("frontal", "frontocentral", "central", "parietal", "occipital") if groups[g]]
        d["mom_5reg_all"] = np.hstack(reg_all)  # (N, 800)

        # Channel-wise summary (60 channels averaged over 32-dim blocks -> 60*5 = 300)
        ch_blk = np.stack([moms[:, :, b*32:(b+1)*32].mean(axis=-1) for b in range(5)], axis=-1)  # (N, 60, 5)
        d["mom_ch_blk5"] = ch_blk.reshape(len(rows), -1)  # (N, 300)
        # Log ratios between blocks (just in case blocks are band powers/energies!)
        if (moms > 0).all():
            blk_pos = np.stack([moms[:, :, b*32:(b+1)*32].mean(axis=-1) for b in range(5)], axis=-1).clip(1e-12)
            d["mom_ch_logblk"] = np.log(blk_pos).reshape(len(rows), -1)
        else:
            # L2 energy of each block per channel
            blk_en = np.stack([(moms[:, :, b*32:(b+1)*32] ** 2).mean(axis=-1) for b in range(5)], axis=-1).clip(1e-12)
            d["mom_ch_logen"] = np.log(blk_en).reshape(len(rows), -1)

        # Standard 4-dim band_response latent (uniform weights over first 32 diag)
        gd = np.diagonal(grams, axis1=-2, axis2=-1)[..., :32].clip(1e-12)
        d["gram_4d"] = np.log(gd[:, :, 1:, :].mean(-1) / gd[:, :, :1, :].mean(-1)).reshape(len(rows), 4)
        d["gram_4d_plus_shared"] = np.c_[
            d["gram_4d"],
            d["gram_4d"][:, 0] + d["gram_4d"][:, 2],
            d["gram_4d"][:, 1] + d["gram_4d"][:, 3],
        ]
        # Full 34x34 trace & log-det ratios
        tr_g = np.trace(grams, axis1=-2, axis2=-1).clip(1e-12)  # (N, 2, 3)
        d["gram_trace_4d"] = np.log(tr_g[:, :, 1:] / tr_g[:, :, :1]).reshape(len(rows), 4)

        fsets[ep] = d
    return fsets


def benchmark(rows_by_ep, fsets, prior):
    print("\n=== REPRESENTATION BENCHMARK (4-seed macro & original macro) ===")
    names = list(fsets["EO1"].keys())
    results = []
    for name in names:
        dim = fsets["EO1"][name].shape[1]
        for model_name, alpha in [("ridge_10", 10.0), ("ridge_100", 100.0), ("ridge_500", 500.0), ("ridge_2000", 2000.0), ("rbf_10", 10.0), ("pls_2", 2)]:
            if model_name == "ridge_10" and dim > 50:
                continue
            if model_name == "ridge_2000" and dim < 50:
                continue
            s_mses, s_maes, s_rs, s_h5, s_h10 = [], [], [], [], []
            orig_cond = {}
            for seed in SEEDS:
                c_mses, c_maes, c_rs, c_h5, c_h10 = [], [], [], [], []
                for ep, ds, rows in rows_by_ep:
                    X = fsets[ep][name]
                    y = np.array([int(r["stai_s"]) for r in rows], dtype=float)
                    ids = np.array([r["subject"] for r in rows])
                    conds = np.array([r["condition"] for r in rows])
                    folds = np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows])
                    oof = np.zeros_like(y)
                    for k in range(5):
                        te = folds == k
                        tr = ~te
                        assert set(ids[te]).isdisjoint(ids[tr])
                        mx, sx = X[tr].mean(0), X[tr].std(0).clip(1e-7)
                        Xtr = (X[tr] - mx) / sx
                        Xte = (X[te] - mx) / sx
                        if model_name.startswith("ridge"):
                            pred = Ridge(alpha=alpha).fit(Xtr, y[tr]).predict(Xte)
                        elif model_name.startswith("rbf"):
                            gamma = 1.0 / max(1, Xtr.shape[1])
                            pred = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(Xtr, y[tr]).predict(Xte)
                        elif model_name.startswith("pls"):
                            nc = min(int(alpha), Xtr.shape[1], Xtr.shape[0] - 2)
                            pred = PLSRegression(n_components=nc).fit(Xtr, y[tr]).predict(Xte).ravel()
                        oof[te] = pred
                    if ep == "both":
                        for c in ("NS", "SD"):
                            m = eval_oof(y[conds == c], oof[conds == c])
                            c_mses.append(m["mse"]); c_maes.append(m["mae"]); c_rs.append(m["r"])
                            c_h5.append(m["hit5"]); c_h10.append(m["hit10"])
                            if seed == "original":
                                orig_cond[c] = m["mse"]
                    else:
                        m = eval_oof(y, oof)
                        c_mses.append(m["mse"]); c_maes.append(m["mae"]); c_rs.append(m["r"])
                        c_h5.append(m["hit5"]); c_h10.append(m["hit10"])
                        if seed == "original":
                            orig_cond[ep] = m["mse"]
                s_mses.append(np.mean(c_mses)); s_maes.append(np.mean(c_maes))
                s_rs.append(np.mean(c_rs)); s_h5.append(np.mean(c_h5)); s_h10.append(np.mean(c_h10))
            results.append((
                np.mean(s_mses), s_mses[0], np.mean(s_maes), np.mean(s_rs),
                np.mean(s_h5), np.mean(s_h10), name, dim, model_name, orig_cond
            ))
    results.sort(key=lambda x: x[0])
    print("TOP 25 BY 4-SEED MACRO MSE:")
    for row in results[:25]:
        m4, m0, mae4, r4, h5, h10, name, dim, mname, oc = row
        print(
            f"  {name:20s} d={dim:3d} {mname:10s} | "
            f"4S-MSE={m4:6.2f} ORIG={m0:6.2f} (EO1={oc['EO1']:5.1f} EO2={oc['EO2']:5.1f} NS={oc['NS']:5.1f} SD={oc['SD']:5.1f}) | "
            f"MAE={mae4:5.2f} r={r4:+.3f} H5={h5*100:5.1f}% H10={h10*100:5.1f}%"
        )
    print("\nTOP 15 BY 4-SEED PEARSON r:")
    results_r = sorted(results, key=lambda x: -x[3])
    for row in results_r[:15]:
        m4, m0, mae4, r4, h5, h10, name, dim, mname, oc = row
        print(
            f"  {name:20s} d={dim:3d} {mname:10s} | "
            f"r={r4:+.3f} 4S-MSE={m4:6.2f} ORIG={m0:6.2f} (EO1={oc['EO1']:5.1f} EO2={oc['EO2']:5.1f} NS={oc['NS']:5.1f} SD={oc['SD']:5.1f})"
        )


def main():
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    ch = inspect_structure(rows_by_ep)
    groups, lr_pairs, idx = build_channel_groups(ch)
    fsets = build_feature_sets(rows_by_ep, groups, lr_pairs, idx)
    benchmark(rows_by_ep, fsets, prior)


if __name__ == "__main__":
    main()
