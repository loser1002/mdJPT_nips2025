"""Test 60-channel MLLA spatial moment blocks, subject-wise scalp normalization (topography),
centered RBF kernel, cross-condition/cross-dataset joint training, and fusion with MLLA band-response."""
import json
import sys
from pathlib import Path

import numpy as np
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


def load_all(rows_by_ep):
    store = {}
    for ep, ds, rows in rows_by_ep:
        moms, grams, banks = [], [], []
        for r in rows:
            st = stem_for(ds, ep, r)
            moms.append(np.load(ADAPTER / "mlla_transfer/moments" / f"{st}.npy").astype(np.float64))
            grams.append(np.load(ADAPTER / "band_response/cache" / f"{st}.npy").astype(np.float64))
            with np.load(ADAPTER / "cache" / f"{st}.npz", allow_pickle=False) as z:
                o, m = z["output"].astype(np.float64), z["mass"].astype(np.float64)
            w = m / m.sum(axis=0, keepdims=True).clip(1e-12)
            banks.append((o * w[:, None, :]).mean(axis=-1).ravel())
        moms = np.asarray(moms)  # (N, 60, 160) -> (N, 60, 5, 32)
        m5 = moms.reshape(len(rows), 60, 5, 32)
        ch_mean = m5.mean(axis=-1)  # (N, 60, 5)
        ch_std = m5.std(axis=-1)    # (N, 60, 5)
        # Subject-wise scalp topography normalization (remove per-subject global baseline across 60 channels)
        ch_topo = ch_mean - ch_mean.mean(axis=1, keepdims=True)
        ch_topo_z = ch_topo / ch_topo.std(axis=1, keepdims=True).clip(1e-7)

        grams = np.asarray(grams)  # (N, 2, 3, 34, 34)
        gd = np.diagonal(grams, axis1=-2, axis2=-1)[..., :32].clip(1e-12)
        g4 = np.log(gd[:, :, 1:, :].mean(-1) / gd[:, :, :1, :].mean(-1)).reshape(len(rows), 4)
        g6 = np.c_[g4, g4[:, 0] + g4[:, 2], g4[:, 1] + g4[:, 3]]

        d = {
            "ch_raw5": ch_mean.reshape(len(rows), -1),         # 300
            "ch_topo5": ch_topo.reshape(len(rows), -1),        # 300
            "ch_topoz5": ch_topo_z.reshape(len(rows), -1),     # 300
            "ch_raw_plus_std": np.c_[ch_mean.reshape(len(rows), -1), ch_std.reshape(len(rows), -1)],  # 600
            "ch_raw_plus_topo": np.c_[ch_mean.reshape(len(rows), -1), ch_topo_z.reshape(len(rows), -1)],
            "gram_4d": g4,
            "gram_6d": g6,
            "bank_128": np.asarray(banks),
        }
        for b in range(5):
            d[f"ch_raw_b{b}"] = ch_mean[:, :, b]     # 60
            d[f"ch_topo_b{b}"] = ch_topo[:, :, b]    # 60
            d[f"ch_topoz_b{b}"] = ch_topo_z[:, :, b] # 60
        # Also test temporal-decay subset (blocks 1,2,3,4 = energy + lag1,2,3; drop block 0 mean)
        d["ch_raw_b1234"] = ch_mean[:, :, 1:].reshape(len(rows), -1)
        d["ch_topo_b1234"] = ch_topo[:, :, 1:].reshape(len(rows), -1)
        d["ch_topoz_b1234"] = ch_topo_z[:, :, 1:].reshape(len(rows), -1)
        d["ch_raw_b234"] = ch_mean[:, :, 2:].reshape(len(rows), -1)
        d["ch_topo_b234"] = ch_topo[:, :, 2:].reshape(len(rows), -1)
        store[ep] = d
    return store


def run_cv(rows_by_ep, store, prior, feat_name, mode="single", kernel="linear", alpha=500.0, gamma_scale=1.0):
    s_mses, s_maes, s_rs, s_h5, s_h10, s_acc, s_bacc = [], [], [], [], [], [], []
    orig_cond = {}
    oof_store = {}
    for seed in SEEDS:
        data = {}
        for ep, ds, rows in rows_by_ep:
            X = store[ep][feat_name]
            y = np.array([int(r["stai_s"]) for r in rows], dtype=float)
            ids = np.array([r["subject"] for r in rows])
            conds = np.array([r["condition"] for r in rows])
            folds = np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows])
            data[ep] = (X, y, ids, conds, folds)

        c_mses, c_maes, c_rs, c_h5, c_h10, c_acc, c_bacc = [], [], [], [], [], [], []
        for ep in ("EO1", "EO2", "both"):
            X, y, ids, conds, folds = data[ep]
            oof = np.zeros_like(y)
            for k in range(5):
                te = folds == k
                tr = ~te
                mx, sx = X[tr].mean(0), X[tr].std(0).clip(1e-7)
                ym, ys = y[tr].mean(), y[tr].std().clip(1e-7)
                X_parts = [(X[tr] - mx) / sx]
                y_parts = [(y[tr] - ym) / ys]
                if mode in ("within_ds", "all_ds") and ep in ("EO1", "EO2"):
                    oep = "EO2" if ep == "EO1" else "EO1"
                    Xo, yo, idso, _, fo = data[oep]
                    tro = fo != k
                    assert set(ids[te]).isdisjoint(idso[tro])
                    mxo, sxo = Xo[tro].mean(0), Xo[tro].std(0).clip(1e-7)
                    ymo, yso = yo[tro].mean(), yo[tro].std().clip(1e-7)
                    X_parts.append((Xo[tro] - mxo) / sxo)
                    y_parts.append((yo[tro] - ymo) / yso)
                if mode == "all_ds":
                    oeps = ("both",) if ep in ("EO1", "EO2") else ("EO1", "EO2")
                    for oep in oeps:
                        Xo, yo, idso, _, fo = data[oep]
                        tro = fo != k
                        mxo, sxo = Xo[tro].mean(0), Xo[tro].std(0).clip(1e-7)
                        ymo, yso = yo[tro].mean(), yo[tro].std().clip(1e-7)
                        X_parts.append((Xo[tro] - mxo) / sxo)
                        y_parts.append((yo[tro] - ymo) / yso)

                Xtr = np.vstack(X_parts)
                ytr = np.concatenate(y_parts)
                Xte = (X[te] - mx) / sx
                if kernel == "linear":
                    pred_z = Ridge(alpha=alpha).fit(Xtr, ytr).predict(Xte)
                else:
                    gamma = gamma_scale / max(1, Xtr.shape[1])
                    pred_z = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(Xtr, ytr).predict(Xte)
                oof[te] = ym + ys * pred_z

            oof_store[(seed, ep)] = (y, oof, conds)
            if ep == "both":
                for c in ("NS", "SD"):
                    m = eval_oof(y[conds == c], oof[conds == c])
                    c_mses.append(m["mse"]); c_maes.append(m["mae"]); c_rs.append(m["r"])
                    c_h5.append(m["hit5"]); c_h10.append(m["hit10"]); c_acc.append(m["acc"]); c_bacc.append(m["bacc"])
                    if seed == "original":
                        orig_cond[c] = m["mse"]
            else:
                m = eval_oof(y, oof)
                c_mses.append(m["mse"]); c_maes.append(m["mae"]); c_rs.append(m["r"])
                c_h5.append(m["hit5"]); c_h10.append(m["hit10"]); c_acc.append(m["acc"]); c_bacc.append(m["bacc"])
                if seed == "original":
                    orig_cond[ep] = m["mse"]
        s_mses.append(np.mean(c_mses)); s_maes.append(np.mean(c_maes)); s_rs.append(np.mean(c_rs))
        s_h5.append(np.mean(c_h5)); s_h10.append(np.mean(c_h10)); s_acc.append(np.mean(c_acc)); s_bacc.append(np.mean(c_bacc))
    return dict(
        mse4=float(np.mean(s_mses)), mse0=float(s_mses[0]), mae4=float(np.mean(s_maes)), mae0=float(s_maes[0]),
        r4=float(np.mean(s_rs)), r0=float(s_rs[0]), h5_4=float(np.mean(s_h5)), h10_4=float(np.mean(s_h10)),
        acc4=float(np.mean(s_acc)), bacc4=float(np.mean(s_bacc)), orig_cond=orig_cond, oof=oof_store
    )


def main():
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    store = load_all(rows_by_ep)

    print("=== 1. SINGLE-BRANCH SCAN (60-ch MLLA moments raw vs topo vs kernel vs pooled) ===")
    rows_res = []
    for fname in store["EO1"].keys():
        d = store["EO1"][fname].shape[1]
        for mode in ("single", "within_ds", "all_ds"):
            # linear
            for alpha in ([10.0, 50.0, 200.0] if d <= 10 else [200.0, 1000.0, 3000.0]):
                res = run_cv(rows_by_ep, store, prior, fname, mode=mode, kernel="linear", alpha=alpha)
                rows_res.append((res["mse4"], res["mse0"], res["r4"], f"{fname} | {mode:9s} | lin a={alpha:.0f}", res))
            # centered RBF
            for alpha in (1.0, 5.0, 20.0):
                res = run_cv(rows_by_ep, store, prior, fname, mode=mode, kernel="rbf", alpha=alpha, gamma_scale=1.0)
                rows_res.append((res["mse4"], res["mse0"], res["r4"], f"{fname} | {mode:9s} | rbf a={alpha:.0f}", res))

    rows_res.sort(key=lambda x: x[0])
    print("TOP 25 BY 4-SEED MACRO MSE:")
    for m4, m0, r4, tag, res in rows_res[:25]:
        oc = res["orig_cond"]
        print(
            f"  {tag:44s} | 4S-MSE={m4:6.2f} ORIG={m0:6.2f} "
            f"(EO1={oc['EO1']:5.1f} EO2={oc['EO2']:5.1f} NS={oc['NS']:5.1f} SD={oc['SD']:5.1f}) | "
            f"MAE4={res['mae4']:5.2f} r4={r4:+.3f} H5={res['h5_4']*100:5.1f}% H10={res['h10_4']*100:5.1f}%"
        )

    print("\nTOP 15 BY 4-SEED PEARSON r:")
    for m4, m0, r4, tag, res in sorted(rows_res, key=lambda x: -x[2])[:15]:
        oc = res["orig_cond"]
        print(
            f"  {tag:44s} | r4={r4:+.3f} 4S-MSE={m4:6.2f} ORIG={m0:6.2f} "
            f"(EO1={oc['EO1']:5.1f} EO2={oc['EO2']:5.1f} NS={oc['NS']:5.1f} SD={oc['SD']:5.1f})"
        )

    # Quick check of multi-branch fusion (top spatial-moment model + gram_4d / gram_6d)
    print("\n=== 2. MULTI-BRANCH FUSION CHECK (Spatial MLLA + Band-Response MLLA) ===")
    best_mom_res = rows_res[0][4]
    print("Best single branch:", rows_res[0][3])
    # Also get best gram_6d and best ch_topoz5
    gram_candidates = [x for x in rows_res if x[3].startswith("gram_")]
    gram_candidates.sort(key=lambda x: x[0])
    best_gram_res = gram_candidates[0][4]
    print("Best gram branch:  ", gram_candidates[0][3], f"4S-MSE={gram_candidates[0][0]:.2f}, r4={gram_candidates[0][2]:+.3f}")

    for w_g in (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0):
        s_mses, s_maes, s_rs, s_h5, s_h10, s_acc, s_bacc = [], [], [], [], [], [], []
        orig_cond = {}
        for seed in SEEDS:
            cm = []
            for ep in ("EO1", "EO2", "both"):
                y, p1, conds = best_mom_res["oof"][(seed, ep)]
                _, p2, _ = best_gram_res["oof"][(seed, ep)]
                p = (1.0 - w_g) * p1 + w_g * p2
                if ep == "both":
                    for c in ("NS", "SD"):
                        m = eval_oof(y[conds == c], p[conds == c])
                        cm.append(m)
                        if seed == "original":
                            orig_cond[c] = m["mse"]
                else:
                    m = eval_oof(y, p)
                    cm.append(m)
                    if seed == "original":
                        orig_cond[ep] = m["mse"]
            s_mses.append(np.mean([x["mse"] for x in cm]))
            s_maes.append(np.mean([x["mae"] for x in cm]))
            s_rs.append(np.mean([x["r"] for x in cm]))
            s_h5.append(np.mean([x["hit5"] for x in cm]))
            s_h10.append(np.mean([x["hit10"] for x in cm]))
            s_acc.append(np.mean([x["acc"] for x in cm]))
            s_bacc.append(np.mean([x["bacc"] for x in cm]))
        print(
            f"  w_gram={w_g:.2f} | 4S-MSE={np.mean(s_mses):6.2f} ORIG={s_mses[0]:6.2f} "
            f"(EO1={orig_cond['EO1']:5.1f} EO2={orig_cond['EO2']:5.1f} NS={orig_cond['NS']:5.1f} SD={orig_cond['SD']:5.1f}) | "
            f"MAE4={np.mean(s_maes):5.2f} r4={np.mean(s_rs):+.3f} H5={np.mean(s_h5)*100:5.1f}% H10={np.mean(s_h10)*100:5.1f}% "
            f"ACC={np.mean(s_acc)*100:5.1f}% BACC={np.mean(s_bacc)*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
