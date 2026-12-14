"""Step 1 diagnostic: exact baseline summary + leak-free signal probe of all pure-mdJPT caches."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
ADAPTER = ROOT / "mdjpt_attention_adapter_2026-12-02"
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
PREV = ROOT / "mdjpt_tolerance_hit_2026-12-03"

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


def eval_preds(y, p_cont, round_int=True):
    p = np.clip(np.floor(p_cont + 0.5), 20, 80).astype(int) if round_int else p_cont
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


def summarize_baselines():
    res = json.loads((JOINT / "results.json").read_text(encoding="utf8"))
    print("=== BASELINE REFERENCE (macro over EO1, EO2, NS, SD) ===")
    for name in ("mean", "ridge", "previous", "joint", "class_priority"):
        orig = res["original"]["macro"][name]
        all4 = {
            k: float(np.mean([res[s]["macro"][name][k] for s in SEEDS]))
            for k in ("mse", "mae", "hit5", "hit10", "accuracy", "balanced")
        }
        print(
            f"{name:15s} | ORIG: MSE={orig['mse']:6.2f} MAE={orig['mae']:5.2f} "
            f"H5={orig['hit5']*100:5.2f}% H10={orig['hit10']*100:5.2f}% "
            f"ACC={orig['accuracy']*100:5.2f}% BACC={orig['balanced']*100:5.2f}% || "
            f"4-SEED: MSE={all4['mse']:6.2f} MAE={all4['mae']:5.2f} "
            f"H5={all4['hit5']*100:5.2f}% H10={all4['hit10']*100:5.2f}% "
            f"ACC={all4['accuracy']*100:5.2f}% BACC={all4['balanced']*100:5.2f}%"
        )
    print("\n=== PER-CONDITION class_priority vs mean/ridge (original / 4-seed MSE) ===")
    for cond in CONDS:
        parts = []
        for name in ("mean", "ridge", "class_priority"):
            o_mse = res["original"][cond][name]["mse"]
            a_mse = np.mean([res[s][cond][name]["mse"] for s in SEEDS])
            a_bacc = np.mean([res[s][cond][name]["balanced"] for s in SEEDS]) * 100
            parts.append(f"{name}={o_mse:.1f}/{a_mse:.1f}(bacc {a_bacc:.1f}%)")
        print(f"  {cond:4s}: " + " | ".join(parts))


def extract_all_features(rows_by_ep):
    """Extract purely mdJPT-derived candidate feature blocks for every record."""
    feats = {}
    for ep, ds, rows in rows_by_ep:
        f_bank_mean = []
        f_bank_std = []
        f_mass_ent = []
        f_gram_diag_ratio = []
        f_gram_full_logratio = []
        f_gram_eig = []
        f_native_tok_stats = []
        f_mlla_moments = []

        for r in rows:
            st = stem_for(ds, ep, r)
            # 1. cache/{st}.npz: output (4, 32, 198), mass (4, 198)
            with np.load(ADAPTER / "cache" / f"{st}.npz", allow_pickle=False) as z:
                o = z["output"].astype(np.float64)  # (4, 32, T)
                m = z["mass"].astype(np.float64)    # (4, T)
            w = m / m.sum(axis=0, keepdims=True).clip(1e-12)
            # weighted mean & std across time
            ow = o * w[:, None, :]  # (4, 32, T)
            f_bank_mean.append(ow.mean(axis=-1).ravel())  # 128
            f_bank_std.append(np.concatenate([o.std(axis=-1).ravel(), ow.std(axis=-1).ravel()]))  # 256
            # mass distribution stats
            p_m = m / m.sum(axis=-1, keepdims=True).clip(1e-12)
            ent = -(p_m * np.log(p_m.clip(1e-12))).sum(axis=-1)
            f_mass_ent.append(np.concatenate([m.mean(-1), m.std(-1), ent]))  # 12

            # 2. band_response/cache/{st}.npy: (2, 3, 34, 34)
            gram = np.load(ADAPTER / "band_response/cache" / f"{st}.npy").astype(np.float64)
            diag = np.diagonal(gram, axis1=-2, axis2=-1).clip(1e-12)  # (2, 3, 34)
            # per-filter log ratio (band 1 / band 0, band 2 / band 0) for all 34 filters!
            lr_diag = np.log(diag[:, 1:, :] / diag[:, :1, :]).ravel()  # 2*2*34 = 136
            f_gram_diag_ratio.append(lr_diag)

            # Log-Euclidean whitened band ratio: log(G0^-1/2 G_b G0^-1/2) eigenvalues & trace/logdet
            eig_feats = []
            tri_feats = []
            for reg in range(2):
                g0 = gram[reg, 0]
                g0 = 0.5 * (g0 + g0.T) + 1e-6 * np.eye(34)
                evals0, evecs0 = np.linalg.eigh(g0)
                evals0 = np.clip(evals0, 1e-8, None)
                inv_sqrt0 = (evecs0 / np.sqrt(evals0)) @ evecs0.T
                for b in (1, 2):
                    gb = gram[reg, b]
                    gb = 0.5 * (gb + gb.T) + 1e-6 * np.eye(34)
                    w_mat = inv_sqrt0 @ gb @ inv_sqrt0
                    w_mat = 0.5 * (w_mat + w_mat.T)
                    ev, vec = np.linalg.eigh(w_mat)
                    log_ev = np.log(np.clip(ev, 1e-8, None))
                    eig_feats.append(np.r_[log_ev.mean(), log_ev.std(), np.percentile(log_ev, [10, 25, 50, 75, 90]), log_ev[-4:], log_ev[:4]])
                    log_m = (vec * log_ev) @ vec.T
                    # upper triangle summary (diag + off-diag norm)
                    iu = np.triu_indices(34, k=1)
                    tri_feats.append(np.r_[np.diag(log_m), log_m[iu].mean(), log_m[iu].std(), np.linalg.norm(log_m[iu])])
            f_gram_eig.append(np.concatenate(eig_feats))  # 2*2*15 = 60
            f_gram_full_logratio.append(np.concatenate(tri_feats))  # 2*2*37 = 148

            # 3. native_mlla/cache/{st}.npz: tokens (2, 2, 99, 34)
            with np.load(ADAPTER / "native_mlla/cache" / f"{st}.npz", allow_pickle=False) as nz:
                tok = nz["tokens"].astype(np.float64)  # (2, 2, T, 34)
            # mean, std, log-energy across time
            t_mean = tok.mean(axis=2).ravel()
            t_std = tok.std(axis=2).ravel()
            t_lenergy = np.log((tok ** 2).mean(axis=2).clip(1e-12)).ravel()
            # difference between the two views/regions
            t_diff = np.log((tok[:, 1] ** 2).mean(axis=1).clip(1e-12) / (tok[:, 0] ** 2).mean(axis=1).clip(1e-12)).ravel()
            f_native_tok_stats.append(np.concatenate([t_mean, t_std, t_lenergy, t_diff]))

            # 4. mlla_transfer/moments/{st}.npy: (60, 160)
            mom = np.load(ADAPTER / "mlla_transfer/moments" / f"{st}.npy").astype(np.float64)
            # regional averages: frontal (first 20), central (20:40), posterior (40:60) + global mean/std
            m_feat = np.concatenate([
                mom.mean(axis=0),
                mom.std(axis=0),
                mom[:20].mean(axis=0) - mom[40:].mean(axis=0),
            ])
            f_mlla_moments.append(m_feat)

        feats[ep] = dict(
            bank_mean=np.asarray(f_bank_mean),
            bank_std=np.asarray(f_bank_std),
            mass_ent=np.asarray(f_mass_ent),
            gram_diag_ratio=np.asarray(f_gram_diag_ratio),
            gram_eig=np.asarray(f_gram_eig),
            gram_logm=np.asarray(f_gram_full_logratio),
            native_tok=np.asarray(f_native_tok_stats),
            mlla_moments=np.asarray(f_mlla_moments),
        )
    return feats


def run_probes(rows_by_ep, feats, prior):
    print("\n=== PURE-mdJPT FEATURE SIGNAL PROBE (OOF Ridge alpha=100, macro 4-seed MSE / r) ===")
    feat_names = list(feats["EO1"].keys())
    for fname in feat_names:
        for alpha in (10.0, 100.0, 1000.0):
            seed_mses, seed_rs = [], []
            orig_mses = {}
            for seed in SEEDS:
                cond_mses, cond_rs = [], []
                for ep, ds, rows in rows_by_ep:
                    X = feats[ep][fname]
                    y = np.array([int(r["stai_s"]) for r in rows], dtype=float)
                    ids = np.array([r["subject"] for r in rows])
                    conds = np.array([r["condition"] for r in rows])
                    folds = np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows])
                    oof = np.zeros_like(y)
                    for k in range(5):
                        te = folds == k
                        tr = ~te
                        assert set(ids[te]).isdisjoint(ids[tr])
                        mu_x = X[tr].mean(0)
                        sd_x = X[tr].std(0).clip(1e-7)
                        Xtr = (X[tr] - mu_x) / sd_x
                        Xte = (X[te] - mu_x) / sd_x
                        reg = Ridge(alpha=alpha).fit(Xtr, y[tr])
                        oof[te] = reg.predict(Xte)
                    if ep == "both":
                        for c in ("NS", "SD"):
                            mask = conds == c
                            m = eval_preds(y[mask], oof[mask])
                            cond_mses.append(m["mse"])
                            cond_rs.append(m["r"])
                            if seed == "original":
                                orig_mses[c] = m["mse"]
                    else:
                        m = eval_preds(y, oof)
                        cond_mses.append(m["mse"])
                        cond_rs.append(m["r"])
                        if seed == "original":
                            orig_mses[ep] = m["mse"]
                seed_mses.append(np.mean(cond_mses))
                seed_rs.append(np.mean(cond_rs))
            if alpha == 100.0 or seed_mses[0] < 81.5 or np.mean(seed_mses) < 84.0:
                print(
                    f"  {fname:16s} (d={feats['EO1'][fname].shape[1]:3d}, a={alpha:6.1f}) | "
                    f"ORIG={seed_mses[0]:6.2f} (EO1={orig_mses['EO1']:5.1f} EO2={orig_mses['EO2']:5.1f} "
                    f"NS={orig_mses['NS']:5.1f} SD={orig_mses['SD']:5.1f}) | "
                    f"4-SEED MSE={np.mean(seed_mses):6.2f}, r={np.mean(seed_rs):+.3f}"
                )

    print("\n=== CROSS-DATASET / CROSS-CONDITION POOLED TRAINING PROBE (strictly leak-free fold k) ===")
    for fname in ("gram_diag_ratio", "gram_eig", "gram_logm", "native_tok", "mlla_moments", "bank_mean"):
        for mode in ("within_ds_joint", "all_ds_joint_z"):
            for alpha in (100.0, 500.0):
                seed_mses, seed_rs = [], []
                orig_mses = {}
                for seed in SEEDS:
                    # Assemble per-endpoint arrays
                    data = {}
                    for ep, ds, rows in rows_by_ep:
                        X = feats[ep][fname]
                        y = np.array([int(r["stai_s"]) for r in rows], dtype=float)
                        ids = np.array([r["subject"] for r in rows])
                        conds = np.array([r["condition"] for r in rows])
                        folds = np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows])
                        data[ep] = (X, y, ids, conds, folds)

                    cond_mses, cond_rs = [], []
                    for ep in ("EO1", "EO2", "both"):
                        X, y, ids, conds, folds = data[ep]
                        oof = np.zeros_like(y)
                        for k in range(5):
                            te = folds == k
                            tr = ~te
                            # Build training set
                            X_parts, y_parts = [], []
                            # Always standardize each domain using ONLY its own training fold!
                            mu_main, sd_main = X[tr].mean(0), X[tr].std(0).clip(1e-7)
                            ym_main, ys_main = y[tr].mean(), y[tr].std().clip(1e-7)
                            X_parts.append((X[tr] - mu_main) / sd_main)
                            y_parts.append((y[tr] - ym_main) / ys_main)

                            if mode in ("within_ds_joint", "all_ds_joint_z") and ep in ("EO1", "EO2"):
                                other_ep = "EO2" if ep == "EO1" else "EO1"
                                Xo, yo, idso, _, foldso = data[other_ep]
                                tro = foldso != k
                                assert set(ids[te]).isdisjoint(idso[tro])
                                mu_o, sd_o = Xo[tro].mean(0), Xo[tro].std(0).clip(1e-7)
                                ym_o, ys_o = yo[tro].mean(), yo[tro].std().clip(1e-7)
                                X_parts.append((Xo[tro] - mu_o) / sd_o)
                                y_parts.append((yo[tro] - ym_o) / ys_o)

                            if mode == "all_ds_joint_z":
                                # Add the OTHER dataset's training fold (disjoint subjects)
                                other_eps = ("both",) if ep in ("EO1", "EO2") else ("EO1", "EO2")
                                for oep in other_eps:
                                    Xo, yo, idso, _, foldso = data[oep]
                                    tro = foldso != k
                                    mu_o, sd_o = Xo[tro].mean(0), Xo[tro].std(0).clip(1e-7)
                                    ym_o, ys_o = yo[tro].mean(), yo[tro].std().clip(1e-7)
                                    X_parts.append((Xo[tro] - mu_o) / sd_o)
                                    y_parts.append((yo[tro] - ym_o) / ys_o)

                            Xtr_all = np.vstack(X_parts)
                            ytr_all = np.concatenate(y_parts)
                            Xte = (X[te] - mu_main) / sd_main
                            reg = Ridge(alpha=alpha).fit(Xtr_all, ytr_all)
                            oof[te] = ym_main + ys_main * reg.predict(Xte)

                        if ep == "both":
                            for c in ("NS", "SD"):
                                mask = conds == c
                                m = eval_preds(y[mask], oof[mask])
                                cond_mses.append(m["mse"])
                                cond_rs.append(m["r"])
                                if seed == "original":
                                    orig_mses[c] = m["mse"]
                        else:
                            m = eval_preds(y, oof)
                            cond_mses.append(m["mse"])
                            cond_rs.append(m["r"])
                            if seed == "original":
                                orig_mses[ep] = m["mse"]
                    seed_mses.append(np.mean(cond_mses))
                    seed_rs.append(np.mean(cond_rs))
                print(
                    f"  {fname:16s} {mode:16s} a={alpha:5.0f} | "
                    f"ORIG={seed_mses[0]:6.2f} (EO1={orig_mses['EO1']:5.1f} EO2={orig_mses['EO2']:5.1f} "
                    f"NS={orig_mses['NS']:5.1f} SD={orig_mses['SD']:5.1f}) | "
                    f"4-SEED MSE={np.mean(seed_mses):6.2f}, r={np.mean(seed_rs):+.3f}"
                )


def main():
    summarize_baselines()
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    feats = extract_all_features(rows_by_ep)
    run_probes(rows_by_ep, feats, prior)


if __name__ == "__main__":
    main()
