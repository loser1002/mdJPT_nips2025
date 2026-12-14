"""Step 2 (v4): Test LDS / tail-weighted imbalanced regression, Class-2 AUROC across pure-mdJPT features,
and inner-CV slope de-shrinkage — strictly leak-free, single-EEG inference, both within_ds & cross_ds tracks."""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
ADAPTER = ROOT / "mdjpt_attention_adapter_2026-12-02"
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"

sys.path.insert(0, str(JOINT))
sys.path.insert(0, str(V3))
import train as joint
import train_v3 as v3

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")


def lds_weights(y_tr, beta=0.5, bw=4.0):
    """Label Distribution Smoothing (Yang et al., ICML 2021) sample weights strictly from training labels."""
    if beta <= 0.0:
        return np.ones(len(y_tr), dtype=float)
    # Smooth Gaussian KDE of training target distribution
    diff = (y_tr[:, None] - y_tr[None, :]) / bw
    dens = np.exp(-0.5 * diff ** 2).mean(axis=1).clip(1e-6)
    w = dens ** (-beta)
    return w / w.mean()


def tail_weights(y_tr, gamma=0.5):
    """Smooth upper-tail emphasis for mid/high anxiety (y >= 45 and y >= 53)."""
    if gamma <= 0.0:
        return np.ones(len(y_tr), dtype=float)
    z = (y_tr - y_tr.mean()) / max(1e-6, y_tr.std())
    w = 1.0 + gamma * np.maximum(0.0, z) ** 1.5
    return w / w.mean()


def load_extended_tensors(rows_by_ep):
    """Load v3 tensors plus candidate Class-2-sensitive pure-mdJPT features (frontal asym, gram_eig, bank_iqr)."""
    data = v3.load_domain_tensors(rows_by_ep)
    # Channel names for LR homologous pairs
    first_ep, first_ds, first_rows = rows_by_ep[0]
    st0 = v3.stem_for(first_ds, first_ep, first_rows[0])
    ch = [str(x).upper() for x in np.load(ADAPTER / "cache" / f"{st0}.npz", allow_pickle=False)["channels"]]
    idx = {c: i for i, c in enumerate(ch)}
    lr_pairs = []
    for i, c in enumerate(ch):
        if c[-1].isdigit() and int(c[-1]) % 2 == 1:
            mate = c[:-1] + str(int(c[-1]) + 1)
            if mate in idx:
                lr_pairs.append((i, idx[mate]))
    l_idx = [p[0] for p in lr_pairs]
    r_idx = [p[1] for p in lr_pairs]

    for ep, ds, rows in rows_by_ep:
        m5_list, geig_list, bank_iqr_list, asym_list = [], [], [], []
        for r in rows:
            st = v3.stem_for(ds, ep, r)
            mom = np.load(ADAPTER / "mlla_transfer/moments" / f"{st}.npy").astype(np.float64).reshape(60, 5, 32)
            ch_m = mom.mean(axis=-1)  # (60, 5)
            # 26 homologous LR asymmetry pairs x 5 blocks = 130 dims
            asym_list.append((ch_m[r_idx, :] - ch_m[l_idx, :]).ravel())
            # Also std across 32 filters per channel for block 4 & block 2
            m5_list.append(mom)

            gram = np.load(ADAPTER / "band_response/cache" / f"{st}.npy").astype(np.float64)
            ev_row = []
            for reg in range(2):
                g0 = 0.5 * (gram[reg, 0] + gram[reg, 0].T) + 1e-6 * np.eye(34)
                e0, v0 = np.linalg.eigh(g0)
                inv_s = (v0 / np.sqrt(np.clip(e0, 1e-8, None))) @ v0.T
                for b in (1, 2):
                    gb = 0.5 * (gram[reg, b] + gram[reg, b].T) + 1e-6 * np.eye(34)
                    wm = inv_s @ gb @ inv_s
                    ev = np.log(np.clip(np.linalg.eigvalsh(0.5 * (wm + wm.T)), 1e-8, None))
                    ev_row.extend([ev.mean(), ev.std(), np.percentile(ev, 25), np.percentile(ev, 75), ev[-1], ev[0]])
            geig_list.append(ev_row)

            with np.load(ADAPTER / "cache" / f"{st}.npz", allow_pickle=False) as z:
                o = z["output"].astype(np.float64)
            q75, q25 = np.percentile(o, [75, 25], axis=-1)
            bank_iqr_list.append((q75 - q25).ravel())

        data[ep]["b_asym"] = np.asarray(asym_list)         # (N, 130)
        data[ep]["b_geig"] = np.asarray(geig_list)         # (N, 24)
        data[ep]["b_bank_iqr"] = np.asarray(bank_iqr_list) # (N, 128)
        # Compact channel-energy + decay-slope feature (block 4 - block 2 = decay rate across 60 ch!)
        m5_arr = np.asarray(m5_list).mean(axis=-1)         # (N, 60, 5)
        data[ep]["b_decay_slope"] = (m5_arr[:, :, 4] - m5_arr[:, :, 2])  # (N, 60)
    return data


def fit_branch_weighted(data, folds_by_ep, target_ep, k, feat_key, mode="all_ds", kernel="linear", alpha=500.0, w_scheme="none", w_param=0.0):
    td = data[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te

    def z_tr(ep):
        d = data[ep]
        m = folds_by_ep[ep] != k
        X, y = d[feat_key], d["y"]
        mx, sx = X[m].mean(0), X[m].std(0).clip(1e-7)
        ym, ys = y[m].mean(), y[m].std().clip(1e-7)
        if w_scheme == "lds":
            sw = lds_weights(y[m], beta=w_param)
        elif w_scheme == "tail":
            sw = tail_weights(y[m], gamma=w_param)
        else:
            sw = np.ones(m.sum(), dtype=float)
        return (X[m] - mx) / sx, (y[m] - ym) / ys, (X - mx) / sx, ym, ys, sw

    Xtr_m, ytr_m, Xall_m, ym_m, ys_m, sw_m = z_tr(target_ep)
    X_parts, y_parts, w_parts = [Xtr_m], [ytr_m], [sw_m]

    if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
        oep = "EO2" if target_ep == "EO1" else "EO1"
        assert set(td["ids"][te]).isdisjoint(data[oep]["ids"][folds_by_ep[oep] != k])
        Xo, yo, _, _, _, swo = z_tr(oep)
        X_parts.append(Xo); y_parts.append(yo); w_parts.append(swo)

    if mode == "all_ds":
        oeps = ("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2")
        for oep in oeps:
            Xo, yo, _, _, _, swo = z_tr(oep)
            X_parts.append(Xo); y_parts.append(yo)
            w_parts.append(swo * (0.75 if target_ep == "both" else 1.0))

    Xtr = np.vstack(X_parts)
    ytr = np.concatenate(y_parts)
    wtr = np.concatenate(w_parts)

    if kernel == "linear":
        reg = Ridge(alpha=alpha).fit(Xtr, ytr, sample_weight=wtr)
    else:
        gamma = 1.0 / max(1, Xtr.shape[1])
        reg = KernelRidge(alpha=alpha, kernel="rbf", gamma=gamma).fit(Xtr, ytr, sample_weight=wtr)
    pred_all_z = reg.predict(Xall_m)
    return pred_all_z[tr], pred_all_z[te], ym_m, ys_m


def fit_c2_probe(data, folds_by_ep, target_ep, k, feat_key, mode="all_ds", C=0.05):
    """Direct binary logistic probe for high anxiety (y >= 53 or top-15% z > 1.0) strictly on training folds."""
    td = data[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te

    def z_tr(ep):
        d = data[ep]
        m = folds_by_ep[ep] != k
        X, y = d[feat_key], d["y"]
        mx, sx = X[m].mean(0), X[m].std(0).clip(1e-7)
        # Use exact Class 2 label (y >= 53)
        yc = (y[m] >= 53).astype(int)
        return (X[m] - mx) / sx, yc, (X - mx) / sx

    Xtr_m, ytr_m, Xall_m = z_tr(target_ep)
    X_parts, y_parts = [Xtr_m], [ytr_m]

    if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
        oep = "EO2" if target_ep == "EO1" else "EO1"
        assert set(td["ids"][te]).isdisjoint(data[oep]["ids"][folds_by_ep[oep] != k])
        Xo, yo, _ = z_tr(oep)
        X_parts.append(Xo); y_parts.append(yo)

    if mode == "all_ds":
        oeps = ("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2")
        for oep in oeps:
            Xo, yo, _ = z_tr(oep)
            X_parts.append(Xo); y_parts.append(yo)

    Xtr = np.vstack(X_parts)
    ytr = np.concatenate(y_parts)
    if ytr.sum() < 2:
        return np.zeros(tr.sum()), np.zeros(te.sum())
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=500).fit(Xtr, ytr)
    scores = clf.decision_function(Xall_m)
    return scores[tr], scores[te]


def main():
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    data = load_extended_tensors(rows_by_ep)

    print("=== 1. CLASS-2 (y>=53) & CLASS>=1 OOF AUROC SCAN ACROSS PURE-mdJPT FEATURES (4-seed macro) ===")
    candidates = [
        ("b_gram", "all_ds", "linear", 80.0),
        ("b_geig", "all_ds", "linear", 200.0),
        ("b_mom_b4", "all_ds", "linear", 800.0),
        ("b_mom_topo_b2", "all_ds", "linear", 300.0),
        ("b_mom_all", "within_ds", "linear", 1500.0),
        ("b_asym", "all_ds", "linear", 800.0),
        ("b_asym", "within_ds", "linear", 800.0),
        ("b_decay_slope", "all_ds", "linear", 500.0),
        ("b_bank0", "within_ds", "rbf", 1.5),
        ("b_bank_iqr", "all_ds", "linear", 800.0),
    ]
    for fkey, mode, kern, alpha in candidates:
        a1_all, a2_all, a2_eo, mses = [], [], [], []
        for seed in SEEDS:
            folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
            c_a1, c_a2, c_mse = [], [], []
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                y, folds, conds = td["y"], folds_by_ep[ep], td["conds"]
                oof = np.zeros(len(y))
                for k in range(5):
                    te = folds == k
                    _, pte, ym, ys = fit_branch_weighted(data, folds_by_ep, ep, k, fkey, mode=mode, kernel=kern, alpha=alpha)
                    oof[te] = ym + ys * pte
                for c in (("NS", "SD") if ep == "both" else (ep,)):
                    m = conds == c
                    cc = joint.classes(y[m])
                    c_a1.append(roc_auc_score((cc >= 1).astype(int), oof[m]))
                    a2 = roc_auc_score((cc == 2).astype(int), oof[m])
                    c_a2.append(a2)
                    if c in ("EO1", "EO2", "SD"):
                        a2_eo.append(a2)
                    c_mse.append(((y[m] - oof[m]) ** 2).mean())
            a1_all.append(np.mean(c_a1)); a2_all.append(np.mean(c_a2)); mses.append(np.mean(c_mse))
        print(
            f"  {fkey:15s} ({mode:9s} {kern:6s}) | 4S-MSE={np.mean(mses):6.2f} | "
            f"AUROC(c>=1)={np.mean(a1_all):.3f} | AUROC(c==2 all4)={np.mean(a2_all):.3f} | AUROC(c==2 EO1/EO2/SD)={np.mean(a2_eo):.3f}"
        )

    print("\n=== 2. DIRECT CLASS-2 (y>=53) BINARY CLASSIFIER PROBE (cross_ds, 4-seed) ===")
    for fkey in ("b_gram", "b_geig", "b_mom_b4", "b_mom_topo_b2", "b_mom_all", "b_asym", "b_decay_slope", "b_bank0"):
        for C in (0.01, 0.05):
            a2_all, a2_eo, a1_all = [], [], []
            for seed in SEEDS:
                folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
                for ep in ("EO1", "EO2", "both"):
                    td = data[ep]
                    y, folds, conds = td["y"], folds_by_ep[ep], td["conds"]
                    oof = np.zeros(len(y))
                    for k in range(5):
                        te = folds == k
                        _, ste = fit_c2_probe(data, folds_by_ep, ep, k, fkey, mode="all_ds", C=C)
                        oof[te] = ste
                    for c in (("NS", "SD") if ep == "both" else (ep,)):
                        m = conds == c
                        cc = joint.classes(y[m])
                        a1_all.append(roc_auc_score((cc >= 1).astype(int), oof[m]))
                        a2 = roc_auc_score((cc == 2).astype(int), oof[m])
                        a2_all.append(a2)
                        if c in ("EO1", "EO2", "SD"):
                            a2_eo.append(a2)
            print(f"  C2-LR {fkey:15s} C={C:.2f} | AUROC(c>=1)={np.mean(a1_all):.3f} | AUROC(c==2 all4)={np.mean(a2_all):.3f} | AUROC(c==2 EO1/EO2/SD)={np.mean(a2_eo):.3f}")

    print("\n=== 3. IMBALANCED REGRESSION (LDS vs TAIL WEIGHTING) ON MULTI-BRANCH mdJPT (4-seed) ===")
    for track in ("within_ds", "cross_ds"):
        mode = "within_ds" if track == "within_ds" else "all_ds"
        for w_scheme, w_param in [("none", 0.0), ("lds", 0.35), ("lds", 0.65), ("lds", 1.0), ("tail", 0.5), ("tail", 1.0), ("tail", 1.5)]:
            mses, a1s, a2s, a2eos, rs = [], [], [], [], []
            for seed in SEEDS:
                folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
                c_mse, c_a1, c_a2, c_r = [], [], [], []
                for ep in ("EO1", "EO2", "both"):
                    td = data[ep]
                    y, folds, conds = td["y"], folds_by_ep[ep], td["conds"]
                    oof = np.zeros(len(y))
                    for k in range(5):
                        te = folds == k
                        _, g1_te, ym, ys = v3.fit_learnable_band_mlla(data, folds_by_ep, ep, k, mode=mode)
                        _, g2_te, _, _ = fit_branch_weighted(data, folds_by_ep, ep, k, "b_gram", mode=mode, alpha=80.0, w_scheme=w_scheme, w_param=w_param)
                        b1_te = 0.5 * g1_te + 0.5 * g2_te
                        _, m1_te, _, _ = fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_b4", mode=mode, alpha=800.0, w_scheme=w_scheme, w_param=w_param)
                        _, m2_te, _, _ = fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_topo_b2", mode=mode, alpha=300.0, w_scheme=w_scheme, w_param=w_param)
                        _, m3_te, _, _ = fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", alpha=1500.0, w_scheme=w_scheme, w_param=w_param)
                        b2_te = 0.45 * m1_te + 0.25 * m2_te + 0.30 * m3_te
                        _, b3_te, _, _ = fit_branch_weighted(data, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5, w_scheme=w_scheme, w_param=w_param)
                        f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te
                        oof[te] = ym + ys * f_te
                    for c in (("NS", "SD") if ep == "both" else (ep,)):
                        m = conds == c
                        cc = joint.classes(y[m])
                        c_mse.append(((y[m] - oof[m]) ** 2).mean())
                        c_a1.append(roc_auc_score((cc >= 1).astype(int), oof[m]))
                        a2 = roc_auc_score((cc == 2).astype(int), oof[m])
                        c_a2.append(a2)
                        if c in ("EO1", "EO2", "SD"):
                            a2eos.append(a2)
                        c_r.append(np.corrcoef(y[m], oof[m])[0, 1])
                mses.append(np.mean(c_mse)); a1s.append(np.mean(c_a1)); a2s.append(np.mean(c_a2)); rs.append(np.mean(c_r))
            print(
                f"  {track:9s} {w_scheme:4s}({w_param:4.2f}) | 4S-MSE={np.mean(mses):6.2f} r={np.mean(rs):+.3f} | "
                f"AUROC(c>=1)={np.mean(a1s):.3f} | AUROC(c==2 all4)={np.mean(a2s):.3f} | AUROC(c==2 EO1/EO2/SD)={np.mean(a2eos):.3f}"
            )


if __name__ == "__main__":
    main()
