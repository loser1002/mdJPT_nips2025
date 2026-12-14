"""mdJPT v9: Real Sliding-Window Expansion (5x non-overlapping 10s windows per EO block = 510 real windows)
for BOTH 60-channel mdJPT and Native 5-channel headband {FP2, O1, O2, C3, C4}.

Evaluates strictly leak-free (subject-disjoint 5-fold CV x 4 seeds):
  1. Single-10s test window (apples-to-apples vs v8): does 5x real sliding-window training improve generalization?
  2. 5-window (50s) & 10-window (100s) test-time aggregation: real-world headband recording benchmark!
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
V6 = ROOT / "mdjpt_explore_v6_2026-12-03"
V7 = ROOT / "mdjpt_explore_v7_2026-12-03"
V8 = ROOT / "mdjpt_explore_v8_2026-12-03"
DEST = Path(__file__).resolve().parent

sys.path.insert(0, str(JOINT))
sys.path.insert(0, str(V3))
sys.path.insert(0, str(V4))
sys.path.insert(0, str(V6))
sys.path.insert(0, str(V7))
sys.path.insert(0, str(V8))
import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux
import train_v4 as v4
import verify_v6 as v6aud
import train_v7 as v7
import probe_v8_32filters_and_5ch as v8p
import train_v8 as v8

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
HEADBAND_5CH = ("FP2", "O1", "O2", "C3", "C4")


def build_window_features(mom_w, mid4_w, bp5_w, idx5):
    """Build identical 60ch & 5ch feature dicts from (N, W, 60, 160), (N, W, 4), (N, W, 5, 6)."""
    N, W = mom_w.shape[:2]
    m5 = mom_w.reshape(N, W, 60, 5, 32).astype(np.float64)
    ch_mean = m5.mean(axis=-1)  # (N, W, 60, 5)
    ch_topo = ch_mean - ch_mean.mean(axis=2, keepdims=True)
    ch_topoz = ch_topo / ch_topo.std(axis=2, keepdims=True).clip(1e-7)

    # 60ch features (N, W, D)
    m4 = mid4_w.astype(np.float64)
    g6 = np.concatenate([m4, (m4[..., 0] + m4[..., 2])[..., None], (m4[..., 1] + m4[..., 3])[..., None]], axis=-1)

    # 5ch features {FP2, O1, O2, C3, C4}
    h5 = m5[:, :, idx5, :, :]  # (N, W, 5, 5, 32)
    h5_mean = h5.mean(axis=-1)  # (N, W, 5, 5)
    h5_decay = np.concatenate([
        h5_mean[:, :, :, 4] - h5_mean[:, :, :, 2],
        h5_mean[:, :, :, 3] - h5_mean[:, :, :, 2],
        h5_mean[:, :, :, 4] / h5_mean[:, :, :, 2].clip(0.05),
    ], axis=-1)  # (N, W, 15)

    return dict(
        b_gram=g6,                                                    # (N, W, 6)
        b_mom_b4=ch_mean[:, :, :, 4],                                 # (N, W, 60)
        b_mom_topo_b2=ch_topo[:, :, :, 2],                            # (N, W, 60)
        b_mom_all=np.concatenate([ch_mean.reshape(N, W, -1), ch_topoz.reshape(N, W, -1)], axis=-1),  # (N, W, 600)
        m5_b4_32=m5[:, :, :, 4, :],                                   # (N, W, 60, 32)
        h5_b4_32=h5[:, :, :, 4, :],                                   # (N, W, 5, 32)
        h5_b4_5=h5_mean[:, :, :, 4],                                  # (N, W, 5)
        h5_b4_160=h5[:, :, :, 4, :].reshape(N, W, -1),                # (N, W, 160)
        h5_decay15=h5_decay,                                          # (N, W, 15)
        h5_bp_ta10=bp5_w[:, :, :, 1:3].astype(np.float64).reshape(N, W, -1),  # (N, W, 10)
    )


def load_all_v9(rows_by_ep):
    """Load 5-window DS007609 tensors + 1-window DS004902 tensors into a unified (N, W, ...) layout."""
    data_1w, idx5 = v8p.load_v8_data(rows_by_ep)
    data_1w = v8.add_5ch_band_response(data_1w, rows_by_ep, idx5)

    z5 = np.load(DEST / "ds007609_5win_mlla.npz", allow_pickle=False)
    subs5 = [str(s) for s in z5["subjects"]]
    assert subs5 == [r["subject"] for r in rows_by_ep[0][2]]
    assert subs5 == [r["subject"] for r in rows_by_ep[1][2]]

    f_eo1 = build_window_features(z5["eo1_mom"], z5["eo1_mid4"], z5["eo1_bp5"], idx5)
    f_eo2 = build_window_features(z5["eo2_mom"], z5["eo2_mid4"], z5["eo2_bp5"], idx5)

    # Wrap DS004902 (W=1) into exact same (N, 1, ...) structure
    d4 = data_1w["both"]
    N4 = len(d4["y"])
    f_both = dict(
        b_gram=d4["b_gram"][:, None, :],
        b_mom_b4=d4["b_mom_b4"][:, None, :],
        b_mom_topo_b2=d4["b_mom_topo_b2"][:, None, :],
        b_mom_all=d4["b_mom_all"][:, None, :],
        m5_b4_32=d4["m5_raw"][:, None, :, 4, :],
        h5_b4_32=d4["h5_raw"][:, None, :, 4, :],
        h5_b4_5=d4["h5_b4_5"][:, None, :],
        h5_b4_160=d4["h5_b4_160"][:, None, :],
        h5_decay15=d4["h5_decay15"][:, None, :],
        h5_bp_ta10=d4["h5_bp_ta10"][:, None, :],
    )

    store = {}
    for ep, fdict in (("EO1", f_eo1), ("EO2", f_eo2), ("both", f_both)):
        store[ep] = dict(
            rows=data_1w[ep]["rows"],
            y=data_1w[ep]["y"],
            ids=data_1w[ep]["ids"],
            conds=data_1w[ep]["conds"],
            b_bank0=data_1w[ep]["b_bank0"],  # (N, 128) on offset=0
            gdiag=data_1w[ep]["gdiag"],      # (N, 2, 3, 32) on offset=0
            **fdict,
        )
    return store, data_1w


def fit_ridge_sw(store, folds_by_ep, target_ep, k, fkey, mode="all_ds", alpha=500.0, use_all_win_train=True, test_agg="single0", teacher_by_ep=None, kd_alpha=0.0):
    """Fit Ridge with 5x real sliding-window training expansion (per-subject weight normalized so 5 windows
    equal 1 subject-unit of weight, preventing DS007609 from drowning out DS004902!)."""
    td = store[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te

    doms = [target_ep]
    if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
        oep = "EO2" if target_ep == "EO1" else "EO1"
        assert set(td["ids"][te]).isdisjoint(store[oep]["ids"][folds_by_ep[oep] != k])
        doms.append(oep)
    if mode == "all_ds":
        doms.extend(("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2"))

    X_parts, y_parts, w_parts = [], [], []
    Xeval_main, ym_main, ys_main = None, 0.0, 1.0
    Xtr_subj_main = None

    for idx_d, ep in enumerate(doms):
        d = store[ep]
        m = folds_by_ep[ep] != k
        X_nw = d[fkey]  # (N, W, D)
        W = X_nw.shape[1]
        y_n = d["y"]
        ym, ys = y_n[m].mean(), y_n[m].std().clip(1e-7)
        yz_n = (y_n[m] - ym) / ys
        if teacher_by_ep is not None and kd_alpha > 0.0:
            yz_n = (1.0 - kd_alpha) * yz_n + kd_alpha * teacher_by_ep[(ep, "reg")]
        sw_n = v4aux.lds_weights(y_n[m], beta=0.35) if mode == "all_ds" else np.ones(m.sum())
        if idx_d > 0 and target_ep == "both":
            sw_n = sw_n * 0.75

        if use_all_win_train and W > 1:
            Xtr_flat = X_nw[m].reshape(-1, X_nw.shape[-1])
            mx, sx = Xtr_flat.mean(0), Xtr_flat.std(0).clip(1e-7)
            X_parts.append((Xtr_flat - mx) / sx)
            y_parts.append(np.repeat(yz_n, W))
            # Normalize per-window weight by 1/W so total subject weight is balanced with 1-window domains!
            w_parts.append(np.repeat(sw_n / W, W))
        else:
            X0 = X_nw[:, 0, :]
            mx, sx = X0[m].mean(0), X0[m].std(0).clip(1e-7)
            X_parts.append((X0[m] - mx) / sx)
            y_parts.append(yz_n)
            w_parts.append(sw_n)

        if idx_d == 0:
            ym_main, ys_main = ym, ys
            # Evaluation view for target_ep (N, D)
            if test_agg == "single0" or W == 1:
                Xeval_main = (X_nw[:, 0, :] - mx) / sx
            elif test_agg == "feat_mean":
                Xeval_main = (X_nw.mean(axis=1) - mx) / sx
            elif test_agg == "feat_median":
                Xeval_main = (np.median(X_nw, axis=1) - mx) / sx
            elif test_agg == "pred_mean":
                Xeval_main = (X_nw - mx) / sx  # (N, W, D) handled below

    reg = Ridge(alpha=alpha).fit(np.vstack(X_parts), np.concatenate(y_parts), sample_weight=np.concatenate(w_parts))
    if test_agg == "pred_mean" and Xeval_main.ndim == 3:
        N, W, D = Xeval_main.shape
        p_all = reg.predict(Xeval_main.reshape(N * W, D)).reshape(N, W).mean(axis=1)
    else:
        p_all = reg.predict(Xeval_main)
    return p_all[tr], p_all[te], ym_main, ys_main


def fit_bilinear_sw(store, folds_by_ep, target_ep, k, mkey="m5_b4_32", mode="all_ds", use_all_win_train=True, test_agg="single0", reg_ch=1.5, reg_f=0.25, teacher_by_ep=None, kd_alpha=0.0):
    """Bilinear 32-Filter MLLA Attention trained with 5x real sliding windows."""
    td = store[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te
    doms = [target_ep]
    if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
        oep = "EO2" if target_ep == "EO1" else "EO1"
        assert set(td["ids"][te]).isdisjoint(store[oep]["ids"][folds_by_ep[oep] != k])
        doms.append(oep)
    if mode == "all_ds":
        doms.extend(("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2"))

    M_parts, y_parts, w_parts = [], [], []
    Meval_main, ym_main, ys_main = None, 0.0, 1.0
    for idx_d, ep in enumerate(doms):
        d = store[ep]
        m = folds_by_ep[ep] != k
        M_nw = d[mkey]  # (N, W, C, 32)
        N, W, C, F = M_nw.shape
        y_n = d["y"]
        ym, ys = y_n[m].mean(), y_n[m].std().clip(1e-7)
        yz_n = (y_n[m] - ym) / ys
        if teacher_by_ep is not None and kd_alpha > 0.0:
            yz_n = (1.0 - kd_alpha) * yz_n + kd_alpha * teacher_by_ep[(ep, "reg")]
        sw_n = v4aux.lds_weights(y_n[m], beta=0.35) if mode == "all_ds" else np.ones(m.sum())
        if idx_d > 0 and target_ep == "both":
            sw_n = sw_n * 0.75

        if use_all_win_train and W > 1:
            Mtr_flat = M_nw[m].reshape(-1, C, F)
            mu = Mtr_flat.mean(axis=0, keepdims=True)
            sd = Mtr_flat.std(axis=0, keepdims=True).clip(1e-7)
            M_parts.append((Mtr_flat - mu) / sd)
            y_parts.append(np.repeat(yz_n, W))
            w_parts.append(np.repeat(sw_n / W, W))
        else:
            M0 = M_nw[:, 0]
            mu = M0[m].mean(axis=0, keepdims=True)
            sd = M0[m].std(axis=0, keepdims=True).clip(1e-7)
            M_parts.append((M0[m] - mu) / sd)
            y_parts.append(yz_n)
            w_parts.append(sw_n)

        if idx_d == 0:
            ym_main, ys_main = ym, ys
            if test_agg == "single0" or W == 1:
                Meval_main = (M_nw[:, 0] - mu) / sd
            elif test_agg == "feat_mean":
                Meval_main = (M_nw.mean(axis=1) - mu) / sd
            elif test_agg == "feat_median":
                Meval_main = (np.median(M_nw, axis=1) - mu) / sd
            elif test_agg == "pred_mean":
                Meval_main = (M_nw - mu[:, None]) / sd[:, None]

    M_tr = np.concatenate(M_parts, axis=0)
    y_tr = np.concatenate(y_parts, axis=0)
    sw = np.concatenate(w_parts, axis=0)
    sw = sw / sw.sum()
    C = M_tr.shape[1]

    params = dict(a=np.zeros(32), w=np.zeros(C), b=np.zeros(1))
    mom = {p: np.zeros_like(v) for p, v in params.items()}
    var = {p: np.zeros_like(v) for p, v in params.items()}
    for epoch in range(1, 121):
        sf = v8p.soft(params["a"])
        X_c = np.einsum("ncf,f->nc", M_tr, sf)
        err = X_c @ params["w"] + params["b"][0] - y_tr
        g_pred = sw * err
        gw = X_c.T @ g_pred + reg_ch * params["w"]
        gb = np.array([g_pred.sum()])
        g_sf = g_pred @ np.einsum("ncf,c->nf", M_tr, params["w"])
        ga = sf * (g_sf - g_sf @ sf) + reg_f * params["a"]
        for p, g in dict(a=ga, w=gw, b=gb).items():
            mom[p] = 0.9 * mom[p] + 0.1 * g
            var[p] = 0.999 * var[p] + 0.001 * (g ** 2)
            params[p] -= 0.02 * (mom[p] / (1 - 0.9 ** epoch)) / (np.sqrt(var[p] / (1 - 0.999 ** epoch)) + 1e-8)

    sf = v8p.soft(params["a"])
    if test_agg == "pred_mean" and Meval_main.ndim == 4:
        p_all = np.einsum("nwcf,f->nwc", Meval_main, sf) @ params["w"] + params["b"][0]
        p_all = p_all.mean(axis=1)
    else:
        p_all = np.einsum("ncf,f->nc", Meval_main, sf) @ params["w"] + params["b"][0]
    return p_all[tr], p_all[te], ym_main, ys_main


def fit_cls_head_sw(store, folds_by_ep, target_ep, k, specs, thresh_y, mode="all_ds", use_all_win_train=True, test_agg="single0", teacher_by_ep=None, kd_key=None, kd_alpha=0.0):
    """Class-balanced C1 (y>=45) or C2 (y>=53) head trained with 5x real sliding windows."""
    td = store[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te
    doms = [target_ep]
    if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
        oep = "EO2" if target_ep == "EO1" else "EO1"
        doms.append(oep)
    if mode == "all_ds":
        doms.extend(("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2"))

    tr_acc, te_acc, w_tot = 0.0, 0.0, 0.0
    for fkey, C_val, w in specs:
        X_parts, y_parts, sw_parts, ysoft_parts = [], [], [], []
        Xeval_main = None
        for idx_d, ep in enumerate(doms):
            d = store[ep]
            m = folds_by_ep[ep] != k
            X_nw = d[fkey]
            W = X_nw.shape[1]
            yc = (d["y"][m] >= thresh_y).astype(int)
            if use_all_win_train and W > 1:
                Xf = X_nw[m].reshape(-1, X_nw.shape[-1])
                mx, sx = Xf.mean(0), Xf.std(0).clip(1e-7)
                X_parts.append((Xf - mx) / sx)
                y_parts.append(np.repeat(yc, W))
                sw_parts.append(np.full(len(Xf), 1.0 / W))
                if teacher_by_ep is not None and kd_alpha > 0.0:
                    ysoft_parts.append(np.repeat(teacher_by_ep[(ep, kd_key)], W))
            else:
                X0 = X_nw[:, 0, :]
                mx, sx = X0[m].mean(0), X0[m].std(0).clip(1e-7)
                X_parts.append((X0[m] - mx) / sx)
                y_parts.append(yc)
                sw_parts.append(np.ones(m.sum()))
                if teacher_by_ep is not None and kd_alpha > 0.0:
                    ysoft_parts.append(teacher_by_ep[(ep, kd_key)])
            if idx_d == 0:
                if test_agg == "single0" or W == 1:
                    Xeval_main = (X_nw[:, 0, :] - mx) / sx
                elif test_agg == "feat_mean":
                    Xeval_main = (X_nw.mean(axis=1) - mx) / sx
                elif test_agg == "feat_median":
                    Xeval_main = (np.median(X_nw, axis=1) - mx) / sx
                elif test_agg == "pred_mean":
                    Xeval_main = (X_nw - mx) / sx

        Xtr = np.vstack(X_parts)
        ytr = np.concatenate(y_parts)
        sw = np.concatenate(sw_parts)
        if ytr.sum() >= 3:
            clf = LogisticRegression(C=C_val, class_weight="balanced", max_iter=500).fit(Xtr, ytr, sample_weight=sw)
            if test_agg == "pred_mean" and Xeval_main.ndim == 3:
                N, W, D = Xeval_main.shape
                sc = clf.decision_function(Xeval_main.reshape(N * W, D)).reshape(N, W).mean(axis=1)
            else:
                sc = clf.decision_function(Xeval_main)
            sc = (sc - sc[tr].mean()) / sc[tr].std().clip(1e-6)
        else:
            sc = np.zeros(len(td["y"]))
        if teacher_by_ep is not None and kd_alpha > 0.0:
            ysoft = np.concatenate(ysoft_parts)
            rkd = Ridge(alpha=2.0 / max(C_val, 1e-3)).fit(Xtr, ysoft, sample_weight=sw)
            if test_agg == "pred_mean" and Xeval_main.ndim == 3:
                N, W, D = Xeval_main.shape
                skd = rkd.predict(Xeval_main.reshape(N * W, D)).reshape(N, W).mean(axis=1)
            else:
                skd = rkd.predict(Xeval_main)
            skd = (skd - skd[tr].mean()) / skd[tr].std().clip(1e-6)
            sc = (1.0 - kd_alpha) * sc + kd_alpha * skd
        tr_acc = tr_acc + w * sc[tr]
        te_acc = te_acc + w * sc[te]
        w_tot += w
    return tr_acc / w_tot, te_acc / w_tot


def run_eval_arm(store, data_1w, rows_by_ep, prior, arm_name, is_5ch, use_all_win_train, test_agg, use_bank0=True, kd_alpha=0.0, teacher_latents=None):
    """Run full 4-seed x 5-fold CV for a given sliding-window training/test configuration."""
    c1_specs_60 = [("b_gram", 0.05, 0.35), ("b_mom_b4", 0.015, 0.40), ("b_mom_all", 0.01, 0.25)]
    c2_specs_60 = [("b_mom_b4", 0.015, 0.35), ("b_mom_topo_b2", 0.02, 0.30), ("b_gram", 0.05, 0.20), ("b_mom_all", 0.01, 0.15)]
    c_specs_5 = [("h5_b4_5", 0.05, 0.40), ("h5_decay15", 0.04, 0.25), ("h5_bp_ta10", 0.03, 0.20), ("h5_b4_160", 0.005, 0.15)]

    cfg_60 = dict(
        c1_mix=0.65, p1_power=0.52, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.82,
        bal_boost=[1.0, 1.32, 1.72], tail_lift=0.38, c2_gate=0.64, c2_temp=0.06,
        w_mse=1.00, w_l1=1.1, w_tol_base=35.0, w_tol_low=380.0, low_gate_th=0.60, h5_share=0.78, w_cls=64.0,
        shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
    )
    cfg_5 = dict(
        c1_mix=0.45, p1_power=0.55, p2_power=0.75, r2_power=0.50, c2_mix=0.65, c2_lift_q1=0.75,
        bal_boost=[1.0, 1.35, 1.55], tail_lift=0.25, c2_gate=0.68, c2_temp=0.06,
        w_mse=1.00, w_l1=1.2, w_tol_base=40.0, w_tol_low=360.0, low_gate_th=0.60, h5_share=0.78, w_cls=58.0,
        shift_gamma=0.55, k_mix=0.75, center_scale=1.00,
    )
    cfg = cfg_5 if is_5ch else cfg_60

    latents_out = {}
    res_cfg = {}
    rows_out = []
    eo10_metrics = []  # 10-window (100s) EO1+EO2 aggregated on DS007609!
    a1s, a2s = [], []

    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        seed_recs = []
        for ep in ("EO1", "EO2", "both"):
            td = store[ep]
            y, ids, folds, conds = td["y"], td["ids"], folds_by_ep[ep], td["conds"]
            pred_ep = np.zeros(len(y), dtype=int)
            s1_oof, s2_oof = np.zeros(len(y)), np.zeros(len(y))

            for k in range(5):
                te = folds == k
                tr = ~te
                assert set(ids[te]).isdisjoint(ids[tr])
                t_ep = teacher_latents[(seed, k)] if teacher_latents is not None else None

                if not is_5ch:
                    # 60-channel v9 with 5x real sliding-window training
                    b1_tr, b1_te, ym, ys = fit_ridge_sw(store, folds_by_ep, ep, k, "b_gram", alpha=60.0, use_all_win_train=use_all_win_train, test_agg=test_agg)
                    m1_tr, m1_te, _, _ = fit_ridge_sw(store, folds_by_ep, ep, k, "b_mom_b4", alpha=800.0, use_all_win_train=use_all_win_train, test_agg=test_agg)
                    bi_tr, bi_te, _, _ = fit_bilinear_sw(store, folds_by_ep, ep, k, "m5_b4_32", use_all_win_train=use_all_win_train, test_agg=test_agg, reg_ch=1.5)
                    m2_tr, m2_te, _, _ = fit_ridge_sw(store, folds_by_ep, ep, k, "b_mom_topo_b2", alpha=300.0, use_all_win_train=use_all_win_train, test_agg=test_agg)
                    m3_tr, m3_te, _, _ = fit_ridge_sw(store, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", alpha=1500.0, use_all_win_train=use_all_win_train, test_agg=test_agg)
                    b2_tr = 0.25 * m1_tr + 0.25 * bi_tr + 0.25 * m2_tr + 0.25 * m3_tr
                    b2_te = 0.25 * m1_te + 0.25 * bi_te + 0.25 * m2_te + 0.25 * m3_te

                    if use_bank0 and test_agg == "single0":
                        b3_tr, b3_te, _, _ = v4aux.fit_branch_weighted(data_1w, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5, w_scheme="lds", w_param=0.35)
                        f_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                        f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te
                        ftr = np.c_[td["b_gram"][tr, 0, :4], b1_tr, b2_tr, b3_tr]
                        fte = np.c_[td["b_gram"][te, 0, :4], b1_te, b2_te, b3_te]
                    else:
                        f_tr = 0.40 * b1_tr + 0.60 * b2_tr
                        f_te = 0.40 * b1_te + 0.60 * b2_te
                        g4_ev = td["b_gram"][:, 0, :4] if test_agg == "single0" else td["b_gram"][:, :, :4].mean(axis=1)
                        ftr = np.c_[g4_ev[tr], b1_tr, b2_tr]
                        fte = np.c_[g4_ev[te], b1_te, b2_te]

                    c1_tr, c1_te = fit_cls_head_sw(store, folds_by_ep, ep, k, c1_specs_60, 45, use_all_win_train=use_all_win_train, test_agg=test_agg)
                    c2_tr, c2_te = fit_cls_head_sw(store, folds_by_ep, ep, k, c2_specs_60, 53, use_all_win_train=use_all_win_train, test_agg=test_agg)
                    bi_z_tr = (bi_tr - bi_tr.mean()) / bi_tr.std().clip(1e-6)
                    bi_z_te = (bi_te - bi_tr.mean()) / bi_tr.std().clip(1e-6)
                    s1_tr, s1_te = 0.80 * c1_tr + 0.20 * bi_z_tr, 0.80 * c1_te + 0.20 * bi_z_te
                    s2_tr, s2_te = 0.78 * c2_tr + 0.22 * bi_z_tr, 0.78 * c2_te + 0.22 * bi_z_te
                else:
                    # Native 5-channel {FP2, O1, O2, C3, C4} with 5x real sliding-window training + 60ch->5ch KD
                    bi_tr, bi_te, ym, ys = fit_bilinear_sw(store, folds_by_ep, ep, k, "h5_b4_32", use_all_win_train=use_all_win_train, test_agg=test_agg, reg_ch=0.8, teacher_by_ep=t_ep, kd_alpha=kd_alpha)
                    b4_tr, b4_te, _, _ = fit_ridge_sw(store, folds_by_ep, ep, k, "h5_b4_5", alpha=100.0, use_all_win_train=use_all_win_train, test_agg=test_agg, teacher_by_ep=t_ep, kd_alpha=kd_alpha)
                    b4f_tr, b4f_te, _, _ = fit_ridge_sw(store, folds_by_ep, ep, k, "h5_b4_160", alpha=3500.0, use_all_win_train=use_all_win_train, test_agg=test_agg, teacher_by_ep=t_ep, kd_alpha=kd_alpha)
                    dec_tr, dec_te, _, _ = fit_ridge_sw(store, folds_by_ep, ep, k, "h5_decay15", alpha=200.0, use_all_win_train=use_all_win_train, test_agg=test_agg, teacher_by_ep=t_ep, kd_alpha=kd_alpha)
                    bp_tr, bp_te, _, _ = fit_ridge_sw(store, folds_by_ep, ep, k, "h5_bp_ta10", alpha=400.0, use_all_win_train=use_all_win_train, test_agg=test_agg, teacher_by_ep=t_ep, kd_alpha=kd_alpha)
                    mlla_tr = 0.40 * bi_tr + 0.25 * b4_tr + 0.15 * b4f_tr + 0.20 * dec_tr
                    mlla_te = 0.40 * bi_te + 0.25 * b4_te + 0.15 * b4f_te + 0.20 * dec_te
                    f_tr = 0.88 * mlla_tr + 0.12 * bp_tr
                    f_te = 0.88 * mlla_te + 0.12 * bp_te

                    c1_tr, c1_te = fit_cls_head_sw(store, folds_by_ep, ep, k, c_specs_5, 45, use_all_win_train=use_all_win_train, test_agg=test_agg, teacher_by_ep=t_ep, kd_key="c1", kd_alpha=kd_alpha)
                    c2_tr, c2_te = fit_cls_head_sw(store, folds_by_ep, ep, k, c_specs_5, 53, use_all_win_train=use_all_win_train, test_agg=test_agg, teacher_by_ep=t_ep, kd_key="c2", kd_alpha=kd_alpha)
                    bi_z_tr = (bi_tr - bi_tr.mean()) / bi_tr.std().clip(1e-6)
                    bi_z_te = (bi_te - bi_tr.mean()) / bi_tr.std().clip(1e-6)
                    s1_tr, s1_te = 0.75 * c1_tr + 0.25 * bi_z_tr, 0.75 * c1_te + 0.25 * bi_z_te
                    s2_tr, s2_te = 0.75 * c2_tr + 0.25 * bi_z_tr, 0.75 * c2_te + 0.25 * bi_z_te
                    h5_ev = td["h5_b4_5"][:, 0] if test_agg == "single0" else td["h5_b4_5"].mean(axis=1)
                    d5_ev = td["h5_decay15"][:, 0, :5] if test_agg == "single0" else td["h5_decay15"][:, :, :5].mean(axis=1)
                    ftr = np.c_[h5_ev[tr], d5_ev[tr], mlla_tr]
                    fte = np.c_[h5_ev[te], d5_ev[te], mlla_te]

                latents_out[(seed, ep, k)] = (f_tr, s1_tr, s2_tr, ftr, y[tr], f_te, s1_te, s2_te, fte, ym, ys)
                pred_ep[te] = v7.decide_v7(f_tr, s1_tr, s2_tr, ftr, y[tr], f_te, s1_te, s2_te, fte, ym, ys, cfg)
                s1_oof[te] = s1_te
                s2_oof[te] = s2_te

            for i, r in enumerate(td["rows"]):
                rec = dict(**r, split=seed, fold=int(folds[i]), pred=int(pred_ep[i]), pred_class=int(joint.classes(pred_ep[i])))
                seed_recs.append(rec); rows_out.append(rec)
            for c in (("NS", "SD") if ep == "both" else (ep,)):
                m = conds == c
                cc = joint.classes(y[m])
                a1s.append(roc_auc_score((cc >= 1).astype(int), s1_oof[m]))
                a2s.append(roc_auc_score((cc == 2).astype(int), s2_oof[m]))

        # Evaluate 10-window (EO1 + EO2 = 100s) subject-level prediction on DS007609
        y_eo = store["EO1"]["y"]
        f_eo = folds_by_ep["EO1"]
        p_eo10 = np.zeros(len(y_eo), dtype=int)
        for k in range(5):
            te = f_eo == k
            a = latents_out[(seed, "EO1", k)]
            b = latents_out[(seed, "EO2", k)]
            p_eo10[te] = v7.decide_v7(
                0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), 0.5 * (a[2] + b[2]), 0.5 * (a[3] + b[3]), a[4],
                0.5 * (a[5] + b[5]), 0.5 * (a[6] + b[6]), 0.5 * (a[7] + b[7]), 0.5 * (a[8] + b[8]), a[9], a[10], cfg,
            )
        eo10_metrics.append(v4.eval_records(y_eo, p_eo10))

        d = {}
        for cond in CONDS:
            rs = [x for x in seed_recs if x["condition"] == cond]
            d[cond] = v4.eval_records(np.array([int(x["stai_s"]) for x in rs]), np.array([x["pred"] for x in rs]))
        d["macro"] = {k: float(np.mean([d[c][k] for c in CONDS])) for k in d["EO1"] if k != "confusion"}
        res_cfg[seed] = d

    o = res_cfg["original"]["macro"]
    s4 = {k: float(np.mean([res_cfg[s]["macro"][k] for s in SEEDS])) for k in o}
    eo10_mse = float(np.mean([m["mse"] for m in eo10_metrics]))
    eo10_bacc = float(np.mean([m["balanced"] for m in eo10_metrics])) * 100
    eo10_h10 = float(np.mean([m["hit10"] for m in eo10_metrics])) * 100
    or12 = f"{o['rec1']*100:4.1f}/{o['rec2']*100:4.1f}"
    rec_str = f"{s4['rec0']*100:4.1f}/{s4['rec1']*100:4.1f}/{s4['rec2']*100:4.1f}"
    print(
        f"{arm_name:24s} | {o['mse']:6.2f} {o['mae']:4.2f} {o['hit5']*100:5.1f}% {o['hit10']*100:5.1f}% "
        f"{o['accuracy']*100:5.1f}% {o['balanced']*100:5.2f}% {or12:9s} || "
        f"{s4['mse']:6.2f} {s4['mae']:4.2f} {s4['hit5']*100:5.1f}% {s4['hit10']*100:5.1f}% "
        f"{s4['accuracy']*100:5.1f}% {s4['balanced']*100:5.2f}% {rec_str} | "
        f"A1/A2={np.mean(a1s):.3f}/{np.mean(a2s):.3f} | 100sEO={eo10_mse:5.1f}(B={eo10_bacc:4.1f}% H10={eo10_h10:4.1f}%)",
        flush=True,
    )
    return res_cfg, rows_out, latents_out


def main():
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    store, data_1w = load_all_v9(rows_by_ep)

    print("=== MDJPT V9: REAL 5x SLIDING-WINDOW EXPANSION & 50s/100s MULTI-WINDOW BENCHMARK ===", flush=True)
    print(f"{'Arm':24s} | {'O_MSE':6s} {'MAE':4s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R1/R2':9s} || {'4S_MSE':6s} {'MAE':4s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':15s} | {'A1/A2':17s} | 100s EO", flush=True)
    print("-" * 185, flush=True)

    all_res = {}
    # 1. 60-channel arms
    r_60_1w, _, lat_60_1w = run_eval_arm(store, data_1w, rows_by_ep, prior, "60ch_1w_train_single0", False, False, "single0", use_bank0=True)
    r_60_5w_s0, oof_60_s0, lat_60_5w = run_eval_arm(store, data_1w, rows_by_ep, prior, "60ch_5w_train_single0", False, True, "single0", use_bank0=True)
    r_60_5w_fm, oof_60_fm, _ = run_eval_arm(store, data_1w, rows_by_ep, prior, "60ch_5w_test_50s_mean", False, True, "feat_mean", use_bank0=False)
    r_60_5w_fmed, oof_60_fmed, _ = run_eval_arm(store, data_1w, rows_by_ep, prior, "60ch_5w_test_50s_med", False, True, "feat_median", use_bank0=False)
    r_60_5w_pm, oof_60_pm, _ = run_eval_arm(store, data_1w, rows_by_ep, prior, "60ch_5w_test_50s_pmean", False, True, "pred_mean", use_bank0=False)

    # Extract 60ch 5w teacher soft targets strictly on training folds for 5ch KD!
    teacher_5w = {}
    for seed in SEEDS:
        for k in range(5):
            teacher_5w[(seed, k)] = {}
            for ep in ("EO1", "EO2", "both"):
                f_tr, s1_tr, s2_tr = lat_60_5w[(seed, ep, k)][:3]
                teacher_5w[(seed, k)][(ep, "reg")] = (f_tr - f_tr.mean()) / f_tr.std().clip(1e-6)
                teacher_5w[(seed, k)][(ep, "c1")] = (s1_tr - s1_tr.mean()) / s1_tr.std().clip(1e-6)
                teacher_5w[(seed, k)][(ep, "c2")] = (s2_tr - s2_tr.mean()) / s2_tr.std().clip(1e-6)

    # 2. Native 5-channel {FP2, O1, O2, C3, C4} headband arms
    r_5_1w, _, _ = run_eval_arm(store, data_1w, rows_by_ep, prior, "5ch_1w_train_single0", True, False, "single0", kd_alpha=0.60, teacher_latents=teacher_5w)
    r_5_5w_s0, oof_5_s0, _ = run_eval_arm(store, data_1w, rows_by_ep, prior, "5ch_5w_train_single0", True, True, "single0", kd_alpha=0.60, teacher_latents=teacher_5w)
    r_5_5w_fm, oof_5_fm, _ = run_eval_arm(store, data_1w, rows_by_ep, prior, "5ch_5w_test_50s_mean", True, True, "feat_mean", kd_alpha=0.60, teacher_latents=teacher_5w)
    r_5_5w_fmed, oof_5_fmed, _ = run_eval_arm(store, data_1w, rows_by_ep, prior, "5ch_5w_test_50s_med", True, True, "feat_median", kd_alpha=0.60, teacher_latents=teacher_5w)
    r_5_5w_pm, oof_5_pm, _ = run_eval_arm(store, data_1w, rows_by_ep, prior, "5ch_5w_test_50s_pmean", True, True, "pred_mean", kd_alpha=0.60, teacher_latents=teacher_5w)

    all_res = dict(
        r_60_1w=r_60_1w, r_60_5w_s0=r_60_5w_s0, r_60_5w_fm=r_60_5w_fm, r_60_5w_fmed=r_60_5w_fmed, r_60_5w_pm=r_60_5w_pm,
        r_5_1w=r_5_1w, r_5_5w_s0=r_5_5w_s0, r_5_5w_fm=r_5_5w_fm, r_5_5w_fmed=r_5_5w_fmed, r_5_5w_pm=r_5_5w_pm,
    )
    (DEST / "results_v9.json").write_text(json.dumps(all_res, indent=2, allow_nan=False), encoding="utf8")
    for fname, rows_o in [
        ("oof_60ch_5w_single0.csv", oof_60_s0),
        ("oof_60ch_5w_50s_mean.csv", oof_60_fm),
        ("oof_60ch_5w_50s_med.csv", oof_60_fmed),
        ("oof_5ch_5w_single0.csv", oof_5_s0),
        ("oof_5ch_5w_50s_mean.csv", oof_5_fm),
        ("oof_5ch_5w_50s_med.csv", oof_5_fmed),
    ]:
        with (DEST / fname).open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_o[0])); w.writeheader(); w.writerows(rows_o)

    print("\n=== PER-CONDITION 4-SEED MSE / BACC BREAKDOWN (60ch & 5ch 5w) ===")
    for label, rr in [
        ("60ch_1w_single0", r_60_1w),
        ("60ch_5w_single0", r_60_5w_s0),
        ("60ch_5w_50s_mean", r_60_5w_fm),
        ("60ch_5w_50s_med", r_60_5w_fmed),
        ("5ch_1w_single0", r_5_1w),
        ("5ch_5w_single0", r_5_5w_s0),
        ("5ch_5w_50s_mean", r_5_5w_fm),
        ("5ch_5w_50s_med", r_5_5w_fmed),
    ]:
        parts = []
        for c in CONDS:
            am = np.mean([rr[s][c]["mse"] for s in SEEDS])
            ab = np.mean([rr[s][c]["balanced"] for s in SEEDS]) * 100
            ar2 = np.mean([rr[s][c]["rec2"] for s in SEEDS]) * 100
            parts.append(f"{c}:{am:5.1f}(B={ab:4.1f}%/R2={ar2:2.0f}%)")
        print(f"  {label:18s} | " + " | ".join(parts))


if __name__ == "__main__":
    main()
