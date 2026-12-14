"""Phase 1 (v8): Leak-free 4-seed probe of:
  A) Unlocking 32-dim MLLA filter attention / bilinear low-rank structure on 60 channels (vs v7 uniform mean)
  B) Native 5-channel headband {FP2, O1, O2, C3, C4} pure-mdJPT features (32 filters, LR/AP contrasts,
     10-pair MLLA cross-channel coherence, scalp topo, and 60ch->5ch knowledge distillation)
  C) Multi-window (EO1 + EO2) feature aggregation benchmark on DS007609.
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
ADAPTER = ROOT / "mdjpt_attention_adapter_2026-12-02"
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
DEST = Path(__file__).resolve().parent

sys.path.insert(0, str(JOINT))
sys.path.insert(0, str(V3))
sys.path.insert(0, str(V4))
import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
HEADBAND_5CH = ("FP2", "O1", "O2", "C3", "C4")


def soft(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def load_v8_data(rows_by_ep):
    # Verify exact indices of the 5 headband channels
    ep0, ds0, r0 = rows_by_ep[0]
    st0 = v3.stem_for(ds0, ep0, r0[0])
    ch_names = [str(c).upper() for c in np.load(ADAPTER / "cache" / f"{st0}.npz", allow_pickle=False)["channels"]]
    ch_map = {c: i for i, c in enumerate(ch_names)}
    idx5 = [ch_map[c] for c in HEADBAND_5CH]
    print("Headband 5ch verified:", list(zip(HEADBAND_5CH, idx5)))

    data = v3.load_domain_tensors(rows_by_ep)
    for ep, ds, rows in rows_by_ep:
        m5_raw = []
        for r in rows:
            st = v3.stem_for(ds, ep, r)
            mom = np.load(ADAPTER / "mlla_transfer/moments" / f"{st}.npy").astype(np.float64).reshape(60, 5, 32)
            m5_raw.append(mom)
        m5 = np.asarray(m5_raw)  # (N, 60, 5, 32)
        N = len(rows)

        # === A. 60-channel 32-filter expanded representations ===
        # Raw (60, 32) for block 4 and block 2 (scalp-centered per filter!)
        m5_b4_full = m5[:, :, 4, :]  # (N, 60, 32)
        m5_b2_full = m5[:, :, 2, :]  # (N, 60, 32)
        m5_b2_topo = m5_b2_full - m5_b2_full.mean(axis=1, keepdims=True)  # (N, 60, 32)
        # Per-channel std across 32 filters (captures filter selectivity per electrode!)
        ch_std = m5.std(axis=-1)  # (N, 60, 5)
        # Filter-level global means (5*32 = 160) & frontal-posterior filter contrasts
        data[ep]["m5_raw"] = m5
        data[ep]["f60_b4_1920"] = m5_b4_full.reshape(N, -1)       # 1920
        data[ep]["f60_b2topo_1920"] = m5_b2_topo.reshape(N, -1)   # 1920
        data[ep]["f60_b4_std"] = ch_std[:, :, 4]                  # 60
        data[ep]["f60_std_all"] = ch_std.reshape(N, -1)           # 300

        # === B. Native 5-channel {FP2, O1, O2, C3, C4} pure-mdJPT representations ===
        # Order: 0=FP2, 1=O1, 2=O2, 3=C3, 4=C4
        h5 = m5[:, idx5, :, :]  # (N, 5, 5, 32)
        h5_mean = h5.mean(axis=-1)  # (N, 5, 5) -> 25
        h5_std = h5.std(axis=-1)    # (N, 5, 5) -> 25
        # 5-ch scalp-centered topography (ONLY using the 5 headband channels!)
        h5_topo = h5_mean - h5_mean.mean(axis=1, keepdims=True)  # (N, 5, 5)
        h5_topo_32 = h5 - h5.mean(axis=1, keepdims=True)         # (N, 5, 5, 32)

        # Neuroscientific spatial contrasts within {FP2, O1, O2, C3, C4} across all 32 filters & 5 blocks:
        #   LR asym: C4 - C3, O2 - O1
        #   AP grad: FP2 - 0.5*(O1+O2), FP2 - 0.5*(C3+C4), 0.5*(C3+C4) - 0.5*(O1+O2)
        c_lr_c = h5[:, 4] - h5[:, 3]                              # (N, 5, 32)
        c_lr_o = h5[:, 2] - h5[:, 1]                              # (N, 5, 32)
        c_ap_fo = h5[:, 0] - 0.5 * (h5[:, 1] + h5[:, 2])          # (N, 5, 32)
        c_ap_fc = h5[:, 0] - 0.5 * (h5[:, 3] + h5[:, 4])          # (N, 5, 32)
        c_ap_co = 0.5 * (h5[:, 3] + h5[:, 4]) - 0.5 * (h5[:, 1] + h5[:, 2])  # (N, 5, 32)
        contrasts_mean = np.stack([c_lr_c.mean(-1), c_lr_o.mean(-1), c_ap_fo.mean(-1), c_ap_fc.mean(-1), c_ap_co.mean(-1)], axis=1)  # (N, 5, 5) -> 25
        contrasts_32 = np.stack([c_lr_c, c_lr_o, c_ap_fo, c_ap_fc, c_ap_co], axis=1)  # (N, 5, 5, 32) -> 800

        # 5-channel cross-electrode MLLA filter-profile coherence (10 pairs x 5 blocks = 50 dims)
        coh_list = []
        for i in range(5):
            for j in range(i + 1, 5):
                vi = h5[:, i]  # (N, 5, 32)
                vj = h5[:, j]
                # Pearson correlation across the 32 MLLA filters for each block
                vi_c = vi - vi.mean(axis=-1, keepdims=True)
                vj_c = vj - vj.mean(axis=-1, keepdims=True)
                num = (vi_c * vj_c).sum(axis=-1)
                den = np.sqrt((vi_c ** 2).sum(axis=-1) * (vj_c ** 2).sum(axis=-1)).clip(1e-12)
                coh_list.append(num / den)  # (N, 5)
        h5_coh = np.hstack(coh_list)  # (N, 50)

        data[ep]["h5_raw"] = h5                                  # (N, 5, 5, 32)
        data[ep]["h5_mean25"] = h5_mean.reshape(N, -1)           # 25
        data[ep]["h5_b4_5"] = h5_mean[:, :, 4]                   # 5
        data[ep]["h5_b4_160"] = h5[:, :, 4, :].reshape(N, -1)    # 160 (5 ch x 32 filters, block 4!)
        data[ep]["h5_b2_160"] = h5[:, :, 2, :].reshape(N, -1)    # 160 (5 ch x 32 filters, block 2!)
        data[ep]["h5_b2topo_160"] = h5_topo_32[:, :, 2, :].reshape(N, -1)  # 160
        data[ep]["h5_b234_480"] = h5[:, :, 2:, :].reshape(N, -1) # 480
        data[ep]["h5_all_800"] = h5.reshape(N, -1)               # 800 (5 ch x 5 blocks x 32 filters!)
        data[ep]["h5_topo_800"] = h5_topo_32.reshape(N, -1)      # 800
        data[ep]["h5_compact75"] = np.c_[h5_mean.reshape(N, -1), h5_std.reshape(N, -1), h5_topo.reshape(N, -1)]  # 75
        data[ep]["h5_contrasts25"] = contrasts_mean.reshape(N, -1)  # 25
        data[ep]["h5_contrasts800"] = contrasts_32.reshape(N, -1)   # 800
        data[ep]["h5_coh50"] = h5_coh                               # 50
        data[ep]["h5_rich"] = np.c_[h5_mean.reshape(N, -1), h5_topo.reshape(N, -1), contrasts_mean.reshape(N, -1), h5_coh]  # 125
        # Also 5-ch log-band ratios from power? NO! Keep 100% pure mdJPT MLLA!
        # Note: block 2,3,4 of MLLA ARE temporal autocorrelations (spectral slope/alpha-theta proxy directly from MLLA!)
        # Add block ratios (lag3/lag1, lag2/lag1) per headband channel (spectral decay ratio from MLLA!)
        h5_decay = np.c_[
            (h5_mean[:, :, 4] - h5_mean[:, :, 2]),
            (h5_mean[:, :, 3] - h5_mean[:, :, 2]),
            (h5_mean[:, :, 4] / h5_mean[:, :, 2].clip(0.05)),
        ]  # 15
        data[ep]["h5_decay15"] = h5_decay
    return data, idx5


def fit_learnable_32filter_spatial(data, folds_by_ep, target_ep, k, block_idx=4, topo=False, ch_subset=None, mode="all_ds", reg_ch=1.0, reg_f=0.25):
    """Learnable bilinear MLLA 32-filter attention x spatial weights on (N, C, 32):
       y_hat = sum_c w_c * (sum_f softmax(a_f) * M_{c, f}) + b
       Total params = C + 32 + 1 (much lower DOF than C*32, preserves spatial-filter structure!)."""
    doms = [target_ep]
    if mode in ("within_ds", "all_ds") and target_ep in ("EO1", "EO2"):
        doms.append("EO2" if target_ep == "EO1" else "EO1")
    if mode == "all_ds":
        doms.extend(("both",) if target_ep in ("EO1", "EO2") else ("EO1", "EO2"))

    def prep_M(ep, m_mask):
        M = data[ep]["m5_raw"][:, :, block_idx, :] if ch_subset is None else data[ep]["h5_raw"][:, :, block_idx, :]
        if topo:
            M = M - M.mean(axis=1, keepdims=True)
        # Per-domain training-fold z-score per (c, f)
        mu = M[m_mask].mean(axis=0, keepdims=True)
        sd = M[m_mask].std(axis=0, keepdims=True).clip(1e-7)
        return (M[m_mask] - mu) / sd, (M - mu) / sd

    M_list, y_list, w_list = [], [], []
    Mall_main, ym_main, ys_main = None, 0.0, 1.0
    for idx_d, ep in enumerate(doms):
        m = folds_by_ep[ep] != k
        Mtr, Mall = prep_M(ep, m)
        ytr = data[ep]["y"][m]
        ym, ys = ytr.mean(), ytr.std().clip(1e-7)
        yz = (ytr - ym) / ys
        sw = v4aux.lds_weights(ytr, beta=0.35) if mode == "all_ds" else np.ones(len(ytr))
        if idx_d > 0 and target_ep == "both":
            sw = sw * 0.75
        M_list.append(Mtr); y_list.append(yz); w_list.append(sw)
        if idx_d == 0:
            Mall_main, ym_main, ys_main = Mall, ym, ys

    C = M_list[0].shape[1]
    M_tr = np.concatenate(M_list, axis=0)  # (N_tot, C, 32)
    y_tr = np.concatenate(y_list, axis=0)
    sw = np.concatenate(w_list, axis=0)
    sw = sw / sw.sum()

    # Initialize filter logits = 0 (uniform over 32 MLLA filters), spatial w = 0
    a_filt = np.zeros(32)
    w_ch = np.zeros(C)
    bias = np.zeros(1)
    params = dict(a=a_filt, w=w_ch, b=bias)
    mom = {p: np.zeros_like(v) for p, v in params.items()}
    var = {p: np.zeros_like(v) for p, v in params.items()}

    for epoch in range(1, 121):
        sf = soft(params["a"])                     # (32,)
        X_c = np.einsum("ncf,f->nc", M_tr, sf)     # (N_tot, C)
        pred = X_c @ params["w"] + params["b"][0]  # (N_tot,)
        err = pred - y_tr
        g_pred = sw * err                          # weighted MSE grad
        gw = X_c.T @ g_pred + reg_ch * params["w"]
        gb = np.array([g_pred.sum()])
        # Grad w.r.t. sf: dL/dsf_f = sum_n g_pred_n * sum_c w_c * M_{n,c,f}
        u_f = np.einsum("ncf,c->nf", M_tr, params["w"])
        g_sf = g_pred @ u_f
        ga = sf * (g_sf - g_sf @ sf) + reg_f * params["a"]

        for p, g in dict(a=ga, w=gw, b=gb).items():
            mom[p] = 0.9 * mom[p] + 0.1 * g
            var[p] = 0.999 * var[p] + 0.001 * (g ** 2)
            params[p] -= 0.02 * (mom[p] / (1 - 0.9 ** epoch)) / (np.sqrt(var[p] / (1 - 0.999 ** epoch)) + 1e-8)

    sf = soft(params["a"])
    pred_all = np.einsum("ncf,f->nc", Mall_main, sf) @ params["w"] + params["b"][0]
    te = folds_by_ep[target_ep] == k
    return pred_all[~te], pred_all[te], ym_main, ys_main


def probe_feature(data, rows_by_ep, prior, fkey, mode="all_ds", alpha=500.0, kernel="linear", w_scheme="lds", w_param=0.35, label=""):
    mses, rs, a1s, a2s, a2eos = [], [], [], [], []
    orig_mses = {}
    eo_mw_mses = []  # Multi-window (EO1 + EO2 averaged) on DS007609!
    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        c_mse, c_r, c_a1, c_a2 = [], [], [], []
        eo_oofs = {}
        for ep in ("EO1", "EO2", "both"):
            td = data[ep]
            y, folds, conds = td["y"], folds_by_ep[ep], td["conds"]
            oof = np.zeros(len(y))
            for k in range(5):
                te = folds == k
                if fkey.startswith("BILINEAR_"):
                    parts = fkey.split("_")
                    blk = int(parts[1][1:])
                    topo = parts[2] == "topo"
                    ch_sub = "5ch" if parts[3] == "5ch" else None
                    _, pte, ym, ys = fit_learnable_32filter_spatial(
                        data, folds_by_ep, ep, k, block_idx=blk, topo=topo, ch_subset=ch_sub, mode=mode, reg_ch=alpha
                    )
                else:
                    _, pte, ym, ys = v4aux.fit_branch_weighted(
                        data, folds_by_ep, ep, k, fkey, mode=mode, kernel=kernel, alpha=alpha, w_scheme=w_scheme, w_param=w_param
                    )
                oof[te] = ym + ys * pte
            if ep in ("EO1", "EO2"):
                eo_oofs[ep] = (y, oof)
            for c in (("NS", "SD") if ep == "both" else (ep,)):
                m = conds == c
                cc = joint.classes(y[m])
                mse_v = ((y[m] - oof[m]) ** 2).mean()
                c_mse.append(mse_v)
                c_r.append(np.corrcoef(y[m], oof[m])[0, 1] if np.std(oof[m]) > 1e-9 else 0.0)
                c_a1.append(roc_auc_score((cc >= 1).astype(int), oof[m]))
                a2 = roc_auc_score((cc == 2).astype(int), oof[m])
                c_a2.append(a2)
                if c in ("EO1", "EO2", "SD"):
                    a2eos.append(a2)
                if seed == "original":
                    orig_mses[c] = mse_v
        # Multi-window DS007609 EO1+EO2 averaged prediction
        y_eo = eo_oofs["EO1"][0]
        p_mw = 0.5 * (eo_oofs["EO1"][1] + eo_oofs["EO2"][1])
        eo_mw_mses.append(((y_eo - p_mw) ** 2).mean())

        mses.append(np.mean(c_mse)); rs.append(np.mean(c_r)); a1s.append(np.mean(c_a1)); a2s.append(np.mean(c_a2))
    print(
        f"  {label or fkey:32s} | 4S-MSE={np.mean(mses):6.2f} ORIG={mses[0]:6.2f} "
        f"(EO1={orig_mses['EO1']:5.1f} EO2={orig_mses['EO2']:5.1f} NS={orig_mses['NS']:5.1f} SD={orig_mses['SD']:5.1f}) | "
        f"r={np.mean(rs):+.3f} A1={np.mean(a1s):.3f} A2={np.mean(a2s):.3f}(eo={np.mean(a2eos):.3f}) | MW_EO={np.mean(eo_mw_mses):5.1f}",
        flush=True,
    )


def main():
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    data, idx5 = load_v8_data(rows_by_ep)

    print("\n=== A. 60-CHANNEL: UNLOCKING 32-DIM MLLA FILTER ATTENTION vs v7 UNIFORM MEAN (cross_ds) ===")
    probe_feature(data, rows_by_ep, prior, "b_mom_b4", alpha=800.0, label="[v7 ref] 60ch b4 mean (60d)")
    probe_feature(data, rows_by_ep, prior, "f60_b4_1920", alpha=8000.0, label="60ch b4 full 32f (1920d a=8k)")
    probe_feature(data, rows_by_ep, prior, "f60_b4_1920", alpha=20000.0, label="60ch b4 full 32f (1920d a=20k)")
    probe_feature(data, rows_by_ep, prior, "BILINEAR_b4_raw_60ch", alpha=1.5, label="60ch b4 Bilinear 32f-Att")
    probe_feature(data, rows_by_ep, prior, "b_mom_topo_b2", alpha=300.0, label="[v7 ref] 60ch b2 topo (60d)")
    probe_feature(data, rows_by_ep, prior, "f60_b2topo_1920", alpha=10000.0, label="60ch b2 topo 32f (1920d a=10k)")
    probe_feature(data, rows_by_ep, prior, "BILINEAR_b2_topo_60ch", alpha=1.5, label="60ch b2 topo Bilinear 32f-Att")
    probe_feature(data, rows_by_ep, prior, "f60_b4_std", alpha=500.0, label="60ch b4 filter-std (60d)")
    probe_feature(data, rows_by_ep, prior, "f60_std_all", alpha=2000.0, label="60ch all filter-std (300d)")

    print("\n=== B. NATIVE 5-CHANNEL HEADBAND {FP2, O1, O2, C3, C4} PURE-mdJPT SIGNAL (cross_ds) ===")
    probe_feature(data, rows_by_ep, prior, "h5_b4_5", alpha=100.0, label="5ch b4 mean (5d a=100)")
    probe_feature(data, rows_by_ep, prior, "h5_mean25", alpha=200.0, label="5ch 5-blk mean (25d a=200)")
    probe_feature(data, rows_by_ep, prior, "h5_b4_160", alpha=1000.0, label="5ch b4 x 32f (160d a=1000)")
    probe_feature(data, rows_by_ep, prior, "h5_b4_160", alpha=3000.0, label="5ch b4 x 32f (160d a=3000)")
    probe_feature(data, rows_by_ep, prior, "BILINEAR_b4_raw_5ch", alpha=0.8, label="5ch b4 Bilinear 32f-Att")
    probe_feature(data, rows_by_ep, prior, "h5_b2_160", alpha=1500.0, label="5ch b2 x 32f (160d a=1500)")
    probe_feature(data, rows_by_ep, prior, "h5_b2topo_160", alpha=1000.0, label="5ch b2 topo x 32f (160d a=1k)")
    probe_feature(data, rows_by_ep, prior, "BILINEAR_b2_topo_5ch", alpha=0.8, label="5ch b2 topo Bilinear 32f-Att")
    probe_feature(data, rows_by_ep, prior, "h5_b234_480", alpha=3000.0, label="5ch b234 x 32f (480d a=3k)")
    probe_feature(data, rows_by_ep, prior, "h5_all_800", alpha=5000.0, label="5ch all 5x32f (800d a=5k)")
    probe_feature(data, rows_by_ep, prior, "h5_topo_800", alpha=5000.0, label="5ch topo 5x32f (800d a=5k)")
    probe_feature(data, rows_by_ep, prior, "h5_compact75", alpha=500.0, label="5ch mean+std+topo (75d a=500)")
    probe_feature(data, rows_by_ep, prior, "h5_contrasts25", alpha=300.0, label="5ch LR+AP contrasts (25d)")
    probe_feature(data, rows_by_ep, prior, "h5_contrasts800", alpha=5000.0, label="5ch LR+AP x 32f (800d a=5k)")
    probe_feature(data, rows_by_ep, prior, "h5_coh50", alpha=500.0, label="5ch 10-pair MLLA coh (50d)")
    probe_feature(data, rows_by_ep, prior, "h5_decay15", alpha=150.0, label="5ch lag-decay ratio (15d)")
    probe_feature(data, rows_by_ep, prior, "h5_rich", alpha=800.0, label="5ch rich 125d (lin a=800)")
    probe_feature(data, rows_by_ep, prior, "h5_all_800", alpha=2.0, kernel="rbf", label="5ch all 800d (RBF a=2)")


if __name__ == "__main__":
    main()
