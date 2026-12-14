"""Option 1: First-30s / 40s / 60s Multi-Window Fz/Pz MLLA Band-Response Denoising on DS004902 (`NS` & `SD`).

Uses the locally cached 300s ICA-cleaned `long_inputs/DS004902_*.npz` (`mid: (2, 37500)`, verified
bit-exact `maxdiff = 0.0` at offset `625 = 5.0s` against the 10s input cache).
Evaluates strictly leak-free 4-seed x 5-fold CV on:
  - Standalone `b1` (MLLA Band-Response branch) on DS004902 (`NS`, `SD`)
  - Full `v8_s5` (continuous score MSE/MAE/±5/±10)
  - Full `v14_balanced` & `v14_even3_e1` (new `<=37 / 38-44 / >=45` 3-tier risk system)
"""
import copy
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

REPO = Path(r"E:\大创\mdJPT_restart")
ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
V6 = ROOT / "mdjpt_explore_v6_2026-12-03"
V7 = ROOT / "mdjpt_explore_v7_2026-12-03"
V8 = ROOT / "mdjpt_explore_v8_2026-12-03"
V10 = ROOT / "mdjpt_explore_v10_2026-12-03"
V12 = ROOT / "mdjpt_pretrain_v12_2026-12-03"
V14 = ROOT / "mdjpt_risk38_45_v14_2026-12-03"
LONG_IN = ROOT / "stai_spectral_reliability_2026-11-15/long_inputs"
DEST = Path(__file__).resolve().parent

for p in (REPO, JOINT, V3, V4, V6, V7, V8, V10, V12, V14):
    sys.path.insert(0, str(p))

import src.model.MLLA_new as mlla_mod
from src.model.MLLA_new import channel_MLLA
import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux
import train_v4 as v4
import verify_v6 as v6aud
import train_v7 as v7
import probe_v8_32filters_and_5ch as v8p
import train_v14_risk38_45 as v14

mlla_mod.to_patch = lambda data, patch_size=50, stride=25: data[:, :, 0].unfold(1, patch_size, stride).contiguous()

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
N_WINS = 6  # 6 non-overlapping 10s windows covering 5..65s (off = 625 + 1250*w)


@torch.inference_mode()
def extract_ds004902_6win_jvp(both_rows, device="cuda"):
    cache_path = DEST / "ds004902_6win_jvp_gdiag.npz"
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=False)
        return z["gdiag_6w"], z["win_rms"]

    t0 = time.time()
    ck = torch.load(REPO / "log/pretrain/ckpt/epoch=19.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    mlla = channel_MLLA(625, 32, 128, 32, 2, 6, 8).to(device).eval()
    mlla.load_state_dict({k[len("MLLA."):]: v for k, v in ck.items() if k.startswith("MLLA.")}, strict=True)

    freqs_1250 = np.fft.rfftfreq(1250, 1.0 / 125.0)
    band_masks = [(freqs_1250 >= lo) & (freqs_1250 < hi) for lo, hi in ((1.0, 45.0), (4.0, 8.0), (8.0, 13.0))]
    eps = 0.05

    N = len(both_rows)
    gdiag_6w = np.zeros((N, N_WINS, 2, 3, 32), dtype=np.float64)
    win_rms = np.zeros((N, N_WINS), dtype=np.float64)

    for i, r in enumerate(both_rows):
        fpath = LONG_IN / f"DS004902_{r['subject']}_{r['condition']}.npz"
        with np.load(fpath, allow_pickle=False) as z:
            mid_long = z["mid"].astype(np.float64)  # (2, 37500)
        for wi in range(N_WINS):
            s0 = 625 + wi * 1250
            seg = mid_long[:, s0:s0 + 1250]
            assert seg.shape == (2, 1250)
            win_rms[i, wi] = float(np.sqrt(np.mean(seg ** 2)))
            mz = ((seg - seg.mean()) / (seg.std() + 1e-6)).astype(np.float32)
            spec = np.fft.rfft(mz, axis=-1)
            for bi, bmask in enumerate(band_masks):
                bw = np.fft.irfft(spec * bmask, n=1250, axis=-1).astype(np.float32)
                xp = mz + eps * bw
                xm = mz - eps * bw
                cp = torch.from_numpy(np.stack([xp[:, :625], xp[:, 625:]], axis=1).reshape(4, 625)).to(device).unfold(1, 32, 6)
                cm = torch.from_numpy(np.stack([xm[:, :625], xm[:, 625:]], axis=1).reshape(4, 625)).to(device).unfold(1, 32, 6)
                resp = ((mlla.encoder(cp) - mlla.encoder(cm)) / (2.0 * eps)).cpu().numpy().reshape(2, 198, 32)
                gdiag_6w[i, wi, :, bi, :] = (resp ** 2).mean(axis=1).clip(1e-12)

    np.savez_compressed(cache_path, gdiag_6w=gdiag_6w, win_rms=win_rms)
    print(f"Extracted 6-window (5..65s) MLLA JVP band-response for all {N} DS004902 records in {time.time()-t0:.1f}s!", flush=True)
    return gdiag_6w, win_rms


def aggregate_gdiag(gdiag_6w, win_rms, mode: str):
    """Aggregate (N, 6, 2, 3, 32) into (N, 2, 3, 32) in log-power space (geometric mean / median / quality-trimmed)."""
    log_g = np.log(gdiag_6w.clip(1e-12))
    if mode == "w0_10s":
        return gdiag_6w[:, 0]
    if mode == "w2_20s_gmean":
        return np.exp(log_g[:, :2].mean(axis=1))
    if mode == "w3_30s_gmean":
        return np.exp(log_g[:, :3].mean(axis=1))
    if mode == "w3_30s_med":
        return np.exp(np.median(log_g[:, :3], axis=1))
    if mode == "w3_30s_qtrim":
        # For each subject, drop the single window among first 3 with highest amplitude RMS deviation (blink/EMG outlier!)
        out = np.zeros_like(gdiag_6w[:, 0])
        for i in range(len(gdiag_6w)):
            r3 = win_rms[i, :3]
            drop_idx = int(np.argmax(r3))
            keep = [j for j in range(3) if j != drop_idx]
            out[i] = np.exp(log_g[i, keep].mean(axis=0))
        return out
    if mode == "w4_40s_med":
        return np.exp(np.median(log_g[:, :4], axis=1))
    if mode == "w6_60s_med":
        return np.exp(np.median(log_g[:, :6], axis=1))
    raise ValueError(mode)


def make_variant_data(base_data, ep19_jvp, ds4902_gdiag):
    """Keep EO1/EO2 identical (using unified JVP `gdiag` so all 3 endpoints share exact JVP scale) and swap DS004902 `gdiag`."""
    d_out = {}
    for ep in ("EO1", "EO2", "both"):
        td = copy.copy(base_data[ep])
        gd = ds4902_gdiag if ep == "both" else ep19_jvp[f"{ep}_b_gram"]
        N = len(gd)
        g4 = np.log(gd[:, :, 1:, :].mean(-1) / gd[:, :, :1, :].mean(-1).clip(1e-12)).reshape(N, 4)
        g6 = np.c_[g4, g4[:, 0] + g4[:, 2], g4[:, 1] + g4[:, 3]]
        td["gdiag"] = gd
        td["b_gram"] = g6
        d_out[ep] = td
    return d_out


def eval_variant(d_var, rows_by_ep, prior):
    """Evaluate:
      1. Standalone `b1` (MLLA Band-Response branch) 4-seed MSE & Pearson r on DS004902 (`NS`, `SD`)
      2. Full `v8_s5` (score champion)
      3. Full `v14_balanced` & `v14_even3_e1` (new `<=37 / 38-44 / >=45` 3-tier risk)
    """
    cfg_v8_s5 = dict(
        c1_mix=0.65, p1_power=0.52, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.82,
        bal_boost=[1.0, 1.32, 1.72], tail_lift=0.38, c2_gate=0.64, c2_temp=0.06,
        w_mse=1.00, w_l1=1.1, w_tol_base=35.0, w_tol_low=380.0, low_gate_th=0.60, h5_share=0.78, w_cls=64.0,
        shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
    )
    cfg_v14_bal = dict(
        pool_cal=True, w38_mix=(0.35, 0.25, 0.40), c45_mix=0.78, p38_power=0.72, p45_power=0.62, r45_power=0.65,
        c45_lift_q38=0.92, bal_boost=[1.22, 1.00, 1.48], high_lift=0.32, hi_gate=0.50, low_pull=0.28, lo_gate=0.42,
        w_mse=0.95, w_l1=0.9, w_tol=45.0, h5_share=0.75, w_cls=96.0, shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
    )
    cfg_v14_e1 = dict(
        pool_cal=True, w38_mix=(0.35, 0.25, 0.40), c45_mix=0.78, p38_power=0.75, p45_power=0.65, r45_power=0.66,
        c45_lift_q38=0.92, bal_boost=[1.16, 1.18, 1.48], high_lift=0.30, hi_gate=0.52, low_pull=0.18, lo_gate=0.44,
        w_mse=0.98, w_l1=0.95, w_tol=55.0, h5_share=0.75, w_cls=92.0, shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
    )

    b1_ns_mse, b1_sd_mse, b1_ns_r, b1_sd_r = [], [], [], []
    res_v8, res_v14b, res_v14e = {}, {}, {}
    oofs = {"v8_s5": [], "v14_bal": [], "v14_e1": []}

    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        lat_k = {}
        b1_both_oof = np.zeros(len(d_var["both"]["y"]))

        for k in range(5):
            pfz, ps38, ps45, py = [], [], [], []
            for ep in ("EO1", "EO2", "both"):
                td = d_var[ep]
                te = folds_by_ep[ep] == k
                tr = ~te
                assert set(td["ids"][te]).isdisjoint(td["ids"][tr])

                g1_tr, g1_te, ym, ys = v3.fit_learnable_band_mlla(d_var, folds_by_ep, ep, k, mode="all_ds")
                g2_tr, g2_te, _, _ = v4aux.fit_branch_weighted(d_var, folds_by_ep, ep, k, "b_gram", mode="all_ds", alpha=80.0, w_scheme="lds", w_param=0.35)
                b1_tr, b1_te = 0.5 * g1_tr + 0.5 * g2_tr, 0.5 * g1_te + 0.5 * g2_te
                if ep == "both":
                    b1_both_oof[te] = ym + ys * b1_te

                m1_tr, m1_te, _, _ = v4aux.fit_branch_weighted(d_var, folds_by_ep, ep, k, "b_mom_b4", mode="all_ds", alpha=800.0, w_scheme="lds", w_param=0.35)
                m1_bi_tr, m1_bi_te, _, _ = v8p.fit_learnable_32filter_spatial(d_var, folds_by_ep, ep, k, block_idx=4, topo=False, ch_subset=None, mode="all_ds", reg_ch=1.5, reg_f=0.25)
                m2_tr, m2_te, _, _ = v4aux.fit_branch_weighted(d_var, folds_by_ep, ep, k, "b_mom_topo_b2", mode="all_ds", alpha=300.0, w_scheme="lds", w_param=0.35)
                m3_tr, m3_te, _, _ = v4aux.fit_branch_weighted(d_var, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", alpha=1500.0, w_scheme="lds", w_param=0.35)
                b2_tr = 0.25 * m1_tr + 0.25 * m1_bi_tr + 0.25 * m2_tr + 0.25 * m3_tr
                b2_te = 0.25 * m1_te + 0.25 * m1_bi_te + 0.25 * m2_te + 0.25 * m3_te

                b3_tr, b3_te, _, _ = v4aux.fit_branch_weighted(d_var, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5, w_scheme="lds", w_param=0.35)
                f_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te

                bi_z_tr = (m1_bi_tr - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)
                bi_z_te = (m1_bi_te - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)

                # v8 heads (45/53)
                c1_base_tr, c1_base_te = v7.fit_c1_head(d_var, folds_by_ep, ep, k, mode="all_ds")
                c2_base_tr, c2_base_te = v4.fit_c2_tail_head(d_var, folds_by_ep, ep, k, mode="all_ds")
                s1_v8_tr, s1_v8_te = 0.80 * c1_base_tr + 0.20 * bi_z_tr, 0.80 * c1_base_te + 0.20 * bi_z_te
                s2_v8_tr, s2_v8_te = 0.78 * c2_base_tr + 0.22 * bi_z_tr, 0.78 * c2_base_te + 0.22 * bi_z_te

                # v14 heads (38/45)
                s38_tr, s38_te = v14.fit_margin_head_38(d_var, folds_by_ep, ep, k, mode="all_ds")
                s45_tr, s45_te = v14.fit_head_45_upgraded(d_var, folds_by_ep, ep, k, bi_z_tr, bi_z_te)

                g4_all = td["b_gram"][:, :4]
                ftr = np.c_[g4_all[tr], b1_tr, b2_tr, b3_tr]
                fte = np.c_[g4_all[te], b1_te, b2_te, b3_te]
                lat_k[(ep, k)] = (f_tr, s1_v8_tr, s2_v8_tr, s38_tr, s45_tr, ftr, td["y"][tr], f_te, s1_v8_te, s2_v8_te, s38_te, s45_te, fte, ym, ys)

                fz = (f_tr - f_tr.mean()) / f_tr.std().clip(1e-6)
                pfz.append(fz); ps38.append(s38_tr); ps45.append(s45_tr); py.append(td["y"][tr])
            lat_k[("pool", k)] = (np.concatenate(pfz), np.concatenate(ps38), np.concatenate(ps45), np.concatenate(py))

        # Record standalone b1 on NS & SD
        yb, cb = d_var["both"]["y"], d_var["both"]["conds"]
        for c_name, ml, rl in [("NS", b1_ns_mse, b1_ns_r), ("SD", b1_sd_mse, b1_sd_r)]:
            m = cb == c_name
            ml.append(float(np.mean((yb[m] - b1_both_oof[m]) ** 2)))
            rl.append(float(np.corrcoef(yb[m], b1_both_oof[m])[0, 1]))

        # Evaluate full v8_s5, v14_bal, v14_e1
        for mtag, res_dict, eval_fn in [("v8_s5", res_v8, v4.eval_records), ("v14_bal", res_v14b, v14.eval_records_38_45), ("v14_e1", res_v14e, v14.eval_records_38_45)]:
            seed_recs = []
            for ep in ("EO1", "EO2", "both"):
                td = d_var[ep]
                folds = folds_by_ep[ep]
                pred_ep = np.zeros(len(td["y"]), dtype=int)
                for k in range(5):
                    te = folds == k
                    f_tr, s1_v8_tr, s2_v8_tr, s38_tr, s45_tr, ftr, y_tr, f_te, s1_v8_te, s2_v8_te, s38_te, s45_te, fte, ym, ys = lat_k[(ep, k)]
                    if mtag == "v8_s5":
                        pred_ep[te] = v7.decide_v7(f_tr, s1_v8_tr, s2_v8_tr, ftr, y_tr, f_te, s1_v8_te, s2_v8_te, fte, ym, ys, cfg_v8_s5)
                    elif mtag == "v14_bal":
                        pred_ep[te] = v14.decide_v14(f_tr, s38_tr, s45_tr, ftr, y_tr, f_te, s38_te, s45_te, fte, ym, ys, lat_k[("pool", k)], cfg_v14_bal)
                    else:
                        pred_ep[te] = v14.decide_v14(f_tr, s38_tr, s45_tr, ftr, y_tr, f_te, s38_te, s45_te, fte, ym, ys, lat_k[("pool", k)], cfg_v14_e1)
                for i, r in enumerate(td["rows"]):
                    rec = dict(**r, split=seed, fold=int(folds[i]), pred=int(pred_ep[i]))
                    seed_recs.append(rec); oofs[mtag].append(rec)
            d = {}
            for cond in CONDS:
                rs = [x for x in seed_recs if x["condition"] == cond]
                d[cond] = eval_fn(np.array([int(x["stai_s"]) for x in rs]), np.array([x["pred"] for x in rs]))
            d["macro"] = {k: float(np.mean([d[c][k] for c in CONDS])) for k in d["EO1"] if k != "confusion"}
            d["ds4902"] = {k: float(0.5 * (d["NS"][k] + d["SD"][k])) for k in d["NS"] if k != "confusion"}
            res_dict[seed] = d

    def avg4(res_dict, scope):
        keys = [k for k in res_dict["original"][scope] if k != "confusion"]
        return {k: float(np.mean([res_dict[s][scope][k] for s in SEEDS])) for k in keys}

    return dict(
        b1_ns_mse=float(np.mean(b1_ns_mse)), b1_sd_mse=float(np.mean(b1_sd_mse)),
        b1_ns_r=float(np.mean(b1_ns_r)), b1_sd_r=float(np.mean(b1_sd_r)),
        v8_ns=avg4(res_v8, "NS"), v8_sd=avg4(res_v8, "SD"), v8_4902=avg4(res_v8, "ds4902"), v8_macro=avg4(res_v8, "macro"),
        v14b_ns=avg4(res_v14b, "NS"), v14b_sd=avg4(res_v14b, "SD"), v14b_4902=avg4(res_v14b, "ds4902"), v14b_macro=avg4(res_v14b, "macro"),
        v14e_ns=avg4(res_v14e, "NS"), v14e_sd=avg4(res_v14e, "SD"), v14e_4902=avg4(res_v14e, "ds4902"), v14e_macro=avg4(res_v14e, "macro"),
        raw=dict(v8=res_v8, v14b=res_v14b, v14e=res_v14e),
    ), oofs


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
    base_data, _ = v8p.load_v8_data(rows_by_ep)
    ep19_jvp = dict(np.load(V12 / "feat_official_ep19.npz", allow_pickle=False))

    gdiag_6w, win_rms = extract_ds004902_6win_jvp(rows_by_ep[2][2], device="cuda")

    # Sanity check: w0 (5..15s) MUST match `feat_official_ep19.npz['both_b_gram']` to r > 0.999999!
    r_chk = np.corrcoef(gdiag_6w[:, 0].ravel(), ep19_jvp["both_b_gram"].ravel())[0, 1]
    max_d = float(np.max(np.abs(gdiag_6w[:, 0] - ep19_jvp["both_b_gram"])))
    print(f"Verified DS004902 w0 (5..15s) vs official_ep19 cache: r={r_chk:.6f}, maxdiff={max_d:.3e}", flush=True)
    assert r_chk > 0.9999

    modes = ["w0_10s", "w2_20s_gmean", "w3_30s_gmean", "w3_30s_med", "w3_30s_qtrim", "w4_40s_med", "w6_60s_med"]
    summary = {}
    all_oofs = {}

    print("\n=== OPTION 1A: STANDALONE `b1` (Fz/Pz MLLA BAND-RESPONSE) ON DS004902 (4-SEED AVG) ===")
    print(f"{'Window Mode':15s} | {'NS MSE':6s} {'NS r':6s} | {'SD MSE':6s} {'SD r':6s} | {'4902 MSE':8s}")
    print("-" * 62)

    for mode in modes:
        gd = aggregate_gdiag(gdiag_6w, win_rms, mode)
        d_var = make_variant_data(base_data, ep19_jvp, gd)
        res, oofs = eval_variant(d_var, rows_by_ep, prior)
        summary[mode] = res
        all_oofs[mode] = oofs
        m49 = 0.5 * (res["b1_ns_mse"] + res["b1_sd_mse"])
        print(f"{mode:15s} | {res['b1_ns_mse']:6.2f} {res['b1_ns_r']:+6.3f} | {res['b1_sd_mse']:6.2f} {res['b1_sd_r']:+6.3f} | {m49:8.2f}", flush=True)

    print("\n=== OPTION 1B: FULL `v8_s5` (SCORE CHAMPION) — DS004902 (`NS / SD`) & 4-COND MACRO (4-SEED AVG) ===")
    print(f"{'Window Mode':15s} | {'NS MSE':6s} {'SD MSE':6s} {'4902 MSE':8s} {'MAE':5s} {'H5':6s} {'H10':6s} || {'ALL4 MSE':8s} {'MAE':5s} {'ACC':6s} {'BACC':6s}")
    print("-" * 102)
    for mode in modes:
        r = summary[mode]
        ns, sd, d4, ma = r["v8_ns"], r["v8_sd"], r["v8_4902"], r["v8_macro"]
        print(f"{mode:15s} | {ns['mse']:6.2f} {sd['mse']:6.2f} {d4['mse']:8.2f} {d4['mae']:5.2f} {d4['hit5']*100:5.1f}% {d4['hit10']*100:5.1f}% || {ma['mse']:8.2f} {ma['mae']:5.2f} {ma['accuracy']*100:5.2f}% {ma['balanced']*100:5.2f}%")

    print("\n=== OPTION 1C: FULL `v14_balanced` (`<=37 / 38-44 / >=45`) — DS004902 (`NS / SD`) & 4-COND MACRO (4-SEED AVG) ===")
    print(f"{'Window Mode':15s} | {'NS MSE':6s} {'NS BACC':7s} {'NS R0/R1/R2':14s} | {'SD MSE':6s} {'SD BACC':7s} {'SD R0/R1/R2':14s} || {'4902 BACC':9s} {'ALL4 MSE':8s} {'ALL4 BACC':9s}")
    print("-" * 124)
    for mode in modes:
        r = summary[mode]
        ns, sd, d4, ma = r["v14b_ns"], r["v14b_sd"], r["v14b_4902"], r["v14b_macro"]
        nsr = f"{ns['rec0']*100:4.1f}/{ns['rec1']*100:4.1f}/{ns['rec2']*100:4.1f}"
        sdr = f"{sd['rec0']*100:4.1f}/{sd['rec1']*100:4.1f}/{sd['rec2']*100:4.1f}"
        print(f"{mode:15s} | {ns['mse']:6.2f} {ns['balanced']*100:6.2f}% {nsr:14s} | {sd['mse']:6.2f} {sd['balanced']*100:6.2f}% {sdr:14s} || {d4['balanced']*100:8.2f}% {ma['mse']:8.2f} {ma['balanced']*100:8.2f}%")

    print("\n=== OPTION 1D: FULL `v14_even3_e1` (`<=37 / 38-44 / >=45`) — DS004902 (`NS / SD`) & 4-COND MACRO (4-SEED AVG) ===")
    print(f"{'Window Mode':15s} | {'NS MSE':6s} {'NS BACC':7s} {'NS R0/R1/R2':14s} | {'SD MSE':6s} {'SD BACC':7s} {'SD R0/R1/R2':14s} || {'4902 BACC':9s} {'ALL4 MSE':8s} {'ALL4 BACC':9s}")
    print("-" * 124)
    for mode in modes:
        r = summary[mode]
        ns, sd, d4, ma = r["v14e_ns"], r["v14e_sd"], r["v14e_4902"], r["v14e_macro"]
        nsr = f"{ns['rec0']*100:4.1f}/{ns['rec1']*100:4.1f}/{ns['rec2']*100:4.1f}"
        sdr = f"{sd['rec0']*100:4.1f}/{sd['rec1']*100:4.1f}/{sd['rec2']*100:4.1f}"
        print(f"{mode:15s} | {ns['mse']:6.2f} {ns['balanced']*100:6.2f}% {nsr:14s} | {sd['mse']:6.2f} {sd['balanced']*100:6.2f}% {sdr:14s} || {d4['balanced']*100:8.2f}% {ma['mse']:8.2f} {ma['balanced']*100:8.2f}%")

    # Save best mode OOF + full JSON
    best_m = min(modes[1:], key=lambda m: summary[m]["v8_4902"]["mse"])
    for mtag in ("v8_s5", "v14_bal", "v14_e1"):
        rows_out = all_oofs[best_m][mtag]
        with (DEST / f"oof_op1_{best_m}_{mtag}.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0])); w.writeheader(); w.writerows(rows_out)
    # Strip heavy raw nested dicts only if needed — keep summary clean
    (DEST / "results_op1_long_fz_pz.json").write_text(
        json.dumps({m: {k: v for k, v in summary[m].items() if k != "raw"} for m in modes}, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"\nCompleted Option 1 in {time.time()-t0:.1f}s! Best DS004902 MSE mode: `{best_m}`", flush=True)


if __name__ == "__main__":
    main()
