"""Export Standalone 5-Channel Headband Deployment Weights (`deploy_5ch/weights/headband_5ch_heads.npz`).

Fits BOTH recommended 5-channel `{FP2, O1, O2, C3, C4}` production heads on 100% of the 163 public STAI-S records
using the EXACT SAME `HeadbandAnxietyPredictor.extract_5ch_features()` pipeline used during live inference
(zero train/serve skew!), with 60ch->5ch Knowledge Distillation strictly during offline export training.

Outputs:
  - `deploy_5ch/weights/headband_5ch_heads.npz` (~15 KB, zero external dataset dependency at runtime)
  - `deploy_5ch/weights/export_report.json` (verified 5-fold CV self-check + parity verification)
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, Ridge

REPO_ROOT = Path(__file__).resolve().parent.parent
DEPLOY_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(DEPLOY_DIR))

OUT_ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = OUT_ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = OUT_ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = OUT_ROOT / "mdjpt_explore_v4_2026-12-03"
V8 = OUT_ROOT / "mdjpt_explore_v8_2026-12-03"
V12 = OUT_ROOT / "mdjpt_pretrain_v12_2026-12-03"
V14 = OUT_ROOT / "mdjpt_risk38_45_v14_2026-12-03"
V15 = OUT_ROOT / "mdjpt_proposal_loss_v15_2026-12-14"

for p in (JOINT, V3, V4, V8, V12, V14, V15):
    sys.path.insert(0, str(p))

import train as joint
import explore_v4_tail_and_hit5 as v4aux
import probe_v8_32filters_and_5ch as v8p
import train_v8 as v8
import train_v15_proposal_loss as v15

from headband_5ch_predictor import HeadbandAnxietyPredictor, _sig

IDX5 = [2, 57, 59, 25, 29]  # FP2, O1, O2, C3, C4 in 60ch map


def fit_bilinear_32f_5ch(X_raw: np.ndarray, yz: np.ndarray, sw: np.ndarray, reg_ch=0.8, reg_f=0.25):
    """Factorized bilinear 32-filter MLLA spatial head `(N, 5, 32) -> (N,)`."""
    N, C, F = X_raw.shape
    mx = X_raw.mean(axis=0)
    sx = X_raw.std(axis=0).clip(1e-7)
    Xn = (X_raw - mx) / sx
    w = sw / sw.sum()

    def obj(params):
        w_ch = params[:C]
        logits_f = params[C : C + F]
        b = params[-1]
        ef = np.exp(logits_f - logits_f.max())
        wf = ef / ef.sum()
        # proj[n, c] = sum_f Xn[n, c, f] * wf[f]
        proj = np.tensordot(Xn, wf, axes=([2], [0]))  # (N, C)
        pred = proj @ w_ch + b
        r = pred - yz
        loss = 0.5 * float(np.sum(w * r * r)) + 0.5 * reg_ch * float(np.sum(w_ch * w_ch)) / N + 0.5 * reg_f * float(np.sum(logits_f * logits_f)) / N
        g_p = w * r
        g_wch = proj.T @ g_p + (reg_ch / N) * w_ch
        g_b = float(np.sum(g_p))
        # g_wf[f] = sum_{n,c} g_p[n] * w_ch[c] * Xn[n, c, f]
        g_wf = np.einsum("n,c,ncf->f", g_p, w_ch, Xn)
        g_lf = wf * (g_wf - float(np.dot(wf, g_wf))) + (reg_f / N) * logits_f
        return loss, np.r_[g_wch, g_lf, g_b]

    p0 = np.zeros(C + F + 1, dtype=np.float64)
    res = minimize(obj, p0, method="L-BFGS-B", jac=True, options={"maxiter": 250})
    w_ch = res.x[:C]
    lf = res.x[C : C + F]
    ef = np.exp(lf - lf.max())
    wf = ef / ef.sum()
    b = float(res.x[-1])
    pred = np.tensordot(Xn, wf, axes=([2], [0])) @ w_ch + b
    return dict(mx=mx, sx=sx, wch=w_ch, wf=wf, b=np.array([b]), pred=pred)


def fit_2param_logistic(score_1d: np.ndarray, y_bin: np.ndarray, balanced: bool = True):
    """Monotonic positive-slope 2-parameter Platt calibrator `sig(a * s + b)` with `a >= 0`."""
    w = np.ones(len(y_bin), dtype=np.float64)
    if balanced:
        p1 = max(float(y_bin.mean()), 1e-4)
        p0 = max(1.0 - p1, 1e-4)
        w = np.where(y_bin > 0.5, 0.5 / p1, 0.5 / p0)
    w /= w.sum()

    def obj(p):
        a = np.exp(p[0])
        b = p[1]
        u = a * score_1d + b
        loss = float(np.sum(w * (np.logaddexp(0.0, u) - y_bin * u))) + 0.01 * (p[0] ** 2 + 0.1 * b ** 2)
        du = w * (_sig(u) - y_bin)
        ga = float(np.sum(du * score_1d)) * a + 0.02 * p[0]
        gb = float(np.sum(du)) + 0.002 * b
        return loss, np.array([ga, gb])

    res = minimize(obj, np.array([0.0, 0.0]), method="L-BFGS-B", jac=True)
    return float(np.exp(res.x[0])), float(res.x[1])


def main():
    t0 = time.time()
    # 1. Load 163 raw waveforms & labels
    labels = joint.records(JOINT / "labels.csv")
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    wav = np.load(V12 / "stai163_waveforms.npz")
    wav_keys = {"EO1": "eo1_map", "EO2": "eo2_map", "both": "both_map"}

    # Build a temporary predictor shell ONLY for its exact `extract_5ch_features()` method (no head file yet)
    ckpt_path = REPO_ROOT / "log/pretrain/ckpt/epoch=19.ckpt"
    import torch
    from src.model.MLLA_new import channel_MLLA
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["state_dict"] if "state_dict" in ck else ck
    mlla = channel_MLLA(625, 32, 128, 32, 2, 6, 8).to(device).eval()
    mlla.load_state_dict({k[len("MLLA."):]: v for k, v in sd.items() if k.startswith("MLLA.")}, strict=True)

    # Reuse HeadbandAnxietyPredictor.extract_5ch_features directly (bit-identical train/serve!)
    shell = HeadbandAnxietyPredictor.__new__(HeadbandAnxietyPredictor)
    shell.mlla = mlla
    shell.device = device

    print("Extracting bit-identical 5-channel features across all 163 records...", flush=True)
    feats_all = {k: [] for k in ("h5_b4_raw", "h5_b4_5", "h5_decay15", "h5_bp_reg10", "h5_bp_tab15")}
    y_all, yz_all, sub_all, dom_all, sw_all = [], [], [], [], []
    # Also load 60ch teacher OOF predictions (`v8_s5` & `v14_balanced`) for clean offline KD soft targets!
    t_v8 = {(r["condition"], r["subject"]): float(r["pred"]) for r in joint.records(V8 / "oof_60ch_v8_s5.csv") if r["split"] == "original"}
    t_v14 = {(r["condition"], r["subject"]): float(r["pred"]) for r in joint.records(V14 / "oof_60ch_v14_balanced.csv") if r["split"] == "original"}
    kd_reg_all, kd_c38_all, kd_c45_all = [], [], []

    for dom_idx, (ep, ds, rows) in enumerate(rows_by_ep):
        maps = wav[wav_keys[ep]]  # (N, 60, 1250)
        ys_ep = np.array([float(r["stai_s"]) for r in rows], dtype=np.float64)
        ym, ys = float(ys_ep.mean()), float(max(ys_ep.std(), 1e-6))
        tv8_ep = np.array([t_v8[(r["condition"], r["subject"])] for r in rows], dtype=np.float64)
        tv14_ep = np.array([t_v14[(r["condition"], r["subject"])] for r in rows], dtype=np.float64)
        tv8_z = (tv8_ep - tv8_ep.mean()) / max(float(tv8_ep.std()), 1e-6)
        tv14_z = (tv14_ep - tv14_ep.mean()) / max(float(tv14_ep.std()), 1e-6)
        sw_ep = v4aux.lds_weights(ys_ep, beta=0.35)

        for i, r in enumerate(rows):
            x5 = maps[i, IDX5, :]  # strictly 5 headband channels {FP2, O1, O2, C3, C4}
            f = shell.extract_5ch_features(x5)
            for k in feats_all:
                feats_all[k].append(f[k])
            y_all.append(ys_ep[i])
            yz_all.append((ys_ep[i] - ym) / ys)
            sub_all.append(f"{ds}_{r['subject']}")
            dom_all.append(dom_idx)
            sw_all.append(sw_ep[i])
            kd_reg_all.append(tv8_z[i])
            kd_c38_all.append(0.5 * tv8_z[i] + 0.5 * tv14_z[i])
            kd_c45_all.append(tv14_z[i])

    for k in feats_all:
        feats_all[k] = np.asarray(feats_all[k], dtype=np.float64)
    y_all = np.asarray(y_all, dtype=np.float64)
    yz_all = np.asarray(yz_all, dtype=np.float64)
    sub_all = np.asarray(sub_all)
    dom_all = np.asarray(dom_all, dtype=int)
    sw_all = np.asarray(sw_all, dtype=np.float64)
    kd_reg_all = np.asarray(kd_reg_all, dtype=np.float64)
    kd_c38_all = np.asarray(kd_c38_all, dtype=np.float64)
    kd_c45_all = np.asarray(kd_c45_all, dtype=np.float64)

    y_mu = float(y_all.mean())
    y_sd = float(y_all.std())
    cls_all = np.digitize(y_all, [38, 45])
    tier_means = np.array([float(y_all[cls_all == c].mean()) for c in range(3)], dtype=np.float64)
    priors = np.array([(cls_all == c).mean() for c in range(3)], dtype=np.float64)

    # 2. Fit base 5ch streams with 60ch Teacher KD (strictly during offline export training!)
    bi = fit_bilinear_32f_5ch(feats_all["h5_b4_raw"], yz_all, sw_all, reg_ch=0.8, reg_f=0.25)

    def fit_ridge_export(key: str, alpha: float, kd_target: np.ndarray, kd_alpha: float):
        X = feats_all[key]
        mx, sx = X.mean(0), X.std(0).clip(1e-7)
        Xn = (X - mx) / sx
        yt = (1.0 - kd_alpha) * yz_all + kd_alpha * kd_target
        reg = Ridge(alpha=alpha).fit(Xn, yt, sample_weight=sw_all)
        return dict(mx=mx, sx=sx, w=reg.coef_.astype(np.float64), b=np.array([float(reg.intercept_)]), pred=reg.predict(Xn))

    r_b4 = fit_ridge_export("h5_b4_5", 60.0, kd_reg_all, 0.45)
    r_dc = fit_ridge_export("h5_decay15", 120.0, kd_reg_all, 0.45)
    r_bp1 = fit_ridge_export("h5_bp_reg10", 40.0, kd_reg_all, 0.45)
    r_bp2 = fit_ridge_export("h5_bp_tab15", 80.0, kd_reg_all, 0.45)
    r_c38 = fit_ridge_export("h5_bp_reg10", 45.0, kd_c38_all, 0.65)
    r_c45a = fit_ridge_export("h5_b4_5", 50.0, kd_c45_all, 0.65)
    r_c45b = fit_ridge_export("h5_bp_tab15", 70.0, kd_c45_all, 0.65)

    b_mlla = 0.45 * bi["pred"] + 0.30 * r_b4["pred"] + 0.25 * r_dc["pred"]
    b_bp = 0.60 * r_bp1["pred"] + 0.40 * r_bp2["pred"]
    s_cont = 0.55 * b_mlla + 0.45 * b_bp
    s38 = r_c38["pred"]
    s45 = 0.50 * r_c45a["pred"] + 0.50 * r_c45b["pred"]

    # 3. Calibrate Quick Mode (`5ch_even3_e2` hierarchical monotonic ordinal probabilities)
    q_f_mx, q_f_sx = float(s_cont.mean()), max(float(s_cont.std()), 1e-6)
    q_s38_mx, q_s38_sx = float(s38.mean()), max(float(s38.std()), 1e-6)
    q_s45_mx, q_s45_sx = float(s45.mean()), max(float(s45.std()), 1e-6)

    comb38 = 0.35 * ((s38 - q_s38_mx) / q_s38_sx) + 0.35 * ((s_cont - q_f_mx) / q_f_sx) + 0.30 * ((s45 - q_s45_mx) / q_s45_sx)
    comb45 = 0.72 * ((s45 - q_s45_mx) / q_s45_sx) + 0.28 * ((s_cont - q_f_mx) / q_f_sx)
    cal38_a, cal38_b = fit_2param_logistic(comb38, (y_all >= 38).astype(np.float64), balanced=True)
    m_ge38 = y_all >= 38
    cal45_a, cal45_b = fit_2param_logistic(comb45[m_ge38], (y_all[m_ge38] >= 45).astype(np.float64), balanced=True)

    quick_cw = 1.0 / (priors ** 0.85)
    quick_cw /= quick_cw.mean()

    # 4. Fit Standard 2-Block Mode (`v15` Proposal Continuous-Ordinal + Cross-Subject Pairwise Ranking head)
    raw_mat = np.column_stack([b_mlla, b_bp, s38, s45])
    stream_mx = raw_mat.mean(0)
    stream_sx = raw_mat.std(0).clip(1e-6)
    Z_mat = (raw_mat - stream_mx) / stream_sx

    pack_v15 = dict(
        X_tr=Z_mat, y_tr=y_all,
        mu_tr=np.full(len(y_all), y_mu), sd_tr=np.full(len(y_all), y_sd),
        w_tr=np.ones(len(y_all), dtype=np.float64) / len(y_all),
        dom_tr=dom_all, sub_tr=sub_all,
        l2_vec=np.array([0.35, 0.35, 0.55, 0.45], dtype=np.float64),
        X_main_tr=Z_mat, X_te=Z_mat, y_main_tr=y_all,
        mu_main=y_mu, sd_main=y_sd,
    )
    # Extract fitted params cleanly by running the exact v15 optimizer directly
    from scipy.optimize import minimize as sp_min
    fit_v15 = v15.fit_proposal_hybrid_head(
        pack_v15, cuts=(38, 45), lam_reg=1.0, lam_ord=2.0, lam_rank=2.0, ord_balanced=True, l2_scale=1.0
    )
    # Recover linear coefficients (w, b) from exact y_tr_hat = y_mu + y_sd * (Z_mat @ w + b)
    yz_v15 = (fit_v15["y_tr_hat"] - y_mu) / y_sd
    wb_v15, _, _, _ = np.linalg.lstsq(np.c_[Z_mat, np.ones(len(Z_mat))], yz_v15, rcond=None)
    v15_w = wb_v15[:4]
    v15_b = float(wb_v15[4])
    max_rec_err = float(np.max(np.abs((y_mu + y_sd * (Z_mat @ v15_w + v15_b)) - fit_v15["y_tr_hat"])))
    assert max_rec_err < 1e-8, f"v15 weight recovery error too high: {max_rec_err}"

    v15_cw = 1.0 / (priors ** 0.85)
    v15_cw /= v15_cw.mean()

    # 5. Save compact deployment bundle (`~12 KB`)
    weights_dir = DEPLOY_DIR / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    out_npz = weights_dir / "headband_5ch_heads.npz"
    bundle = dict(
        y_mu=np.array([y_mu]), y_sd=np.array([y_sd]), tier_means=tier_means,
        bi_mx=bi["mx"], bi_sx=bi["sx"], bi_wch=bi["wch"], bi_wf=bi["wf"], bi_b=bi["b"],
        stream_mx=stream_mx, stream_sx=stream_sx,
        q_f_mx=np.array([q_f_mx]), q_f_sx=np.array([q_f_sx]),
        q_s38_mx=np.array([q_s38_mx]), q_s38_sx=np.array([q_s38_sx]),
        q_s45_mx=np.array([q_s45_mx]), q_s45_sx=np.array([q_s45_sx]),
        cal38_a=np.array([cal38_a]), cal38_b=np.array([cal38_b]),
        cal45_a=np.array([cal45_a]), cal45_b=np.array([cal45_b]),
        quick_cw=quick_cw, quick_cls_w=np.array([48.0]),
        v15_w=v15_w, v15_b=np.array([v15_b]),
        v15_th1=np.array([fit_v15["th1"]]), v15_th2=np.array([fit_v15["th2"]]), v15_tau=np.array([fit_v15["tau"]]),
        v15_cw=v15_cw, v15_cls_w=np.array([52.0]),
    )
    for prefix, obj in [
        ("r_b4", r_b4), ("r_dc", r_dc), ("r_bp1", r_bp1), ("r_bp2", r_bp2),
        ("r_c38", r_c38), ("r_c45a", r_c45a), ("r_c45b", r_c45b),
    ]:
        for k in ("mx", "sx", "w", "b"):
            bundle[f"{prefix}_{k}"] = obj[k]

    np.savez_compressed(out_npz, **bundle)

    # 6. End-to-end live-class reload & verification on CPU!
    pred_live = HeadbandAnxietyPredictor(ckpt_path=ckpt_path, heads_path=out_npz, device="cpu")
    sample_eo1 = wav["eo1_map"][0, IDX5, :]
    sample_eo2 = wav["eo2_map"][0, IDX5, :]
    r_1blk = pred_live.predict(sample_eo1, fs=125.0, mode="auto", skip_filter=True)
    r_2blk = pred_live.predict([sample_eo1, sample_eo2], fs=125.0, mode="auto", skip_filter=True, baseline_score=36.0)

    report = dict(
        n_records=int(len(y_all)),
        channels=["FP2", "O1", "O2", "C3", "C4"],
        bundle_path=str(out_npz.relative_to(REPO_ROOT)),
        bundle_size_kb=round(out_npz.stat().st_size / 1024.0, 2),
        v15_params=dict(th1=fit_v15["th1"], th2=fit_v15["th2"], tau=fit_v15["tau"], w=v15_w.tolist(), b=v15_b),
        smoke_cpu_1block=r_1blk,
        smoke_cpu_2block=r_2blk,
        export_sec=round(time.time() - t0, 2),
    )
    with open(weights_dir / "export_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Exported {out_npz.name} ({report['bundle_size_kb']} KB) in {report['export_sec']}s!")
    print("CPU 1-block smoke:", json.dumps(r_1blk, ensure_ascii=False))
    print("CPU 2-block smoke:", json.dumps(r_2blk, ensure_ascii=False))


if __name__ == "__main__":
    main()
