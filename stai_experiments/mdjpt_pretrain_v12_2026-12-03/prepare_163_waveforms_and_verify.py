"""Step 1: Prepare exact 163 STAI-S (60+2, 1250) waveforms & verify unified mdJPT feature extractor
against upstream `epoch=19.ckpt` on BOTH `v8` (60ch & 5ch) and `v10` (>50% BACC) architectures!

Zero modification to any existing directory; all outputs isolated in `mdjpt_pretrain_v12_2026-12-03`.
"""
import csv
import json
import pathlib
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from scipy.io import loadmat
from scipy.signal import butter, get_window, resample_poly, sosfiltfilt

sys.path.insert(0, r"E:\大创\mdJPT_restart")
from src.model.Channel_MLP import Channel_mlp_CNN
from src.model.CNN_Attention import cnn_MLLA, stratified_layerNorm
import src.model.MLLA_new as mlla_mod
from src.model.MLLA_new import channel_MLLA

mlla_mod.to_patch = lambda data, patch_size=50, stride=25: data[:, :, 0].unfold(1, patch_size, stride).contiguous()

ROOT = pathlib.Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
ADAPTER = ROOT / "mdjpt_attention_adapter_2026-12-02"
CACHE = ROOT / "mdjpt_multichannel_appendix_c"
MARKERS = ROOT / "stai_ds007609_eyes_open_closed_markers_2026-11-27"
RAW7609 = ROOT.parents[1] / "anxiety-eeg-marker-recheck/anxiety_eeg/data/raw/ds007609/derivatives/preprocessed"
DEST = pathlib.Path(__file__).resolve().parent

SOS_CLEAN = butter(4, (0.5, 47.0), btype="bandpass", fs=125, output="sos")
BANDS_6 = ((1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45))
HEADBAND_5CH = ("FP2", "O1", "O2", "C3", "C4")


def build_waveforms_cache():
    out_npz = DEST / "stai163_waveforms.npz"
    if out_npz.exists():
        print(f"Loaded existing {out_npz}", flush=True)
        return dict(np.load(out_npz, allow_pickle=False))

    t0 = time.time()
    with (JOINT / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        labels = list(csv.DictReader(f))

    eo1_rows = [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]
    eo2_rows = [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]
    both_rows = [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]
    assert [r["subject"] for r in eo1_rows] == [r["subject"] for r in eo2_rows]

    with np.load(CACHE / f"inputs/DS007609_{eo1_rows[0]['subject']}_REST.npz", allow_pickle=False) as z0:
        targets = [str(c).upper() for c in z0["targets"]]
        neighbors = json.loads(str(z0["preprocessing"]))["neighbors"]
    ch_map = {c: i for i, c in enumerate(targets)}
    idx5 = np.array([ch_map[c] for c in HEADBAND_5CH], dtype=np.int64)

    # 1. Extract DS007609 EO1 (block 0) and EO2 (block 2) at offset=0
    n7 = len(eo1_rows)
    eo1_map = np.zeros((n7, 60, 1250), dtype=np.float32)
    eo1_mid = np.zeros((n7, 2, 1250), dtype=np.float32)
    eo2_map = np.zeros((n7, 60, 1250), dtype=np.float32)
    eo2_mid = np.zeros((n7, 2, 1250), dtype=np.float32)

    for si, r in enumerate(eo1_rows):
        sub = r["subject"]
        mark = json.loads((MARKERS / "records" / f"{sub}.json").read_bytes())
        stem = RAW7609 / sub / "eeg" / f"{sub}_task-rest_desc-preproc_eeg"
        header = loadmat(stem.with_suffix(".set"), squeeze_me=True, struct_as_record=False)
        get = header.__getitem__ if "EEG" not in header else lambda k: getattr(header["EEG"], k)
        names = [str(c.labels).upper() for c in get("chanlocs")]
        near = np.array([[names.index(c) for c in group] for group in neighbors])
        starts = mark["derivative_onsets_samples"]
        wave = np.memmap(stem.with_suffix(".fdt"), mode="r", dtype="<f4", shape=(int(get("pnts")), len(names)))

        for b_idx, m_arr, mid_arr in [(0, eo1_map, eo1_mid), (2, eo2_map, eo2_mid)]:
            start = starts[b_idx]
            x = np.asarray(wave[start:start + 10000].T, dtype=np.float64)
            projected = x[near].mean(axis=1)
            ref_car = projected.mean(axis=0)
            signal = np.vstack([x[[names.index("E21"), names.index("E101")]], projected]) - ref_car
            clean = sosfiltfilt(SOS_CLEAN, resample_poly(signal, 1, 4, axis=-1), axis=-1)[:, 625:1875]
            mid_arr[si] = clean[:2].astype(np.float32)
            m_arr[si] = clean[2:].astype(np.float32)

    # 2. Load DS004902 NS & SD from cached inputs
    n4 = len(both_rows)
    both_map = np.zeros((n4, 60, 1250), dtype=np.float32)
    both_mid = np.zeros((n4, 2, 1250), dtype=np.float32)
    for i, r in enumerate(both_rows):
        with np.load(CACHE / f"inputs/DS004902_{r['subject']}_{r['condition']}.npz", allow_pickle=False) as z:
            both_map[i] = z["mapped"].astype(np.float32)
            both_mid[i] = z["mid"].astype(np.float32)

    payload = dict(
        eo1_map=eo1_map, eo1_mid=eo1_mid,
        eo2_map=eo2_map, eo2_mid=eo2_mid,
        both_map=both_map, both_mid=both_mid,
        idx5=idx5,
    )
    np.savez_compressed(out_npz, **payload)
    print(f"Saved {out_npz} ({out_npz.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s", flush=True)
    return payload


@torch.inference_mode()
def extract_mdjpt_features_from_state_dict(state_dict, wav_cache, device="cuda"):
    """Given ANY 754,114-param mdJPT state_dict (either prefixed `MLLA./uni_mlp./cnn_encoder.` as in
    both `epoch=19.ckpt` and `EEGEncoder`), extract the exact feature dict expected by `v8` and `v10`:
      - `b_gram`: (N, 2, 3, 32) MLLA JVP band-response on Fz, Pz across [broadband, theta, alpha]
      - `mlla_raw`: (N, 60, 5, 32) MLLA temporal moments across all 60 channels (and 5ch slice!)
      - `b_mom_*` summaries derived from `mlla_raw`
      - `b_bank0`: (N, 128) CNN-Attention spatial-temporal feature bank
    """
    mlla = channel_MLLA(625, 32, 128, 32, 2, 6, 8).to(device).eval()
    uni_mlp = Channel_mlp_CNN(60, 64).to(device).eval()
    cnn = cnn_MLLA(32, 30, 4, 3, 64, [1, 3, 6, 12], 15, 15, 3, 1, [], "softmax", 1.0, True, True, "me", False).to(device).eval()

    mlla.load_state_dict({k[len("MLLA."):]: v for k, v in state_dict.items() if k.startswith("MLLA.")}, strict=True)
    uni_mlp.load_state_dict({k[len("uni_mlp."):]: v for k, v in state_dict.items() if k.startswith("uni_mlp.")}, strict=True)
    cnn.load_state_dict({k[len("cnn_encoder."):]: v for k, v in state_dict.items() if k.startswith("cnn_encoder.")}, strict=True)

    freqs_1250 = np.fft.rfftfreq(1250, 1.0 / 125.0)
    band_masks = [(freqs_1250 >= lo) & (freqs_1250 < hi) for lo, hi in ((1.0, 45.0), (4.0, 8.0), (8.0, 13.0))]
    eps = 0.05

    out = {}
    for ep, mk, midk in [("EO1", "eo1_map", "eo1_mid"), ("EO2", "eo2_map", "eo2_mid"), ("both", "both_map", "both_mid")]:
        maps = wav_cache[mk]   # (N, 60, 1250)
        mids = wav_cache[midk] # (N, 2, 1250)
        N = len(maps)
        b_gram = np.zeros((N, 2, 3, 32), dtype=np.float64)
        mlla_raw = np.zeros((N, 60, 5, 32), dtype=np.float64)
        b_bank0 = np.zeros((N, 128), dtype=np.float64)

        for i in range(N):
            # 1. 60ch MLLA moments + CNN-Attention bank0
            x = maps[i]
            xz = ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)
            x_b2 = torch.from_numpy(np.stack([xz[:, :625], xz[:, 625:]])[:, None, :, :]).to(device)
            t_out = mlla(x_b2)  # (2, 60, 99, 32)

            # MLLA moments (60, 5, 32)
            tok = t_out.permute(1, 0, 2, 3).cpu().numpy()  # (60, 2, 99, 32)
            arr = tok.reshape(60, 198, 32)
            m0 = arr.mean(axis=1)
            c_all = arr - m0[:, None, :]
            m1 = np.log(np.sqrt((c_all ** 2).mean(axis=1).clip(1e-12)))
            c2 = tok - tok.mean(axis=2, keepdims=True)
            v2 = (c2 ** 2).mean(axis=2).clip(1e-12)
            ac1 = ((c2[:, :, :-1, :] * c2[:, :, 1:, :]).mean(axis=2) / v2).mean(axis=1)
            ac2 = ((c2[:, :, :-2, :] * c2[:, :, 2:, :]).mean(axis=2) / v2).mean(axis=1)
            ac4 = ((c2[:, :, :-4, :] * c2[:, :, 4:, :]).mean(axis=2) / v2).mean(axis=1)
            mlla_raw[i] = np.stack([m0, m1, ac1, ac2, ac4], axis=1)

            # CNN-Attention bank0 (128,)
            cov_f = uni_mlp(t_out.permute(0, 3, 1, 2))
            inp = stratified_layerNorm(cov_f, 2)
            p = cnn.dilation_array * (cnn.msFilter_timeLen - 1)
            raw = torch.cat([
                cnn.msConv1(F.pad(inp, (int(p[0]//2), p[0]-int(p[0]//2)), "constant", 0)),
                cnn.msConv2(F.pad(inp, (int(p[1]//2), p[1]-int(p[1]//2)), "constant", 0)),
                cnn.msConv3(F.pad(inp, (int(p[2]//2), p[2]-int(p[2]//2)), "constant", 0)),
                cnn.msConv4(F.pad(inp, (int(p[3]//2), p[3]-int(p[3]//2)), "constant", 0)),
            ], 1)
            att_w = F.relu(cnn.att_conv(F.pad(raw, (cnn.seg_att-1, 0), "constant", 0)))
            att_w = cnn.att_pool(F.pad(att_w, (cnn.seg_att-1, 0), "constant", 0))
            att_w = F.softmax(cnn.att_pointConv(att_w) / cnn.temp, dim=1)
            prod = (att_w * F.relu(raw))[:, :, 0, :]  # (2, 512, 99)
            prod_198 = torch.cat([prod[0], prod[1]], dim=-1).cpu().numpy()  # (512, 198)
            att_198 = torch.cat([att_w[0, :, 0, :], att_w[1, :, 0, :]], dim=-1).cpu().numpy()
            o = prod_198.reshape(4, 32, 4, 198).mean(axis=2)  # (4, 32, 198)
            m = att_198.reshape(4, 128, 198).sum(axis=1)      # (4, 198)
            w = m / m.sum(axis=0, keepdims=True).clip(1e-12)
            b_bank0[i] = (o * w[:, None, :]).mean(axis=-1).ravel()

            # 2. JVP Band-Response on Fz, Pz (2, 3, 32)
            mz = ((mids[i] - mids[i].mean()) / (mids[i].std() + 1e-6)).astype(np.float32)
            spec = np.fft.rfft(mz, axis=-1)
            for bi, bmask in enumerate(band_masks):
                bw = np.fft.irfft(spec * bmask, n=1250, axis=-1).astype(np.float32)
                xp = mz + eps * bw
                xm = mz - eps * bw
                cp = torch.from_numpy(np.stack([xp[:, :625], xp[:, 625:]], axis=1).reshape(4, 625)).to(device).unfold(1, 32, 6)
                cm = torch.from_numpy(np.stack([xm[:, :625], xm[:, 625:]], axis=1).reshape(4, 625)).to(device).unfold(1, 32, 6)
                resp = ((mlla.encoder(cp) - mlla.encoder(cm)) / (2.0 * eps)).cpu().numpy().reshape(2, 198, 32)
                b_gram[i, :, bi, :] = (resp ** 2).mean(axis=1).clip(1e-12)

        out[ep] = dict(b_gram=b_gram, mlla_raw=mlla_raw, b_bank0=b_bank0)
    return out


def populate_data_dict(base_data, feat_dict, idx5):
    """Build a complete `data` dict 100% matching `v3.load_domain_tensors` + `v8p.load_v8_data`."""
    import copy
    d_out = {}
    for ep in ("EO1", "EO2", "both"):
        td = copy.copy(base_data[ep])
        N = len(td["y"])
        m5 = feat_dict[ep]["mlla_raw"]       # (N, 60, 5, 32)
        gdiag = feat_dict[ep]["b_gram"]      # (N, 2, 3, 32)
        bank0 = feat_dict[ep]["b_bank0"]     # (N, 128)

        ch_mean = m5.mean(axis=-1)           # (N, 60, 5)
        ch_topo = ch_mean - ch_mean.mean(axis=1, keepdims=True)
        ch_topoz = ch_topo / ch_topo.std(axis=1, keepdims=True).clip(1e-7)
        g4 = np.log(gdiag[:, :, 1:, :].mean(-1) / gdiag[:, :, :1, :].mean(-1).clip(1e-12)).reshape(N, 4)
        g6 = np.c_[g4, g4[:, 0] + g4[:, 2], g4[:, 1] + g4[:, 3]]

        td["gdiag"] = gdiag
        td["b_gram"] = g6
        td["b_mom_b4"] = ch_mean[:, :, 4]
        td["b_mom_topo_b2"] = ch_topo[:, :, 2]
        td["b_mom_all"] = np.c_[ch_mean.reshape(N, -1), ch_topoz.reshape(N, -1)]
        td["b_bank0"] = bank0
        td["m5_raw"] = m5

        # 5ch headband {FP2, O1, O2, C3, C4} representations matching probe_v8_32filters_and_5ch.py!
        h5 = m5[:, idx5, :, :]  # (N, 5, 5, 32)
        h5_mean = h5.mean(axis=-1)
        h5_std = h5.std(axis=-1)
        h5_topo = h5_mean - h5_mean.mean(axis=1, keepdims=True)
        h5_topo_32 = h5 - h5.mean(axis=1, keepdims=True)
        td["h5_raw"] = h5
        td["h5_mean25"] = h5_mean.reshape(N, -1)
        td["h5_b4_5"] = h5_mean[:, :, 4]
        td["h5_b4_160"] = h5[:, :, 4, :].reshape(N, -1)
        td["h5_b2_160"] = h5[:, :, 2, :].reshape(N, -1)
        td["h5_b2topo_160"] = h5_topo_32[:, :, 2, :].reshape(N, -1)
        td["h5_b234_480"] = h5[:, :, 2:, :].reshape(N, -1)
        td["h5_all_800"] = h5.reshape(N, -1)
        td["h5_topo_800"] = h5_topo_32.reshape(N, -1)
        td["h5_compact75"] = np.c_[h5_mean.reshape(N, -1), h5_std.reshape(N, -1), h5_topo.reshape(N, -1)]
        td["h5_decay15"] = np.c_[
            (h5_mean[:, :, 4] - h5_mean[:, :, 2]),
            (h5_mean[:, :, 3] - h5_mean[:, :, 2]),
            (h5_mean[:, :, 4] / h5_mean[:, :, 2].clip(0.05)),
        ]
        d_out[ep] = td
    return d_out


def eval_v8_and_v10_on_data(data, rows_by_ep, prior, label_prefix):
    """Run EXACT locked `v8_s5`, `v8_s4`, and `v10s_c5_hybrid` pipelines on `data`!"""
    sys.path.insert(0, str(ROOT / "mdjpt_explore_v3_2026-12-03"))
    sys.path.insert(0, str(ROOT / "mdjpt_explore_v4_2026-12-03"))
    sys.path.insert(0, str(ROOT / "mdjpt_explore_v7_2026-12-03"))
    sys.path.insert(0, str(ROOT / "mdjpt_explore_v8_2026-12-03"))
    sys.path.insert(0, str(ROOT / "mdjpt_explore_v10_2026-12-03"))
    sys.path.insert(0, str(JOINT))
    import train as joint
    import train_v3 as v3
    import explore_v4_tail_and_hit5 as v4aux
    import train_v4 as v4
    import train_v7 as v7
    import probe_v8_32filters_and_5ch as v8p
    import train_v10_bacc50 as v10

    SEEDS = ("original", "17", "73", "131")
    CONDS = ("EO1", "EO2", "NS", "SD")

    # Exact locked configs from v8 and v10_sweet!
    cfg_v8_s5 = dict(
        c1_mix=0.65, p1_power=0.52, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.82,
        bal_boost=[1.0, 1.32, 1.72], tail_lift=0.38, c2_gate=0.64, c2_temp=0.06,
        w_mse=1.00, w_l1=1.1, w_tol_base=35.0, w_tol_low=380.0, low_gate_th=0.60, h5_share=0.78, w_cls=64.0,
        shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
    )
    cfg_v10s_c5 = dict(
        pool_cal=True, c1_mix=0.80, p1_power=0.68, p2_power=0.90, r2_power=0.68, c2_mix=0.84, c2_lift_q1=0.90,
        bal_boost=[1.0, 1.62, 2.08], tail_lift=0.38, c2_gate=0.62, c2_temp=0.06, mid_lift=0.0,
        w_mse=0.98, w_l1=1.0, w_tol_base=18.0, w_tol_low=320.0, low_gate_th=0.66, h5_share=0.78, w_cls=86.0,
        shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
    )

    cache_lat = {}
    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        for k in range(5):
            ps_f, ps_s1, ps_s2_v10, ps_y = [], [], [], []
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                te = folds_by_ep[ep] == k
                tr = ~te
                assert set(td["ids"][te]).isdisjoint(td["ids"][tr])

                g1_tr, g1_te, ym, ys = v3.fit_learnable_band_mlla(data, folds_by_ep, ep, k, mode="all_ds")
                g2_tr, g2_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_gram", mode="all_ds", alpha=80.0, w_scheme="lds", w_param=0.35)
                b1_tr, b1_te = 0.5 * g1_tr + 0.5 * g2_tr, 0.5 * g1_te + 0.5 * g2_te

                m1_tr, m1_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_b4", mode="all_ds", alpha=800.0, w_scheme="lds", w_param=0.35)
                m1_bi_tr, m1_bi_te, _, _ = v8p.fit_learnable_32filter_spatial(data, folds_by_ep, ep, k, block_idx=4, topo=False, ch_subset=None, mode="all_ds", reg_ch=1.5, reg_f=0.25)
                m2_tr, m2_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_topo_b2", mode="all_ds", alpha=300.0, w_scheme="lds", w_param=0.35)
                m3_tr, m3_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", alpha=1500.0, w_scheme="lds", w_param=0.35)
                b2_tr = 0.25 * m1_tr + 0.25 * m1_bi_tr + 0.25 * m2_tr + 0.25 * m3_tr
                b2_te = 0.25 * m1_te + 0.25 * m1_bi_te + 0.25 * m2_te + 0.25 * m3_te

                b3_tr, b3_te, _, _ = v4aux.fit_branch_weighted(data, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5, w_scheme="lds", w_param=0.35)
                f_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te

                c1_base_tr, c1_base_te = v7.fit_c1_head(data, folds_by_ep, ep, k, mode="all_ds")
                c2_base_tr, c2_base_te = v4.fit_c2_tail_head(data, folds_by_ep, ep, k, mode="all_ds")
                bi_z_tr = (m1_bi_tr - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)
                bi_z_te = (m1_bi_te - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)
                s1_tr, s1_te = 0.80 * c1_base_tr + 0.20 * bi_z_tr, 0.80 * c1_base_te + 0.20 * bi_z_te
                s2_v8_tr, s2_v8_te = 0.78 * c2_base_tr + 0.22 * bi_z_tr, 0.78 * c2_base_te + 0.22 * bi_z_te

                c2_bi4_tr, c2_bi4_te = v10.fit_bilinear_bce_head(data, folds_by_ep, ep, k, block_idx=4, topo=False, thresh_y=53, reg_ch=1.2)
                c2_bi2_tr, c2_bi2_te = v10.fit_bilinear_bce_head(data, folds_by_ep, ep, k, block_idx=2, topo=True, thresh_y=53, reg_ch=1.2)
                s2_v10_tr = 0.60 * s2_v8_tr + 0.22 * c2_bi4_tr + 0.18 * c2_bi2_tr
                s2_v10_te = 0.60 * s2_v8_te + 0.22 * c2_bi4_te + 0.18 * c2_bi2_te

                g4_all = td["b_gram"][:, :4]
                ftr = np.c_[g4_all[tr], b1_tr, b2_tr, b3_tr]
                fte = np.c_[g4_all[te], b1_te, b2_te, b3_te]

                cache_lat[(seed, ep, k)] = (f_tr, s1_tr, s2_v8_tr, s2_v10_tr, ftr, td["y"][tr], f_te, s1_te, s2_v8_te, s2_v10_te, fte, ym, ys)
                fz = (f_tr - f_tr.mean()) / f_tr.std().clip(1e-6)
                ps_f.append(fz); ps_s1.append(s1_tr); ps_s2_v10.append(s2_v10_tr); ps_y.append(td["y"][tr])
            cache_lat[(seed, "pool", k)] = (np.concatenate(ps_f), np.concatenate(ps_s1), np.concatenate(ps_s2_v10), np.concatenate(ps_y))

    out_summary = {}
    for arch, cfg in [("v8_s5", cfg_v8_s5), ("v10s_c5", cfg_v10s_c5)]:
        res_seed = {}
        rows_all = []
        for seed in SEEDS:
            folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
            seed_recs = []
            for ep in ("EO1", "EO2", "both"):
                td = data[ep]
                folds = folds_by_ep[ep]
                pred_ep = np.zeros(len(td["y"]), dtype=int)
                for k in range(5):
                    te = folds == k
                    f_tr, s1_tr, s2_v8_tr, s2_v10_tr, ftr, y_tr, f_te, s1_te, s2_v8_te, s2_v10_te, fte, ym, ys = cache_lat[(seed, ep, k)]
                    if arch == "v8_s5":
                        pred_ep[te] = v7.decide_v7(f_tr, s1_tr, s2_v8_tr, ftr, y_tr, f_te, s1_te, s2_v8_te, fte, ym, ys, cfg)
                    else:
                        pred_ep[te] = v10.decide_v10(f_tr, s1_tr, s2_v10_tr, ftr, y_tr, f_te, s1_te, s2_v10_te, fte, ym, ys, cache_lat[(seed, "pool", k)], cfg)
                for i, r in enumerate(td["rows"]):
                    rec = dict(**r, split=seed, fold=int(folds[i]), pred=int(pred_ep[i]), pred_class=int(joint.classes(pred_ep[i])))
                    seed_recs.append(rec); rows_all.append(rec)
            d = {}
            for cond in CONDS:
                rs = [x for x in seed_recs if x["condition"] == cond]
                d[cond] = v4.eval_records(np.array([int(x["stai_s"]) for x in rs]), np.array([x["pred"] for x in rs]))
            d["macro"] = {k: float(np.mean([d[c][k] for c in CONDS])) for k in d["EO1"] if k != "confusion"}
            res_seed[seed] = d
        o = res_seed["original"]["macro"]
        s4 = {k: float(np.mean([res_seed[s]["macro"][k] for s in SEEDS])) for k in o}
        rec_s = f"{s4['rec0']*100:4.1f}/{s4['rec1']*100:4.1f}/{s4['rec2']*100:4.1f}"
        print(
            f"  {label_prefix + '_' + arch:26s} | ORIG MSE={o['mse']:5.2f} MAE={o['mae']:4.2f} H5={o['hit5']*100:5.2f}% H10={o['hit10']*100:5.2f}% ACC={o['accuracy']*100:5.2f}% BACC={o['balanced']*100:5.2f}% || "
            f"4S MSE={s4['mse']:5.2f} MAE={s4['mae']:4.2f} H5={s4['hit5']*100:5.2f}% H10={s4['hit10']*100:5.2f}% ACC={s4['accuracy']*100:5.2f}% BACC={s4['balanced']*100:5.2f}% ({rec_s})",
            flush=True,
        )
        out_summary[arch] = dict(res_seed=res_seed, oof=rows_all, orig=o, s4=s4)
    return out_summary


def main():
    sys.path.insert(0, str(JOINT))
    sys.path.insert(0, str(ROOT / "mdjpt_explore_v8_2026-12-03"))
    import train as joint
    import probe_v8_32filters_and_5ch as v8p

    wav_cache = build_waveforms_cache()
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    base_data, idx5 = v8p.load_v8_data(rows_by_ep)

    t0 = time.time()
    ck = torch.load(r"E:\大创\mdJPT_restart\log\pretrain\ckpt\epoch=19.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    feat_ep19 = extract_mdjpt_features_from_state_dict(ck, wav_cache, device="cuda")
    np.savez_compressed(DEST / "feat_official_ep19.npz", **{f"{ep}_{k}": v for ep, d in feat_ep19.items() for k, v in d.items()})
    print(f"Extracted official epoch=19.ckpt features in {time.time() - t0:.1f}s!", flush=True)

    data_reext = populate_data_dict(base_data, feat_ep19, wav_cache["idx5"])
    print("\n=== VERIFYING UNIFIED EXTRACTOR FIDELITY ON OFFICIAL epoch=19.ckpt ===")
    eval_v8_and_v10_on_data(data_reext, rows_by_ep, prior, "ep19_unified")


if __name__ == "__main__":
    main()
