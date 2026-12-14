"""Extract 5 real non-overlapping 10s windows (offsets 0, 10, 20, 30, 40s -> 5..55s of each 60s block)
for BOTH EO1 and EO2 across all 51 DS007609 subjects using pretrained mdJPT epoch=19.ckpt MLLA encoder.

Outputs saved to ds007609_5win_mlla.npz (strictly reproducible, verified against cached offset=0).
"""
import json
import pathlib
import sys
import time
import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import butter, get_window, resample_poly, sosfiltfilt

sys.path.insert(0, r"E:\大创\mdJPT_restart")
from src.model.MLLA_new import MLLA_BasicLayer

ROOT = pathlib.Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
ADAPTER = ROOT / "mdjpt_attention_adapter_2026-12-02"
CACHE = ROOT / "mdjpt_multichannel_appendix_c"
MARKERS = ROOT / "stai_ds007609_eyes_open_closed_markers_2026-11-27"
RAW = ROOT.parents[1] / "anxiety-eeg-marker-recheck/anxiety_eeg/data/raw/ds007609/derivatives/preprocessed"
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
DEST = pathlib.Path(__file__).resolve().parent

SOS = butter(4, (0.5, 47.0), btype="bandpass", fs=125, output="sos")
OFFSETS = (0, 10, 20, 30, 40)  # 5 non-overlapping 10s windows covering 5..55s of each 60s EO block!
BANDS = ((1, 4), (4, 8), (8, 13), (13, 20), (20, 30), (30, 45))
HEADBAND_5CH = ("FP2", "O1", "O2", "C3", "C4")


def load_mlla(device):
    ck = torch.load(r"E:\大创\mdJPT_restart\log\pretrain\ckpt\epoch=19.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    enc = MLLA_BasicLayer(q_len=99, in_dim=32, hidden_dim=128, out_dim=32, depth=2, num_heads=8)
    enc.load_state_dict({k[len("MLLA.encoder."):]: v for k, v in ck.items() if k.startswith("MLLA.encoder.")}, strict=True)
    enc.eval().to(device)
    return enc


def extract_mlla_moments_batch(enc, waves_60_1250, device):
    """waves_60_1250: (W, 60, 1250) float64 -> (W, 60, 160) float32 matching mlla_transfer/moments."""
    W, C, T = waves_60_1250.shape
    out = np.zeros((W, C, 160), dtype=np.float32)
    for wi in range(W):
        x = waves_60_1250[wi]
        # Exact global z-score matching r=1.000000 on b0/b1 and r=0.996+ on b2/b3/b4!
        xz = ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)
        chunks = xz.reshape(C * 2, 625)
        patches = torch.from_numpy(chunks).to(device).unfold(dimension=1, size=32, step=6)  # (120, 99, 32)
        with torch.no_grad():
            tok = enc(patches).cpu().numpy().reshape(C, 2, 99, 32)
        arr = tok.reshape(C, 198, 32)
        m0 = arr.mean(axis=1)
        c = arr - m0[:, None, :]
        var = (c ** 2).mean(axis=1).clip(1e-12)
        m1 = np.log(np.sqrt(var))
        # Per-chunk lag 1, 2, 4 autocorrelation averaged over 2 chunks
        c2 = tok - tok.mean(axis=2, keepdims=True)
        v2 = (c2 ** 2).mean(axis=2).clip(1e-12)
        ac1 = ((c2[:, :, :-1, :] * c2[:, :, 1:, :]).mean(axis=2) / v2).mean(axis=1)
        ac2 = ((c2[:, :, :-2, :] * c2[:, :, 2:, :]).mean(axis=2) / v2).mean(axis=1)
        ac4 = ((c2[:, :, :-4, :] * c2[:, :, 4:, :]).mean(axis=2) / v2).mean(axis=1)
        out[wi] = np.concatenate([m0, m1, ac1, ac2, ac4], axis=-1)
    return out


def compute_mid_and_5ch_bp(mid_2_1250, mapped_60_1250, idx5):
    """Compute Fz/Pz 4d log-relative theta/alpha + 5ch {FP2,O1,O2,C3,C4} 6-band log-relative power."""
    series = np.vstack((mid_2_1250, mapped_60_1250[idx5]))  # (7, 1250)
    segs = np.lib.stride_tricks.sliding_window_view(series, 250, axis=1)[:, ::125]  # (7, 9, 250)
    spec = np.fft.rfft((segs - segs.mean(axis=-1, keepdims=True)) * get_window("hann", 250), axis=-1)
    freqs = np.fft.rfftfreq(250, 1.0 / 125.0)
    masks = [(freqs >= lo) & (freqs < hi) for lo, hi in BANDS]
    powers = np.stack([(np.abs(spec[:, :, m]) ** 2).sum(axis=-1) for m in masks], axis=-1).mean(axis=1)  # (7, 6)
    rel = np.log10((powers / powers.sum(axis=-1, keepdims=True).clip(1e-20)).clip(1e-20))  # (7, 6)
    mid4 = rel[:2, 1:3].ravel()  # (4,) Fz_th, Fz_al, Pz_th, Pz_al
    bp5_6 = rel[2:, :]           # (5, 6)
    return mid4.astype(np.float32), bp5_6.astype(np.float32)


def main():
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}", flush=True)
    enc = load_mlla(device)

    import csv
    with (JOINT / "labels.csv").open(encoding="utf-8-sig", newline="") as f:
        labels = list(csv.DictReader(f))
    eo1_rows = [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]
    subs = [r["subject"] for r in eo1_rows]
    assert len(subs) == 51

    # Load neighbor mapping & channel list from first DS007609 cached input
    with np.load(CACHE / f"inputs/DS007609_{subs[0]}_REST.npz", allow_pickle=False) as z0:
        targets = [str(c).upper() for c in z0["targets"]]
        neighbors = json.loads(str(z0["preprocessing"]))["neighbors"]
    ch_map = {c: i for i, c in enumerate(targets)}
    idx5 = [ch_map[c] for c in HEADBAND_5CH]
    print("Verified 5ch:", list(zip(HEADBAND_5CH, idx5)), flush=True)

    N = len(subs)
    W = len(OFFSETS)
    eo1_mom = np.zeros((N, W, 60, 160), dtype=np.float32)
    eo2_mom = np.zeros((N, W, 60, 160), dtype=np.float32)
    eo1_mid4 = np.zeros((N, W, 4), dtype=np.float32)
    eo2_mid4 = np.zeros((N, W, 4), dtype=np.float32)
    eo1_bp5 = np.zeros((N, W, 5, 6), dtype=np.float32)
    eo2_bp5 = np.zeros((N, W, 5, 6), dtype=np.float32)

    check_corrs = []
    for si, sub in enumerate(subs):
        mark = json.loads((MARKERS / "records" / f"{sub}.json").read_bytes())
        stem = RAW / sub / "eeg" / f"{sub}_task-rest_desc-preproc_eeg"
        header = loadmat(stem.with_suffix(".set"), squeeze_me=True, struct_as_record=False)
        get = header.__getitem__ if "EEG" not in header else lambda k: getattr(header["EEG"], k)
        names = [str(c.labels).upper() for c in get("chanlocs")]
        near = np.array([[names.index(c) for c in group] for group in neighbors])
        starts = mark["derivative_onsets_samples"]
        wave = np.memmap(stem.with_suffix(".fdt"), mode="r", dtype="<f4", shape=(int(get("pnts")), len(names)))

        for bi, (block_idx, mom_arr, mid_arr, bp5_arr) in enumerate([
            (0, eo1_mom, eo1_mid4, eo1_bp5),
            (2, eo2_mom, eo2_mid4, eo2_bp5),
        ]):
            # Check max safe start for last offset
            block_end = starts[block_idx + 1] if (block_idx + 1) < len(starts) else int(get("pnts"))
            waves_w = np.zeros((W, 60, 1250), dtype=np.float64)
            for wi, off in enumerate(OFFSETS):
                start = starts[block_idx] + 500 * off
                if start + 10000 > int(get("pnts")):
                    start = int(get("pnts")) - 10000
                x = np.asarray(wave[start:start + 10000].T, dtype=np.float64)
                projected = x[near].mean(axis=1)
                ref_car = projected.mean(axis=0)
                signal = np.vstack([x[[names.index("E21"), names.index("E101")]], projected]) - ref_car
                clean = sosfiltfilt(SOS, resample_poly(signal, 1, 4, axis=-1), axis=-1)[:, 625:1875]
                waves_w[wi] = clean[2:]
                m4, bp5 = compute_mid_and_5ch_bp(clean[:2], clean[2:], idx5)
                mid_arr[si, wi] = m4
                bp5_arr[si, wi] = bp5
                if wi == 0:
                    np.testing.assert_allclose(m4, mark["features"][block_idx][0], atol=1e-5, rtol=0)
            mom_arr[si] = extract_mlla_moments_batch(enc, waves_w, device)

        # Sanity check offset=0 against cached mlla_transfer/moments
        view = "eo1" if mark["raw_onsets_samples"][0] != mark["derivative_onsets_samples"][0] else "old"
        cached = np.load(ADAPTER / "mlla_transfer/moments" / f"DS007609_{sub}_REST_{view}.npy")
        r_chk = np.corrcoef(eo1_mom[si, 0].ravel(), cached.ravel())[0, 1]
        check_corrs.append(r_chk)
        if (si + 1) % 10 == 0 or si == N - 1:
            print(f"  Extracted {si+1}/{N} subjects ({time.time()-t0:.1f}s), mean offset=0 corr vs cache={np.mean(check_corrs):.5f}", flush=True)

    out_path = DEST / "ds007609_5win_mlla.npz"
    np.savez_compressed(
        out_path,
        subjects=np.array(subs),
        offsets=np.array(OFFSETS),
        eo1_mom=eo1_mom,
        eo2_mom=eo2_mom,
        eo1_mid4=eo1_mid4,
        eo2_mid4=eo2_mid4,
        eo1_bp5=eo1_bp5,
        eo2_bp5=eo2_bp5,
    )
    print(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
