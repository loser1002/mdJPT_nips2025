"""Standalone Real-Time 5-Channel Headband Anxiety Predictor (`mdJPT` `channel_MLLA` + Exported Heads).

Hardware Target:
  - 5-channel dry/wet EEG headband in fixed channel order:
        ["FP2", "O1", "O2", "C3", "C4"]
  - Accepts ANY sampling rate `fs` (e.g., 125 / 250 / 256 / 500 Hz) via automatic notch + 0.5-45 Hz bandpass
    + polyphase resampling to 125 Hz.
  - Supports:
      * Standard Precision Mode (Recommended): Two independent 10-20s eyes-open blocks (`[block1, block2]`),
        using `v15` Proposal Continuous-Ordinal + Cross-Subject Ranking head (50.5% ACC / 50.3% BACC / 75% high-risk recall).
      * Quick Check Mode: Single 10-15s eyes-open block (`block1`), using `v14` `5ch_even3_e2` balanced 3-tier head
        (80.9% ±10 hit / 41.1% BACC / QWK +0.237).

Runtime Requirements:
  - ZERO 60-channel input at inference time; ZERO OpenNeuro dataset dependency.
  - Runs on CPU (< 100 ms) or CUDA (< 10 ms) using ONLY `log/pretrain/ckpt/epoch=19.ckpt`
    and `deploy_5ch/weights/headband_5ch_heads.npz`.
"""
from __future__ import annotations

from math import gcd
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, resample_poly, welch
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model import MLLA_new as mlla_mod
from src.model.MLLA_new import channel_MLLA

# CPU/CUDA-safe vectorized patchifier (avoids upstream hardcoded .to('cuda'))
mlla_mod.to_patch = lambda data, patch_size=50, stride=25: data[:, :, 0].unfold(1, patch_size, stride).contiguous()

HEADBAND_CHANNELS = ("FP2", "O1", "O2", "C3", "C4")
TARGET_FS = 125.0
WINDOW_SAMPLES = 1250  # 10.0 seconds @ 125 Hz
GRID = np.arange(20, 81, dtype=np.int32)
GRID_CLS = np.digitize(GRID, [38, 45])
RISK_LABELS = {
    0: "无焦虑风险 (<=37)",
    1: "轻微焦虑风险 (38-44)",
    2: "中高焦虑风险 (>=45)",
}
BAND_SLICES = (
    slice(0, 6),    # delta 1-4 Hz
    slice(6, 14),   # theta 4-8 Hz
    slice(14, 24),  # alpha 8-13 Hz
    slice(24, 38),  # low_beta 13-20 Hz
    slice(38, 58),  # high_beta 20-30 Hz
    slice(58, 88),  # gamma 30-45 Hz
)


def _sig(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def preprocess_5ch_eeg(
    eeg: np.ndarray,
    fs: float = 125.0,
    notch_hz: Optional[float] = 50.0,
    bandpass_hz: tuple = (0.5, 45.0),
    skip_filter: bool = False,
) -> np.ndarray:
    """Filter and resample raw `(5, T)` EEG to `125 Hz`, returning clean float32 `(5, T_125)`."""
    x = np.asarray(eeg, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 5:
        raise ValueError(f"Expected EEG array of shape (5, T) for {HEADBAND_CHANNELS}, got {x.shape}")
    if not np.all(np.isfinite(x)):
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

    # Remove DC offset per channel
    x = x - x.mean(axis=-1, keepdims=True)

    if not skip_filter:
        nyq = 0.5 * fs
        if notch_hz is not None and 0 < notch_hz < nyq:
            b_n, a_n = iirnotch(notch_hz / nyq, Q=30.0)
            if x.shape[-1] > 18:
                x = filtfilt(b_n, a_n, x, axis=-1)
        lo, hi = bandpass_hz
        hi_eff = min(hi, nyq * 0.96)
        if 0 < lo < hi_eff and x.shape[-1] > 27:
            b_bp, a_bp = butter(4, [lo / nyq, hi_eff / nyq], btype="bandpass")
            x = filtfilt(b_bp, a_bp, x, axis=-1)

    if abs(fs - TARGET_FS) > 1e-3:
        up = int(round(TARGET_FS))
        down = int(round(fs))
        g = gcd(up, down)
        x = resample_poly(x, up // g, down // g, axis=-1)

    return x.astype(np.float32)


def select_best_10s_window(x_125: np.ndarray, prefer_early_sec: float = 20.0) -> np.ndarray:
    """Pick the cleanest 10s (1250-sample) segment inside the first `prefer_early_sec` seconds
    (avoiding >20-30s drowsiness/habituation drift validated in DS004902/DS007609)."""
    T = x_125.shape[-1]
    if T < WINDOW_SAMPLES:
        raise ValueError(f"Recording too short after resampling to 125 Hz: need >= {WINDOW_SAMPLES} samples (10s), got {T}")
    if T == WINDOW_SAMPLES:
        return x_125

    max_end = min(T, int(round(prefer_early_sec * TARGET_FS)))
    if max_end < WINDOW_SAMPLES:
        max_end = WINDOW_SAMPLES

    # Slide by 1s (125 samples) within [0, max_end] and choose window with lowest extreme-amplitude / EMG burst score
    best_s, best_cost = 0, float("inf")
    for s in range(0, max_end - WINDOW_SAMPLES + 1, 125):
        seg = x_125[:, s : s + WINDOW_SAMPLES]
        std_c = np.std(seg, axis=-1).clip(1e-8)
        z_peak = float(np.max(np.abs(seg - seg.mean(axis=-1, keepdims=True)) / std_c[:, None]))
        # High-frequency ratio proxy via first-difference energy
        hf_ratio = float(np.mean(np.var(np.diff(seg, axis=-1), axis=-1) / (std_c ** 2)))
        cost = 0.6 * z_peak + 2.0 * hf_ratio
        if cost < best_cost:
            best_cost = cost
            best_s = s
    return x_125[:, best_s : best_s + WINDOW_SAMPLES]


def assess_signal_quality(seg_125: np.ndarray) -> Dict[str, Any]:
    """Compute lightweight real-time Signal Quality Index (SQI) for dry/wet 5ch headband."""
    _, psd = welch(seg_125.astype(np.float64), fs=TARGET_FS, nperseg=250, noverlap=125, axis=-1)
    psd_1_45 = psd[:, 2:90]
    tot = psd_1_45.sum(axis=-1).clip(1e-20)
    emg_ratio = psd_1_45[:, 58:88].sum(axis=-1) / tot  # 30-45 Hz / 1-45 Hz
    std_ch = seg_125.std(axis=-1)
    z_peak = np.max(np.abs(seg_125 - seg_125.mean(axis=-1, keepdims=True)) / std_ch[:, None].clip(1e-8), axis=-1)

    ch_report = {}
    warnings = []
    bad_count = 0
    for i, ch in enumerate(HEADBAND_CHANNELS):
        flat = bool(std_ch[i] < 1e-6)
        emg_hi = bool(emg_ratio[i] > 0.35)
        spike_hi = bool(z_peak[i] > 8.5)
        if flat:
            st = "bad"
            bad_count += 1
            warnings.append(f"{ch} 信号平坦/脱落，请检查电极接触")
        elif emg_hi or spike_hi:
            st = "warn"
            if emg_hi:
                warnings.append(f"{ch} 高频肌电偏高({emg_ratio[i]*100:.0f}%)，请放松额头或下颌")
            if spike_hi:
                warnings.append(f"{ch} 存在大幅瞬态伪迹/眨眼")
        else:
            st = "good"
        ch_report[ch] = dict(
            status=st,
            std=round(float(std_ch[i]), 5),
            emg_ratio=round(float(emg_ratio[i]), 4),
            peak_z=round(float(z_peak[i]), 2),
        )

    overall = "bad" if bad_count > 0 else ("warn" if len(warnings) >= 2 else "good")
    return dict(status=overall, warnings=warnings, channels=ch_report)


def compute_5ch_band_features(seg_125: np.ndarray) -> Dict[str, np.ndarray]:
    """Compute compact relative log-band power strictly from the 5 headband electrodes `{FP2, O1, O2, C3, C4}`."""
    _, psd = welch(seg_125.astype(np.float64), fs=TARGET_FS, nperseg=250, noverlap=125, axis=-1)
    pwr = psd[:, 2:90]  # (5, 88): 1.0..44.5 Hz at 0.5 Hz resolution
    b_sums = np.stack([pwr[:, sl].sum(axis=-1) for sl in BAND_SLICES], axis=-1)  # (5, 6)
    tot = b_sums.sum(axis=-1, keepdims=True).clip(1e-20)
    rel = np.log10((b_sums / tot).clip(1e-20))  # (5, 6)

    bp_tab15 = rel[:, 1:4].ravel()  # theta, alpha, low-beta x 5ch = 15 dims
    fp2_ta = rel[0, 1:3]
    cen_ta = 0.5 * (rel[3, 1:3] + rel[4, 1:3])
    occ_ta = 0.5 * (rel[1, 1:3] + rel[2, 1:3])
    glob_ta = rel[:, 1:3].mean(axis=0)
    lr_a = np.array([rel[2, 2] - rel[1, 2], rel[4, 2] - rel[3, 2]])
    bp_reg10 = np.r_[fp2_ta, cen_ta, occ_ta, glob_ta, lr_a]  # 10 dims
    return dict(h5_bp_reg10=bp_reg10, h5_bp_tab15=bp_tab15)


class HeadbandAnxietyPredictor:
    """Real-time 5-channel `{FP2, O1, O2, C3, C4}` STAI-S anxiety score & risk-tier predictor."""

    def __init__(
        self,
        ckpt_path: Optional[Union[str, Path]] = None,
        heads_path: Optional[Union[str, Path]] = None,
        device: Optional[str] = None,
    ):
        self.ckpt_path = Path(ckpt_path) if ckpt_path else REPO_ROOT / "log/pretrain/ckpt/epoch=19.ckpt"
        self.heads_path = Path(heads_path) if heads_path else Path(__file__).resolve().parent / "weights/headband_5ch_heads.npz"
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        if not self.ckpt_path.exists():
            raise FileNotFoundError(f"Backbone checkpoint not found: {self.ckpt_path}")
        if not self.heads_path.exists():
            raise FileNotFoundError(f"Exported 5ch head weights not found: {self.heads_path}")

        # 1. Load frozen `channel_MLLA` from `epoch=19.ckpt` (pure 5ch independent execution!)
        ck = torch.load(self.ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck
        mlla_sd = {k[len("MLLA."):]: v for k, v in sd.items() if k.startswith("MLLA.")}
        self.mlla = channel_MLLA(625, 32, 128, 32, 2, 6, 8).to(self.device).eval()
        self.mlla.load_state_dict(mlla_sd, strict=True)
        for p in self.mlla.parameters():
            p.requires_grad_(False)

        # 2. Load exported 5-channel prediction head weights
        with np.load(self.heads_path, allow_pickle=False) as z:
            self.H = {k: z[k] for k in z.files}

    @torch.inference_mode()
    def extract_5ch_features(self, seg_125: np.ndarray) -> Dict[str, np.ndarray]:
        """Extract all native 5-channel `mdJPT` MLLA + spectral features from a `(5, 1250)` 10s segment."""
        # Record-level z-score strictly across the 5 headband channels (zero 60ch dependency)
        x = seg_125.astype(np.float32)
        xz = (x - float(x.mean())) / (float(x.std()) + 1e-6)
        chunks = np.stack([xz[:, :625], xz[:, 625:]], axis=0).reshape(10, 625)  # (2*5, 625)
        patches = torch.from_numpy(chunks).to(self.device).unfold(1, 32, 6).contiguous()  # (10, 99, 32)
        tok_raw = self.mlla.encoder(patches).reshape(2, 5, 99, 32)

        # Exact stratified LayerNorm along time dim (99) independently per (channel, filter)
        m = tok_raw.mean(dim=-2, keepdim=True)
        s = tok_raw.std(dim=-2, unbiased=True, keepdim=True) + 1e-3
        tok = ((tok_raw - m) / s).permute(1, 0, 2, 3)  # (5, 2, 99, 32)

        arr = tok.reshape(5, 198, 32)
        m0 = arr.mean(dim=1)
        c_all = arr - m0.unsqueeze(1)
        m1 = 0.5 * torch.log((c_all * c_all).mean(dim=1).clamp_min(1e-12))
        c2 = tok - tok.mean(dim=2, keepdim=True)
        v2 = (c2 * c2).mean(dim=2).clamp_min(1e-12)
        ac1 = ((c2[:, :, :-1, :] * c2[:, :, 1:, :]).mean(dim=2) / v2).mean(dim=1)
        ac2 = ((c2[:, :, :-2, :] * c2[:, :, 2:, :]).mean(dim=2) / v2).mean(dim=1)
        ac4 = ((c2[:, :, :-4, :] * c2[:, :, 4:, :]).mean(dim=2) / v2).mean(dim=1)
        m5 = torch.stack([m0, m1, ac1, ac2, ac4], dim=1).cpu().numpy().astype(np.float64)  # (5, 5, 32)

        h5_b4_raw = m5[:, 4, :]  # (5, 32) for 32-filter bilinear attention
        h5_b4_5 = m5[:, 4, :].mean(axis=-1)  # (5,)
        ac_mean = m5[:, 2:5, :].mean(axis=-1)  # (5, 3): ac1, ac2, ac4
        # Lag-decay features: [ac1, ac2, ac4] + differences (ac1-ac2, ac2-ac4, ac1-ac4) -> wait match v8 h5_decay15 (15 dims)
        d12 = ac_mean[:, 0] - ac_mean[:, 1]
        d24 = ac_mean[:, 1] - ac_mean[:, 2]
        d14 = ac_mean[:, 0] - ac_mean[:, 2]
        h5_decay15 = np.concatenate([d12, d24, d14])  # (15,)

        bp = compute_5ch_band_features(seg_125)
        return dict(
            h5_b4_raw=h5_b4_raw,
            h5_b4_5=h5_b4_5,
            h5_decay15=h5_decay15,
            h5_bp_reg10=bp["h5_bp_reg10"],
            h5_bp_tab15=bp["h5_bp_tab15"],
        )

    def _score_streams(self, feat: Dict[str, np.ndarray]) -> Dict[str, float]:
        """Compute standardized 5-channel latent streams `[b_mlla, b_bp, s38, s45, s_cont]`."""
        H = self.H
        # 1. Bilinear 32-filter MLLA projection
        x_bi = (feat["h5_b4_raw"] - H["bi_mx"]) / H["bi_sx"]
        m_bi = float((x_bi @ H["bi_wf"]) @ H["bi_wch"] + H["bi_b"][0])

        def ridge_pred(key: str, prefix: str) -> float:
            xn = (feat[key] - H[f"{prefix}_mx"]) / H[f"{prefix}_sx"]
            return float(xn @ H[f"{prefix}_w"] + H[f"{prefix}_b"][0])

        m_b4 = ridge_pred("h5_b4_5", "r_b4")
        m_dc = ridge_pred("h5_decay15", "r_dc")
        bp1 = ridge_pred("h5_bp_reg10", "r_bp1")
        bp2 = ridge_pred("h5_bp_tab15", "r_bp2")

        b_mlla = 0.45 * m_bi + 0.30 * m_b4 + 0.25 * m_dc
        b_bp = 0.60 * bp1 + 0.40 * bp2
        s_cont = 0.55 * b_mlla + 0.45 * b_bp

        s38 = ridge_pred("h5_bp_reg10", "r_c38")
        s45 = 0.50 * ridge_pred("h5_b4_5", "r_c45a") + 0.50 * ridge_pred("h5_bp_tab15", "r_c45b")

        # Standardize each stream using export training stats
        raw_vec = np.array([b_mlla, b_bp, s38, s45], dtype=np.float64)
        z_vec = (raw_vec - H["stream_mx"]) / H["stream_sx"]
        return dict(
            s_cont=float(s_cont),
            b_mlla=float(b_mlla),
            b_bp=float(b_bp),
            s38=float(s38),
            s45=float(s45),
            z_vec=z_vec,
        )

    def _predict_quick_even3(self, st: Dict[str, Any]) -> Dict[str, Any]:
        """Single-block quick mode (`5ch_even3_e2` hierarchical monotonic 3-tier decision)."""
        H = self.H
        f_z = (st["s_cont"] - float(H["q_f_mx"][0])) / float(H["q_f_sx"][0])
        s38_z = (st["s38"] - float(H["q_s38_mx"][0])) / float(H["q_s38_sx"][0])
        s45_z = (st["s45"] - float(H["q_s45_mx"][0])) / float(H["q_s45_sx"][0])

        comb38 = 0.35 * s38_z + 0.35 * f_z + 0.30 * s45_z
        comb45 = 0.72 * s45_z + 0.28 * f_z
        q38 = float(_sig(H["cal38_a"][0] * comb38 + H["cal38_b"][0]))
        r45 = float(_sig(H["cal45_a"][0] * comb45 + H["cal45_b"][0]))

        p0 = 1.0 - q38
        p1 = q38 * (1.0 - r45)
        p2 = q38 * r45
        probs = np.array([p0, p1, p2], dtype=np.float64)
        probs = np.clip(probs, 0.0, 1.0)
        probs /= probs.sum()

        # Reference continuous score in STAI-S units + balanced 3-tier Bayes risk on integer grid 20..80
        y_center = float(H["y_mu"][0] + H["y_sd"][0] * st["s_cont"])
        y_exp = float(probs @ H["tier_means"])
        eff_center = 0.78 * y_center + 0.22 * y_exp

        cw = H["quick_cw"]  # inverse-prior balanced tier weights
        sq = (GRID - eff_center) ** 2
        miss = float(H["quick_cls_w"][0]) * np.array([
            sum(probs[c] * cw[c] for c in range(3) if c != gc) for gc in GRID_CLS
        ])
        pred_int = int(GRID[int(np.argmin(sq + miss))])
        tier = int(np.digitize(pred_int, [38, 45]))
        return dict(
            stai_s_score=pred_int,
            stai_s_cont=round(float(np.clip(y_center, 20.0, 80.0)), 2),
            risk_tier=tier,
            probs=probs,
        )

    def _predict_v15_proposal(self, st: Dict[str, Any]) -> Dict[str, Any]:
        """Standard 2-block precision mode (`v15` Proposal Continuous-Ordinal + Cross-Subject Ranking head)."""
        H = self.H
        zv = st["z_vec"]
        y_hat = float(H["y_mu"][0] + H["y_sd"][0] * (zv @ H["v15_w"] + H["v15_b"][0]))
        th1, th2, tau = float(H["v15_th1"][0]), float(H["v15_th2"][0]), float(H["v15_tau"][0])

        q0 = float(_sig((th1 - y_hat) / tau))
        q1 = float(_sig((th2 - y_hat) / tau))
        probs = np.array([q0, max(0.0, q1 - q0), max(0.0, 1.0 - q1)], dtype=np.float64)
        probs /= max(float(probs.sum()), 1e-12)

        y_exp = float(probs @ H["tier_means"])
        eff_center = 0.75 * y_hat + 0.25 * y_exp
        cw = H["v15_cw"]
        sq = (GRID - eff_center) ** 2
        miss = float(H["v15_cls_w"][0]) * np.array([
            sum(probs[c] * cw[c] for c in range(3) if c != gc) for gc in GRID_CLS
        ])
        pred_int = int(GRID[int(np.argmin(sq + miss))])
        tier = int(np.digitize(pred_int, [38, 45]))
        return dict(
            stai_s_score=pred_int,
            stai_s_cont=round(float(np.clip(y_hat, 20.0, 80.0)), 2),
            risk_tier=tier,
            probs=probs,
        )

    def predict(
        self,
        eeg: Union[np.ndarray, Sequence[np.ndarray]],
        fs: float = 125.0,
        mode: str = "auto",
        notch_hz: Optional[float] = 50.0,
        skip_filter: bool = False,
        baseline_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run end-to-end real-time inference on 1 block `(5, T)` or 2 blocks `[(5, T1), (5, T2)]`.

        Args:
            eeg: Single `(5, T)` array or list/tuple of 2 independent eyes-open blocks in order
                 `["FP2", "O1", "O2", "C3", "C4"]`.
            fs: Sampling rate in Hz of the input headband stream.
            mode: `"auto"` (uses `v15` for 2+ blocks, `quick_even3` for 1 block), `"v15"`, or `"quick_even3"`.
            notch_hz: Powerline notch frequency (`50.0` in China/EU, `60.0` in US, or `None`).
            skip_filter: Set `True` only if EEG is already clean 0.5-45 Hz filtered at 125 Hz.
            baseline_score: Optional previous resting STAI-S score for longitudinal worsening alert (`>= +5`).
        """
        t0 = time.perf_counter()
        blocks = list(eeg) if isinstance(eeg, (list, tuple)) else [eeg]
        if len(blocks) == 0:
            raise ValueError("Empty EEG block list.")

        sqi_list = []
        stream_list = []
        for blk in blocks:
            x125 = preprocess_5ch_eeg(blk, fs=fs, notch_hz=notch_hz, skip_filter=skip_filter)
            seg = select_best_10s_window(x125, prefer_early_sec=20.0)
            sqi_list.append(assess_signal_quality(seg))
            feat = self.extract_5ch_features(seg)
            stream_list.append(self._score_streams(feat))

        # Average latent streams across independent blocks (reduces dry-EEG variance & avoids >20s drowsiness)
        st_avg = dict(
            s_cont=float(np.mean([s["s_cont"] for s in stream_list])),
            b_mlla=float(np.mean([s["b_mlla"] for s in stream_list])),
            b_bp=float(np.mean([s["b_bp"] for s in stream_list])),
            s38=float(np.mean([s["s38"] for s in stream_list])),
            s45=float(np.mean([s["s45"] for s in stream_list])),
            z_vec=np.mean([s["z_vec"] for s in stream_list], axis=0),
        )

        use_mode = ("two_block_v15" if len(blocks) >= 2 else "quick_even3") if mode == "auto" else mode
        if use_mode in ("v15", "two_block_v15"):
            out = self._predict_v15_proposal(st_avg)
            mode_name = "two_block_v15" if len(blocks) >= 2 else "single_block_v15"
        else:
            out = self._predict_quick_even3(st_avg)
            mode_name = "quick_even3"

        score = out["stai_s_score"]
        tier = out["risk_tier"]
        probs = out["probs"]
        sqi_statuses = [q["status"] for q in sqi_list]
        overall_sqi = "bad" if "bad" in sqi_statuses else ("warn" if "warn" in sqi_statuses else "good")

        result: Dict[str, Any] = dict(
            stai_s_score=score,
            stai_s_continuous=out["stai_s_cont"],
            score_interval=[max(20, score - 5), min(80, score + 5)],
            risk_tier=tier,
            risk_label=RISK_LABELS[tier],
            tier_probs=dict(
                no_risk_le37=round(float(probs[0]), 4),
                mild_38_44=round(float(probs[1]), 4),
                high_ge45=round(float(probs[2]), 4),
            ),
            mode=mode_name,
            n_blocks=len(blocks),
            sqi=dict(status=overall_sqi, blocks=sqi_list),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

        if baseline_score is not None:
            delta = round(float(score - baseline_score), 1)
            result["personal_trend"] = dict(
                baseline_score=float(baseline_score),
                delta_score=delta,
                worsening_alert=bool(delta >= 5.0),
            )
        return result
