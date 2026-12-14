"""Teammate Smoke Test for `deploy_5ch/headband_5ch_predictor.py`.

Verifies zero-dataset CPU inference using ONLY files tracked in this repository:
  - `log/pretrain/ckpt/epoch=19.ckpt`
  - `deploy_5ch/weights/headband_5ch_heads.npz`

Run:
    python deploy_5ch/test_realtime_smoke.py
"""
from __future__ import annotations

import json
import numpy as np

from headband_5ch_predictor import HEADBAND_CHANNELS, HeadbandAnxietyPredictor


def make_synthetic_eeg(fs: float = 250.0, seconds: float = 15.0, seed: int = 0) -> np.ndarray:
    """Generate clean synthetic 5-channel EEG with realistic alpha (10 Hz) + theta (6 Hz) + 50 Hz mains."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(round(fs * seconds)), dtype=np.float64) / fs
    sigs = []
    for ch_i in range(5):
        alpha = (12.0 + 3.0 * ch_i) * np.sin(2 * np.pi * 10.2 * t + ch_i * 0.4)
        theta = 6.0 * np.sin(2 * np.pi * 6.0 * t + ch_i * 0.8)
        beta = 3.0 * np.sin(2 * np.pi * 18.0 * t + ch_i * 1.1)
        mains = 4.0 * np.sin(2 * np.pi * 50.0 * t)
        noise = rng.normal(0.0, 2.5, size=len(t))
        sigs.append(alpha + theta + beta + mains + noise)
    return np.asarray(sigs, dtype=np.float32)


def main():
    print(f"Loading 5-channel headband predictor for channels {HEADBAND_CHANNELS} on CPU...")
    predictor = HeadbandAnxietyPredictor(device="cpu")

    # 1. Single-block quick check at 250 Hz (15s)
    blk1_250 = make_synthetic_eeg(fs=250.0, seconds=15.0, seed=1)
    res_quick = predictor.predict(blk1_250, fs=250.0, mode="auto", notch_hz=50.0)
    print("\n[1] Quick Check Mode (1 block, 250 Hz, 15s):")
    print(json.dumps(res_quick, indent=2, ensure_ascii=False))
    assert 20 <= res_quick["stai_s_score"] <= 80
    assert res_quick["risk_tier"] in (0, 1, 2)

    # 2. Standard 2-block precision check at 500 Hz (2 x 15s) with baseline tracking
    blk1_500 = make_synthetic_eeg(fs=500.0, seconds=15.0, seed=2)
    blk2_500 = make_synthetic_eeg(fs=500.0, seconds=15.0, seed=3)
    res_2blk = predictor.predict([blk1_500, blk2_500], fs=500.0, mode="auto", notch_hz=50.0, baseline_score=35.0)
    print("\n[2] Standard Precision Mode (2 blocks, 500 Hz, 2x15s + baseline tracking):")
    print(json.dumps(res_2blk, indent=2, ensure_ascii=False))
    assert res_2blk["mode"] == "two_block_v15"
    assert abs(sum(res_2blk["tier_probs"].values()) - 1.0) < 1e-3

    # 3. Signal Quality Index (SQI) flatline detection test
    bad_blk = blk1_250.copy()
    bad_blk[0, :] = 0.0  # Simulate FP2 electrode detachment
    res_bad = predictor.predict(bad_blk, fs=250.0, mode="auto")
    print("\n[3] SQI Electrode Detachment Check (FP2 flatline):")
    print("SQI status:", res_bad["sqi"]["status"], "| warnings:", res_bad["sqi"]["blocks"][0]["warnings"])
    assert res_bad["sqi"]["status"] == "bad"

    print("\nALL REAL-TIME SMOKE TESTS PASSED!")


if __name__ == "__main__":
    main()
