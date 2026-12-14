"""Verify exact reproduction of mlla_moments (60, 160), band_response (2, 3, 34, 34), and CNN bank output
from raw (60, 1250) EEG using E:/大创/mdJPT_restart/log/pretrain/ckpt/epoch=19.ckpt."""
import pathlib
import sys
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, r"E:\大创\mdJPT_restart")
from src.model.MLLA_new import MLLA_BasicLayer

ROOT = pathlib.Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
ADAPTER = ROOT / "mdjpt_attention_adapter_2026-12-02"


def load_mlla_encoder(device="cpu"):
    ck = torch.load(r"E:\大创\mdJPT_restart\log\pretrain\ckpt\epoch=19.ckpt", map_location="cpu", weights_only=False)["state_dict"]
    enc = MLLA_BasicLayer(q_len=99, in_dim=32, hidden_dim=128, out_dim=32, depth=2, num_heads=8)
    enc_sd = {k[len("MLLA.encoder."):]: v for k, v in ck.items() if k.startswith("MLLA.encoder.")}
    missing, unexpected = enc.load_state_dict(enc_sd, strict=True)
    assert not missing and not unexpected
    enc.eval().to(device)
    return enc, ck


def run_mlla_chunks(enc, x_ch_t, device="cpu", zscore_mode="per_chunk"):
    """x_ch_t: (C, 1250) float32 -> (C, 2, 99, 32) MLLA tokens."""
    C, T = x_ch_t.shape
    assert T == 1250
    chunks = x_ch_t.reshape(C, 2, 625)  # (C, 2, 625)
    if zscore_mode == "per_chunk":
        chunks = (chunks - chunks.mean(axis=-1, keepdims=True)) / (chunks.std(axis=-1, keepdims=True) + 1e-6)
    elif zscore_mode == "per_ch":
        mu = x_ch_t.mean(axis=-1, keepdims=True)
        sd = x_ch_t.std(axis=-1, keepdims=True) + 1e-6
        chunks = ((x_ch_t - mu) / sd).reshape(C, 2, 625)
    elif zscore_mode == "global":
        chunks = ((x_ch_t - x_ch_t.mean()) / (x_ch_t.std() + 1e-6)).reshape(C, 2, 625)
    # Patchify: patch_size=32, stride=6 -> 99 patches
    # chunks shape (C*2, 625)
    flat = torch.from_numpy(chunks.reshape(C * 2, 625).astype(np.float32)).to(device)
    patches = flat.unfold(dimension=1, size=32, step=6)  # (C*2, 99, 32)
    with torch.no_grad():
        tok = enc(patches)  # (C*2, 99, 32)
    return tok.cpu().numpy().reshape(C, 2, 99, 32)


def compute_moments_candidates(tok):
    """tok: (60, 2, 99, 32) -> try candidate moment definitions against ref (60, 160)."""
    # Reshape to (60, 198, 32) or average over 2 chunks
    # Recall blocks: b0 mean ~0.05, b1 ~-0.37 (log std!), b2 ~0.10..0.69 (lag1 autocorr), b3 (lag2), b4 (lag3)
    out = {}
    for name, arr in [("concat198", tok.reshape(60, 198, 32)), ("chunk2", tok)]:
        if name == "concat198":
            m0 = arr.mean(axis=1)  # (60, 32)
            centered = arr - m0[:, None, :]
            var = (centered ** 2).mean(axis=1).clip(1e-12)
            m1 = np.log(np.sqrt(var))  # or 0.5*log(var)
            m1_var = np.log(var)
            ac = []
            for lag in (1, 2, 3):
                ac.append((centered[:, :-lag, :] * centered[:, lag:, :]).mean(axis=1) / var)
            out["concat_logstd"] = np.concatenate([m0, m1] + ac, axis=-1)
            out["concat_logvar"] = np.concatenate([m0, m1_var] + ac, axis=-1)
        else:
            # Per chunk mean, logstd, ac1, ac2, ac3, then mean over 2 chunks
            m0 = arr.mean(axis=2)  # (60, 2, 32)
            c = arr - m0[:, :, None, :]
            var = (c ** 2).mean(axis=2).clip(1e-12)
            m1 = np.log(np.sqrt(var))
            m1v = np.log(var)
            ac = [(c[:, :, :-lag, :] * c[:, :, lag:, :]).mean(axis=2) / var for lag in (1, 2, 3)]
            out["chunk_logstd"] = np.concatenate([m0.mean(1), m1.mean(1)] + [a.mean(1) for a in ac], axis=-1)
            out["chunk_logvar"] = np.concatenate([m0.mean(1), m1v.mean(1)] + [a.mean(1) for a in ac], axis=-1)
    return out


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc, _ = load_mlla_encoder(device)
    z = np.load(ROOT / "mdjpt_multichannel_appendix_c/inputs/DS004902_sub-39_NS.npz")
    x = z["mapped"].astype(np.float32)  # (60, 1250)
    ref = np.load(ADAPTER / "mlla_transfer/moments/DS004902_sub-39_NS_old.npy")

    for zmode in ("none", "per_chunk", "per_ch", "global"):
        tok = run_mlla_chunks(enc, x, device=device, zscore_mode=zmode)
        cands = compute_moments_candidates(tok)
        for cname, pred in cands.items():
            max_err = np.abs(pred - ref).max()
            mae = np.abs(pred - ref).mean()
            r = np.corrcoef(pred.ravel(), ref.ravel())[0, 1]
            if r > 0.90 or max_err < 0.2:
                print(f"MATCH zmode={zmode:10s} {cname:15s} | r={r:.6f} mae={mae:.6f} max_err={max_err:.6f}")
            else:
                b_rs = [round(float(np.corrcoef(pred[:, b*32:(b+1)*32].ravel(), ref[:, b*32:(b+1)*32].ravel())[0, 1]), 3) for b in range(5)]
                print(f"      zmode={zmode:10s} {cname:15s} | r={r:.4f} block_r={b_rs}")


if __name__ == "__main__":
    main()
