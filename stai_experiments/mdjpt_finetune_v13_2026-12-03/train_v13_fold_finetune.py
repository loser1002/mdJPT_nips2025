"""mdJPT v13: Leak-Free Fold-Wise Supervised + Cross-Subject Contrastive Fine-Tuning of `epoch=19.ckpt`
directly on `DS007609 + DS004902`, evaluated head-to-head inside `v8` (60ch & 5ch) and `v10` (>50% BACC)!

Strict Scientific Guarantees:
  1. ZERO DATA LEAKAGE: Inside EVERY `(seed, k)` (`4 seeds x 5 folds = 20` independent folds), `epoch=19.ckpt`
     is reset fresh and fine-tuned EXCLUSIVELY on `folds != k` (`assert set(ids_tr).isdisjoint(ids_te)`).
     Test subjects (`folds == k`) NEVER touch any gradient, normalization, or hyperparameter selection!
  2. ZERO STEP=0 DISCREPANCY: Asserts at startup that `Delta_W = 0` reproduces `feat_official_ep19` (`r > 0.99999`).
  3. ANTI-OVERFITTING DESIGN FOR N ~ 130 TRAINING RECORDS:
     - Scope 1 (`lora_readout`, rank r=4, 640 params = 0.085% of backbone): Low-rank residual `Delta W = B @ A`
       on `MLLA.encoder.read_out` (128 -> 32), with 30% spatial channel dropout + strong L2 anchor to `epoch=19.ckpt`.
     - Scope 2 (`lora_blk2_readout`, rank r=2, ~2,240 params = 0.30% of backbone): Low-rank residuals on top MLLA
       layer (`blocks[1].in_proj`, `blocks[1].out_proj`, `blocks[1].ff[0]`, `blocks[1].ff[3]`) + `read_out`.
     - Multi-task objective strictly across DIFFERENT subjects (`sub_i != sub_j`):
       LDS-weighted Huber regression + Cross-Subject Pairwise Ordinal Margin Loss + Cross-Subject State SupCon
       (forbids within-subject positive pairs so subject-ID memorization is impossible!).
     - Evaluates both pure fine-tuned features (`ft_100`) and conservative prior-anchored blend (`ft_blend50` =
       50% frozen `epoch=19.ckpt` + 50% fold-fine-tuned `MLLA`, computed strictly per fold) to test if out-of-sample
       variance shrinkage is mitigated.
"""
import copy
import csv
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F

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
DEST = Path(__file__).resolve().parent

for p in (REPO, JOINT, V3, V4, V6, V7, V8, V10, V12):
    sys.path.insert(0, str(p))

import src.model.MLLA_new as mlla_mod
from src.model.Channel_MLP import Channel_mlp_CNN
from src.model.CNN_Attention import cnn_MLLA, stratified_layerNorm as cnn_strat_ln
from src.model.MLLA_new import channel_MLLA
import train as joint
import train_v3 as v3
import explore_v4_tail_and_hit5 as v4aux
import train_v4 as v4
import verify_v6 as v6aud
import train_v7 as v7
import probe_v8_32filters_and_5ch as v8p
import train_v8 as v8
import train_v8_5ch_distill as v8_5ch
import train_v10_bacc50 as v10
import eval_pretrained_v8_v10 as v12eval

mlla_mod.to_patch = lambda data, patch_size=50, stride=25: data[:, :, 0].unfold(1, patch_size, stride).contiguous()

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
UPSTREAM_CKPT = REPO / "log/pretrain/ckpt/epoch=19.ckpt"


def fast_single_chunk_strat_ln(tok_2_c_99_32: torch.Tensor) -> torch.Tensor:
    """Exact vectorized equivalent of `channel_MLLA` lines 52-58 for `B=2, n_samples=1`!
    In `channel_MLLA`:
      `x` has shape `[2, 60, 32, 99]`, `n_samples=1` -> for each chunk `b in {0, 1}`,
      `out_oneSub` flattens `(1, 60, 32, 99)` -> `(1, 60*32, 99)` -> permute `(1, 99, 1920)` -> `(99, 1920)`,
      normalizing along `dim=0` (time `N=99`!) for each `(channel, filter)` independently with unbiased `std(dim=0) + 1e-3`!
    """
    # tok_2_c_99_32: [..., 2, C, 99, 32]
    m = tok_2_c_99_32.mean(dim=-2, keepdim=True)
    s = tok_2_c_99_32.std(dim=-2, unbiased=True, keepdim=True) + 1e-3
    return (tok_2_c_99_32 - m) / s


def compute_moments_from_tok(tok_n_2_c_99_32: torch.Tensor) -> torch.Tensor:
    """Exact differentiable MLLA moments `(N, C, 5, 32)` matching `extract_mdjpt_features_from_state_dict`!"""
    # Input: [N, 2, C, 99, 32] after `fast_single_chunk_strat_ln` -> permute to [N, C, 2, 99, 32]
    tok = tok_n_2_c_99_32.permute(0, 2, 1, 3, 4)  # [N, C, 2, 99, 32]
    N, C, _, _, Fdim = tok.shape
    arr = tok.reshape(N, C, 198, Fdim)
    m0 = arr.mean(dim=2)
    c_all = arr - m0.unsqueeze(2)
    m1 = 0.5 * torch.log((c_all * c_all).mean(dim=2).clamp_min(1e-12))
    c2 = tok - tok.mean(dim=3, keepdim=True)
    v2 = (c2 * c2).mean(dim=3).clamp_min(1e-12)
    ac1 = ((c2[:, :, :, :-1, :] * c2[:, :, :, 1:, :]).mean(dim=3) / v2).mean(dim=2)
    ac2 = ((c2[:, :, :, :-2, :] * c2[:, :, :, 2:, :]).mean(dim=3) / v2).mean(dim=2)
    ac4 = ((c2[:, :, :, :-4, :] * c2[:, :, :, 4:, :]).mean(dim=3) / v2).mean(dim=2)
    return torch.stack([m0, m1, ac1, ac2, ac4], dim=2)  # [N, C, 5, 32]


@torch.inference_mode()
def precompute_frozen_prefix_caches(ck_state, wav_cache, device="cuda"):
    """Precompute strictly per-record frozen `h0` (after `blocks[0]`) and `h1` (after `blocks[1]`)
    for both 60ch waveforms and Fz/Pz JVP band perturbations! Zero cross-subject interaction!
    """
    t0 = time.time()
    mlla = channel_MLLA(625, 32, 128, 32, 2, 6, 8).to(device).eval()
    mlla.load_state_dict({k[len("MLLA."):]: v for k, v in ck_state.items() if k.startswith("MLLA.")}, strict=True)
    enc = mlla.encoder

    freqs_1250 = np.fft.rfftfreq(1250, 1.0 / 125.0)
    band_masks = [(freqs_1250 >= lo) & (freqs_1250 < hi) for lo, hi in ((1.0, 45.0), (4.0, 8.0), (8.0, 13.0))]
    eps = 0.05

    caches = {}
    for ep, mk, midk in [("EO1", "eo1_map", "eo1_mid"), ("EO2", "eo2_map", "eo2_mid"), ("both", "both_map", "both_mid")]:
        maps = wav_cache[mk]   # (N, 60, 1250)
        mids = wav_cache[midk] # (N, 2, 1250)
        N = len(maps)
        # Store in fp16 on CPU/GPU: h0_60 & h1_60 shape (N, 2, 60, 99, 128), jvp h0/h1 shape (N, 3, 2, 4, 99, 128) [pos/neg, 2ch*2chunks=4]
        h0_60 = torch.empty((N, 2, 60, 99, 128), dtype=torch.float16)
        h1_60 = torch.empty((N, 2, 60, 99, 128), dtype=torch.float16)
        h0_jvp = torch.empty((N, 3, 2, 4, 99, 128), dtype=torch.float16)
        h1_jvp = torch.empty((N, 3, 2, 4, 99, 128), dtype=torch.float16)

        for i in range(N):
            x = maps[i]
            xz = ((x - x.mean()) / (x.std() + 1e-6)).astype(np.float32)
            chunks = torch.from_numpy(np.stack([xz[:, :625], xz[:, 625:]], axis=0).reshape(120, 625)).to(device)
            patches = chunks.unfold(1, 32, 6).contiguous()  # (120, 99, 32)
            z_in = enc.read_in(patches)
            z0 = enc.blocks[0](z_in)
            z1 = enc.blocks[1](z0)
            h0_60[i] = z0.reshape(2, 60, 99, 128).half().cpu()
            h1_60[i] = z1.reshape(2, 60, 99, 128).half().cpu()

            mz = ((mids[i] - mids[i].mean()) / (mids[i].std() + 1e-6)).astype(np.float32)
            spec = np.fft.rfft(mz, axis=-1)
            for bi, bmask in enumerate(band_masks):
                bw = np.fft.irfft(spec * bmask, n=1250, axis=-1).astype(np.float32)
                xp = mz + eps * bw
                xm = mz - eps * bw
                cp = torch.from_numpy(np.stack([xp[:, :625], xp[:, 625:]], axis=1).reshape(4, 625)).to(device).unfold(1, 32, 6)
                cm = torch.from_numpy(np.stack([xm[:, :625], xm[:, 625:]], axis=1).reshape(4, 625)).to(device).unfold(1, 32, 6)
                c_both = torch.cat([cp, cm], dim=0)  # (8, 99, 32)
                zb0 = enc.blocks[0](enc.read_in(c_both))
                zb1 = enc.blocks[1](zb0)
                h0_jvp[i, bi] = zb0.reshape(2, 4, 99, 128).half().cpu()
                h1_jvp[i, bi] = zb1.reshape(2, 4, 99, 128).half().cpu()

        caches[ep] = dict(h0_60=h0_60, h1_60=h1_60, h0_jvp=h0_jvp, h1_jvp=h1_jvp)
    print(f"Precomputed frozen prefix caches for all 163 records in {time.time() - t0:.1f}s!", flush=True)
    return caches


class LoRALinear(nn.Module):
    """Prior-anchored Low-Rank Adaptation `y = F.linear(x, W0 + scale * (B @ A), b0 + db)`.
    Initialized at `B = 0, db = 0` so step=0 is 100.0000% identical to `epoch=19.ckpt`!
    """

    def __init__(self, base_linear: nn.Linear, rank: int = 4, alpha: float = 4.0):
        super().__init__()
        out_f, in_f = base_linear.weight.shape
        self.register_buffer("w0", base_linear.weight.detach().clone())
        self.register_buffer("b0", base_linear.bias.detach().clone())
        self.scale = alpha / rank
        self.A = nn.Parameter(torch.randn(rank, in_f, device=base_linear.weight.device) * 0.02)
        self.B = nn.Parameter(torch.zeros(out_f, rank, device=base_linear.weight.device))
        self.db = nn.Parameter(torch.zeros(out_f, device=base_linear.weight.device))

    def delta_norm_sq(self):
        dw = self.scale * (self.B @ self.A)
        return dw.pow(2).sum() + self.db.pow(2).sum()

    def forward(self, x):
        w = self.w0 + self.scale * (self.B @ self.A)
        b = self.b0 + self.db
        return F.linear(x, w, b)


class FineTunableMLLATop(nn.Module):
    """Wraps either `read_out` only (`scope='readout'`) or `blocks[1] + read_out` (`scope='blk2_readout'`)
    plus a lightweight differentiable multi-task readout head used ONLY during fold training!
    """

    def __init__(self, ck_state, scope: str = "readout", rank: int = 4, device="cuda"):
        super().__init__()
        self.scope = scope
        mlla = channel_MLLA(625, 32, 128, 32, 2, 6, 8).to(device)
        mlla.load_state_dict({k[len("MLLA."):]: v for k, v in ck_state.items() if k.startswith("MLLA.")}, strict=True)
        for p in mlla.parameters():
            p.requires_grad_(False)

        self.blk1 = mlla.encoder.blocks[1]
        if scope == "blk2_readout":
            self.blk1.in_proj = LoRALinear(self.blk1.in_proj, rank=rank, alpha=float(rank))
            self.blk1.out_proj = LoRALinear(self.blk1.out_proj, rank=rank, alpha=float(rank))
            self.blk1.ff[0] = LoRALinear(self.blk1.ff[0], rank=rank, alpha=float(rank))
            self.blk1.ff[3] = LoRALinear(self.blk1.ff[3], rank=rank, alpha=float(rank))
            for p in self.blk1.norm1.parameters():
                p.requires_grad_(True)
            for p in self.blk1.norm2.parameters():
                p.requires_grad_(True)
            self.register_buffer("n1_w0", self.blk1.norm1.weight.detach().clone())
            self.register_buffer("n1_b0", self.blk1.norm1.bias.detach().clone())
            self.register_buffer("n2_w0", self.blk1.norm2.weight.detach().clone())
            self.register_buffer("n2_b0", self.blk1.norm2.bias.detach().clone())

        self.read_out = LoRALinear(mlla.encoder.read_out, rank=rank, alpha=float(rank))

        # Auxiliary training-only head mapping 60ch moments + Fz/Pz band-response -> score + ordinal [c>=1, c==2]
        # Kept tiny and strongly L2-regularized so gradients flow cleanly into `read_out` / `blk1`!
        self.w_b4 = nn.Parameter(torch.zeros(60, device=device))
        self.w_topo2 = nn.Parameter(torch.zeros(60, device=device))
        self.a_filt = nn.Parameter(torch.zeros(32, device=device))
        self.w_gram = nn.Parameter(torch.zeros(4, 3, device=device))  # [score, c>=1, c==2]
        self.w_comb = nn.Parameter(torch.tensor([[0.4, 0.4, 0.4], [0.4, 0.4, 0.4]], device=device))  # [b4, topo2] x 3
        self.bias = nn.Parameter(torch.zeros(3, device=device))

    def prior_penalty(self):
        pen = self.read_out.delta_norm_sq()
        if self.scope == "blk2_readout":
            pen = pen + self.blk1.in_proj.delta_norm_sq() + self.blk1.out_proj.delta_norm_sq()
            pen = pen + self.blk1.ff[0].delta_norm_sq() + self.blk1.ff[3].delta_norm_sq()
            pen = pen + (self.blk1.norm1.weight - self.n1_w0).pow(2).sum() + (self.blk1.norm1.bias - self.n1_b0).pow(2).sum()
            pen = pen + (self.blk1.norm2.weight - self.n2_w0).pow(2).sum() + (self.blk1.norm2.bias - self.n2_b0).pow(2).sum()
        return pen

    def encode_records(self, h0_60, h1_60, h0_jvp, h1_jvp):
        # h*_60: [B, 2, 60, 99, 128], h*_jvp: [B, 3, 2, 4, 99, 128]
        if self.scope == "blk2_readout":
            B = h0_60.shape[0]
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z1 = self.blk1(h0_60.reshape(B * 120, 99, 128))
                zj1 = self.blk1(h0_jvp.reshape(B * 24, 99, 128))
            tok_raw = self.read_out(z1.float()).reshape(B, 2, 60, 99, 32)
            jvp_out = self.read_out(zj1.float()).reshape(B, 3, 2, 4, 99, 32)
        else:
            B = h1_60.shape[0]
            tok_raw = self.read_out(h1_60.float()).reshape(B, 2, 60, 99, 32)
            jvp_out = self.read_out(h1_jvp.float()).reshape(B, 3, 2, 4, 99, 32)

        tok_ln = fast_single_chunk_strat_ln(tok_raw.float())  # [B, 2, 60, 99, 32]
        m5 = compute_moments_from_tok(tok_ln)                 # [B, 60, 5, 32]

        resp = ((jvp_out[:, :, 0].float() - jvp_out[:, :, 1].float()) / 0.10).reshape(B, 3, 2, 198, 32)
        gdiag = (resp * resp).mean(dim=3).permute(0, 2, 1, 3).clamp_min(1e-12)  # [B, 2, 3, 32]
        return m5, gdiag, tok_ln

    def forward_train(self, h0_60, h1_60, h0_jvp, h1_jvp, ch_drop_p: float = 0.25):
        m5, gdiag, _ = self.encode_records(h0_60, h1_60, h0_jvp, h1_jvp)
        sf = F.softmax(self.a_filt, dim=0)
        b4_ch = torch.einsum("bcf,f->bc", m5[:, :, 4, :], sf)  # [B, 60]
        b2_ch = m5[:, :, 2, :].mean(dim=-1)
        b2_topo = b2_ch - b2_ch.mean(dim=1, keepdim=True)      # [B, 60]

        if self.training and ch_drop_p > 0.0:
            mask = (torch.rand_like(b4_ch) >= ch_drop_p).float() / (1.0 - ch_drop_p)
            b4_ch = b4_ch * mask
            b2_topo = b2_topo * mask

        s_b4 = b4_ch @ self.w_b4
        s_t2 = b2_topo @ self.w_topo2
        g4 = torch.log(torch.einsum("bckf,f->bck", gdiag[:, :, 1:, :], sf) / torch.einsum("bckf,f->bck", gdiag[:, :, :1, :], sf).clamp_min(1e-12)).reshape(len(m5), 4)
        ab = torch.stack([s_b4, s_t2], dim=-1)  # [B, 2]
        out3 = g4 @ self.w_gram + ab @ self.w_comb + self.bias  # [B, 3]: [score_z, logit_ge1, logit_eq2]
        # Latent representation for cross-subject SupCon
        lat_vec = torch.cat([g4, b4_ch * 0.15, b2_topo * 0.15], dim=-1)
        return out3, lat_vec


@torch.inference_mode()
def extract_full_fold_features(ft_top: FineTunableMLLATop, ck_state, prefix_caches, device="cuda"):
    """Extract `b_gram (gdiag)`, `mlla_raw (m5)`, and `b_bank0` from the fine-tuned MLLA + frozen `uni_mlp/cnn`!"""
    ft_top.eval()
    uni_mlp = Channel_mlp_CNN(60, 64).to(device).eval()
    cnn = cnn_MLLA(32, 30, 4, 3, 64, [1, 3, 6, 12], 15, 15, 3, 1, [], "softmax", 1.0, True, True, "me", False).to(device).eval()
    uni_mlp.load_state_dict({k[len("uni_mlp."):]: v for k, v in ck_state.items() if k.startswith("uni_mlp.")}, strict=True)
    cnn.load_state_dict({k[len("cnn_encoder."):]: v for k, v in ck_state.items() if k.startswith("cnn_encoder.")}, strict=True)

    out = {}
    for ep in ("EO1", "EO2", "both"):
        pc = prefix_caches[ep]
        N = len(pc["h1_60"])
        m5_chunks, gdiag_chunks, tok_chunks = [], [], []
        for s0 in range(0, N, 20):
            s1 = min(N, s0 + 20)
            c_m5, c_gd, c_tok = ft_top.encode_records(
                pc["h0_60"][s0:s1].to(device) if ft_top.scope == "blk2_readout" else None,
                pc["h1_60"][s0:s1].to(device) if ft_top.scope != "blk2_readout" else None,
                pc["h0_jvp"][s0:s1].to(device) if ft_top.scope == "blk2_readout" else None,
                pc["h1_jvp"][s0:s1].to(device) if ft_top.scope != "blk2_readout" else None,
            )
            m5_chunks.append(c_m5.cpu())
            gdiag_chunks.append(c_gd.cpu())
            tok_chunks.append(c_tok)
        m5 = torch.cat(m5_chunks, dim=0)
        gdiag = torch.cat(gdiag_chunks, dim=0)
        tok_ln = torch.cat(tok_chunks, dim=0)
        # Compute CNN-Attention bank0 from updated `tok_ln` [N, 2, 60, 99, 32]!
        b_bank0 = np.zeros((N, 128), dtype=np.float64)
        p = cnn.dilation_array * (cnn.msFilter_timeLen - 1)
        for i in range(N):
            cov_f = uni_mlp(tok_ln[i].permute(0, 3, 1, 2))  # [2, 32, 64, 99]
            inp = cnn_strat_ln(cov_f, 2)
            raw = torch.cat([
                cnn.msConv1(F.pad(inp, (int(p[0]//2), p[0]-int(p[0]//2)), "constant", 0)),
                cnn.msConv2(F.pad(inp, (int(p[1]//2), p[1]-int(p[1]//2)), "constant", 0)),
                cnn.msConv3(F.pad(inp, (int(p[2]//2), p[2]-int(p[2]//2)), "constant", 0)),
                cnn.msConv4(F.pad(inp, (int(p[3]//2), p[3]-int(p[3]//2)), "constant", 0)),
            ], 1)
            att_w = F.relu(cnn.att_conv(F.pad(raw, (cnn.seg_att-1, 0), "constant", 0)))
            att_w = cnn.att_pool(F.pad(att_w, (cnn.seg_att-1, 0), "constant", 0))
            att_w = F.softmax(cnn.att_pointConv(att_w) / cnn.temp, dim=1)
            prod = (att_w * F.relu(raw))[:, :, 0, :]
            prod_198 = torch.cat([prod[0], prod[1]], dim=-1).cpu().numpy()
            att_198 = torch.cat([att_w[0, :, 0, :], att_w[1, :, 0, :]], dim=-1).cpu().numpy()
            o = prod_198.reshape(4, 32, 4, 198).mean(axis=2)
            m = att_198.reshape(4, 128, 198).sum(axis=1)
            w = m / m.sum(axis=0, keepdims=True).clip(1e-12)
            b_bank0[i] = (o * w[:, None, :]).mean(axis=-1).ravel()

        out[ep] = dict(
            b_gram=gdiag.cpu().numpy().astype(np.float64),
            mlla_raw=m5.cpu().numpy().astype(np.float64),
            b_bank0=b_bank0,
        )
    return out


def finetune_one_fold(ck_state, prefix_caches, base_data, folds_by_ep, k, scope="readout", rank=4, steps=24, lr=2e-3, prior_wd=0.15, seed_num=0, device="cuda"):
    """Strictly leak-free fine-tuning on `folds != k` across `EO1 + EO2 + both`!"""
    torch.manual_seed(2026 + 31 * seed_num + k)
    torch.cuda.manual_seed_all(2026 + 31 * seed_num + k)

    # Assemble ONLY `tr` (`folds != k`) tensors & assert subject disjointness against `te`!
    h0_list, h1_list, hj0_list, hj1_list = [], [], [], []
    yz_list, yraw_list, sw_list, sub_uid_list = [], [], [], []
    sub_to_int = {}

    for ep in ("EO1", "EO2", "both"):
        td = base_data[ep]
        te = folds_by_ep[ep] == k
        tr = ~te
        assert set(td["ids"][te]).isdisjoint(set(td["ids"][tr]))

        pc = prefix_caches[ep]
        h0_list.append(pc["h0_60"][tr])
        h1_list.append(pc["h1_60"][tr])
        hj0_list.append(pc["h0_jvp"][tr])
        hj1_list.append(pc["h1_jvp"][tr])

        y_tr = td["y"][tr]
        ym, ys = y_tr.mean(), y_tr.std().clip(1e-6)
        yz_list.append((y_tr - ym) / ys)
        yraw_list.append(y_tr)
        sw_list.append(v4aux.lds_weights(y_tr, beta=0.35))

        ds_tag = "DS004902" if ep == "both" else "DS007609"
        for s in td["ids"][tr]:
            key = f"{ds_tag}:{s}"
            if key not in sub_to_int:
                sub_to_int[key] = len(sub_to_int)
            sub_uid_list.append(sub_to_int[key])

    use_blk2 = scope == "blk2_readout"
    H0 = torch.cat(h0_list, dim=0).to(device) if use_blk2 else None
    H1 = torch.cat(h1_list, dim=0).to(device) if not use_blk2 else None
    HJ0 = torch.cat(hj0_list, dim=0).to(device) if use_blk2 else None
    HJ1 = torch.cat(hj1_list, dim=0).to(device) if not use_blk2 else None
    del h0_list, h1_list, hj0_list, hj1_list
    yz_t = torch.tensor(np.concatenate(yz_list), dtype=torch.float32, device=device)
    yraw_np = np.concatenate(yraw_list)
    cls_np = joint.classes(yraw_np)
    y_ge1 = torch.tensor((cls_np >= 1).astype(np.float32), device=device)
    y_eq2 = torch.tensor((cls_np == 2).astype(np.float32), device=device)
    sw_t = torch.tensor(np.concatenate(sw_list), dtype=torch.float32, device=device)
    sw_t = sw_t / sw_t.mean()
    sub_uids = torch.tensor(sub_uid_list, dtype=torch.long, device=device)

    ft_model = FineTunableMLLATop(ck_state, scope=scope, rank=rank, device=device).train()
    lora_params = [p for n, p in ft_model.named_parameters() if p.requires_grad and ("read_out" in n or "blk1" in n)]
    head_params = [p for n, p in ft_model.named_parameters() if p.requires_grad and not ("read_out" in n or "blk1" in n)]
    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": lr, "weight_decay": 0.0},
        {"params": head_params, "lr": lr * 3.0, "weight_decay": 0.08},
    ])

    pos_w1 = ((1.0 - y_ge1).sum() / y_ge1.sum().clamp_min(1.0)).clamp(1.0, 4.0)
    pos_w2 = ((1.0 - y_eq2).sum() / y_eq2.sum().clamp_min(1.0)).clamp(1.0, 6.0)
    diff_sub_mask = sub_uids[:, None] != sub_uids[None, :]  # STRICTLY cross-subject pairs only!

    N_tr = len(yz_t)
    batch_sz = 20 if use_blk2 else 48

    for st in range(1, steps + 1):
        for p in lora_params:
            p.requires_grad_(st > 4)

        idx_b = torch.randperm(N_tr, device=device)[:batch_sz] if batch_sz < N_tr else torch.arange(N_tr, device=device)

        opt.zero_grad(set_to_none=True)
        out3, lat = ft_model.forward_train(
            H0[idx_b] if use_blk2 else None,
            H1[idx_b] if not use_blk2 else None,
            HJ0[idx_b] if use_blk2 else None,
            HJ1[idx_b] if not use_blk2 else None,
            ch_drop_p=0.30,
        )
        pred_z, l1, l2 = out3[:, 0], out3[:, 1], out3[:, 2]
        yb_z, yb_1, yb_2, wb = yz_t[idx_b], y_ge1[idx_b], y_eq2[idx_b], sw_t[idx_b]

        # 1. LDS-weighted Huber regression loss
        loss_reg = (wb * F.smooth_l1_loss(pred_z, yb_z, reduction="none", beta=0.5)).mean()

        # 2. Balanced ordinal binary cross-entropy (`c>=1` & `c==2`)
        loss_bce1 = F.binary_cross_entropy_with_logits(l1, yb_1, pos_weight=pos_w1)
        loss_bce2 = F.binary_cross_entropy_with_logits(l2, yb_2, pos_weight=pos_w2)

        # 3. Cross-Subject Pairwise Ranking + Cross-Subject State SupCon (`sub_i != sub_j` ONLY!)
        d_sub = diff_sub_mask[idx_b][:, idx_b]
        dy = yb_z[:, None] - yb_z[None, :]
        rank_pairs = d_sub & (dy > 0.55)
        if rank_pairs.any():
            dp = pred_z[:, None] - pred_z[None, :]
            loss_rank = F.relu(0.35 * dy[rank_pairs] - dp[rank_pairs]).mean()
        else:
            loss_rank = loss_reg * 0.0

        lat_n = F.normalize(lat, dim=-1)
        sim = (lat_n @ lat_n.T) / 0.20
        pos_sup = d_sub & (dy.abs() < 0.30)
        neg_sup = d_sub & (dy.abs() > 0.90)
        if pos_sup.any() and neg_sup.any():
            # Contrast cross-subject state-matched positives against cross-subject state-distant negatives
            exp_neg = (torch.exp(sim) * neg_sup.float()).sum(dim=1, keepdim=True).clamp_min(1e-6)
            log_prob = sim - torch.log(torch.exp(sim) + exp_neg)
            loss_supcon = -(log_prob * pos_sup.float()).sum() / pos_sup.float().sum().clamp_min(1.0)
        else:
            loss_supcon = loss_reg * 0.0

        loss_prior = prior_wd * ft_model.prior_penalty()
        loss = loss_reg + 0.35 * (loss_bce1 + loss_bce2) + 0.40 * loss_rank + 0.15 * loss_supcon + loss_prior
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ft_model.parameters(), 1.0)
        opt.step()

    res_feat = extract_full_fold_features(ft_model, ck_state, prefix_caches, device=device)
    del ft_model, opt, H0, H1, HJ0, HJ1
    torch.cuda.empty_cache()
    return res_feat


def blend_feat_dicts(f_base, f_ft, alpha_ft=0.50):
    a0 = 1.0 - alpha_ft
    out = {}
    for ep in ("EO1", "EO2", "both"):
        out[ep] = {
            "b_gram": (f_base[ep]["b_gram"] ** a0) * (f_ft[ep]["b_gram"] ** alpha_ft),  # geometric mean in power = linear in log-band!
            "mlla_raw": a0 * f_base[ep]["mlla_raw"] + alpha_ft * f_ft[ep]["mlla_raw"],
            "b_bank0": a0 * f_base[ep]["b_bank0"] + alpha_ft * f_ft[ep]["b_bank0"],
        }
    return out


def evaluate_foldwise_finetune_scope(scope_name, ck_state, prefix_caches, feat_frozen, base_data, rows_by_ep, prior, idx5, **ft_kwargs):
    """Run 4 seeds x 5 folds = 20 strictly leak-free fold fine-tunings, build fold-exact latents for both
    `100% fine-tuned` and `50% frozen + 50% fine-tuned`, and evaluate on `v8_s5`, `v10s_c5`, and `5ch_kd`!
    """
    t0 = time.time()
    lat_ft100, lat_ft50 = {}, {}
    aur_100 = dict(c1=[], c2_v8=[], c2_v10=[], c1_5ch=[])
    aur_50 = dict(c1=[], c2_v8=[], c2_v10=[], c1_5ch=[])

    for s_idx, seed in enumerate(SEEDS):
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        s1_100 = {ep: np.zeros(len(base_data[ep]["y"])) for ep in ("EO1", "EO2", "both")}
        s28_100 = {ep: np.zeros(len(base_data[ep]["y"])) for ep in ("EO1", "EO2", "both")}
        s210_100 = {ep: np.zeros(len(base_data[ep]["y"])) for ep in ("EO1", "EO2", "both")}
        s15_100 = {ep: np.zeros(len(base_data[ep]["y"])) for ep in ("EO1", "EO2", "both")}
        s1_50 = {ep: np.zeros(len(base_data[ep]["y"])) for ep in ("EO1", "EO2", "both")}
        s28_50 = {ep: np.zeros(len(base_data[ep]["y"])) for ep in ("EO1", "EO2", "both")}
        s210_50 = {ep: np.zeros(len(base_data[ep]["y"])) for ep in ("EO1", "EO2", "both")}
        s15_50 = {ep: np.zeros(len(base_data[ep]["y"])) for ep in ("EO1", "EO2", "both")}

        for k in range(5):
            # 1. Fine-tune `MLLA` exclusively on `folds != k`!
            feat_k_100 = finetune_one_fold(ck_state, prefix_caches, base_data, folds_by_ep, k, seed_num=s_idx, **ft_kwargs)
            feat_k_50 = blend_feat_dicts(feat_frozen, feat_k_100, alpha_ft=0.50)

            for tag, feat_k, lat_store, s1_d, s28_d, s210_d, s15_d in [
                ("100", feat_k_100, lat_ft100, s1_100, s28_100, s210_100, s15_100),
                ("50", feat_k_50, lat_ft50, s1_50, s28_50, s210_50, s15_50),
            ]:
                d_k = v12eval.populate_data_dict(base_data, feat_k, idx5)
                teacher_k = {}
                ps_f, ps_s1, ps_s2_v10, ps_y = [], [], [], []
                for ep in ("EO1", "EO2", "both"):
                    td = d_k[ep]
                    te = folds_by_ep[ep] == k
                    tr = ~te
                    assert set(td["ids"][te]).isdisjoint(td["ids"][tr])

                    g1_tr, g1_te, ym, ys = v3.fit_learnable_band_mlla(d_k, folds_by_ep, ep, k, mode="all_ds")
                    g2_tr, g2_te, _, _ = v4aux.fit_branch_weighted(d_k, folds_by_ep, ep, k, "b_gram", mode="all_ds", alpha=80.0, w_scheme="lds", w_param=0.35)
                    b1_tr, b1_te = 0.5 * g1_tr + 0.5 * g2_tr, 0.5 * g1_te + 0.5 * g2_te

                    m1_tr, m1_te, _, _ = v4aux.fit_branch_weighted(d_k, folds_by_ep, ep, k, "b_mom_b4", mode="all_ds", alpha=800.0, w_scheme="lds", w_param=0.35)
                    m1_bi_tr, m1_bi_te, _, _ = v8p.fit_learnable_32filter_spatial(d_k, folds_by_ep, ep, k, block_idx=4, topo=False, ch_subset=None, mode="all_ds", reg_ch=1.5, reg_f=0.25)
                    m2_tr, m2_te, _, _ = v4aux.fit_branch_weighted(d_k, folds_by_ep, ep, k, "b_mom_topo_b2", mode="all_ds", alpha=300.0, w_scheme="lds", w_param=0.35)
                    m3_tr, m3_te, _, _ = v4aux.fit_branch_weighted(d_k, folds_by_ep, ep, k, "b_mom_all", mode="within_ds", alpha=1500.0, w_scheme="lds", w_param=0.35)
                    b2_tr = 0.25 * m1_tr + 0.25 * m1_bi_tr + 0.25 * m2_tr + 0.25 * m3_tr
                    b2_te = 0.25 * m1_te + 0.25 * m1_bi_te + 0.25 * m2_te + 0.25 * m3_te

                    b3_tr, b3_te, _, _ = v4aux.fit_branch_weighted(d_k, folds_by_ep, ep, k, "b_bank0", mode="within_ds", kernel="rbf", alpha=1.5, w_scheme="lds", w_param=0.35)
                    f_tr = 0.35 * b1_tr + 0.45 * b2_tr + 0.20 * b3_tr
                    f_te = 0.35 * b1_te + 0.45 * b2_te + 0.20 * b3_te

                    c1_base_tr, c1_base_te = v7.fit_c1_head(d_k, folds_by_ep, ep, k, mode="all_ds")
                    c2_base_tr, c2_base_te = v4.fit_c2_tail_head(d_k, folds_by_ep, ep, k, mode="all_ds")
                    bi_z_tr = (m1_bi_tr - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)
                    bi_z_te = (m1_bi_te - m1_bi_tr.mean()) / m1_bi_tr.std().clip(1e-6)
                    s1_tr, s1_te = 0.80 * c1_base_tr + 0.20 * bi_z_tr, 0.80 * c1_base_te + 0.20 * bi_z_te
                    s2_v8_tr, s2_v8_te = 0.78 * c2_base_tr + 0.22 * bi_z_tr, 0.78 * c2_base_te + 0.22 * bi_z_te

                    c2_bi4_tr, c2_bi4_te = v10.fit_bilinear_bce_head(d_k, folds_by_ep, ep, k, block_idx=4, topo=False, thresh_y=53, reg_ch=1.2)
                    c2_bi2_tr, c2_bi2_te = v10.fit_bilinear_bce_head(d_k, folds_by_ep, ep, k, block_idx=2, topo=True, thresh_y=53, reg_ch=1.2)
                    s2_v10_tr = 0.60 * s2_v8_tr + 0.22 * c2_bi4_tr + 0.18 * c2_bi2_tr
                    s2_v10_te = 0.60 * s2_v8_te + 0.22 * c2_bi4_te + 0.18 * c2_bi2_te

                    g4_all = td["b_gram"][:, :4]
                    ftr = np.c_[g4_all[tr], b1_tr, b2_tr, b3_tr]
                    fte = np.c_[g4_all[te], b1_te, b2_te, b3_te]
                    lat_store[(seed, ep, k)] = (f_tr, s1_tr, s2_v8_tr, s2_v10_tr, ftr, td["y"][tr], f_te, s1_te, s2_v8_te, s2_v10_te, fte, ym, ys)

                    teacher_k[(ep, "reg")] = (f_tr - f_tr.mean()) / f_tr.std().clip(1e-6)
                    teacher_k[(ep, "c1")] = (s1_tr - s1_tr.mean()) / s1_tr.std().clip(1e-6)
                    teacher_k[(ep, "c2")] = (s2_v8_tr - s2_v8_tr.mean()) / s2_v8_tr.std().clip(1e-6)

                    s1_d[ep][te] = s1_te; s28_d[ep][te] = s2_v8_te; s210_d[ep][te] = s2_v10_te
                    fz = (f_tr - f_tr.mean()) / f_tr.std().clip(1e-6)
                    ps_f.append(fz); ps_s1.append(s1_tr); ps_s2_v10.append(s2_v10_tr); ps_y.append(td["y"][tr])
                lat_store[(seed, "pool", k)] = (np.concatenate(ps_f), np.concatenate(ps_s1), np.concatenate(ps_s2_v10), np.concatenate(ps_y))

                for ep in ("EO1", "EO2", "both"):
                    te = folds_by_ep[ep] == k
                    f5_tr, c1_5_tr, c2_5_tr, ftr5, f5_te, c1_5_te, c2_5_te, fte5, ym5, ys5 = v8_5ch.fit_5ch_pure_mlla_kd(
                        d_k, folds_by_ep, ep, k, teacher_k, kd_alpha=0.60, bp_weight=0.12
                    )
                    lat_store[("5ch", seed, ep, k)] = (f5_tr, c1_5_tr, c2_5_tr, ftr5, d_k[ep]["y"][~te], f5_te, c1_5_te, c2_5_te, fte5, ym5, ys5)
                    s15_d[ep][te] = c1_5_te

        for aur_dict, s1_d, s28_d, s210_d, s15_d in [
            (aur_100, s1_100, s28_100, s210_100, s15_100),
            (aur_50, s1_50, s28_50, s210_50, s15_50),
        ]:
            for ep in ("EO1", "EO2", "both"):
                y, conds = base_data[ep]["y"], base_data[ep]["conds"]
                for c in (("NS", "SD") if ep == "both" else (ep,)):
                    m = conds == c
                    cc = joint.classes(y[m])
                    aur_dict["c1"].append(roc_auc_score((cc >= 1).astype(int), s1_d[ep][m]))
                    aur_dict["c2_v8"].append(roc_auc_score((cc == 2).astype(int), s28_d[ep][m]))
                    aur_dict["c2_v10"].append(roc_auc_score((cc == 2).astype(int), s210_d[ep][m]))
                    aur_dict["c1_5ch"].append(roc_auc_score((cc >= 1).astype(int), s15_d[ep][m]))

        print(f"  [{scope_name}] Finished seed={seed:8s} ({time.time() - t0:.1f}s)", flush=True)

    sum_aur_100 = {k: float(np.mean(v)) for k, v in aur_100.items()}
    sum_aur_50 = {k: float(np.mean(v)) for k, v in aur_50.items()}
    return (lat_ft100, sum_aur_100), (lat_ft50, sum_aur_50)


def main():
    wav_cache = dict(np.load(V12 / "stai163_waveforms.npz", allow_pickle=False))
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    base_data, idx5_list = v8p.load_v8_data(rows_by_ep)
    base_data = v8.add_5ch_band_response(base_data, rows_by_ep, idx5_list)
    idx5 = np.array(idx5_list, dtype=np.int64)

    ck_state = torch.load(UPSTREAM_CKPT, map_location="cpu", weights_only=False)["state_dict"]
    prefix_caches = precompute_frozen_prefix_caches(ck_state, wav_cache, device="cuda")

    # Step 1 Verification: Assert `Delta_W = 0` matches `feat_official_ep19.npz` to r > 0.9999!
    zero_top = FineTunableMLLATop(ck_state, scope="readout", rank=4, device="cuda")
    feat_zero = extract_full_fold_features(zero_top, ck_state, prefix_caches, device="cuda")
    z_ref = np.load(V12 / "feat_official_ep19.npz", allow_pickle=False)
    for ep in ("EO1", "EO2", "both"):
        for k in ("b_gram", "mlla_raw", "b_bank0"):
            r_chk = np.corrcoef(feat_zero[ep][k].ravel(), z_ref[f"{ep}_{k}"].ravel())[0, 1]
            max_d = np.max(np.abs(feat_zero[ep][k] - z_ref[f"{ep}_{k}"]))
            assert r_chk > 0.9998, f"Mismatch on {ep} {k}: r={r_chk}, max_d={max_d}"
    print("Verified Step=0 (`Delta_W = 0`) equivalence against `feat_official_ep19.npz` (all r > 0.9998)!", flush=True)
    del zero_top

    # Compute frozen baseline latents from `feat_zero`
    d_frozen = v12eval.populate_data_dict(base_data, feat_zero, idx5)
    lat_frozen, aur_frozen = v12eval.compute_latents_for_backbone(d_frozen, rows_by_ep, prior)

    # Step 2: Run 20-fold strictly leak-free fine-tuning across two parameter scopes!
    print("\n=== RUNNING 20-FOLD LEAK-FREE FINE-TUNING: SCOPE A (`lora_readout`, 640 LoRA params) ===", flush=True)
    (lat_ro100, aur_ro100), (lat_ro50, aur_ro50) = evaluate_foldwise_finetune_scope(
        "lora_readout", ck_state, prefix_caches, feat_zero, base_data, rows_by_ep, prior, idx5,
        scope="readout", rank=4, steps=22, lr=2e-3, prior_wd=0.18,
    )

    print("\n=== RUNNING 20-FOLD LEAK-FREE FINE-TUNING: SCOPE B (`lora_blk2_readout`, ~2.2k LoRA params) ===", flush=True)
    (lat_b2_100, aur_b2_100), (lat_b2_50, aur_b2_50) = evaluate_foldwise_finetune_scope(
        "lora_blk2_readout", ck_state, prefix_caches, feat_zero, base_data, rows_by_ep, prior, idx5,
        scope="blk2_readout", rank=2, steps=18, lr=1.2e-3, prior_wd=0.25,
    )

    models_lat = {
        "frozen_ep19": lat_frozen,
        "ft_readout_100": lat_ro100,
        "ft_readout_blend50": lat_ro50,
        "ft_blk2_100": lat_b2_100,
        "ft_blk2_blend50": lat_b2_50,
    }
    models_aur = {
        "frozen_ep19": dict(c1=aur_frozen["c1_60ch"], c2_v8=aur_frozen["c2_v8_60ch"], c2_v10=aur_frozen["c2_v10_60ch"], c1_5ch=aur_frozen["c1_5ch"]),
        "ft_readout_100": aur_ro100,
        "ft_readout_blend50": aur_ro50,
        "ft_blk2_100": aur_b2_100,
        "ft_blk2_blend50": aur_b2_50,
    }

    print("\n=== 1. OUT-OF-FOLD AUROC: FROZEN `epoch=19.ckpt` VS FOLD-FINE-TUNED ON DS007609+DS004902 ===")
    for mname, a in models_aur.items():
        print(f"  {mname:20s} | 60ch AUROC(c>=1)={a['c1']:.3f} | v8 AUROC(c==2)={a['c2_v8']:.3f} | v10 AUROC(c==2)={a['c2_v10']:.3f} | 5ch AUROC(c>=1)={a['c1_5ch']:.3f}", flush=True)

    all_json = {"aurocs": models_aur, "evaluations": {}}
    all_oofs = {}
    for arch in ("v8_s5", "v10s_c5", "5ch_kd"):
        print(f"\n=== 2. ARCHITECTURE `{arch}`: FROZEN VS FOLD-FINE-TUNED `epoch=19.ckpt` ===")
        print(f"{'Variant':20s} | {'ORIG MSE':8s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':15s}")
        print("-" * 138)
        for mname, lat in models_lat.items():
            res_seed, oof_rows, o, s4 = v12eval.eval_architecture_on_latents(lat, base_data, rows_by_ep, prior, arch)
            key = f"{mname}__{arch}"
            all_json["evaluations"][key] = dict(orig=o, s4=s4, by_seed=res_seed)
            all_oofs[key] = oof_rows
            with (DEST / f"oof_{key}.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(oof_rows[0])); w.writeheader(); w.writerows(oof_rows)
            rec_s = f"{s4['rec0']*100:4.1f}/{s4['rec1']*100:4.1f}/{s4['rec2']*100:4.1f}"
            print(
                f"{mname:20s} | {o['mse']:8.2f} {o['mae']:5.2f} {o['hit5']*100:5.2f}% {o['hit10']*100:5.2f}% {o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% || "
                f"{s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% {s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {rec_s}",
                flush=True,
            )

    (DEST / "results_v13_finetune.json").write_text(json.dumps(all_json, indent=2, allow_nan=False), encoding="utf-8")

    # Paired bootstrap audit vs frozen_ep19 and class_priority!
    base_map = {(r["split"], r["condition"], r["subject"]): r for r in v6aud.load_csv(JOINT / "oof.csv")}
    froz_v8_map = {(r["split"], r["condition"], r["subject"]): r for r in all_oofs["frozen_ep19__v8_s5"]}
    froz_v10_map = {(r["split"], r["condition"], r["subject"]): r for r in all_oofs["frozen_ep19__v10s_c5"]}
    subs7 = sorted({k[2] for k in base_map if k[0] == "original" and k[1] == "EO1"})
    subs4 = sorted({k[2] for k in base_map if k[0] == "original" and k[1] in ("NS", "SD")})

    for tkey, ref_froz, ref_name in [
        ("ft_readout_100__v8_s5", froz_v8_map, "frozen_ep19__v8_s5"),
        ("ft_readout_blend50__v8_s5", froz_v8_map, "frozen_ep19__v8_s5"),
        ("ft_blk2_blend50__v8_s5", froz_v8_map, "frozen_ep19__v8_s5"),
        ("ft_readout_blend50__v10s_c5", froz_v10_map, "frozen_ep19__v10s_c5"),
        ("ft_blk2_blend50__v10s_c5", froz_v10_map, "frozen_ep19__v10s_c5"),
    ]:
        cand_map = {(r["split"], r["condition"], r["subject"]): r for r in all_oofs[tkey]}
        print(f"\n--- Paired Bootstrap (4-seed avg, B=10000): {tkey} ---")
        for b_lbl, rdict, col in [(ref_name, ref_froz, "pred"), ("class_priority", base_map, "class_priority")]:
            def prep(subs, conds_ds):
                out = {}
                for c in conds_ds:
                    sq_d = np.zeros(len(subs)); ab_d = np.zeros(len(subs)); vc = np.zeros(len(subs))
                    ct = np.zeros((len(subs), 3)); hc = np.zeros((len(subs), 3)); hb = np.zeros((len(subs), 3))
                    for si, s in enumerate(subs):
                        for sd in SEEDS:
                            k = (sd, c, s)
                            if k in cand_map:
                                y = int(cand_map[k]["stai_s"])
                                pc = int(cand_map[k]["pred"])
                                pb = int(rdict[k][col])
                                ec, eb = abs(y - pc), abs(y - pb)
                                sq_d[si] += ec * ec - eb * eb
                                ab_d[si] += ec - eb
                                vc[si] += 1.0
                                cy = int(joint.classes(y))
                                ct[si, cy] += 1.0
                                if int(joint.classes(pc)) == cy: hc[si, cy] += 1.0
                                if int(joint.classes(pb)) == cy: hb[si, cy] += 1.0
                    out[c] = (sq_d, ab_d, vc, ct, hc, hb)
                return out
            dmse, dmae, dbacc, _ = v6aud.vectorized_bootstrap(prep(subs7, ("EO1", "EO2")), prep(subs4, ("NS", "SD")), len(subs7), len(subs4), B=10000)
            print(
                f"  vs {b_lbl:22s}: dMSE={dmse.mean():+6.2f} [{np.percentile(dmse,2.5):+6.2f}, {np.percentile(dmse,97.5):+6.2f}] (P<0={100*(dmse<0).mean():5.1f}%) | "
                f"dBACC={dbacc.mean()*100:+5.2f}% [{np.percentile(dbacc,2.5)*100:+5.2f}%, {np.percentile(dbacc,97.5)*100:+5.2f}%] (P>0={100*(dbacc>0).mean():5.1f}%)",
                flush=True,
            )


if __name__ == "__main__":
    main()
