"""Full 20-Epoch Four-Source mdJPT Pretraining (`DASPS + SAM40 + EEGMAT + DEAP`) with Resource Guards.

Supports two scientifically matched tracks on the exact 754,114-parameter reference mdJPT encoder:
  1. `--mode scratch`: Full 20-epoch pretraining from random initialization (`seed=2026`)
  2. `--mode dapt`   : Full 20-epoch Domain-Adaptive Pretraining initialized from upstream `epoch=19.ckpt`

Key fixes over historical provisional runs (`RESTART.md` & Oct-14/19 audits):
  - Strictly `split == 'train'` (79 subjects) for optimization and `split == 'val'` (26 subjects) for validation;
    `split == 'test'` is 100% excluded and asserted disjoint.
  - Per-window global z-score normalization (`mean=0, std=1`) matching downstream STAI-S inference and eliminating
    cross-dataset raw unit discrepancies.
  - Bug-fixed Trace-Normalized `CDA` (`centered @ centered.T / (T-1)`, trace-normalized per centroid) with 2-epoch
    warmup so feature RMS never collapses.
  - Exact `ISA` on `DEAP` shared stimulus-time pairs + Task-Condition `ISA` on `SAM40` (4 distinct stress/relax
    tasks per subject) + Four-Source Disjoint-Window MLLA Moment Contrastive Loss (`WT-MLLA`) so ALL 4 sources
    (`DASPS` anxiety, `SAM40` stress, `EEGMAT` cognitive load, `DEAP` emotion) directly train the 32 MLLA filters
    and CNN-Attention spatial bank without fabricating cross-subject pairs.
"""
import argparse
from collections import OrderedDict
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO = Path(r"E:\大创\mdJPT_restart")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from src.model.Channel_MLP import Channel_mlp_CNN
from src.model.CNN_Attention import cnn_MLLA
import src.model.MLLA_new as mlla_mod
from src.model.MLLA_new import channel_MLLA
import resource_gate

# Mathematically identical vectorized unfold replacement for upstream `to_patch` Python loop
# (avoids 99 in-place CopySlices autograd nodes & preserves BF16 TensorCore dtype; upstream file untouched)
mlla_mod.to_patch = lambda data, patch_size=50, stride=25: data[:, :, 0].unfold(1, patch_size, stride).contiguous()

DATA_ROOT = Path(r"E:\大创\data\processed_clean_v4")
UPSTREAM_CKPT = REPO / "log/pretrain/ckpt/epoch=19.ckpt"
DEST = Path(__file__).resolve().parent
SOURCES = ("DASPS", "SAM40", "EEGMAT", "DEAP")


class ReferenceMDJPT(nn.Module):
    """Exact 754,114-parameter upstream mdJPT architecture (`MLLA` + `uni_mlp` + `cnn_encoder`)."""

    def __init__(self):
        super().__init__()
        self.MLLA = channel_MLLA(625, 32, 128, 32, 2, 6, 8)
        self.uni_mlp = Channel_mlp_CNN(60, 64)
        self.cnn_encoder = cnn_MLLA(
            32, 30, 4, 3, 64, [1, 3, 6, 12], 15, 15, 3, 1,
            ["initial", "middle1", "middle2"], "softmax", 1.0, False, True, "me", False,
        )

    def forward(self, x: torch.Tensor):
        # x: [B, 1, 60, 625], B even >= 2
        temporal = self.MLLA(x)  # [B, 60, 99, 32]
        cov_feat = self.uni_mlp(temporal.permute(0, 3, 1, 2))  # [B, 32, 64, 99]
        emb = self.cnn_encoder(cov_feat)  # [B, 2048] normalized
        return emb, cov_feat, temporal


def trace_normalized_cda(cov_features, eps=1e-12):
    """Bug-fixed inter-channel covariance alignment across all 8 subject centroids (4 sources x 2 halves)."""
    centers = []
    for feat in cov_features:
        x = feat.float()
        centered = x - x.mean(dim=-1, keepdim=True)
        cov = centered @ centered.transpose(-1, -2) / (x.shape[-1] - 1)  # [B, 32, 64, 64]
        half = x.shape[0] // 2
        mask = 1.0 - torch.eye(cov.shape[-1], device=cov.device, dtype=cov.dtype)
        for grp in (cov[:half], cov[half:]):
            c = grp.mean(dim=0)
            tr = c.diagonal(dim1=-2, dim2=-1).sum(dim=-1).clamp_min(eps)
            centers.append((c * mask) / tr[..., None, None])
    dist = centers[0].sum() * 0.0
    for i, a in enumerate(centers):
        for b in centers[i + 1:]:
            dist = dist + torch.linalg.vector_norm(a - b, dim=(-2, -1)).sum()
    return torch.log1p(dist)


def paired_infonce(emb: torch.Tensor, temperature: float = 0.07):
    """Symmetric InfoNCE between first half `0..H-1` and matched second half `H..2H-1`."""
    x = F.normalize(emb.float(), dim=1, eps=1e-8)
    B = x.shape[0]
    H = B // 2
    sim = (x @ x.T) / temperature
    sim = sim.masked_fill(torch.eye(B, device=x.device, dtype=torch.bool), -torch.inf)
    targets = (torch.arange(B, device=x.device) + H) % B
    return F.cross_entropy(sim, targets)


def mlla_moment_summary(temporal: torch.Tensor) -> torch.Tensor:
    """Differentiable summary of MLLA temporal moments `[m0, m1, ac1, ac2, ac4]` -> `[B, 160]` + spatial topo."""
    # temporal: [B, 60, 99, 32] -> float32 for numerical stability
    t = temporal.float()
    m0 = t.mean(dim=2)  # [B, 60, 32]
    c = t - m0.unsqueeze(2)
    v = (c * c).mean(dim=2).clamp_min(1e-8)
    m1 = 0.5 * torch.log(v)
    ac1 = (c[:, :, :-1, :] * c[:, :, 1:, :]).mean(dim=2) / v
    ac2 = (c[:, :, :-2, :] * c[:, :, 2:, :]).mean(dim=2) / v
    ac4 = (c[:, :, :-4, :] * c[:, :, 4:, :]).mean(dim=2) / v
    # Concatenate global 32-filter moments (5*32=160) + 60ch filter-mean topography on lag2 & lag4 (120) -> 280d
    glob_160 = torch.cat([m0.mean(1), m1.mean(1), ac1.mean(1), ac2.mean(1), ac4.mean(1)], dim=-1)
    topo_b2 = ac2.mean(-1) - ac2.mean(-1).mean(dim=1, keepdim=True)
    topo_b4 = ac4.mean(-1) - ac4.mean(-1).mean(dim=1, keepdim=True)
    return torch.cat([glob_160, topo_b2, topo_b4], dim=-1)


class CompactFourSourceIndex:
    """Ultra-fast, near-zero-RAM four-source window store using a single contiguous packed binary file."""

    BYTES_PER_WIN = 60 * 625 * 2  # float16 (75,000 bytes per 5s 60ch window)

    def __init__(self, data_root: Path):
        self.data_root = data_root
        self.bin_path = DEST / "four_source_packed_fp16.bin"
        self.meta_path = DEST / "four_source_packed_meta.json"

        if not (self.bin_path.exists() and self.meta_path.exists()):
            self._build_packed_store()

        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        # Load non-redundant full-coverage subset into a single 640 MiB float16 RAM array (zero disk seeks during training!):
        #   - 100% of DASPS (anxiety) & EEGMAT (cognitive stress) windows
        #   - All non-overlapping 5s windows (`trial_offset % 625 == 0`) for SAM40 & every 15s (`trial_offset % 1875 == 0`) for DEAP
        #     (preserves 100% of subjects, 100% of trials/videos, and exact cross-subject `(alignment_key, trial_offset)` correspondence!)
        keep_old_ids = []
        old_to_new = {}
        self.splits = {"train": {s: {} for s in SOURCES}, "val": {s: {} for s in SOURCES}}
        for sp in ("train", "val"):
            for ds in SOURCES:
                for sub, rows in meta["splits"][sp][ds].items():
                    kept = []
                    for wid, off, tid, toff, akey in rows:
                        if ds == "DEAP" and (toff % 1875) != 0:
                            continue
                        if ds == "SAM40" and (toff % 625) != 0:
                            continue
                        nid = len(keep_old_ids)
                        keep_old_ids.append(wid)
                        kept.append((nid, off, tid, toff, akey))
                    self.splits[sp][ds][sub] = kept

        t_ram = time.time()
        n_keep = len(keep_old_ids)
        self.ram_bank = np.empty((n_keep, 60, 625), dtype=np.float16)
        nb = self.BYTES_PER_WIN
        with self.bin_path.open("rb") as fp:
            # Read in monotonic wid order for pure sequential disk throughput!
            order = np.argsort(keep_old_ids)
            for new_pos in order:
                wid = keep_old_ids[int(new_pos)]
                fp.seek(wid * nb)
                self.ram_bank[int(new_pos)] = np.frombuffer(fp.read(nb), dtype=np.float16).reshape(60, 625)
        print(f"  Loaded {n_keep} full-coverage 4-source windows ({self.ram_bank.nbytes / 2**20:.1f} MiB fp16) into RAM in {time.time()-t_ram:.1f}s!", flush=True)

    def _build_packed_store(self):
        t0 = time.time()
        print("  Packing 26,090 QC-clean train/val 5s windows sequentially (one-time, zero RAM bloat)...", flush=True)
        by_path = OrderedDict()
        test_subs = {s: set() for s in SOURCES}
        tr_subs = {s: set() for s in SOURCES}
        va_subs = {s: set() for s in SOURCES}

        with (self.data_root / "windows.jsonl").open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                ds, sp, sub = r["dataset"], r["split"], r["subject"]
                if sp == "test":
                    test_subs[ds].add(sub)
                    continue
                if sp not in ("train", "val") or r.get("quality_flags"):
                    continue
                (tr_subs if sp == "train" else va_subs)[ds].add(sub)
                by_path.setdefault(r["signal_path"], []).append(
                    (sp, ds, sub, int(r["offset"]), str(r["trial_id"]), int(r["trial_offset"]), r.get("alignment_key"))
                )

        for ds in SOURCES:
            assert tr_subs[ds].isdisjoint(va_subs[ds]) and tr_subs[ds].isdisjoint(test_subs[ds]) and va_subs[ds].isdisjoint(test_subs[ds])

        splits_out = {"train": {s: {} for s in SOURCES}, "val": {s: {} for s in SOURCES}}
        win_idx = 0
        tmp_bin = self.bin_path.with_suffix(".tmp")
        with tmp_bin.open("wb") as out_f:
            for si, (sp_str, items) in enumerate(by_path.items(), 1):
                sig = np.load(sp_str, allow_pickle=False)  # Sequential read of 1 subject at a time, freed immediately!
                buf = np.empty((len(items), 60, 625), dtype=np.float16)
                for i, (sp, ds, sub, off, tid, toff, akey) in enumerate(items):
                    w = sig[:, off:off + 625].astype(np.float32, copy=False)
                    m = float(w.mean())
                    s = float(w.std()) + 1e-6
                    buf[i] = ((w - m) / s).astype(np.float16)
                    splits_out[sp][ds].setdefault(sub, []).append([win_idx, off, tid, toff, akey])
                    win_idx += 1
                out_f.write(buf.tobytes())
                del sig, buf
                if si % 25 == 0 or si == len(by_path):
                    print(f"    Packed {si}/{len(by_path)} subject files ({win_idx} windows, {time.time()-t0:.1f}s)", flush=True)
        tmp_bin.replace(self.bin_path)
        self.meta_path.write_text(json.dumps({"total_windows": win_idx, "splits": splits_out}), encoding="utf-8")
        gc.collect()
        print(f"  Packed store ready: {win_idx} windows ({self.bin_path.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s!", flush=True)

    def load_zscored_batch(self, recs) -> torch.Tensor:
        ids = [r[0] for r in recs]
        return torch.from_numpy(self.ram_bank[ids][:, None, :, :]).float()

    def sample_deap_strict_isa(self, sub_dict, rng):
        subs = sorted(sub_dict)
        for _ in range(16):
            s0, s1 = rng.choice(subs, 2, replace=False).tolist()
            m0 = {(r[4], r[3]): r for r in sub_dict[s0] if r[4] is not None}
            m1 = {(r[4], r[3]): r for r in sub_dict[s1] if r[4] is not None}
            common = sorted(set(m0) & set(m1))
            by_key = {}
            for k, toff in common:
                by_key.setdefault(k, []).append((k, toff))
            if len(by_key) >= 4:
                chosen_k = rng.choice(sorted(by_key), 4, replace=False).tolist()
                pairs = [by_key[k][int(rng.integers(len(by_key[k])))] for k in chosen_k]
                return [m0[p] for p in pairs] + [m1[p] for p in pairs], True
        raise RuntimeError("Failed to find 4 strict DEAP stimulus pairs")

    def sample_sam40_task_isa(self, sub_dict, rng):
        """Sample 2 subjects matched across 2 distinct SAM40 stress/relax tasks (`B=4`)."""
        subs = sorted(sub_dict)
        for _ in range(16):
            s0, s1 = rng.choice(subs, 2, replace=False).tolist()
            by_t0, by_t1 = {}, {}
            for r in sub_dict[s0]:
                if r[4]:
                    by_t0.setdefault(r[4].split(":")[1], []).append(r)
            for r in sub_dict[s1]:
                if r[4]:
                    by_t1.setdefault(r[4].split(":")[1], []).append(r)
            common_t = sorted(set(by_t0) & set(by_t1))
            if len(common_t) >= 2:
                chosen_t = rng.choice(common_t, 2, replace=False).tolist()
                h0 = [by_t0[t][int(rng.integers(len(by_t0[t])))] for t in chosen_t]
                h1 = [by_t1[t][int(rng.integers(len(by_t1[t])))] for t in chosen_t]
                return h0 + h1, True
        return self.sample_disjoint_trial_pairs(sub_dict, rng)[0], False

    def sample_disjoint_trial_pairs(self, sub_dict, rng):
        """Sample 2 subjects x 1 trial x 2 disjoint 5s windows (`|off_a - off_b| >= 625`, `B=4`)!
        First 2 belong to subject 0, second 2 belong to subject 1 -> exact `stratified_layerNorm` & `CDA`,
        and `([0, 2], [1, 3])` gives 2 disjoint within-trial state pairs!
        """
        subs = sorted(sub_dict)
        s0, s1 = rng.choice(subs, 2, replace=False).tolist()
        cda_recs = []
        for s in (s0, s1):
            by_trial = {}
            for r in sub_dict[s]:
                by_trial.setdefault(r[2], []).append(r)
            valid_trials = [
                trows for trows in by_trial.values()
                if len(trows) >= 2 and (max(x[1] for x in trows) - min(x[1] for x in trows)) >= 625
            ]
            trows = valid_trials[int(rng.integers(len(valid_trials)))] if valid_trials else sub_dict[s]
            for _ in range(20):
                i0 = int(rng.integers(len(trows)))
                cands = [r for r in trows if abs(r[1] - trows[i0][1]) >= 625]
                if cands:
                    cda_recs.extend([trows[i0], cands[int(rng.integers(len(cands)))]])
                    break
            else:
                i0, i1 = rng.choice(len(trows), 2, replace=False)
                cda_recs.extend([trows[int(i0)], trows[int(i1)]])
        return cda_recs, ([0, 2], [1, 3])


def check_safety(proc: psutil.Process):
    s = resource_gate.sample(proc)
    # Runtime safety checks: available RAM >= 1200 MiB, GPU <= 6700 MiB, Temp < 86 C
    if s["ram_mib"] < 1200:
        raise RuntimeError(f"Low system RAM: {s['ram_mib']:.0f} MiB")
    if s["gpu_mib"] > 6700:
        raise RuntimeError(f"High GPU VRAM: {s['gpu_mib']:.0f} MiB")
    if s["temperature_c"] >= 86:
        raise RuntimeError(f"High GPU temperature: {s['temperature_c']:.1f} C")
    return s


def run_pretrain(mode: str, idx: CompactFourSourceIndex, epochs: int = 20, steps_per_epoch: int = 50, val_steps: int = 24, accumulate: int = 1, seed: int = 2026):
    out_dir = DEST / f"pretrain_{mode}_{epochs}ep"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_flag = out_dir / "run_summary.json"
    if done_flag.exists():
        print(f"[{mode}] Already completed at {out_dir}, skipping!", flush=True)
        return out_dir

    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    proc = psutil.Process(os.getpid())

    print(f"\n=== STARTING PRETRAINING (mode={mode}, epochs={epochs}, steps/ep={steps_per_epoch}) ===", flush=True)
    model = ReferenceMDJPT()
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 754114, f"Expected 754114 params, got {n_params}"

    # Save exact seed=2026 random initialization once for downstream ablation control!
    rand_path = DEST / "random_init_seed2026.pt"
    if not rand_path.exists():
        torch.save({"state_dict": copy.deepcopy(model.state_dict())}, rand_path)

    anchor_state = None
    if mode == "dapt":
        ck = torch.load(UPSTREAM_CKPT, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(ck, strict=True)
        anchor_state = {k: v.detach().clone().cuda() for k, v in model.state_dict().items()}
        lr = 8e-5
        min_lr = 4e-6
        wd = 1e-4
        l2_anchor = 2e-3
    elif mode == "scratch":
        lr = 5e-4
        min_lr = 1e-5
        wd = 1e-4
        l2_anchor = 0.0
    else:
        raise ValueError(f"Unknown mode {mode}")

    model = model.cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=min_lr)

    def compute_four_source_step(split_name: str, rng: np.random.Generator, cda_scale: float, do_backward: bool = False, accum_div: float = 1.0):
        sp_groups = idx.splits[split_name]
        r_dasps, wt_idx = idx.sample_disjoint_trial_pairs(sp_groups["DASPS"], rng)
        r_sam40, sam_ok = idx.sample_sam40_task_isa(sp_groups["SAM40"], rng)
        r_eegmat, _ = idx.sample_disjoint_trial_pairs(sp_groups["EEGMAT"], rng)
        r_deap, _ = idx.sample_deap_strict_isa(sp_groups["DEAP"], rng)

        xs = [idx.load_zscored_batch(r).cuda(non_blocking=True) for r in (r_dasps, r_sam40, r_eegmat, r_deap)]

        # Also pool SAM40 (4 windows) into WT-MLLA alongside DASPS (4) & EEGMAT (4) -> 12 windows (6 positive pairs)!
        if not do_backward:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                outs = [model(x) for x in xs]
                moms = [mlla_moment_summary(outs[si][2]) for si in (0, 1, 2)]
            loss_isa_deap = paired_infonce(outs[3][0], temperature=0.07)
            loss_isa_sam = paired_infonce(outs[1][0], temperature=0.10) if sam_ok else loss_isa_deap * 0.0
            loss_isa = loss_isa_deap + 0.30 * loss_isa_sam
            half_a = torch.cat([moms[0][wt_idx[0]], moms[1][[0, 2]], moms[2][wt_idx[0]]], dim=0)
            half_b = torch.cat([moms[0][wt_idx[1]], moms[1][[1, 3]], moms[2][wt_idx[1]]], dim=0)
            loss_wt_mlla = paired_infonce(torch.cat([half_a, half_b], dim=0), temperature=0.10)
            loss_cda = trace_normalized_cda([o[1] for o in outs])
            total = loss_isa + 0.45 * loss_wt_mlla + cda_scale * loss_cda
            return float(total), float(loss_isa), float(loss_wt_mlla), float(loss_cda)

        # Single-pass forward + backward (20 windows = 1,200 MLLA seqs fits cleanly in ~3.3 GiB VRAM, no double forward!)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            outs = [model(x) for x in xs]
            moms = [mlla_moment_summary(outs[si][2]) for si in (0, 1, 2)]
        loss_isa_deap = paired_infonce(outs[3][0], temperature=0.07)
        loss_isa_sam = paired_infonce(outs[1][0], temperature=0.10) if sam_ok else loss_isa_deap * 0.0
        loss_isa = loss_isa_deap + 0.30 * loss_isa_sam
        half_a = torch.cat([moms[0][wt_idx[0]], moms[1][[0, 2]], moms[2][wt_idx[0]]], dim=0)
        half_b = torch.cat([moms[0][wt_idx[1]], moms[1][[1, 3]], moms[2][wt_idx[1]]], dim=0)
        loss_wt_mlla = paired_infonce(torch.cat([half_a, half_b], dim=0), temperature=0.10)
        loss_cda = trace_normalized_cda([o[1] for o in outs])
        total_obj = (loss_isa + 0.45 * loss_wt_mlla + cda_scale * loss_cda) / accum_div
        if l2_anchor > 0.0:
            anc = sum((p - anchor_state[n]).float().pow(2).sum() for n, p in model.named_parameters())
            total_obj = total_obj + (l2_anchor / accum_div) * anc
        total_obj.backward()
        tot_val = float(loss_isa.detach()) + 0.45 * float(loss_wt_mlla.detach()) + cda_scale * float(loss_cda.detach())
        del outs, moms, total_obj
        return tot_val, float(loss_isa.detach()), float(loss_wt_mlla.detach()), float(loss_cda.detach())

    def run_val(cda_scale: float):
        model.eval()
        vrng = np.random.default_rng(seed + 99999)
        vals = np.zeros(4, dtype=np.float64)
        for _ in range(val_steps):
            tot, li, lw, lc = compute_four_source_step("val", vrng, cda_scale, do_backward=False)
            vals += [tot, li, lw, lc]
        vals /= val_steps
        return dict(val_total=vals[0], val_isa=vals[1], val_wt_mlla=vals[2], val_trace_cda=vals[3])

    init_val = run_val(cda_scale=1.0)
    res0 = check_safety(proc)
    print(f"  Initial Val: total={init_val['val_total']:.4f} | ISA={init_val['val_isa']:.4f} | WT-MLLA={init_val['val_wt_mlla']:.4f} | TraceCDA={init_val['val_trace_cda']:.4f} | GPU={res0['gpu_mib']:.0f}MiB RAM_free={res0['ram_mib']:.0f}MiB", flush=True)

    history = []
    best_val = float("inf")
    best_ep = 0
    best_state = copy.deepcopy(model.state_dict())
    trng = np.random.default_rng(seed)
    t_start = time.time()

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        # 2-epoch linear warmup on Trace-CDA weight (from 0.4 -> 1.0) so ISA/WT-MLLA form clean clusters first!
        cda_w = 1.0 if mode == "dapt" else min(1.0, 0.4 + 0.3 * ep)
        sums = np.zeros(4, dtype=np.float64)

        for step in range(steps_per_epoch):
            tot, li, lw, lc = compute_four_source_step("train", trng, cda_w, do_backward=True, accum_div=float(accumulate))
            sums += [tot, li, lw, lc]
            if (step + 1) % accumulate == 0 or (step + 1) == steps_per_epoch:
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(norm):
                    raise FloatingPointError(f"Non-finite grad norm at epoch {ep} step {step+1}")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            if ep == 1 and (step + 1) in (20, 100):
                print(f"    [Ep 01] step {step+1}/{steps_per_epoch} elapsed={time.time()-ep_t0:.1f}s", flush=True)

        scheduler.step()
        gc.collect()
        s_hw = check_safety(proc)
        v_metrics = run_val(cda_scale=1.0)
        tr_means = sums / steps_per_epoch

        # Selection metric on held-out validation subjects (unweighted objective sum with cda=1.0)
        val_score = v_metrics["val_isa"] + 0.45 * v_metrics["val_wt_mlla"] + 1.0 * v_metrics["val_trace_cda"]
        if val_score < best_val:
            best_val = val_score
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save({"state_dict": best_state, "epoch": ep, "val": v_metrics}, out_dir / "best.ckpt")

        rec = dict(
            epoch=ep,
            lr=float(optimizer.param_groups[0]["lr"]),
            train_total=float(tr_means[0]), train_isa=float(tr_means[1]), train_wt_mlla=float(tr_means[2]), train_trace_cda=float(tr_means[3]),
            **v_metrics,
            gpu_mib=float(s_hw["gpu_mib"]), ram_free_mib=float(s_hw["ram_mib"]), temp_c=float(s_hw["temperature_c"]),
            elapsed_s=float(time.time() - ep_t0),
        )
        history.append(rec)
        print(
            f"  Ep {ep:02d}/{epochs:02d} ({rec['elapsed_s']:4.1f}s) | Tr ISA={rec['train_isa']:.3f} WT={rec['train_wt_mlla']:.3f} CDA={rec['train_trace_cda']:.3f} || "
            f"Val ISA={rec['val_isa']:.3f} WT={rec['val_wt_mlla']:.3f} CDA={rec['val_trace_cda']:.3f} {'*BEST*' if best_ep == ep else ''} | GPU={rec['gpu_mib']:.0f}M T={rec['temp_c']:.0f}C",
            flush=True,
        )

    final_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"state_dict": final_state, "epoch": epochs, "history": history}, out_dir / "epoch=19.ckpt")
    summary = dict(
        mode=mode, epochs=epochs, steps_per_epoch=steps_per_epoch, optimizer_updates=epochs * (steps_per_epoch // accumulate),
        parameters=n_params, seed=seed, best_epoch=best_ep, best_val_score=best_val,
        initial_val=init_val, final_val=history[-1], total_seconds=float(time.time() - t_start),
        history=history,
    )
    done_flag.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Completed {mode} 20-epoch pretraining in {summary['total_seconds']:.1f}s! Best epoch={best_ep} saved to {out_dir}", flush=True)
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("scratch", "dapt", "both"), default="both")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--steps-per-epoch", type=int, default=50)
    args = ap.parse_args()
    shared_idx = CompactFourSourceIndex(DATA_ROOT)
    if args.mode in ("scratch", "both"):
        run_pretrain("scratch", shared_idx, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch)
        torch.cuda.empty_cache(); gc.collect()
    if args.mode in ("dapt", "both"):
        run_pretrain("dapt", shared_idx, epochs=args.epochs, steps_per_epoch=args.steps_per_epoch)
        torch.cuda.empty_cache(); gc.collect()
