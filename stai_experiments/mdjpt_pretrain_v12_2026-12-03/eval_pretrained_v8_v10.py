"""Steps 4 & 5: Extract 163 STAI-S downstream features from all pretrained mdJPT checkpoints
and evaluate head-to-head inside the EXACT `v8` (60ch & 5ch `{FP2,O1,O2,C3,C4}`) and `v10` architectures!

Evaluated backbones (all 754,114-param `ReferenceMDJPT`, identical feature extraction pipeline):
  1. `rand_2026`        : Untrained random initialization (`seed=2026`)
  2. `scratch_4src_best`: Newly pretrained from scratch on `DASPS+SAM40+EEGMAT+DEAP` (best val epoch)
  3. `scratch_4src_ep20`: Newly pretrained from scratch on `DASPS+SAM40+EEGMAT+DEAP` (final epoch 20)
  4. `dapt_4src_best`   : Domain-Adaptive Pretrained (`epoch=19.ckpt` -> 4 anxiety/stress sources, best val)
  5. `dapt_4src_ep20`   : Domain-Adaptive Pretrained (`epoch=19.ckpt` -> 4 anxiety/stress sources, epoch 20)
  6. `official_ep19`    : Upstream `epoch=19.ckpt` (`SEED/FACED` pretrain) under identical unified extractor
  7. `dual_ep19_scratch`: Equal 50/50 multi-pretrain latent fusion (`official_ep19` + `scratch_4src_best`, zero tuning)
"""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.metrics import roc_auc_score
import torch

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
V6 = ROOT / "mdjpt_explore_v6_2026-12-03"
V7 = ROOT / "mdjpt_explore_v7_2026-12-03"
V8 = ROOT / "mdjpt_explore_v8_2026-12-03"
V10 = ROOT / "mdjpt_explore_v10_2026-12-03"
DEST = Path(__file__).resolve().parent

for p in (JOINT, V3, V4, V6, V7, V8, V10, DEST):
    sys.path.insert(0, str(p))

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
from prepare_163_waveforms_and_verify import (
    build_waveforms_cache,
    extract_mdjpt_features_from_state_dict,
    populate_data_dict,
)

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")

CFG_V8_S5 = dict(
    c1_mix=0.65, p1_power=0.52, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.82,
    bal_boost=[1.0, 1.32, 1.72], tail_lift=0.38, c2_gate=0.64, c2_temp=0.06,
    w_mse=1.00, w_l1=1.1, w_tol_base=35.0, w_tol_low=380.0, low_gate_th=0.60, h5_share=0.78, w_cls=64.0,
    shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
)
CFG_V8_S4 = dict(
    c1_mix=0.75, p1_power=0.55, p2_power=0.82, r2_power=0.55, c2_mix=0.78, c2_lift_q1=0.82,
    bal_boost=[1.0, 1.40, 1.78], tail_lift=0.40, c2_gate=0.64, c2_temp=0.06,
    w_mse=1.00, w_l1=1.1, w_tol_base=25.0, w_tol_low=360.0, low_gate_th=0.62, h5_share=0.78, w_cls=66.0,
    shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
)
CFG_V10S_C5 = dict(
    pool_cal=True, c1_mix=0.80, p1_power=0.68, p2_power=0.90, r2_power=0.68, c2_mix=0.84, c2_lift_q1=0.90,
    bal_boost=[1.0, 1.62, 2.08], tail_lift=0.38, c2_gate=0.62, c2_temp=0.06, mid_lift=0.0,
    w_mse=0.98, w_l1=1.0, w_tol_base=18.0, w_tol_low=320.0, low_gate_th=0.66, h5_share=0.78, w_cls=86.0,
    shift_gamma=0.52, k_mix=0.78, center_scale=1.05,
)
CFG_5CH = dict(
    c1_mix=0.55, p1_power=0.55, p2_power=0.78, r2_power=0.55, c2_mix=0.72, c2_lift_q1=0.78,
    bal_boost=[1.0, 1.35, 1.65], tail_lift=0.30, c2_gate=0.66, c2_temp=0.06,
    w_mse=1.00, w_l1=1.1, w_tol_base=35.0, w_tol_low=360.0, low_gate_th=0.60, h5_share=0.78, w_cls=58.0,
    shift_gamma=0.52, k_mix=0.75, center_scale=1.00,
)


def load_or_extract(name: str, ckpt_path: Path, wav_cache: dict):
    cache_file = DEST / f"feat_{name}.npz"
    if cache_file.exists():
        z = np.load(cache_file, allow_pickle=False)
        return {
            ep: {k: z[f"{ep}_{k}"] for k in ("b_gram", "mlla_raw", "b_bank0")}
            for ep in ("EO1", "EO2", "both")
        }
    t0 = time.time()
    raw_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = raw_ck["state_dict"] if "state_dict" in raw_ck else raw_ck
    feat = extract_mdjpt_features_from_state_dict(sd, wav_cache, device="cuda")
    np.savez_compressed(cache_file, **{f"{ep}_{k}": v for ep, d in feat.items() for k, v in d.items()})
    print(f"  Extracted `{name}` in {time.time() - t0:.1f}s -> {cache_file.name}", flush=True)
    return feat


def compute_latents_for_backbone(data, rows_by_ep, prior):
    """Compute leak-free 4-seed x 5-fold latents for 60ch (v8/v10) AND 5ch KD headband (`kd=0.60`)."""
    lat = {}
    a1_list, a2_v8_list, a2_v10_list, a1_5ch_list = [], [], [], []

    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        teacher_by_k = {k: {} for k in range(5)}

        # 60ch latents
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
                lat[(seed, ep, k)] = (f_tr, s1_tr, s2_v8_tr, s2_v10_tr, ftr, td["y"][tr], f_te, s1_te, s2_v8_te, s2_v10_te, fte, ym, ys)

                teacher_by_k[k][(ep, "reg")] = (f_tr - f_tr.mean()) / f_tr.std().clip(1e-6)
                teacher_by_k[k][(ep, "c1")] = (s1_tr - s1_tr.mean()) / s1_tr.std().clip(1e-6)
                teacher_by_k[k][(ep, "c2")] = (s2_v8_tr - s2_v8_tr.mean()) / s2_v8_tr.std().clip(1e-6)

                fz = (f_tr - f_tr.mean()) / f_tr.std().clip(1e-6)
                ps_f.append(fz); ps_s1.append(s1_tr); ps_s2_v10.append(s2_v10_tr); ps_y.append(td["y"][tr])
            lat[(seed, "pool", k)] = (np.concatenate(ps_f), np.concatenate(ps_s1), np.concatenate(ps_s2_v10), np.concatenate(ps_y))

        # 5ch pure-mdJPT KD student (`use_bp=False, kd=0.65`) + collect AUROC diagnostics
        for ep in ("EO1", "EO2", "both"):
            td = data[ep]
            y, folds, conds = td["y"], folds_by_ep[ep], td["conds"]
            s1_oof, s2_v8_oof, s2_v10_oof, s1_5ch_oof = np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y)), np.zeros(len(y))
            for k in range(5):
                te = folds == k
                _, _, _, _, _, _, _, s1_te, s2_v8_te, s2_v10_te, _, _, _ = lat[(seed, ep, k)]
                s1_oof[te] = s1_te; s2_v8_oof[te] = s2_v8_te; s2_v10_oof[te] = s2_v10_te

                f5_tr, c1_5_tr, c2_5_tr, ftr5, f5_te, c1_5_te, c2_5_te, fte5, ym5, ys5 = v8_5ch.fit_5ch_pure_mlla_kd(
                    data, folds_by_ep, ep, k, teacher_by_k[k], kd_alpha=0.60, bp_weight=0.12
                )
                lat[("5ch", seed, ep, k)] = (f5_tr, c1_5_tr, c2_5_tr, ftr5, y[~te], f5_te, c1_5_te, c2_5_te, fte5, ym5, ys5)
                s1_5ch_oof[te] = c1_5_te

            for c in (("NS", "SD") if ep == "both" else (ep,)):
                m = conds == c
                cc = joint.classes(y[m])
                a1_list.append(roc_auc_score((cc >= 1).astype(int), s1_oof[m]))
                a2_v8_list.append(roc_auc_score((cc == 2).astype(int), s2_v8_oof[m]))
                a2_v10_list.append(roc_auc_score((cc == 2).astype(int), s2_v10_oof[m]))
                a1_5ch_list.append(roc_auc_score((cc >= 1).astype(int), s1_5ch_oof[m]))

    aurocs = dict(
        c1_60ch=float(np.mean(a1_list)),
        c2_v8_60ch=float(np.mean(a2_v8_list)),
        c2_v10_60ch=float(np.mean(a2_v10_list)),
        c1_5ch=float(np.mean(a1_5ch_list)),
    )
    return lat, aurocs


def fuse_two_latents(lat_a, lat_b, w_a=0.50):
    """Strict fold-internal fusion of two pretrained mdJPT backbones (zero test leakage)."""
    w_b = 1.0 - w_a
    out = {}
    for key in lat_a:
        if len(key) == 3 and key[1] == "pool":
            fa, s1a, s2a, ya = lat_a[key]
            fb, s1b, s2b, _ = lat_b[key]
            out[key] = (w_a * fa + w_b * fb, w_a * s1a + w_b * s1b, w_a * s2a + w_b * s2b, ya)
        elif key[0] == "5ch":
            f_tr_a, s1_tr_a, s2_tr_a, ftr_a, y_tr, f_te_a, s1_te_a, s2_te_a, fte_a, ym, ys = lat_a[key]
            f_tr_b, s1_tr_b, s2_tr_b, ftr_b, _, f_te_b, s1_te_b, s2_te_b, fte_b, _, _ = lat_b[key]
            out[key] = (
                w_a * f_tr_a + w_b * f_tr_b, w_a * s1_tr_a + w_b * s1_tr_b, w_a * s2_tr_a + w_b * s2_tr_b,
                np.c_[ftr_a, ftr_b], y_tr,
                w_a * f_te_a + w_b * f_te_b, w_a * s1_te_a + w_b * s1_te_b, w_a * s2_te_a + w_b * s2_te_b,
                np.c_[fte_a, fte_b], ym, ys,
            )
        else:
            fa_tr, s1a_tr, s28a_tr, s210a_tr, ftra, y_tr, fa_te, s1a_te, s28a_te, s210a_te, ftea, ym, ys = lat_a[key]
            fb_tr, s1b_tr, s28b_tr, s210b_tr, ftrb, _, fb_te, s1b_te, s28b_te, s210b_te, fteb, _, _ = lat_b[key]
            out[key] = (
                w_a * fa_tr + w_b * fb_tr, w_a * s1a_tr + w_b * s1b_tr,
                w_a * s28a_tr + w_b * s28b_tr, w_a * s210a_tr + w_b * s210b_tr,
                np.c_[ftra, ftrb], y_tr,
                w_a * fa_te + w_b * fb_te, w_a * s1a_te + w_b * s1b_te,
                w_a * s28a_te + w_b * s28b_te, w_a * s210a_te + w_b * s210b_te,
                np.c_[ftea, fteb], ym, ys,
            )
    return out


def eval_architecture_on_latents(lat, data_ref, rows_by_ep, prior, arch_name):
    res_seed = {}
    rows_all = []
    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        seed_recs = []
        for ep in ("EO1", "EO2", "both"):
            td = data_ref[ep]
            folds = folds_by_ep[ep]
            pred_ep = np.zeros(len(td["y"]), dtype=int)
            for k in range(5):
                te = folds == k
                if arch_name == "5ch_kd":
                    f_tr, s1_tr, s2_tr, ftr, y_tr, f_te, s1_te, s2_te, fte, ym, ys = lat[("5ch", seed, ep, k)]
                    pred_ep[te] = v7.decide_v7(f_tr, s1_tr, s2_tr, ftr, y_tr, f_te, s1_te, s2_te, fte, ym, ys, CFG_5CH)
                else:
                    f_tr, s1_tr, s2_v8_tr, s2_v10_tr, ftr, y_tr, f_te, s1_te, s2_v8_te, s2_v10_te, fte, ym, ys = lat[(seed, ep, k)]
                    if arch_name == "v8_s5":
                        pred_ep[te] = v7.decide_v7(f_tr, s1_tr, s2_v8_tr, ftr, y_tr, f_te, s1_te, s2_v8_te, fte, ym, ys, CFG_V8_S5)
                    elif arch_name == "v8_s4":
                        pred_ep[te] = v7.decide_v7(f_tr, s1_tr, s2_v8_tr, ftr, y_tr, f_te, s1_te, s2_v8_te, fte, ym, ys, CFG_V8_S4)
                    elif arch_name == "v10s_c5":
                        pred_ep[te] = v10.decide_v10(f_tr, s1_tr, s2_v10_tr, ftr, y_tr, f_te, s1_te, s2_v10_te, fte, ym, ys, lat[(seed, "pool", k)], CFG_V10S_C5)
                    else:
                        raise ValueError(arch_name)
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
    return res_seed, rows_all, o, s4


def main():
    wav_cache = build_waveforms_cache()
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

    ckpts = [
        ("rand_2026", DEST / "random_init_seed2026.pt"),
        ("scratch_4src_best", DEST / "pretrain_scratch_20ep/best.ckpt"),
        ("scratch_4src_ep20", DEST / "pretrain_scratch_20ep/epoch=19.ckpt"),
        ("dapt_4src_best", DEST / "pretrain_dapt_20ep/best.ckpt"),
        ("dapt_4src_ep20", DEST / "pretrain_dapt_20ep/epoch=19.ckpt"),
        ("official_ep19", Path(r"E:\大创\mdJPT_restart\log\pretrain\ckpt\epoch=19.ckpt")),
    ]

    print("\n=== STEP 4: EXTRACTING 163 STAI-S FEATURES ACROSS ALL PRETRAINED BACKBONES ===", flush=True)
    latents_by_bb = {}
    aurocs_by_bb = {}
    for bname, cpath in ckpts:
        feat = load_or_extract(bname, cpath, wav_cache)
        d_bb = populate_data_dict(base_data, feat, idx5)
        lat, aur = compute_latents_for_backbone(d_bb, rows_by_ep, prior)
        latents_by_bb[bname] = lat
        aurocs_by_bb[bname] = aur

    # Also evaluate zero-hyperparameter 50/50 fusion of Official Upstream + New 4-Source Scratch Pretrain
    latents_by_bb["dual_ep19_scratch"] = fuse_two_latents(latents_by_bb["official_ep19"], latents_by_bb["scratch_4src_best"], w_a=0.50)
    latents_by_bb["dual_ep19_dapt"] = fuse_two_latents(latents_by_bb["official_ep19"], latents_by_bb["dapt_4src_best"], w_a=0.50)

    print("\n=== 1. OUT-OF-FOLD REPRESENTATION AUROC BY PRETRAINED BACKBONE (4-SEED MACRO) ===")
    for bname, aur in aurocs_by_bb.items():
        print(
            f"  {bname:18s} | 60ch AUROC(c>=1)={aur['c1_60ch']:.3f} | 60ch v8 AUROC(c==2)={aur['c2_v8_60ch']:.3f} | "
            f"60ch v10 AUROC(c==2)={aur['c2_v10_60ch']:.3f} | 5ch AUROC(c>=1)={aur['c1_5ch']:.3f}",
            flush=True,
        )

    all_json = {"aurocs": aurocs_by_bb, "evaluations": {}}
    all_oofs = {}

    for arch in ("v8_s5", "v10s_c5", "5ch_kd"):
        print(f"\n=== 2. ARCHITECTURE `{arch}` ACROSS PRETRAINED BACKBONES ===")
        print(f"{'Backbone':20s} | {'ORIG MSE':8s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} || {'4S MSE':6s} {'MAE':5s} {'H5':6s} {'H10':6s} {'ACC':6s} {'BACC':6s} {'R0/R1/R2':15s}")
        print("-" * 138)
        for bname, lat in latents_by_bb.items():
            res_seed, oof_rows, o, s4 = eval_architecture_on_latents(lat, base_data, rows_by_ep, prior, arch)
            key = f"{bname}__{arch}"
            all_json["evaluations"][key] = dict(orig=o, s4=s4, by_seed=res_seed)
            all_oofs[key] = oof_rows
            with (DEST / f"oof_{key}.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(oof_rows[0])); w.writeheader(); w.writerows(oof_rows)
            rec_s = f"{s4['rec0']*100:4.1f}/{s4['rec1']*100:4.1f}/{s4['rec2']*100:4.1f}"
            print(
                f"{bname:20s} | {o['mse']:8.2f} {o['mae']:5.2f} {o['hit5']*100:5.2f}% {o['hit10']*100:5.2f}% {o['accuracy']*100:5.2f}% {o['balanced']*100:5.2f}% || "
                f"{s4['mse']:6.2f} {s4['mae']:5.2f} {s4['hit5']*100:5.2f}% {s4['hit10']*100:5.2f}% {s4['accuracy']*100:5.2f}% {s4['balanced']*100:5.2f}% {rec_s}",
                flush=True,
            )

    (DEST / "results_v12_pretrain.json").write_text(json.dumps(all_json, indent=2, allow_nan=False), encoding="utf-8")

    # Paired bootstrap audit of Scratch 4-Source & Best Pretrain vs Random Init & Baselines!
    base_map = {(r["split"], r["condition"], r["subject"]): r for r in v6aud.load_csv(JOINT / "oof.csv")}
    rand_map = {(r["split"], r["condition"], r["subject"]): r for r in all_oofs["rand_2026__v8_s5"]}
    ep19_map = {(r["split"], r["condition"], r["subject"]): r for r in all_oofs["official_ep19__v8_s5"]}
    subs7 = sorted({k[2] for k in base_map if k[0] == "original" and k[1] == "EO1"})
    subs4 = sorted({k[2] for k in base_map if k[0] == "original" and k[1] in ("NS", "SD")})

    for target_key in (
        "scratch_4src_best__v8_s5",
        "scratch_4src_ep20__v8_s5",
        "dapt_4src_best__v8_s5",
        "dapt_4src_ep20__v8_s5",
        "dual_ep19_scratch__v8_s5",
        "dual_ep19_dapt__v8_s5",
    ):
        cand_map = {(r["split"], r["condition"], r["subject"]): r for r in all_oofs[target_key]}
        print(f"\n--- Paired Bootstrap (4-seed avg, B=10000): {target_key} ---")
        for bname_cmp, ref_dict, col in [
            ("rand_2026__v8_s5", rand_map, "pred"),
            ("class_priority", base_map, "class_priority"),
            ("official_ep19__v8_s5", ep19_map, "pred"),
        ]:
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
                                pb = int(ref_dict[k][col])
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
                f"  vs {bname_cmp:20s}: dMSE={dmse.mean():+6.2f} [{np.percentile(dmse,2.5):+6.2f}, {np.percentile(dmse,97.5):+6.2f}] (P<0={100*(dmse<0).mean():5.1f}%) | "
                f"dBACC={dbacc.mean()*100:+5.2f}% [{np.percentile(dbacc,2.5)*100:+5.2f}%, {np.percentile(dbacc,97.5)*100:+5.2f}%] (P>0={100*(dbacc>0).mean():5.1f}%)",
                flush=True,
            )


if __name__ == "__main__":
    main()
