"""mdJPT v15: Proposal Continuous-Ordinal Hybrid Loss & Cross-Subject Pairwise Ranking Ablation.

Directly implements & rigorously ablates the Project Proposal (立项书 Section 二.3.3.b) hybrid loss:
    L_total = lambda1 * L_regression + lambda2 * L_ordering  (+ lambda3 * L_pair_rank_cross_sub)
where:
    L_regression = sqrt(sum_i w_i * (y_i - y_hat_i)^2 + eps)                     [Exact RMSE]
    L_ordering   = -sum_i sum_{k=1}^{K-1} c_ik [ 1[z_i <= k-1] log F((theta_k - y_hat_i)/tau)
                                                + 1[z_i >  k-1] log(1 - F((theta_k - y_hat_i)/tau)) ]
    L_pair_rank  = sum_{(i,j) in P_cross_sub} gamma_ij * log(1 + exp(-(y_hat_i - y_hat_j)/tau_r))

Strict Scientific Guarantees:
  - Uses ONLY locked `epoch=19.ckpt` pure-mdJPT representations (60ch & native 5ch {FP2,O1,O2,C3,C4}).
  - Strict subject-grouped 5-fold CV across all 4 seeds (`original`, `17`, `73`, `131`), asserting
    `set(ids[te]).isdisjoint(ids[tr])` on every fold; zero test leakage; fold-internal scaling only.
  - Pairwise ranking pairs strictly enforce `sub_i != sub_j` AND `dom_i == dom_j` (zero within-subject
    or cross-dataset shortcut).
  - Exact analytic gradients verified against central finite differences (< 1e-6 rel error) at startup.
  - Evaluates ALL 立项书 metrics: MSE, RMSE, MAE, ±5, ±10, Pearson r, Spearman rho, ACC, BACC,
    Macro-F1, Quadratic Weighted Kappa (QWK), R0/R1/R2, AUROC(>=38), AUROC(>=45), plus DS007609 EO1+EO2.
"""
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, roc_auc_score

ROOT = Path(r"E:\大创\outputs\stai_state_diagnostics_2026-11-12")
JOINT = ROOT / "mdjpt_joint_score_class_2026-12-03"
V3 = ROOT / "mdjpt_explore_v3_2026-12-03"
V4 = ROOT / "mdjpt_explore_v4_2026-12-03"
V6 = ROOT / "mdjpt_explore_v6_2026-12-03"
V7 = ROOT / "mdjpt_explore_v7_2026-12-03"
V8 = ROOT / "mdjpt_explore_v8_2026-12-03"
V10 = ROOT / "mdjpt_explore_v10_2026-12-03"
V14 = ROOT / "mdjpt_risk38_45_v14_2026-12-03"
DEST = Path(__file__).resolve().parent

for p in (JOINT, V3, V4, V6, V7, V8, V10, V14):
    sys.path.insert(0, str(p))

import train as joint
import explore_v4_tail_and_hit5 as v4aux
import probe_v8_32filters_and_5ch as v8p
import train_v8 as v8
import train_v14_risk38_45 as v14

SEEDS = ("original", "17", "73", "131")
CONDS = ("EO1", "EO2", "NS", "SD")
GRID = np.arange(20, 81)


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def softplus(x):
    return np.logaddexp(0.0, x)


def classes_for(score, cuts=(38, 45)):
    return np.digitize(score, list(cuts))


def eval_full(y, p_int, p_cont=None, cuts=(38, 45)):
    """Compute ALL proposal + benchmark metrics including RMSE, MAE, QWK, Macro-F1, BACC, Spearman, AUROC."""
    y = np.asarray(y, dtype=np.float64)
    p_int = np.asarray(p_int, dtype=np.float64)
    p_score = p_int if p_cont is None else np.asarray(p_cont, dtype=np.float64)
    cy = classes_for(y, cuts)
    cp = classes_for(p_int, cuts)
    cm = np.zeros((3, 3), dtype=int)
    np.add.at(cm, (cy, cp), 1)
    rec = cm.diagonal() / cm.sum(1).clip(1)
    f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)).clip(1)
    err = np.abs(y - p_int)
    mse = float((err ** 2).mean())
    rmse = float(np.sqrt(mse))
    mae = float(err.mean())
    r = float(np.corrcoef(y, p_score)[0, 1]) if np.std(p_score) > 0 and np.std(y) > 0 else 0.0
    rho = float(spearmanr(y, p_score).statistic) if np.std(p_score) > 0 and np.std(y) > 0 else 0.0
    if not np.isfinite(rho):
        rho = 0.0
    try:
        qwk = float(cohen_kappa_score(cy, cp, labels=[0, 1, 2], weights="quadratic"))
        if not np.isfinite(qwk):
            qwk = 0.0
    except Exception:
        qwk = 0.0
    c0, c1 = cuts
    auc0 = float(roc_auc_score((y >= c0).astype(int), p_score)) if len(np.unique(y >= c0)) == 2 else 0.5
    auc1 = float(roc_auc_score((y >= c1).astype(int), p_score)) if len(np.unique(y >= c1)) == 2 else 0.5
    by, bp = y >= c1, p_int >= c1
    sens_hi = float((bp & by).sum() / max(1, by.sum()))
    spec_hi = float((~bp & ~by).sum() / max(1, (~by).sum()))
    return dict(
        mse=mse, rmse=rmse, mae=mae,
        hit5=float((err <= 5).mean()), hit10=float((err <= 10).mean()),
        r=r, rho=rho, auc0=auc0, auc1=auc1,
        accuracy=float(np.trace(cm) / len(y)),
        balanced=float(rec.mean()),
        macro_f1=float(f1.mean()),
        qwk=qwk,
        rec0=float(rec[0]), rec1=float(rec[1]), rec2=float(rec[2]),
        sens_hi=sens_hi, spec_hi=spec_hi,
    )


def macro_agg(metric_list):
    keys = [k for k in metric_list[0].keys() if k != "confusion"]
    return {k: float(np.mean([m[k] for m in metric_list])) for k in keys}


def build_block_design(data, folds_by_ep, target_ep, k, block_specs, aux_weight=0.75):
    """Build strictly fold-internal standardized multi-block training & test design matrices."""
    td = data[target_ep]
    te = folds_by_ep[target_ep] == k
    tr = ~te
    doms = [target_ep]
    if target_ep in ("EO1", "EO2"):
        oep = "EO2" if target_ep == "EO1" else "EO1"
        assert set(td["ids"][te]).isdisjoint(data[oep]["ids"][folds_by_ep[oep] != k])
        doms.append(oep)
        doms.append("both")
    else:
        doms.extend(("EO1", "EO2"))

    X_tr_rows, y_tr_rows, mu_tr_rows, sd_tr_rows = [], [], [], []
    w_tr_rows, sub_tr_rows, dom_tr_rows = [], [], []
    X_te_blocks, X_main_tr_blocks = [], []
    mu_main, sd_main = 0.0, 1.0

    # Block-wise L2 penalty vector (per feature dimension)
    l2_vec = []
    for fk, reg_alpha in block_specs:
        D_b = data[target_ep][fk].shape[1]
        l2_vec.append(np.full(D_b, float(reg_alpha), dtype=np.float64))
    l2_vec = np.concatenate(l2_vec)

    for idx_d, ep in enumerate(doms):
        d = data[ep]
        m = folds_by_ep[ep] != k
        y_m = d["y"][m].astype(np.float64)
        ym, ys = float(y_m.mean()), float(max(y_m.std(), 1e-6))
        blocks_tr_d = []
        for fk, _ in block_specs:
            X = d[fk].astype(np.float64)
            mx = X[m].mean(0)
            sx = X[m].std(0).clip(1e-7)
            blocks_tr_d.append((X[m] - mx) / sx)
            if idx_d == 0:
                X_main_tr_blocks.append((X[tr] - mx) / sx)
                X_te_blocks.append((X[te] - mx) / sx)
        X_tr_rows.append(np.hstack(blocks_tr_d))
        y_tr_rows.append(y_m)
        mu_tr_rows.append(np.full(m.sum(), ym))
        sd_tr_rows.append(np.full(m.sum(), ys))
        sw = np.ones(m.sum(), dtype=np.float64)
        if idx_d > 0 and target_ep == "both":
            sw *= aux_weight
        w_tr_rows.append(sw)
        # Unique subject identifier across datasets
        sub_tr_rows.extend([f"{ep if ep == 'both' else '7609'}_{sid}" for sid in d["ids"][m]])
        dom_tr_rows.append(np.full(m.sum(), idx_d, dtype=int))
        if idx_d == 0:
            mu_main, sd_main = ym, ys

    X_tr = np.vstack(X_tr_rows)
    y_tr = np.concatenate(y_tr_rows)
    mu_tr = np.concatenate(mu_tr_rows)
    sd_tr = np.concatenate(sd_tr_rows)
    w_tr = np.concatenate(w_tr_rows)
    w_tr = w_tr / w_tr.sum()
    dom_tr = np.concatenate(dom_tr_rows)
    sub_tr = np.array(sub_tr_rows)

    X_main_tr = np.hstack(X_main_tr_blocks)
    X_te = np.hstack(X_te_blocks)
    return dict(
        X_tr=X_tr, y_tr=y_tr, mu_tr=mu_tr, sd_tr=sd_tr, w_tr=w_tr,
        dom_tr=dom_tr, sub_tr=sub_tr, l2_vec=l2_vec,
        X_main_tr=X_main_tr, X_te=X_te,
        y_main_tr=td["y"][tr].astype(np.float64),
        mu_main=mu_main, sd_main=sd_main,
    )


def fit_proposal_hybrid_head(
    pack,
    cuts=(38, 45),
    lam_reg=1.0,
    lam_ord=0.5,
    lam_rank=0.0,
    ord_balanced=False,
    l2_scale=1.0,
    tau_init=4.0,
    tau_rank=4.0,
    rank_min_diff=4.0,
    theta_prior=0.02,
    check_grad=False,
):
    """Fit unified single-latent Continuous + Cumulative-Ordinal + Cross-Subject Pairwise-Rank head via L-BFGS-B.

    Model:
        y_hat = mu + sd * (X @ w + b)
        theta_1 = th1
        theta_2 = th1 + softplus(delta) + 0.5   (strictly ordered theta_1 < theta_2)
        tau     = softplus(eta) + 1.0           (strictly positive logistic scale)
    """
    X = pack["X_tr"]
    y = pack["y_tr"]
    mu = pack["mu_tr"]
    sd = pack["sd_tr"]
    w_s = pack["w_tr"]
    l2 = pack["l2_vec"] * float(l2_scale)
    N, D = X.shape

    z = classes_for(y, cuts)  # 0, 1, 2
    # Cumulative binary indicators t_ik = 1[z_i <= k] for k=0 (<=c0-1) and k=1 (<=c1-1)
    t0 = (z <= 0).astype(np.float64)
    t1 = (z <= 1).astype(np.float64)

    # Ordinal sample weights c_ik
    if ord_balanced:
        p0_pos = float(np.sum(w_s * t0))
        p0_neg = float(np.sum(w_s * (1.0 - t0)))
        c0 = np.where(t0 > 0.5, w_s / max(2.0 * p0_pos, 1e-6), w_s / max(2.0 * p0_neg, 1e-6))
        p1_pos = float(np.sum(w_s * t1))
        p1_neg = float(np.sum(w_s * (1.0 - t1)))
        c1 = np.where(t1 > 0.5, w_s / max(2.0 * p1_pos, 1e-6), w_s / max(2.0 * p1_neg, 1e-6))
    else:
        c0 = w_s.copy()
        c1 = w_s.copy()

    # Cross-subject, within-domain pairwise ranking matrix Gamma[i, j] > 0 iff y_i - y_j >= rank_min_diff
    if lam_rank > 0.0:
        sub = pack["sub_tr"]
        dom = pack["dom_tr"]
        dy = y[:, None] - y[None, :]
        mask_p = (sub[:, None] != sub[None, :]) & (dom[:, None] == dom[None, :]) & (dy >= rank_min_diff)
        gamma = np.where(mask_p, (w_s[:, None] * w_s[None, :]) * np.clip(dy / 10.0, 0.3, 3.0), 0.0)
        gsum = float(gamma.sum())
        if gsum > 0:
            gamma /= gsum
        else:
            lam_rank = 0.0
    else:
        gamma = None

    th1_anchor = cuts[0] - 0.5
    th2_anchor = cuts[1] - 0.5
    gap_init = max(th2_anchor - th1_anchor - 0.5, 0.5)
    delta_init = float(np.log(np.expm1(gap_init)))
    eta_init = float(np.log(np.expm1(max(tau_init - 1.0, 0.2))))

    params0 = np.zeros(D + 4, dtype=np.float64)
    params0[D + 1] = th1_anchor
    params0[D + 2] = delta_init
    params0[D + 3] = eta_init

    eps_rmse = 1e-6

    def obj_and_grad(params):
        wv = params[:D]
        bv = params[D]
        th1 = params[D + 1]
        delta = params[D + 2]
        eta = params[D + 3]

        sp_d = softplus(delta)
        sig_d = sig(delta)
        th2 = th1 + sp_d + 0.5

        sp_e = softplus(eta)
        sig_e = sig(eta)
        tau = sp_e + 1.0

        yhat = mu + sd * (X @ wv + bv)
        loss = 0.0
        g_yhat = np.zeros(N, dtype=np.float64)
        g_th1 = 0.0
        g_th2 = 0.0
        g_tau = 0.0

        # 1. Exact Proposal RMSE regression loss
        if lam_reg > 0.0:
            diff = yhat - y
            rmse = np.sqrt(float(np.sum(w_s * diff * diff)) + eps_rmse)
            loss += lam_reg * rmse
            g_yhat += lam_reg * (w_s * diff) / rmse

        # 2. Exact Proposal Cumulative Link Ordinal loss
        if lam_ord > 0.0:
            u0 = (th1 - yhat) / tau
            u1 = (th2 - yhat) / tau
            l_ord = float(np.sum(c0 * (softplus(u0) - t0 * u0)) + np.sum(c1 * (softplus(u1) - t1 * u1)))
            loss += lam_ord * l_ord

            du0 = lam_ord * c0 * (sig(u0) - t0)
            du1 = lam_ord * c1 * (sig(u1) - t1)
            g_yhat += -(du0 + du1) / tau
            g_th1 += float(np.sum(du0)) / tau
            g_th2 += float(np.sum(du1)) / tau
            g_tau += -float(np.sum(du0 * (th1 - yhat) + du1 * (th2 - yhat))) / (tau * tau)

        # 3. Cross-Subject Pairwise Ranking Loss (RankNet)
        if lam_rank > 0.0:
            dp = (yhat[:, None] - yhat[None, :]) / tau_rank
            loss += lam_rank * float(np.sum(gamma * softplus(-dp)))
            q_ij = gamma * sig(-dp)  # derivative of softplus(-dp) wrt dp is -sig(-dp)
            g_yhat += (lam_rank / tau_rank) * (q_ij.sum(axis=0) - q_ij.sum(axis=1))

        # 4. Block-wise L2 regularization + mild threshold/temperature anchor
        loss += 0.5 * float(np.sum(l2 * wv * wv))
        # Mild L2 on b and threshold anchors (keeps pure Ord-Only identifiable and numerically well-posed)
        b_reg = 0.05 if lam_reg == 0.0 else 1e-4
        loss += 0.5 * b_reg * (bv * bv)
        loss += 0.5 * theta_prior * ((th1 - th1_anchor) ** 2 + (th2 - th2_anchor) ** 2)
        loss += 0.01 * ((eta - eta_init) ** 2)

        # Chain rule back to params
        g_z = g_yhat * sd
        grad = np.empty_like(params)
        grad[:D] = X.T @ g_z + l2 * wv
        grad[D] = float(np.sum(g_z)) + b_reg * bv
        g_th1_tot = g_th1 + theta_prior * (th1 - th1_anchor)
        g_th2_tot = g_th2 + theta_prior * (th2 - th2_anchor)
        grad[D + 1] = g_th1_tot + g_th2_tot
        grad[D + 2] = g_th2_tot * sig_d
        grad[D + 3] = g_tau * sig_e + 0.02 * (eta - eta_init)
        return float(loss), grad

    if check_grad:
        rng = np.random.default_rng(42)
        p_test = params0.copy()
        p_test[:D] = rng.normal(0.0, 0.02, size=D)
        p_test[D] = 0.1
        _, g_ana = obj_and_grad(p_test)
        g_num = np.zeros_like(p_test)
        eps_fd = 1e-6
        for j in range(len(p_test)):
            e = np.zeros_like(p_test); e[j] = eps_fd
            f1, _ = obj_and_grad(p_test + e)
            f0, _ = obj_and_grad(p_test - e)
            g_num[j] = (f1 - f0) / (2 * eps_fd)
        rel_err = np.linalg.norm(g_ana - g_num) / max(np.linalg.norm(g_num), 1e-12)
        assert rel_err < 1e-6, f"Gradient check failed! rel_err={rel_err}"
        print(f"Verified exact analytic gradient for Proposal Hybrid+Rank loss: rel_err={rel_err:.2e}")

    res = minimize(obj_and_grad, params0, method="L-BFGS-B", jac=True, options={"maxiter": 300, "ftol": 1e-10})
    p_opt = res.x
    wv, bv = p_opt[:D], p_opt[D]
    th1 = p_opt[D + 1]
    th2 = th1 + softplus(p_opt[D + 2]) + 0.5
    tau = softplus(p_opt[D + 3]) + 1.0

    # Predictions on main target domain (train & test)
    y_tr_hat = pack["mu_main"] + pack["sd_main"] * (pack["X_main_tr"] @ wv + bv)
    y_te_hat = pack["mu_main"] + pack["sd_main"] * (pack["X_te"] @ wv + bv)

    # For pure Ord-Only (lam_reg == 0), calibrate latent back to STAI-S score units strictly on main train fold
    if lam_reg == 0.0:
        ym_t = pack["y_main_tr"]
        sx = max(float(np.std(y_tr_hat)), 1e-6)
        cov = float(np.mean((y_tr_hat - y_tr_hat.mean()) * (ym_t - ym_t.mean())))
        slope = np.clip(cov / (sx * sx), 0.0, 5.0)
        intercept = float(ym_t.mean() - slope * y_tr_hat.mean())
        y_tr_cal = slope * y_tr_hat + intercept
        y_te_cal = slope * y_te_hat + intercept
    else:
        y_tr_cal = y_tr_hat
        y_te_cal = y_te_hat

    # Cumulative ordinal probabilities from the model's OWN (th1, th2, tau)
    def ord_probs(yh):
        q0 = sig((th1 - yh) / tau)   # P(z <= 0)
        q1 = sig((th2 - yh) / tau)   # P(z <= 1)
        p0 = q0
        p1 = np.clip(q1 - q0, 0.0, 1.0)
        p2 = np.clip(1.0 - q1, 0.0, 1.0)
        s = (p0 + p1 + p2).clip(1e-12)
        return np.column_stack([p0 / s, p1 / s, p2 / s])

    return dict(
        y_tr_hat=y_tr_hat,
        y_te_hat=y_te_hat,
        y_tr_cal=y_tr_cal,
        y_te_cal=y_te_cal,
        P_tr=ord_probs(y_tr_hat),
        P_te=ord_probs(y_te_hat),
        th1=float(th1), th2=float(th2), tau=float(tau),
    )


def decide_from_proposal_probs(y_tr_cal, y_tr_true, P_tr, y_te_cal, P_te, cuts=(38, 45),
                               cls_w=52.0, inv_prior_pow=0.80, spread_pull=0.20):
    """Unified integer score decision driven purely by the Proposal Head's (y_hat, P_ord)."""
    grid_cls = classes_for(GRID, cuts)
    y_tr_cls = classes_for(y_tr_true, cuts)
    priors = np.array([(y_tr_cls == c).mean() for c in range(3)], dtype=np.float64).clip(0.05)
    cw = (1.0 / (priors ** inv_prior_pow))
    cw = cw / cw.mean()

    c_means = np.array([
        float(y_tr_true[y_tr_cls == c].mean()) if (y_tr_cls == c).any() else float(cuts[0] - 5 if c == 0 else (cuts[1] + 5 if c == 2 else 0.5 * (cuts[0] + cuts[1])))
        for c in range(3)
    ])

    # Gentle class-expectation anchor using P_te
    y_exp = P_te @ c_means
    y_center = (1.0 - spread_pull) * y_te_cal + spread_pull * y_exp

    out = np.empty(len(y_te_cal), dtype=int)
    for i in range(len(y_te_cal)):
        # Continuous squared error + balanced ordinal misclassification risk
        sq = (GRID - y_center[i]) ** 2
        miss = cls_w * np.array([sum(P_te[i, c] * cw[c] for c in range(3) if c != gc) for gc in grid_cls])
        out[i] = int(GRID[np.argmin(sq + miss)])
    return out


def eval_config_across_seeds(data, rows_by_ep, prior, block_specs, cuts, cfg_kwargs,
                             use_bayes=False, bayes_kwargs=None, do_grad_check=False):
    """Run strict 4-seed x 5-fold subject-grouped CV for a Proposal Loss configuration."""
    seed_macros = []
    oof_orig = {}
    oof_all = []
    eo_mw_metrics = []
    grad_checked = not do_grad_check

    for seed in SEEDS:
        folds_by_ep = {ep: np.array([int(prior[(seed, r["condition"], r["subject"])]["fold"]) for r in rows]) for ep, _, rows in rows_by_ep}
        cond_metrics = []
        eo_cont = {}
        eo_probs = {}
        eo_ytr = {}

        for ep, ds, rows in rows_by_ep:
            td = data[ep]
            y = td["y"]
            p_int = np.zeros(len(y), dtype=int)
            p_cont = np.zeros(len(y), dtype=np.float64)
            p_prob = np.zeros((len(y), 3), dtype=np.float64)
            y_tr_store = {}

            for k in range(5):
                te = folds_by_ep[ep] == k
                tr = ~te
                assert set(td["ids"][te]).isdisjoint(td["ids"][tr])
                pack = build_block_design(data, folds_by_ep, ep, k, block_specs)
                fit = fit_proposal_hybrid_head(pack, cuts=cuts, check_grad=(not grad_checked), **cfg_kwargs)
                grad_checked = True

                p_cont[te] = fit["y_te_cal"]
                p_prob[te] = fit["P_te"]
                if use_bayes:
                    p_int[te] = decide_from_proposal_probs(
                        fit["y_tr_cal"], pack["y_main_tr"], fit["P_tr"],
                        fit["y_te_cal"], fit["P_te"], cuts=cuts, **(bayes_kwargs or {})
                    )
                else:
                    p_int[te] = np.clip(np.rint(fit["y_te_cal"]), 20, 80).astype(int)
                y_tr_store[k] = (fit["y_tr_cal"], pack["y_main_tr"], fit["P_tr"])

            if ep in ("EO1", "EO2"):
                eo_cont[ep] = p_cont
                eo_probs[ep] = p_prob
                eo_ytr[ep] = y_tr_store
                cond_metrics.append(eval_full(y, p_int, p_cont, cuts=cuts))
            else:
                conds = np.array([r["condition"] for r in rows])
                for c in ("NS", "SD"):
                    m = conds == c
                    cond_metrics.append(eval_full(y[m], p_int[m], p_cont[m], cuts=cuts))

            for i, r in enumerate(rows):
                rec = dict(split=seed, condition=r["condition"], subject=r["subject"],
                           fold=int(folds_by_ep[ep][i]), y=int(y[i]),
                           pred_int=int(p_int[i]), pred_cont=float(p_cont[i]),
                           p0=float(p_prob[i, 0]), p1=float(p_prob[i, 1]), p2=float(p_prob[i, 2]))
                oof_all.append(rec)
                if seed == "original":
                    oof_orig[(r["condition"], r["subject"])] = rec

        seed_macros.append(macro_agg(cond_metrics))

        # DS007609 2-block EO1+EO2 averaged evaluation (strictly leak-free, identical folds!)
        y_eo = data["EO1"]["y"]
        f_eo = folds_by_ep["EO1"]
        np.testing.assert_array_equal(f_eo, folds_by_ep["EO2"])
        p_cont_mw = 0.5 * (eo_cont["EO1"] + eo_cont["EO2"])
        p_prob_mw = 0.5 * (eo_probs["EO1"] + eo_probs["EO2"])
        if use_bayes:
            p_int_mw = np.zeros(len(y_eo), dtype=int)
            for k in range(5):
                te = f_eo == k
                yt1, ytr, pt1 = eo_ytr["EO1"][k]
                yt2, _, pt2 = eo_ytr["EO2"][k]
                p_int_mw[te] = decide_from_proposal_probs(
                    0.5 * (yt1 + yt2), ytr, 0.5 * (pt1 + pt2),
                    p_cont_mw[te], p_prob_mw[te], cuts=cuts, **(bayes_kwargs or {})
                )
        else:
            p_int_mw = np.clip(np.rint(p_cont_mw), 20, 80).astype(int)
        eo_mw_metrics.append(eval_full(y_eo, p_int_mw, p_cont_mw, cuts=cuts))

    return dict(
        orig=seed_macros[0],
        s4=macro_agg(seed_macros),
        eo_mw_s4=macro_agg(eo_mw_metrics),
        oof_all=oof_all,
    )


def eval_existing_oof(oof_path, pred_col, cuts=(38, 45), cont_col=None):
    """Evaluate an existing locked OOF CSV with the exact same full metric suite (incl. QWK & Spearman)."""
    rows = joint.records(oof_path)
    seed_macros = []
    for seed in SEEDS:
        cm = []
        for c in CONDS:
            sub = [r for r in rows if r["split"] == seed and r["condition"] == c]
            y = np.array([float(r["stai_s"]) for r in sub])
            pi = np.array([float(r[pred_col]) for r in sub])
            pc = np.array([float(r[cont_col]) for r in sub]) if (cont_col and cont_col in sub[0]) else pi
            cm.append(eval_full(y, pi, pc, cuts=cuts))
        seed_macros.append(macro_agg(cm))
    return dict(orig=seed_macros[0], s4=macro_agg(seed_macros))


def paired_bootstrap_vs_ref(oof_a, oof_b, cuts=(38, 45), n_boot=5000):
    """Subject-level paired bootstrap comparing oof_a (list of dicts) vs oof_b (list of dicts) on 4-seed metrics."""
    # Align by (split, condition, subject)
    map_a = {(r["split"], r["condition"], r["subject"]): r for r in oof_a}
    map_b = {(r["split"], r["condition"], r["subject"]): r for r in oof_b}
    subs = sorted({(r["condition"] if r["condition"] in ("NS", "SD") else "7609", r["subject"]) for r in oof_a})
    # Group unique subjects by dataset
    ds76 = sorted({r["subject"] for r in oof_a if r["condition"] in ("EO1", "EO2")})
    ds49 = sorted({r["subject"] for r in oof_a if r["condition"] in ("NS", "SD")})

    # Pre-index per subject per seed per cond for fast bootstrap
    rng = np.random.default_rng(2026)
    d_mse, d_bacc, d_qwk, d_rho = [], [], [], []
    # Quick exact subject-level bootstrap on original + 4-seed stacked
    for _ in range(n_boot):
        s76 = rng.choice(ds76, size=len(ds76), replace=True)
        s49 = rng.choice(ds49, size=len(ds49), replace=True)
        ma_list, mb_list = [], []
        for seed in SEEDS:
            for c in CONDS:
                slist = s76 if c in ("EO1", "EO2") else s49
                ya, pa, ca, pb, cb = [], [], [], [], []
                for s in slist:
                    key = (seed, c, s)
                    if key in map_a and key in map_b:
                        ra, rb = map_a[key], map_b[key]
                        ya.append(ra["y"]); pa.append(ra["pred_int"]); ca.append(ra["pred_cont"])
                        pb.append(rb["pred_int"]); cb.append(rb["pred_cont"])
                ya = np.asarray(ya, dtype=np.float64)
                pa = np.asarray(pa, dtype=np.float64); pb = np.asarray(pb, dtype=np.float64)
                ca = np.asarray(ca, dtype=np.float64); cb = np.asarray(cb, dtype=np.float64)
                # Fast metrics
                ea, eb = (ya - pa) ** 2, (ya - pb) ** 2
                cya, cpa, cpb = classes_for(ya, cuts), classes_for(pa, cuts), classes_for(pb, cuts)
                cma = np.zeros((3, 3)); np.add.at(cma, (cya, cpa), 1)
                cmb = np.zeros((3, 3)); np.add.at(cmb, (cya, cpb), 1)
                ba = (cma.diagonal() / cma.sum(1).clip(1)).mean()
                bb = (cmb.diagonal() / cmb.sum(1).clip(1)).mean()
                ra_r = np.corrcoef(ya, ca)[0, 1] if np.std(ca) > 0 and np.std(ya) > 0 else 0.0
                rb_r = np.corrcoef(ya, cb)[0, 1] if np.std(cb) > 0 and np.std(ya) > 0 else 0.0
                ma_list.append((ea.mean(), ba, ra_r))
                mb_list.append((eb.mean(), bb, rb_r))
        ma_arr = np.mean(ma_list, axis=0)
        mb_arr = np.mean(mb_list, axis=0)
        d_mse.append(mb_arr[0] - ma_arr[0])  # positive = A has LOWER MSE than B
        d_bacc.append(ma_arr[1] - mb_arr[1])
        d_rho.append(ma_arr[2] - mb_arr[2])
    return dict(
        mse_gain=float(np.mean(d_mse)), mse_p=float(np.mean(np.array(d_mse) > 0)),
        bacc_gain=float(np.mean(d_bacc)), bacc_p=float(np.mean(np.array(d_bacc) > 0)),
        r_gain=float(np.mean(d_rho)), r_p=float(np.mean(np.array(d_rho) > 0)),
    )


def fmt_row(name, m):
    return (
        f"{name:<32s} | {m['mse']:6.2f} {m['rmse']:5.2f} {m['mae']:5.2f} "
        f"{m['hit10']*100:5.1f}% | {m['r']:+5.3f} {m['rho']:+5.3f} "
        f"{m['auc0']:.3f}/{m['auc1']:.3f} | {m['accuracy']*100:5.2f}% {m['balanced']*100:5.2f}% "
        f"{m['macro_f1']*100:5.2f}% {m['qwk']:+5.3f} | {m['rec0']*100:4.1f}/{m['rec1']*100:4.1f}/{m['rec2']*100:4.1f}"
    )


def main():
    t0 = time.time()
    labels = joint.records(JOINT / "labels.csv")
    prior = {(r["split"], r["condition"], r["subject"]): r for r in joint.records(JOINT / "oof.csv")}
    rows_by_ep = [
        ("EO1", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO1"]),
        ("EO2", "DS007609", [r for r in labels if r["dataset"] == "DS007609" and r["condition"] == "EO2"]),
        ("both", "DS004902", [r for r in labels if r["dataset"] == "DS004902" and r["condition"] in ("NS", "SD")]),
    ]
    data, idx5 = v8p.load_v8_data(rows_by_ep)
    data = v8.add_5ch_band_response(data, rows_by_ep, idx5)

    # Feature block specs with matched effective regularization across heterogeneous stream dims:
    # 60ch pure-mdJPT: b_gram(6), b_mom_b4(60), b_mom_topo_b2(60), b_bank0(128)
    blocks_60ch = [
        ("b_gram", 0.35),
        ("b_mom_b4", 18.0),
        ("b_mom_topo_b2", 18.0),
        ("b_bank0", 65.0),
    ]
    # Native 5ch Headband {FP2, O1, O2, C3, C4}: h5_b4_5(5), h5_decay15(15), h5_bp_reg10(10), h5_bp_tab15(15)
    blocks_5ch = [
        ("h5_b4_5", 1.8),
        ("h5_decay15", 5.5),
        ("h5_bp_reg10", 2.0),
        ("h5_bp_tab15", 4.5),
    ]

    all_results = {}
    header = (
        f"{'Model / Loss Variant':<32s} | {'MSE':>6s} {'RMSE':>5s} {'MAE':>5s} {'H10':>6s} | "
        f"{'r':>6s} {'rho':>6s} {'AUC0/AUC1':>11s} | {'ACC':>6s} {'BACC':>6s} {'MacF1':>6s} {'QWK':>6s} | {'R0/R1/R2':>14s}"
    )

    # =========================================================================
    # PART 1: NEW 3-TIER RISK SYSTEM (`<=37 / 38-44 / >=45`) — 60-CHANNEL ABLATION
    # =========================================================================
    print("\n" + "=" * len(header))
    print("PART 1: 60-CHANNEL PROPOSAL LOSS ABLATION — NEW 3-TIER (`<=37 / 38-44 / >=45`, 4-SEED AVG)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    # Reference baselines & locked champions
    ref_files_38_45 = [
        ("REF_mean (baseline)", JOINT / "oof.csv", "mean"),
        ("REF_ridge (baseline)", JOINT / "oof.csv", "ridge"),
        ("REF_previous (baseline)", JOINT / "oof.csv", "previous"),
        ("REF_class_priority", JOINT / "oof.csv", "class_priority"),
        ("REF_60ch_v8_s5 (score champ)", V8 / "oof_60ch_v8_s5.csv", "pred"),
        ("REF_60ch_v14_balanced", V14 / "oof_60ch_v14_balanced.csv", "pred"),
        ("REF_60ch_even3_e1", V14 / "oof_60ch_even3_e1.csv", "pred"),
    ]
    for name, path, col in ref_files_38_45:
        ev = eval_existing_oof(path, col, cuts=(38, 45))
        all_results[f"t38_45__{name}"] = ev
        print(fmt_row(name, ev["s4"]))
    print("-" * len(header))

    configs_60_38_45 = [
        ("A1_60ch_RegOnly (RMSE)", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("A2_60ch_OrdOnly (L_ord)", dict(lam_reg=0.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=True, l2_scale=0.18), False, None),
        ("A3a_60ch_PropHybrid (l2=0.5)", dict(lam_reg=1.0, lam_ord=0.5, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("A3b_60ch_PropHybrid (l2=1.5)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("A3c_60ch_PropHybridBal (l2=1.5)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("A4a_60ch_Prop+CrossRank (0.5)", dict(lam_reg=1.0, lam_ord=1.0, lam_rank=0.5, ord_balanced=True, l2_scale=1.0), False, None),
        ("A4b_60ch_Prop+CrossRank (1.5)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=1.5, ord_balanced=True, l2_scale=1.1), False, None),
        ("A4c_60ch_Reg+CrossRankOnly", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=1.5, ord_balanced=False, l2_scale=1.0), False, None),
        ("A5a_60ch_PropHybrid+Bayes", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), True, dict(cls_w=55.0, inv_prior_pow=0.80, spread_pull=0.20)),
        ("A5b_60ch_Prop+Rank+Bayes", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=1.5, ord_balanced=True, l2_scale=1.1), True, dict(cls_w=55.0, inv_prior_pow=0.80, spread_pull=0.20)),
        ("A5c_60ch_Prop+Rank+BayesEven", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=1.5, ord_balanced=True, l2_scale=1.1), True, dict(cls_w=75.0, inv_prior_pow=0.95, spread_pull=0.28)),
    ]

    oofs_60 = {}
    for idx_c, (name, kw, ub, bkw) in enumerate(configs_60_38_45):
        res = eval_config_across_seeds(
            data, rows_by_ep, prior, blocks_60ch, cuts=(38, 45),
            cfg_kwargs=kw, use_bayes=ub, bayes_kwargs=bkw, do_grad_check=(idx_c == 5)
        )
        all_results[f"t38_45__{name}"] = dict(orig=res["orig"], s4=res["s4"], eo_mw_s4=res["eo_mw_s4"])
        oofs_60[name] = res["oof_all"]
        print(fmt_row(name, res["s4"]))

    # =========================================================================
    # PART 2: NEW 3-TIER RISK SYSTEM (`<=37 / 38-44 / >=45`) — NATIVE 5CH HEADBAND
    # =========================================================================
    print("\n" + "=" * len(header))
    print("PART 2: NATIVE 5CH HEADBAND {FP2,O1,O2,C3,C4} PROPOSAL LOSS ABLATION (`<=37 / 38-44 / >=45`, 4-SEED AVG)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    for name, path, col in [
        ("REF_5ch_v8_kd60", V8 / "oof_5ch_mlla_bp_kd60.csv", "pred"),
        ("REF_5ch_even3_e2 (5ch champ)", V14 / "oof_5ch_even3_e2.csv", "pred"),
    ]:
        ev = eval_existing_oof(path, col, cuts=(38, 45))
        all_results[f"t38_45__{name}"] = ev
        print(fmt_row(name, ev["s4"]))
    print("-" * len(header))

    configs_5_38_45 = [
        ("B1_5ch_RegOnly (RMSE)", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("B2_5ch_OrdOnly (L_ord)", dict(lam_reg=0.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=True, l2_scale=0.18), False, None),
        ("B3a_5ch_PropHybrid (l2=1.0)", dict(lam_reg=1.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("B3b_5ch_PropHybridBal (l2=1.5)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("B4a_5ch_Prop+CrossRank (1.0)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=1.0, ord_balanced=True, l2_scale=1.1), False, None),
        ("B4b_5ch_Prop+CrossRank (2.0)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=2.0, ord_balanced=True, l2_scale=1.2), False, None),
        ("B5a_5ch_PropHybrid+Bayes", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), True, dict(cls_w=55.0, inv_prior_pow=0.80, spread_pull=0.20)),
        ("B5b_5ch_Prop+Rank+Bayes", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=1.5, ord_balanced=True, l2_scale=1.1), True, dict(cls_w=60.0, inv_prior_pow=0.85, spread_pull=0.22)),
    ]

    oofs_5 = {}
    for name, kw, ub, bkw in configs_5_38_45:
        res = eval_config_across_seeds(
            data, rows_by_ep, prior, blocks_5ch, cuts=(38, 45),
            cfg_kwargs=kw, use_bayes=ub, bayes_kwargs=bkw, do_grad_check=False
        )
        all_results[f"t38_45__{name}"] = dict(orig=res["orig"], s4=res["s4"], eo_mw_s4=res["eo_mw_s4"])
        oofs_5[name] = res["oof_all"]
        print(fmt_row(name, res["s4"]))

    # =========================================================================
    # PART 3: OLD 3-TIER SYSTEM (`<=44 / 45-52 / >=53`) — DIRECT PROPOSAL ABLATION
    # =========================================================================
    print("\n" + "=" * len(header))
    print("PART 3: 60-CHANNEL PROPOSAL LOSS ABLATION — OLD 3-TIER (`<=44 / 45-52 / >=53`, 4-SEED AVG)")
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for name, path, col in [
        ("REF_mean (45/53)", JOINT / "oof.csv", "mean"),
        ("REF_60ch_v8_s5 (45/53)", V8 / "oof_60ch_v8_s5.csv", "pred"),
    ]:
        ev = eval_existing_oof(path, col, cuts=(45, 53))
        all_results[f"t45_53__{name}"] = ev
        print(fmt_row(name, ev["s4"]))
    print("-" * len(header))

    configs_60_45_53 = [
        ("C1_60ch_RegOnly (45/53)", dict(lam_reg=1.0, lam_ord=0.0, lam_rank=0.0, ord_balanced=False, l2_scale=1.0), False, None),
        ("C2_60ch_OrdOnly (45/53)", dict(lam_reg=0.0, lam_ord=1.0, lam_rank=0.0, ord_balanced=True, l2_scale=0.18), False, None),
        ("C3_60ch_PropHybridBal (45/53)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=0.0, ord_balanced=True, l2_scale=1.0), False, None),
        ("C4_60ch_Prop+CrossRank (45/53)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=1.5, ord_balanced=True, l2_scale=1.1), False, None),
        ("C5_60ch_Prop+Rank+Bayes (45/53)", dict(lam_reg=1.0, lam_ord=1.5, lam_rank=1.5, ord_balanced=True, l2_scale=1.1), True, dict(cls_w=65.0, inv_prior_pow=0.90, spread_pull=0.22)),
    ]
    for name, kw, ub, bkw in configs_60_45_53:
        res = eval_config_across_seeds(
            data, rows_by_ep, prior, blocks_60ch, cuts=(45, 53),
            cfg_kwargs=kw, use_bayes=ub, bayes_kwargs=bkw, do_grad_check=False
        )
        all_results[f"t45_53__{name}"] = dict(orig=res["orig"], s4=res["s4"], eo_mw_s4=res["eo_mw_s4"])
        print(fmt_row(name, res["s4"]))

    # =========================================================================
    # PART 4: DS007609 2-BLOCK (EO1+EO2) CHECK & PAIRED BOOTSTRAP
    # =========================================================================
    print("\n=== PART 4: DS007609 2-BLOCK (EO1+EO2 AVG) WITH PROPOSAL LOSS (`<=37 / 38-44 / >=45`) ===")
    for k in (
        "t38_45__A1_60ch_RegOnly (RMSE)",
        "t38_45__A3c_60ch_PropHybridBal (l2=1.5)",
        "t38_45__A4b_60ch_Prop+CrossRank (1.5)",
        "t38_45__A5b_60ch_Prop+Rank+Bayes",
        "t38_45__B1_5ch_RegOnly (RMSE)",
        "t38_45__B4a_5ch_Prop+CrossRank (1.0)",
        "t38_45__B5b_5ch_Prop+Rank+Bayes",
    ):
        print(fmt_row(k.replace("t38_45__", "EO1+EO2 "), all_results[k]["eo_mw_s4"]))

    # Paired bootstrap: Proposal+CrossRank vs RegOnly (both 60ch and 5ch)
    bs_60_raw = paired_bootstrap_vs_ref(oofs_60["A4b_60ch_Prop+CrossRank (1.5)"], oofs_60["A1_60ch_RegOnly (RMSE)"], cuts=(38, 45), n_boot=3000)
    bs_60_bay = paired_bootstrap_vs_ref(oofs_60["A5b_60ch_Prop+Rank+Bayes"], oofs_60["A1_60ch_RegOnly (RMSE)"], cuts=(38, 45), n_boot=3000)
    bs_5_bay = paired_bootstrap_vs_ref(oofs_5["B5b_5ch_Prop+Rank+Bayes"], oofs_5["B1_5ch_RegOnly (RMSE)"], cuts=(38, 45), n_boot=3000)
    all_results["bootstrap"] = dict(bs_60_raw=bs_60_raw, bs_60_bay=bs_60_bay, bs_5_bay=bs_5_bay)
    print("\n=== PAIRED SUBJECT BOOTSTRAP (3000 resamples, vs RegOnly) ===")
    for tag, bs in all_results["bootstrap"].items():
        print(f"  {tag:<14s}: dMSE={bs['mse_gain']:+5.2f} (P>0={bs['mse_p']*100:5.1f}%), dBACC={bs['bacc_gain']*100:+5.2f}% (P>0={bs['bacc_p']*100:5.1f}%), dr={bs['r_gain']:+6.4f} (P>0={bs['r_p']*100:5.1f}%)")

    # Save best OOF CSVs and JSON
    for tag, rows_out in [
        ("oof_v15_60ch_prop_rank_raw.csv", oofs_60["A4b_60ch_Prop+CrossRank (1.5)"]),
        ("oof_v15_60ch_prop_rank_bayes.csv", oofs_60["A5b_60ch_Prop+Rank+Bayes"]),
        ("oof_v15_5ch_prop_rank_bayes.csv", oofs_5["B5b_5ch_Prop+Rank+Bayes"]),
    ]:
        with open(DEST / tag, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)

    with open(DEST / "results_v15_proposal_loss.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nCompleted v15 Proposal Loss Ablation in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
