r"""
extra_stats.py
==============
Five additional analyses of the synthetic contribution, computed only from the
saved results of the 160 runs (no training, no images needed):

  1. Minimum detectable effect (MDE) and power
  2. Bayes factors for "no synthetic effect" (BF01)
  3. Meta-analysis of the two tasks (and of the models within each task), with I^2
  4. Mixed-effects logistic model with a random intercept for every validation image
  5. Stability of the model ranking (bootstrap) and per-class F1 changes

Usage
-----
    python src/analysis/extra_stats.py --caltech results/caltech44
                          --intel   results/intel5
                          --out     extra_stats_out

Requirements: Python 3.9+, numpy, pandas, scipy (no other packages). Runtime: a few minutes.

Outputs
-------
    <out>/extra_stats_report.txt          short report with all main numbers
    <out>/<task>/1_mde_power.csv           ... one CSV per analysis and task
    <out>/meta_analysis.csv               meta-analysis across the two tasks
    <out>/key_numbers.json                every number of the report

Definitions and formulas
------------------------
Synthetic contribution D_syn (points) = acc(mixture) - acc(same real subset alone), mean of two
seeds; per model and real share (15 per task), pooled over models per share, and over all shares.
Its standard error SE is the standard deviation of the two-level bootstrap (4,000 resamples of
validation images and, independently, of the two seeds), exactly as in verify_stats.py.

1. MDE (alpha = 0.05 two-sided, power 80%):  MDE = (z_0.975 + z_0.80) * SE = 2.80 * SE.
   Power to detect a true effect d:  Phi(|d|/SE - 1.96) + Phi(-|d|/SE - 1.96).
2. Bayes factor with a normal prior on the effect (Dienes 2014):
      H0: delta = 0,  H1: delta ~ N(0, tau^2);  observed estimate x ~ N(delta, SE^2)
      BF01 = N(x; 0, SE^2) / N(x; 0, SE^2 + tau^2).
   BF01 > 3: moderate, > 10: strong evidence for "no effect"; BF01 < 1/3: evidence for an effect.
   tau = 0.5, 1 and 2 points (prior scale of plausible synthetic effects) for sensitivity.
3. Inverse-variance meta-analysis of k estimates x_i with standard errors s_i:
      fixed effect   w_i = 1/s_i^2,  x_FE = sum w x / sum w,  SE_FE = 1/sqrt(sum w)
      Cochran Q = sum w (x - x_FE)^2 (df = k - 1),  I^2 = max(0, (Q - df)/Q)
      DerSimonian-Laird tau^2 = max(0, (Q - df) / (sum w - sum w^2 / sum w))
      random effects w*_i = 1/(s_i^2 + tau^2),  x_RE, SE_RE as above with w*.
4. Mixed-effects logistic model (one per task), fitted by maximum likelihood with
   Gauss-Hermite quadrature (30 nodes) over the random intercept:
      logit P(correct_ic = 1) = alpha_c + beta * synthetic_ic + u_i,   u_i ~ N(0, sigma^2)
   i = validation image, c = cell (model x real share x seed, 30 cells), synthetic = 1 for the
   mixture and 0 for the same real subset alone. beta is the synthetic effect on the log-odds
   scale; exp(beta) is the odds ratio. 95% CI from the observed information (numerical Hessian).
   As a check, the Mantel-Haenszel matched-pair odds ratio sum(b)/sum(c) over the 30 cells is also
   given (b = images right only with synthetic images, c = right only without them).
5. Ranking: 4,000 bootstrap resamples of the validation images; in each, the five models are
   ranked by seed-mean accuracy within every training set. Reported: how often each model is
   ranked first, and the mean Spearman correlation between the bootstrap and the observed ranking.
   Per-class F1 (from the saved predictions) is compared between each mixture and its real subset
   (same seed), and the same change is computed between the two seeds of the real subset
   (reseed baseline).

All random draws use fixed seeds, so every run gives the same numbers.
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit
from scipy.stats import norm

MODELS = ["EfficientNet-B0", "ConvNeXtV2-T", "InceptionNeXt-T", "SwinV2-S", "EVA-02-B"]
SEEDS = [42, 100]
SETS = ["RealAll", "Real75Syn25", "Real50Syn50", "Real25Syn75", "Real75", "Real50", "Real25", "AllSyn"]
LABEL = dict(zip(SETS, ["100R", "75R/25S", "50R/50S", "25R/75S", "75R", "50R", "25R", "100S"]))
LEVELS = [(75, "Real75Syn25", "Real75"), (50, "Real50Syn50", "Real50"), (25, "Real25Syn75", "Real25")]
B_BOOT = 4000
Z975, Z80 = norm.ppf(0.975), norm.ppf(0.80)
TAUS = [0.5, 1.0, 2.0]


# ---------------------------------------------------------------------------- loading
def find_set_dirs(root):
    out = {}
    for d in os.listdir(root):
        m = re.match(r"^\d+_([A-Za-z0-9]+?)(only)?_", d)
        if m and os.path.isdir(os.path.join(root, d)) and m.group(1) in SETS:
            out[m.group(1)] = d
    if len(out) != len(SETS):
        sys.exit(f"Missing training-set folders in {root}: {[s for s in SETS if s not in out]}")
    return out


def load(root):
    dirs = find_set_dirs(root)
    C, PRED, TRUE = {}, {}, None
    for s in SETS:
        for m in MODELS:
            for sd in SEEDS:
                v = pd.read_csv(os.path.join(root, dirs[s], m, f"seed{sd}", "val_predictions.csv"))
                C[(s, m, sd)] = v["correct"].values.astype(int)
                PRED[(s, m, sd)] = v["pred_idx"].values.astype(int)
                if TRUE is None:
                    TRUE = v["true_idx"].values.astype(int)
    return C, PRED, TRUE


# ---------------------------------------------------------------------------- helpers
def bf01(x, se, tau):
    return norm.pdf(x, 0, se) / norm.pdf(x, 0, np.sqrt(se ** 2 + tau ** 2))


def power(d, se):
    return norm.cdf(abs(d) / se - Z975) + norm.cdf(-abs(d) / se - Z975)


def meta(x, s):
    x, s = np.asarray(x, float), np.asarray(s, float)
    w = 1 / s ** 2
    fe = (w * x).sum() / w.sum()
    se_fe = 1 / np.sqrt(w.sum())
    q = (w * (x - fe) ** 2).sum()
    df = len(x) - 1
    i2 = max(0.0, (q - df) / q) if q > 0 else 0.0
    tau2 = max(0.0, (q - df) / (w.sum() - (w ** 2).sum() / w.sum()))
    ws = 1 / (s ** 2 + tau2)
    re_ = (ws * x).sum() / ws.sum()
    se_re = 1 / np.sqrt(ws.sum())
    from scipy.stats import chi2
    return {"k": len(x), "fixed": fe, "fixed_ci": [fe - Z975 * se_fe, fe + Z975 * se_fe],
            "random": re_, "random_ci": [re_ - Z975 * se_re, re_ + Z975 * se_re],
            "Q": q, "Q_p": float(chi2.sf(q, df)) if df > 0 else np.nan, "I2_pct": 100 * i2, "tau2": tau2}


def f1_per_class(true, pred, n_cls):
    f1 = np.zeros(n_cls)
    for k in range(n_cls):
        tp = np.sum((pred == k) & (true == k))
        fp = np.sum((pred == k) & (true != k))
        fn = np.sum((pred != k) & (true == k))
        f1[k] = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return 100 * f1


# ---------------------------------------------------------------------------- 4. GLMM
def fit_glmm(C, N):
    """Random-intercept logistic model, ML with Gauss-Hermite quadrature."""
    cells = [(lvl, mix, real, m, sd) for lvl, mix, real in LEVELS for m in MODELS for sd in SEEDS]
    K = len(cells)
    Y0 = np.stack([C[(real, m, sd)] for _, _, real, m, sd in cells], 1)   # N x K (real subset alone)
    Y1 = np.stack([C[(mix, m, sd)] for _, mix, _, m, sd in cells], 1)     # N x K (mixture)
    gh_x, gh_w = np.polynomial.hermite.hermgauss(30)
    nodes = np.sqrt(2) * gh_x
    lw = np.log(gh_w / np.sqrt(np.pi))

    def negll(theta):
        alpha, beta, logsig = theta[:K], theta[K], theta[K + 1]
        u = np.exp(logsig) * nodes                                     # Q
        eta0 = alpha[None, :, None] + u[None, None, :]                 # 1 x K x Q
        eta1 = eta0 + beta
        ll = (Y0[:, :, None] * log_expit(eta0) + (1 - Y0[:, :, None]) * log_expit(-eta0)
              + Y1[:, :, None] * log_expit(eta1) + (1 - Y1[:, :, None]) * log_expit(-eta1)).sum(1)  # N x Q
        a = ll + lw[None, :]
        mx = a.max(1, keepdims=True)
        return -(mx[:, 0] + np.log(np.exp(a - mx).sum(1))).sum()

    p0 = np.clip(np.r_[Y0, Y1].mean(0), 0.02, 0.98)
    theta0 = np.r_[np.log(p0 / (1 - p0)) + 1.0, 0.0, np.log(2.0)]
    res = minimize(negll, theta0, method="L-BFGS-B", options={"maxiter": 2000})
    th = res.x
    # full numerical Hessian (cell intercepts are nuisance parameters) -> SE of beta
    h = 1e-3
    Hf = np.zeros((K + 2, K + 2))
    g = lambda t: _grad(negll, t, h)
    for j in range(K + 2):
        e = np.zeros_like(th); e[j] = h
        Hf[:, j] = (g(th + e) - g(th - e)) / (2 * h)
    Hf = (Hf + Hf.T) / 2
    cov = np.linalg.inv(Hf)
    se_b = float(np.sqrt(cov[K, K]))
    beta = float(th[K])
    b = sum(int(((Y1[:, k] == 1) & (Y0[:, k] == 0)).sum()) for k in range(K))
    c = sum(int(((Y1[:, k] == 0) & (Y0[:, k] == 1)).sum()) for k in range(K))
    return {"converged": bool(res.success), "beta_logodds": beta, "se": se_b,
            "odds_ratio": np.exp(beta), "or_ci95": [np.exp(beta - Z975 * se_b), np.exp(beta + Z975 * se_b)],
            "p_wald": float(2 * norm.sf(abs(beta / se_b))), "sigma_image": float(np.exp(th[K + 1])),
            "mh_matched_or": b / c, "discordant_b": b, "discordant_c": c,
            "mh_or_ci95": [float(np.exp(np.log(b / c) - Z975 * np.sqrt(1 / b + 1 / c))),
                           float(np.exp(np.log(b / c) + Z975 * np.sqrt(1 / b + 1 / c)))]}


def _grad(f, t, h):
    g = np.zeros_like(t)
    for j in range(len(t)):
        e = np.zeros_like(t); e[j] = h
        g[j] = (f(t + e) - f(t - e)) / (2 * h)
    return g


# ---------------------------------------------------------------------------- one task
def analyse(name, root, out):
    os.makedirs(out, exist_ok=True)
    C, PRED, TRUE = load(root)
    N = len(TRUE)
    n_cls = int(TRUE.max()) + 1
    K = {"N_val": N, "n_classes": n_cls}

    # two-level bootstrap draws, same generator order as verify_stats.py (rng1 after its tests
    # is not reproduced here; a separate fixed seed is used, so SEs agree up to Monte Carlo error)
    rng = np.random.default_rng(1)
    idx = rng.integers(0, N, size=(B_BOOT, N))
    sidx = rng.integers(0, 2, size=(B_BOOT, 2))
    rows = np.arange(B_BOOT)[:, None]

    def twolevel(D):
        return 100 * (D[sidx[:, 0]][rows, idx].mean(1) + D[sidx[:, 1]][rows, idx].mean(1)) / 2

    est, boot = {}, {}
    for lvl, mix, real in LEVELS:
        for m in MODELS:
            D = np.stack([C[(mix, m, sd)] - C[(real, m, sd)] for sd in SEEDS])
            est[(lvl, m)] = 100 * D.mean()
            boot[(lvl, m)] = twolevel(D)

    # ---- 1 + 2: MDE, power, Bayes factors ----
    rows_out = []
    units = [(f"{lvl}% / {m}", [(lvl, m)]) for lvl, _, _ in LEVELS for m in MODELS]
    units += [(f"{lvl}% / pooled", [(lvl, m) for m in MODELS]) for lvl, _, _ in LEVELS]
    units += [("all shares / pooled", [(l, m) for l, _, _ in LEVELS for m in MODELS])]
    for lab, keys in units:
        x = np.mean([est[k] for k in keys])
        se = np.std(np.mean([boot[k] for k in keys], axis=0), ddof=1)
        r = {"unit": lab, "estimate": x, "se": se, "ci95_lo": x - Z975 * se, "ci95_hi": x + Z975 * se,
             "MDE_80pct_power": (Z975 + Z80) * se,
             "power_0.5pt": power(0.5, se), "power_1pt": power(1.0, se), "power_2pt": power(2.0, se)}
        for t in TAUS:
            r[f"BF01_tau{t}"] = bf01(x, se, t)
        rows_out.append(r)
    mde = pd.DataFrame(rows_out)
    mde.to_csv(f"{out}/1_2_mde_power_bayes.csv", index=False)
    K["mde"] = mde.set_index("unit").to_dict(orient="index")

    # ---- 3 (within task): meta-analysis across the 15 model x share estimates ----
    xs = [est[(l, m)] for l, _, _ in LEVELS for m in MODELS]
    ss = [np.std(boot[(l, m)], ddof=1) for l, _, _ in LEVELS for m in MODELS]
    K["meta_within_task"] = meta(xs, ss)
    K["meta_within_task_by_share"] = {lvl: meta([est[(lvl, m)] for m in MODELS],
                                               [np.std(boot[(lvl, m)], ddof=1) for m in MODELS]) for lvl, _, _ in LEVELS}
    pd.DataFrame([{"unit": "15 model x share", **K["meta_within_task"]}] +
                 [{"unit": f"{l}% (5 models)", **v} for l, v in K["meta_within_task_by_share"].items()]
                 ).to_csv(f"{out}/3_meta_within_task.csv", index=False)

    # ---- 4: mixed-effects logistic model ----
    K["glmm"] = fit_glmm(C, N)
    pd.DataFrame([K["glmm"]]).to_csv(f"{out}/4_mixed_logistic.csv", index=False)

    # ---- 5a: ranking stability ----
    rng5 = np.random.default_rng(5)
    I5 = rng5.integers(0, N, size=(B_BOOT, N))
    rk = []
    for s in SETS:
        accs = np.stack([np.mean([C[(s, m, sd)] for sd in SEEDS], axis=0) for m in MODELS])   # 5 x N
        obs = accs.mean(1)
        bs = accs[:, I5].mean(2)                                                          # 5 x B
        first = np.bincount(np.argmax(bs, 0), minlength=5) / B_BOOT
        obs_rank = pd.Series(obs).rank().values
        rhos = [np.corrcoef(obs_rank, pd.Series(bs[:, b]).rank().values)[0, 1] for b in range(0, B_BOOT, 4)]
        r = {"set": LABEL[s], "mean_spearman_with_observed": float(np.nanmean(rhos))}
        r.update({f"P_first_{m}": first[i] for i, m in enumerate(MODELS)})
        r["observed_best"] = MODELS[int(np.argmax(obs))]
        rk.append(r)
    rk = pd.DataFrame(rk)
    rk.to_csv(f"{out}/5a_ranking_stability.csv", index=False)
    K["ranking"] = rk.set_index("set").to_dict(orient="index")

    # ---- 5b: per-class F1 change ----
    f1rows = []
    for lvl, mix, real in LEVELS:
        for m in MODELS:
            for sd in SEEDS:
                other = 100 if sd == 42 else 42
                f_mix = f1_per_class(TRUE, PRED[(mix, m, sd)], n_cls)
                f_real = f1_per_class(TRUE, PRED[(real, m, sd)], n_cls)
                f_rs = f1_per_class(TRUE, PRED[(real, m, other)], n_cls)
                for k in range(n_cls):
                    f1rows.append({"real_pct": lvl, "model": m, "seed": sd, "class_idx": k,
                                   "dF1_synthetic": f_mix[k] - f_real[k], "dF1_reseed": f_rs[k] - f_real[k]})
    f1d = pd.DataFrame(f1rows)
    f1d.to_csv(f"{out}/5b_per_class_f1_changes.csv", index=False)
    summ = f1d.groupby("real_pct").agg(mean_abs_dF1_synthetic=("dF1_synthetic", lambda v: v.abs().mean()),
                                        mean_abs_dF1_reseed=("dF1_reseed", lambda v: v.abs().mean()),
                                        share_up_synthetic=("dF1_synthetic", lambda v: (v > 1e-9).mean()),
                                        share_down_synthetic=("dF1_synthetic", lambda v: (v < -1e-9).mean()))
    summ.loc["all"] = [f1d.dF1_synthetic.abs().mean(), f1d.dF1_reseed.abs().mean(),
                       (f1d.dF1_synthetic > 1e-9).mean(), (f1d.dF1_synthetic < -1e-9).mean()]
    summ.to_csv(f"{out}/5b_per_class_f1_summary.csv")
    K["f1"] = summ.to_dict(orient="index")
    return K


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caltech", required=True)
    ap.add_argument("--intel", required=True)
    ap.add_argument("--out", default="extra_stats_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    R = {}
    for name, root in [("caltech44", a.caltech), ("intel5", a.intel)]:
        print(f"Analysing {name} ...", flush=True)
        R[name] = analyse(name, root, os.path.join(a.out, name))

    # ---- 3 (across tasks) ----
    mt = {}
    for key in ["all shares / pooled", "75% / pooled", "50% / pooled", "25% / pooled"]:
        mt[key] = meta([R[t]["mde"][key]["estimate"] for t in R], [R[t]["mde"][key]["se"] for t in R])
    pd.DataFrame([{"unit": k, **v} for k, v in mt.items()]).to_csv(f"{a.out}/meta_analysis.csv", index=False)
    R["meta_across_tasks"] = mt

    L = ["Extra statistics (computed from the saved results; no training)", "=" * 78]
    for t, nm in [("caltech44", "Caltech-44"), ("intel5", "Intel-5")]:
        k = R[t]
        p = k["mde"]["all shares / pooled"]
        L.append(f"\n[{nm}]  N validation images = {k['N_val']}")
        L.append("1. Minimum detectable effect (80% power, alpha 0.05)")
        L.append(f"   all shares pooled: estimate {p['estimate']:+.2f} (SE {p['se']:.2f}); MDE = {p['MDE_80pct_power']:.2f} points; "
                 f"power for 0.5 / 1 point = {100*p['power_0.5pt']:.0f}% / {100*p['power_1pt']:.0f}%")
        for lvl in [75, 50, 25]:
            q = k["mde"][f"{lvl}% / pooled"]
            L.append(f"   {lvl}% real pooled: MDE = {q['MDE_80pct_power']:.2f}; single model MDE = "
                     f"{min(k['mde'][f'{lvl}% / {m}']['MDE_80pct_power'] for m in MODELS):.2f}-"
                     f"{max(k['mde'][f'{lvl}% / {m}']['MDE_80pct_power'] for m in MODELS):.2f}")
        L.append("2. Bayes factor BF01 (evidence for 'no effect'), prior scale tau = 0.5 / 1 / 2 points")
        L.append(f"   all shares pooled: {p['BF01_tau0.5']:.1f} / {p['BF01_tau1.0']:.1f} / {p['BF01_tau2.0']:.1f}")
        for lvl in [75, 50, 25]:
            q = k["mde"][f"{lvl}% / pooled"]
            L.append(f"   {lvl}% real pooled: {q['BF01_tau0.5']:.1f} / {q['BF01_tau1.0']:.1f} / {q['BF01_tau2.0']:.1f}")
        mw = k["meta_within_task"]
        L.append(f"3. Heterogeneity across the 15 model x share estimates: Q = {mw['Q']:.1f} (p = {mw['Q_p']:.2f}), "
                 f"I2 = {mw['I2_pct']:.0f}%, random-effects mean {mw['random']:+.2f} [{mw['random_ci'][0]:+.2f}, {mw['random_ci'][1]:+.2f}]")
        g = k["glmm"]
        L.append(f"4. Mixed-effects logistic model: odds ratio for synthetic images = {g['odds_ratio']:.3f} "
                 f"[{g['or_ci95'][0]:.3f}, {g['or_ci95'][1]:.3f}], p = {g['p_wald']:.2f}; image SD sigma = {g['sigma_image']:.2f}; "
                 f"converged = {g['converged']}")
        L.append(f"   check: matched-pair Mantel-Haenszel OR = {g['mh_matched_or']:.3f} "
                 f"[{g['mh_or_ci95'][0]:.3f}, {g['mh_or_ci95'][1]:.3f}] (b = {g['discordant_b']}, c = {g['discordant_c']})")
        L.append("5. Ranking stability (bootstrap over images): mean Spearman with observed ranking per set")
        L.append("   " + ", ".join(f"{s} {v['mean_spearman_with_observed']:.2f}" for s, v in k["ranking"].items()))
        L.append("   probability that the observed best model is ranked first: " + ", ".join(
            f"{s} {v['P_first_' + v['observed_best']]*100:.0f}% ({v['observed_best']})" for s, v in k["ranking"].items()))
        f = k["f1"]["all"]
        L.append(f"   per-class F1: mean |change| with synthetic images = {f['mean_abs_dF1_synthetic']:.2f} points, "
                 f"after reseeding = {f['mean_abs_dF1_reseed']:.2f} points; classes up / down = "
                 f"{100*f['share_up_synthetic']:.0f}% / {100*f['share_down_synthetic']:.0f}%")
    L.append("\n[Both tasks] Meta-analysis of the pooled synthetic contribution (inverse variance)")
    for key, v in mt.items():
        L.append(f"   {key:<22} fixed {v['fixed']:+.2f} [{v['fixed_ci'][0]:+.2f}, {v['fixed_ci'][1]:+.2f}]; "
                 f"random {v['random']:+.2f} [{v['random_ci'][0]:+.2f}, {v['random_ci'][1]:+.2f}]; "
                 f"Q p = {v['Q_p']:.2f}; I2 = {v['I2_pct']:.0f}%")
    rep = "\n".join(L)
    open(os.path.join(a.out, "extra_stats_report.txt"), "w", encoding="utf-8").write(rep)
    json.dump(R, open(os.path.join(a.out, "key_numbers.json"), "w"), indent=1,
              default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(rep)


if __name__ == "__main__":
    main()
