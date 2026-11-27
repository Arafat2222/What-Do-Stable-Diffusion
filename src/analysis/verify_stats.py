r"""
verify_stats.py
===============
Recomputes every statistic reported in the paper

  "What Do Stable Diffusion v1.5 Images Really Add When They Replace Real
    Training Data? Evidence from Object and Scene Classification"

directly from the saved results of the 160 training runs (2 tasks x 8 training sets
x 5 models x 2 seeds). Nothing is typed in by hand: image counts, accuracies and
all derived statistics are read from the result folders and recomputed.

Usage
-----
    python src/analysis/verify_stats.py --caltech results/caltech44
                           --intel   results/intel5
                           --out     verify_out

Requirements: Python 3.9+, numpy, pandas, scipy. Runtime: a few minutes on a CPU.

Expected folder layout (as written by src/training/run_experiment_*.py)
--------------------------------------------------------------
    <results>/01_RealAll_100R-0S/<Model>/seed42/val_predictions.csv
                                           /seed42/metrics.json
                                           /seed42/history.csv
    ... 02_Real75Syn25..., 03_Real50Syn50..., 04_Real25Syn75...,
        05_Real75only..., 06_Real50only..., 07_Real25only..., 08_AllSyn...
    <results>/99_summary/01_all_runs_all_metrics.csv     (only used for a cross-check)

Outputs
-------
    <out>/<task>/*.csv              all tables (one row per model, set, seed ...)
    <out>/<task>/key_numbers.json   every number quoted in the paper
    <out>/verification_report.txt   paper value vs recomputed value, with OK / CHECK

Notation and formulas
---------------------
N                      number of real validation images of a task (same for every run).
c_i(run) in {0,1}      1 if validation image i is classified correctly by the run.
acc(run)               = 100 * mean_i c_i(run)                      (top-1 accuracy, %)
Seed mean              acc(set, model) = mean over seeds 42 and 100.
Retention              = 100 * acc(set) / acc(100R)                 (seed means, per model)

Decomposition (per model, real share r in {75, 50, 25} and seed s):
  removal cost         D_rem = acc(rR, s) - acc(100R, s)
  synthetic contr.     D_syn = acc(rR/(100-r)S, s) - acc(rR, s)
  replacement effect   D_rep = acc(rR/(100-r)S, s) - acc(100R, s) = D_rem + D_syn
  The paper reports seed means of these three numbers.

Recovery ratio         rho = sum D_syn / sum (-D_rem), sums over models, seeds (and shares).
Learning curve         Acc(n) = a + b ln n, fitted by least squares to the pooled mean
                       accuracy (5 models x 2 seeds) of the four real-only sets.
                       Slope per doubling = b ln 2.
Real-equivalent images n_eq = n_r (exp(D_syn / b) - 1), n_r = real images in the mixture.
Exchange rate          E = n_syn / n_eq (defined only if D_syn > 0).

Seed baseline          seed-to-seed change = |acc(config, 42) - acc(config, 100)| for each of
                       the 40 configurations. Compared with the 30 single-run |D_syn| values
                       by a two-sided permutation test on the difference of means
                       (20,000 random relabellings) and by a Mann-Whitney U test.
Sign agreement         D_syn(42) and D_syn(100) agree only if both are non-zero and have the
                       same sign; "zero" means at least one of them is exactly zero.

Image-level sign-flip permutation test (used for the 15 synthetic contributions and for the
35 comparisons with 100R):
  d_i = mean over seeds of (c_i(A, s) - c_i(B, s));  T = sum_i d_i.
  Each non-zero d_i gets a random sign 20,000 times; p = (#{|T*| >= |T|} + 1) / 20,001.
  The smallest possible p is 1/20,001; after Holm correction over k tests it is k/20,001.
Holm correction        sort p ascending, adj_(j) = max_{l<=j} min(1, (k - l + 1) p_(l)).
Exact McNemar test     single runs A and B: b = #{A right, B wrong}, c = #{A wrong, B right};
                       p = two-sided exact binomial test of min(b, c) out of b + c, P = 0.5.
Wilson interval        95% score interval for a single-run accuracy.

Image bootstrap (comparisons with 100R): 4,000 resamples of the N validation images, the
  same resampled images for every run; seed-averaged difference per resample.
Two-level bootstrap (synthetic contribution, recovery ratio, n_eq): 4,000 resamples; in each
  resample the N validation images are drawn with replacement and, independently, two seeds
  are drawn with replacement from {42, 100}; the contribution is the mean over the two drawn
  seeds. The same draws are used for every model, so pooled intervals keep the correlation
  between models.
TOST equivalence       a difference is equivalent within delta if its 90% bootstrap interval
                       lies inside (-delta, delta); delta = 1 and 2 points.

Error churn            for each model, share and seed: fixed = #{rR wrong, mixture right},
                       new = #{rR right, mixture wrong}; reseed baseline: the same counts
                       between rR with seed s and rR with the other seed.
Oracle accuracy        100 * share of images that at least one of two runs gets right
                       (100R + 100S of the same seed, or 100R + 100R of the other seed).

Class level            class accuracy = correct predictions / validation images of the class,
                       pooled over 5 models x 2 seeds. Fidelity = class accuracy of 100S.
                       Spearman correlations use average ranks for ties. Exact ties are kept
                       exact: values are rounded to 9 decimals before ranking (two different
                       class accuracies always differ by more than 1e-6).
Partial Spearman       ranks of x and y are regressed on the ranks of z (100R class accuracy);
                       r = correlation of the residuals; p from t = r sqrt((n-3)/(1-r^2)), n-3 df.
Backbone correlation   Spearman between loss at 25% real and the synthetic-only gap over the
                       five models, with ties; exact p over all 5! = 120 permutations.

Random number generators are fixed (see RNG section in the code), so every run of this script
gives exactly the same numbers. The order of the random draws follows the analysis used for
the paper, so the bootstrap intervals and permutation p-values reproduce the published values.
"""
import argparse
import itertools
import json
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, mannwhitneyu, rankdata, spearmanr
from scipy.stats import t as t_dist

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MODELS = ["EfficientNet-B0", "ConvNeXtV2-T", "InceptionNeXt-T", "SwinV2-S", "EVA-02-B"]
SEEDS = [42, 100]
SETS = ["RealAll", "Real75Syn25", "Real50Syn50", "Real25Syn75", "Real75", "Real50", "Real25", "AllSyn"]
LABEL = dict(zip(SETS, ["100R", "75R/25S", "50R/50S", "25R/75S", "75R", "50R", "25R", "100S"]))
LEVELS = [(75, "Real75Syn25", "Real75"), (50, "Real50Syn50", "Real50"), (25, "Real25Syn75", "Real25")]
REAL_ONLY = ["Real25", "Real50", "Real75", "RealAll"]
B_BOOT = 4000          # bootstrap resamples
N_PERM = 20000         # permutations
ROUND_TIES = 9         # decimals kept before ranking (exact ties)


# ---------------------------------------------------------------------------
# Small statistical helpers (each one is a direct implementation of a formula above)
# ---------------------------------------------------------------------------
def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for i, k in enumerate(order):
        running = max(running, (m - i) * p[k])
        adj[k] = min(running, 1.0)
    return adj


def mcnemar_exact(a, b):
    """Exact two-sided McNemar test for paired 0/1 vectors a and b."""
    n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum())
    if n10 + n01 == 0:
        return 1.0, n10, n01
    return binomtest(min(n10, n01), n10 + n01, 0.5).pvalue, n10, n01


def wilson(k, n, z=1.959963984540054):
    """95% Wilson score interval for k successes out of n, in %."""
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (centre - half), 100 * (centre + half)


def signflip_p(d, rng):
    """Image-level sign-flip permutation test of sum(d) = 0 (two-sided)."""
    nz = d[d != 0]
    obs = d.sum()
    sims = (rng.choice([-1, 1], size=(N_PERM, len(nz))) * nz).sum(1)
    return (np.sum(np.abs(sims) >= abs(obs) - 1e-12) + 1) / (N_PERM + 1)


def spearman_ties(x, y):
    """Spearman correlation with exact ties (values rounded before ranking)."""
    x = np.round(np.asarray(x, float), ROUND_TIES)
    y = np.round(np.asarray(y, float), ROUND_TIES)
    r = spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def spearman_exact_p(x, y):
    """Spearman rho with ties and its exact two-sided permutation p (small n only)."""
    x = np.round(np.asarray(x, float), ROUND_TIES)
    y = np.round(np.asarray(y, float), ROUND_TIES)
    rx, ry = rankdata(x), rankdata(y)
    rho = np.corrcoef(rx, ry)[0, 1]
    perms = list(itertools.permutations(range(len(x))))
    cnt = sum(abs(np.corrcoef(rx, ry[list(p)])[0, 1]) >= abs(rho) - 1e-12 for p in perms)
    return float(rho), cnt / len(perms)


def partial_spearman(x, y, z):
    """Partial Spearman correlation of x and y given z (rank residual method)."""
    rx, ry, rz = [rankdata(np.round(np.asarray(v, float), ROUND_TIES)) for v in (x, y, z)]
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    r = np.corrcoef(ex, ey)[0, 1]
    n = len(x)
    t = r * np.sqrt((n - 3) / (1 - r ** 2))
    return float(r), float(2 * t_dist.sf(abs(t), n - 3))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def find_set_dirs(root):
    """Map set name -> folder, from names such as '04_Real25Syn75_25R-75S' or '07_Real25only_25R-0S'."""
    out = {}
    for d in os.listdir(root):
        m = re.match(r"^\d+_([A-Za-z0-9]+?)(only)?_", d)
        if m and os.path.isdir(os.path.join(root, d)) and m.group(1) in SETS:
            out[m.group(1)] = d
    missing = [s for s in SETS if s not in out]
    if missing:
        sys.exit(f"Missing training-set folders in {root}: {missing}")
    return out


def load_task(root):
    sd_map = find_set_dirs(root)
    C, P, T, META, HIST = {}, {}, {}, {}, {}
    files = None
    for s in SETS:
        for m in MODELS:
            for sd in SEEDS:
                run = os.path.join(root, sd_map[s], m, f"seed{sd}")
                v = pd.read_csv(os.path.join(run, "val_predictions.csv"))
                if files is None:
                    files = v["file"].tolist()
                elif v["file"].tolist() != files:
                    sys.exit(f"Validation images differ in {run}")
                C[(s, m, sd)] = v["correct"].values.astype(int)
                P[(s, m, sd)] = v["pred_idx"].values
                T[(s, m, sd)] = v["true"].values
                META[(s, m, sd)] = json.load(open(os.path.join(run, "metrics.json")))
                HIST[(s, m, sd)] = pd.read_csv(os.path.join(run, "history.csv"))
    summary = os.path.join(root, "99_summary", "01_all_runs_all_metrics.csv")
    summ = pd.read_csv(summary) if os.path.exists(summary) else None
    return C, P, T, META, HIST, summ


# ---------------------------------------------------------------------------
# Analysis of one task
# ---------------------------------------------------------------------------
def analyse(name, root, out):
    os.makedirs(out, exist_ok=True)
    C, P, T, META, HIST, summ = load_task(root)
    N = len(C[("RealAll", MODELS[0], 42)])
    K = {"task": name, "N_val": N}

    # RNG: same order of draws as the analysis used for the paper
    rng0 = np.random.default_rng(0)                  # image bootstrap
    IDX = rng0.integers(0, N, size=(B_BOOT, N))
    rng1 = np.random.default_rng(1)                  # seed-baseline test, contribution tests, two-level bootstrap
    rng2 = np.random.default_rng(2)                  # tests against 100R

    # ---- 1. image counts, accuracies, cross-checks ----------------------------------------
    n_train = {s: META[(s, MODELS[0], 42)]["n_train"] for s in SETS}
    n_syn = {s: META[(s, MODELS[0], 42)]["n_train_synthetic"] for s in SETS}
    K["n_train"] = n_train
    K["n_synthetic"] = n_syn
    acc = {k: 100 * v.mean() for k, v in C.items()}
    rows = []
    for (s, m, sd), c in C.items():
        k = int(c.sum())
        lo, hi = wilson(k, N)
        rows.append({"set": s, "label": LABEL[s], "model": m, "seed": sd, "correct": k, "accuracy": 100 * k / N,
                     "wilson_lo": lo, "wilson_hi": hi, "metrics_json_accuracy": META[(s, m, sd)]["accuracy"],
                     "macro_f1": META[(s, m, sd)]["macro_f1"], "mcc": META[(s, m, sd)]["mcc"],
                     "ece": META[(s, m, sd)]["ece"], "best_epoch": META[(s, m, sd)]["best_epoch"]})
    runs = pd.DataFrame(rows)
    K["max_abs_diff_acc_vs_metrics_json"] = float((runs.accuracy - runs.metrics_json_accuracy).abs().max())
    if summ is not None:
        mm = runs.merge(summ[["train_folder", "model", "seed", "accuracy"]].rename(
            columns={"train_folder": "set", "accuracy": "summary_accuracy"}), on=["set", "model", "seed"])
        K["max_abs_diff_acc_vs_summary_csv"] = float((mm.accuracy - mm.summary_accuracy).abs().max())
    runs.to_csv(f"{out}/runs.csv", index=False)

    A = {(s, m): np.mean([acc[(s, m, sd)] for sd in SEEDS]) for s in SETS for m in MODELS}
    SD = {(s, m): np.std([acc[(s, m, sd)] for sd in SEEDS], ddof=1) for s in SETS for m in MODELS}
    tab = pd.DataFrame({LABEL[s]: [A[(s, m)] for m in MODELS] for s in SETS}, index=MODELS)
    tab.loc["Mean of models"] = tab.mean()
    tab.to_csv(f"{out}/accuracy_seed_mean.csv")
    pd.DataFrame({LABEL[s]: [SD[(s, m)] for m in MODELS] for s in SETS}, index=MODELS).to_csv(f"{out}/accuracy_seed_sd.csv")
    K["acc_seed_mean"] = {LABEL[s]: {m: A[(s, m)] for m in MODELS} for s in SETS}
    K["retention_range"] = {LABEL[s]: [min(100 * A[(s, m)] / A[("RealAll", m)] for m in MODELS),
                                       max(100 * A[(s, m)] / A[("RealAll", m)] for m in MODELS)] for s in SETS[1:]}

    # ---- 2. seed baseline -------------------------------------------------------------------
    sn = []
    for s in SETS:
        for m in MODELS:
            a, b = C[(s, m, 42)], C[(s, m, 100)]
            sn.append({"set": LABEL[s], "model": m, "acc42": acc[(s, m, 42)], "acc100": acc[(s, m, 100)],
                       "abs_diff": abs(acc[(s, m, 42)] - acc[(s, m, 100)]),
                       "pred_disagree_pct": 100 * (P[(s, m, 42)] != P[(s, m, 100)]).mean()})
    sn = pd.DataFrame(sn)
    sn.to_csv(f"{out}/seed_noise.csv", index=False)
    K["reseed_abs_change_mean"] = sn.abs_diff.mean()
    K["reseed_abs_change_median"] = sn.abs_diff.median()
    K["reseed_abs_change_max"] = sn.abs_diff.max()
    K["reseed_abs_change_max_at"] = sn.loc[sn.abs_diff.idxmax(), ["set", "model"]].tolist()
    K["reseed_pred_disagree_pct_mean"] = sn.pred_disagree_pct.mean()

    # ---- 3. decomposition -------------------------------------------------------------------
    dec = []
    for lvl, mix, real in LEVELS:
        for m in MODELS:
            r = {"real_pct": lvl, "model": m}
            for sd in SEEDS:
                r[f"syn_s{sd}"] = acc[(mix, m, sd)] - acc[(real, m, sd)]
                r[f"rem_s{sd}"] = acc[(real, m, sd)] - acc[("RealAll", m, sd)]
                r[f"syn_count_s{sd}"] = int(C[(mix, m, sd)].sum() - C[(real, m, sd)].sum())
                p, _, _ = mcnemar_exact(C[(mix, m, sd)], C[(real, m, sd)])
                r[f"mcnemar_p_s{sd}"] = p
            r["removal"] = np.mean([r[f"rem_s{sd}"] for sd in SEEDS])
            r["synthetic"] = np.mean([r[f"syn_s{sd}"] for sd in SEEDS])
            r["replacement"] = r["removal"] + r["synthetic"]
            dec.append(r)
    dec = pd.DataFrame(dec)
    K["contribution_mean_all"] = dec.synthetic.mean()
    K["contribution_mean_by_share"] = dec.groupby("real_pct").synthetic.mean().to_dict()
    K["removal_mean_by_share"] = dec.groupby("real_pct").removal.mean().to_dict()
    K["replacement_mean_by_share"] = dec.groupby("real_pct").replacement.mean().to_dict()

    # sign agreement (exact zero = same number of correct images)
    a42, a100 = dec.syn_count_s42.values, dec.syn_count_s100.values
    K["sign_agree"] = int(((a42 != 0) & (a100 != 0) & (np.sign(a42) == np.sign(a100))).sum())
    K["sign_opposite"] = int(((a42 != 0) & (a100 != 0) & (np.sign(a42) != np.sign(a100))).sum())
    K["sign_zero_in_a_seed"] = int(((a42 == 0) | (a100 == 0)).sum())

    # single-seed McNemar tests of the contribution
    mc = dec.melt(id_vars=["real_pct", "model"], value_vars=["mcnemar_p_s42", "mcnemar_p_s100"],
                  var_name="seed", value_name="p")
    K["mcnemar_single_seed_min_p"] = float(mc.p.min())
    K["mcnemar_min_s42"] = float(dec.mcnemar_p_s42.min())
    K["mcnemar_min_s100"] = float(dec.mcnemar_p_s100.min())
    K["mcnemar_single_seed_significant"] = mc[mc.p < 0.05][["real_pct", "model", "seed", "p"]].values.tolist()

    # ---- 4. seed baseline vs single-run contribution (matched comparison) -------------------
    single = np.abs(np.concatenate([dec.syn_s42.values, dec.syn_s100.values]))   # 30 values
    reseed = sn.abs_diff.values                                                 # 40 values
    pool = np.concatenate([single, reseed])
    obs = single.mean() - reseed.mean()
    cnt = 0
    for _ in range(N_PERM):
        rng1.shuffle(pool)
        cnt += abs(pool[:len(single)].mean() - pool[len(single):].mean()) >= abs(obs)
    K["single_run_abs_contribution_mean"] = single.mean()
    K["single_vs_reseed_perm_p"] = (cnt + 1) / (N_PERM + 1)
    K["single_vs_reseed_mannwhitney_p"] = float(mannwhitneyu(single, reseed, alternative="two-sided").pvalue)
    K["seedmean_abs_contribution_mean"] = dec.synthetic.abs().mean()
    K["expected_noise_of_two_run_mean"] = reseed.mean() / np.sqrt(2)

    # ---- 5. image-level permutation tests of the 15 contributions --------------------------
    perm = []
    for lvl, mix, real in LEVELS:
        for m in MODELS:
            d = np.mean([C[(mix, m, sd)] - C[(real, m, sd)] for sd in SEEDS], axis=0)
            perm.append(signflip_p(d, rng1))
    dec["perm_p"] = perm
    dec["perm_p_holm"] = holm(dec.perm_p)
    K["contribution_perm_p_min"] = float(dec.perm_p.min())
    K["contribution_perm_p_min_at"] = dec.loc[dec.perm_p.idxmin(), ["real_pct", "model"]].tolist()
    K["contribution_perm_p_holm_min"] = float(dec.perm_p_holm.min())

    # ---- 6. two-level bootstrap -------------------------------------------------------------
    idx = rng1.integers(0, N, size=(B_BOOT, N))
    sidx = rng1.integers(0, 2, size=(B_BOOT, 2))
    rows_b = np.arange(B_BOOT)[:, None]

    def twolevel_vec(D):          # D: 2 x N matrix (seed x image) -> B bootstrap means (points)
        a = D[sidx[:, 0]][rows_b, idx].mean(1)
        b = D[sidx[:, 1]][rows_b, idx].mean(1)
        return 100 * (a + b) / 2

    syn_boot, rem_boot = {}, {}
    for lvl, mix, real in LEVELS:
        for m in MODELS:
            syn_boot[(lvl, m)] = twolevel_vec(np.stack([C[(mix, m, sd)] - C[(real, m, sd)] for sd in SEEDS]))
            rem_boot[(lvl, m)] = twolevel_vec(np.stack([C[("RealAll", m, sd)] - C[(real, m, sd)] for sd in SEEDS]))
    for col, q in [("ci95_lo", 2.5), ("ci95_hi", 97.5), ("ci90_lo", 5), ("ci90_hi", 95)]:
        dec[col] = [np.percentile(syn_boot[(r.real_pct, r.model)], q) for r in dec.itertuples()]
    dec["tost_equiv_1pt"] = (dec.ci90_lo > -1) & (dec.ci90_hi < 1)
    dec["tost_equiv_2pt"] = (dec.ci90_lo > -2) & (dec.ci90_hi < 2)
    K["contribution_ci_contains_0"] = int(((dec.ci95_lo <= 0) & (dec.ci95_hi >= 0)).sum())
    K["contribution_tost_equiv_1pt"] = int(dec.tost_equiv_1pt.sum())
    K["contribution_tost_equiv_2pt"] = int(dec.tost_equiv_2pt.sum())

    pooled = {}
    for key, lv in [("75", [75]), ("50", [50]), ("25", [25]), ("all", [75, 50, 25])]:
        G = np.mean([syn_boot[(l, m)] for l in lv for m in MODELS], axis=0)
        Rm = np.sum([rem_boot[(l, m)] for l in lv for m in MODELS], axis=0)
        Gs = np.sum([syn_boot[(l, m)] for l in lv for m in MODELS], axis=0)
        sub = dec[dec.real_pct.isin(lv)]
        removal_points = -sub.removal.sum()
        pooled[key] = {"mean_contribution": sub.synthetic.mean(),
                       "ci95": list(np.percentile(G, [2.5, 97.5])),
                       "removal_cost": sub.removal.mean(),
                       "recovery_pct": 100 * sub.synthetic.sum() / removal_points,
                       # a resample with zero removal cost gives +-inf; the paper calls such intervals unstable
                       "recovery_ci95": list(100 * np.percentile(np.divide(Gs, Rm, out=np.full(B_BOOT, np.inf) * np.sign(Gs + 1e-300),
                                                                          where=Rm != 0), [2.5, 97.5]))}
    K["pooled"] = pooled

    # ---- 7. learning curve, n_eq and exchange rate -----------------------------------------
    xs = np.log([n_train[s] for s in REAL_ONLY])
    ybar = np.array([np.mean([A[(s, m)] for m in MODELS]) for s in REAL_ONLY])
    b_pool, a_pool = np.polyfit(xs, ybar, 1)
    r2 = 1 - ((ybar - (a_pool + b_pool * xs)) ** 2).sum() / ((ybar - ybar.mean()) ** 2).sum()
    K["curve_slope_per_doubling"] = b_pool * np.log(2)
    K["curve_r2"] = r2
    per_model = {}
    for m in MODELS:
        y = np.array([A[(s, m)] for s in REAL_ONLY])
        bm, am = np.polyfit(xs, y, 1)
        per_model[m] = {"slope_per_doubling": bm * np.log(2),
                        "r2": 1 - ((y - (am + bm * xs)) ** 2).sum() / ((y - y.mean()) ** 2).sum()}
    K["curve_per_model"] = per_model
    ex = []
    for lvl, mix, real in LEVELS:
        nr, ns = n_train[real], n_syn[mix]
        g = dec[dec.real_pct == lvl].synthetic.mean()
        neq = nr * (np.exp(g / b_pool) - 1)
        G = np.mean([syn_boot[(lvl, m)] for m in MODELS], axis=0)
        neq_b = nr * (np.exp(G / b_pool) - 1)
        lo, hi = np.percentile(neq_b, [2.5, 97.5])
        ex.append({"real_pct": lvl, "n_real": nr, "n_syn": ns, "contribution": g, "n_eq": neq,
                   "n_eq_ci95_lo": lo, "n_eq_ci95_hi": hi,
                   "E": ns / neq if neq > 0 else np.nan, "E_best_case": ns / hi if hi > 0 else np.nan})
    ex = pd.DataFrame(ex)
    ex.to_csv(f"{out}/exchange_rate.csv", index=False)
    K["exchange"] = ex.set_index("real_pct").to_dict(orient="index")

    # ---- 8. comparisons with 100R (35 per task) --------------------------------------------
    ctl = []
    for s in SETS[1:]:
        for m in MODELS:
            d = np.mean([C[(s, m, sd)] - C[("RealAll", m, sd)] for sd in SEEDS], axis=0)
            rb = 100 * d[IDX].mean(1)
            lo90, hi90 = np.percentile(rb, [5, 95])
            lo, hi = np.percentile(rb, [2.5, 97.5])
            ctl.append({"set": LABEL[s], "model": m, "acc": A[(s, m)], "retention": 100 * A[(s, m)] / A[("RealAll", m)],
                        "diff": A[(s, m)] - A[("RealAll", m)], "ci95_lo": lo, "ci95_hi": hi,
                        "tost_equiv_1pt": bool(lo90 > -1 and hi90 < 1), "tost_equiv_2pt": bool(lo90 > -2 and hi90 < 2),
                        "perm_p": signflip_p(d, rng2)})
    ctl = pd.DataFrame(ctl)
    ctl["perm_p_holm"] = holm(ctl.perm_p)
    ctl.to_csv(f"{out}/comparisons_with_100R.csv", index=False)
    g = ctl.groupby("set", sort=False)
    K["vs100R_equiv_1pt"] = g.tost_equiv_1pt.sum().astype(int).to_dict()
    K["vs100R_equiv_2pt"] = g.tost_equiv_2pt.sum().astype(int).to_dict()
    K["vs100R_significant_holm"] = g.perm_p_holm.apply(lambda x: int((x < 0.05).sum())).to_dict()
    K["vs100R_holm_p_floor"] = len(ctl) / (N_PERM + 1)
    K["vs100R_significant_rows"] = ctl[ctl.perm_p_holm < 0.05][["set", "model", "diff", "perm_p_holm"]].values.tolist()
    K["vs100R_all_rows"] = ctl[["set", "model", "diff", "perm_p_holm"]].values.tolist()
    K["vs100R_uncorrected"] = {(r.set, r.model): r.perm_p for r in ctl.itertuples()}

    # replacement effect (mixture vs 100R) columns for the decomposition table
    for col in ["ci95_lo", "ci95_hi", "perm_p_holm", "tost_equiv_1pt", "tost_equiv_2pt"]:
        dec["rep_" + col] = [ctl[(ctl.set == LABEL[mix]) & (ctl.model == r.model)][col].iloc[0]
                             for r, (lvl, mix, real) in zip(dec.itertuples(),
                                                             [l for l in LEVELS for _ in MODELS])]
    dec.to_csv(f"{out}/decomposition.csv", index=False)

    # ---- 9. churn and complementarity -------------------------------------------------------
    ch = []
    for lvl, mix, real in LEVELS:
        for m in MODELS:
            for sd in SEEDS:
                other = 100 if sd == 42 else 42
                cr, cm, cr2 = C[(real, m, sd)], C[(mix, m, sd)], C[(real, m, other)]
                ch.append({"real_pct": lvl, "model": m, "seed": sd,
                           "mix_fixed": int(((cr == 0) & (cm == 1)).sum()), "mix_new": int(((cr == 1) & (cm == 0)).sum()),
                           "reseed_fixed": int(((cr == 0) & (cr2 == 1)).sum()), "reseed_new": int(((cr == 1) & (cr2 == 0)).sum())})
    ch = pd.DataFrame(ch)
    ch.to_csv(f"{out}/churn.csv", index=False)
    K["churn"] = {"fixed": int(ch.mix_fixed.sum()), "new": int(ch.mix_new.sum()),
                  "reseed_fixed": int(ch.reseed_fixed.sum()), "reseed_new": int(ch.reseed_new.sum()),
                  "predictions": int(len(ch) * N),
                  "ratio_changes_vs_reseed": float((ch.mix_fixed + ch.mix_new).sum() / (ch.reseed_fixed + ch.reseed_new).sum())}
    cp = []
    for m in MODELS:
        for sd in SEEDS:
            other = 100 if sd == 42 else 42
            e25 = C[("Real25", m, sd)] == 0
            e100 = C[("RealAll", m, sd)] == 0
            cp.append({"model": m, "seed": sd,
                       "pct_25R_errors_fixed_by_100S": 100 * (C[("AllSyn", m, sd)][e25] == 1).mean(),
                       "pct_25R_errors_fixed_by_25R_other_seed": 100 * (C[("Real25", m, other)][e25] == 1).mean(),
                       "pct_25R_errors_fixed_by_100R": 100 * (C[("RealAll", m, sd)][e25] == 1).mean(),
                       "oracle_100R_100S": 100 * (1 - (e100 & (C[("AllSyn", m, sd)] == 0)).mean()),
                       "oracle_100R_100R_other_seed": 100 * (1 - (e100 & (C[("RealAll", m, other)] == 0)).mean())})
    cp = pd.DataFrame(cp).groupby("model").mean(numeric_only=True).drop(columns="seed").loc[MODELS]
    cp["oracle_gain"] = cp.oracle_100R_100S - cp.oracle_100R_100R_other_seed
    cp.to_csv(f"{out}/complementarity.csv")
    K["oracle_100R_100S_range"] = [cp.oracle_100R_100S.min(), cp.oracle_100R_100S.max()]
    K["oracle_100R_100R_range"] = [cp.oracle_100R_100R_other_seed.min(), cp.oracle_100R_100R_other_seed.max()]
    K["oracle_gain_range"] = [cp.oracle_gain.min(), cp.oracle_gain.max()]

    # ---- 10. synthetic only and backbone link ----------------------------------------------
    so = pd.DataFrame({"model": MODELS,
                       "acc_100R": [A[("RealAll", m)] for m in MODELS],
                       "acc_100S": [A[("AllSyn", m)] for m in MODELS],
                       "gap": [A[("RealAll", m)] - A[("AllSyn", m)] for m in MODELS],
                       "loss_25R": [A[("RealAll", m)] - A[("Real25", m)] for m in MODELS]})
    so["retention"] = 100 * so.acc_100S / so.acc_100R
    so.to_csv(f"{out}/synthetic_only.csv", index=False)
    K["synthetic_only_acc_range"] = [so.acc_100S.min(), so.acc_100S.max()]
    K["synthetic_only_retention_range"] = [so.retention.min(), so.retention.max()]
    rho, p = spearman_exact_p(so.loss_25R, so.gap)
    K["backbone_spearman_rho"] = rho
    K["backbone_spearman_exact_p"] = p

    # ---- 11. class level --------------------------------------------------------------------
    labels = T[("RealAll", MODELS[0], 42)]
    classes = sorted(set(labels))
    n_cls = pd.Series(labels).value_counts()
    pc = pd.DataFrame(index=classes)
    pc["n_val"] = [int(n_cls[c]) for c in classes]
    for s in SETS:
        tot = sum(pd.Series(C[(s, m, sd)]).groupby(labels).sum() for m in MODELS for sd in SEEDS)
        pc[LABEL[s]] = [100 * tot[c] / (len(MODELS) * len(SEEDS) * n_cls[c]) for c in classes]
    for lvl, mix, real in LEVELS:
        pc[f"contribution_{lvl}"] = pc[LABEL[mix]] - pc[LABEL[real]]
        pc[f"replacement_{lvl}"] = pc[LABEL[mix]] - pc["100R"]
    pc.to_csv(f"{out}/per_class.csv")
    corr = []
    for lvl, _, _ in LEVELS:
        r1, p1 = spearman_ties(pc["100S"], pc[f"replacement_{lvl}"])
        r2_, p2 = spearman_ties(pc["100S"], pc[f"contribution_{lvl}"])
        pr1, pp1 = partial_spearman(pc["100S"], pc[f"replacement_{lvl}"], pc["100R"])
        pr2, pp2 = partial_spearman(pc["100S"], pc[f"contribution_{lvl}"], pc["100R"])
        corr.append({"real_pct": lvl, "rho_fidelity_replacement": r1, "p": p1, "partial_rho_replacement": pr1, "partial_p": pp1,
                     "rho_fidelity_contribution": r2_, "p_contribution": p2,
                     "partial_rho_contribution": pr2, "partial_p_contribution": pp2})
    corr = pd.DataFrame(corr)
    corr.to_csv(f"{out}/per_class_correlations.csv", index=False)
    K["class_correlations"] = corr.set_index("real_pct").to_dict(orient="index")
    K["classes_gained_at_25"] = int((np.round(pc.contribution_25, ROUND_TIES) > 0).sum())
    K["classes_lost_at_25"] = int((np.round(pc.contribution_25, ROUND_TIES) < 0).sum())
    K["worst_replacement_25"] = pc.replacement_25.sort_values().head(3).round(2).to_dict()
    K["fidelity_lowest"] = pc["100S"].sort_values().head(3).round(2).to_dict()

    # ---- 12. training dynamics and other metrics -------------------------------------------
    dyn = pd.DataFrame([{"set": LABEL[s], "model": m, "seed": sd,
                         "train_acc_epoch1": HIST[(s, m, sd)].train_acc.iloc[0],
                         "val_range_last3": HIST[(s, m, sd)].val_acc.iloc[-3:].max() - HIST[(s, m, sd)].val_acc.iloc[-3:].min(),
                         "best_epoch": META[(s, m, sd)]["best_epoch"], "ece": META[(s, m, sd)]["ece"],
                         "optimiser_steps": int(np.ceil(META[(s, m, sd)]["n_train"] / 32)) * 15}
                        for s in SETS for m in MODELS for sd in SEEDS])
    dyn.to_csv(f"{out}/dynamics.csv", index=False)
    gd = dyn.groupby("set", sort=False)
    K["train_acc_epoch1_mean"] = gd.train_acc_epoch1.mean().to_dict()
    K["ece_mean"] = gd.ece.mean().to_dict()
    K["best_epoch_25R_mean"] = float(dyn[dyn.set == "25R"].best_epoch.mean())
    K["val_range_last3_25R_mean"] = float(dyn[dyn.set == "25R"].val_range_last3.mean())
    K["optimiser_steps"] = gd.optimiser_steps.first().to_dict()
    rank = pd.DataFrame({s: [A[(s, m)] for m in MODELS] for s in SETS}).round(ROUND_TIES)
    K["model_rank_spearman_min"] = float(rank.corr(method="spearman").values.min())

    Kj = {k: v for k, v in K.items() if k != "vs100R_uncorrected"}
    json.dump(Kj, open(f"{out}/key_numbers.json", "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return K, dec, ctl


# ---------------------------------------------------------------------------
# Paper values (as printed in the manuscript) and comparison
# ---------------------------------------------------------------------------
def paper_checks(K):
    """List of (description, paper value, recomputed value, decimals)."""
    c, i = K["caltech44"], K["intel5"]
    pc, pi = c["pooled"], i["pooled"]
    rows = []

    def add(desc, paper, value, dec=2):
        rows.append((desc, paper, value, dec))

    for name, k, p, vals in [("Caltech-44", c, pc, dict(
            mean=-0.03, ci=(-0.38, 0.31), l75=0.08, l50=-0.11, l25=-0.06, rem=(-0.33, -0.70, -1.66),
            ci75=(-0.22, 0.38), ci50=(-0.58, 0.35), ci25=(-0.62, 0.49), rec=-3.4, rec25=-3.7, rec25ci=(-45, 27),
            recci=(-55, 31), rec50=-15, rec50ci=(-141, 42), rec75=23,
            single=0.29, reseed=0.24, pm=0.49, seedmean=0.22, expected=0.17,
            sign=(5, 5, 5), slope=0.82, r2=0.993, neq=(257, -222, -64), E75=5.0,
            Ebest=(0.9, 2.9, 5.9), ret_so=(87.4, 98.6), so=(81.86, 97.43), rho_bb=1.00, p_bb=0.017,
            churn=(526, 538, 361, 361), oracle_gain=(-0.04, 0.46), permmin=0.08, ep25=13.2, last3=0.41,
            equiv1=11)),
            ("Intel-5", i, pi, dict(
            mean=0.16, ci=(-0.20, 0.52), l75=0.14, l50=0.04, l25=0.29, rem=(-0.29, -0.43, -1.12),
            ci75=(-0.33, 0.61), ci50=(-0.53, 0.61), ci25=(-0.29, 0.86), rec=26, rec25=25, rec25ci=(-36, 80),
            recci=(-86, 120), rec50=10, rec50ci=None, rec75=50,
            single=0.35, reseed=0.33, pm=0.89, seedmean=0.27, expected=0.23,
            sign=(5, 5, 5), slope=0.54, r2=0.974, neq=(294, 52, 216), E75=1.7,
            Ebest=(0.3, 0.8, 1.5), ret_so=(91.9, 98.2), so=(89.06, 96.22), rho_bb=0.87, p_bb=0.10,
            churn=(154, 131, 109, 109), oracle_gain=(0.3, 0.8), permmin=0.21, ep25=10.3, last3=0.70,
            equiv1=4))]:
        v = vals
        add(f"{name}: mean synthetic contribution, all shares (points)", v["mean"], p["all"]["mean_contribution"])
        add(f"{name}: 95% CI lower", v["ci"][0], p["all"]["ci95"][0])
        add(f"{name}: 95% CI upper", v["ci"][1], p["all"]["ci95"][1])
        for lvl, key in [(75, "l75"), (50, "l50"), (25, "l25")]:
            add(f"{name}: mean contribution at {lvl}% real", v[key], p[str(lvl)]["mean_contribution"])
            add(f"{name}:   95% CI lower at {lvl}%", v[f"ci{lvl}"][0], p[str(lvl)]["ci95"][0])
            add(f"{name}:   95% CI upper at {lvl}%", v[f"ci{lvl}"][1], p[str(lvl)]["ci95"][1])
        for j, lvl in enumerate([75, 50, 25]):
            add(f"{name}: removal cost at {lvl}% real", v["rem"][j], p[str(lvl)]["removal_cost"])
        add(f"{name}: recovery ratio, all shares (%)", v["rec"], p["all"]["recovery_pct"], 0)
        add(f"{name}:   CI lower (%)", v["recci"][0], p["all"]["recovery_ci95"][0], 0)
        add(f"{name}:   CI upper (%)", v["recci"][1], p["all"]["recovery_ci95"][1], 0)
        add(f"{name}: recovery ratio at 25% (%)", v["rec25"], p["25"]["recovery_pct"], 0)
        add(f"{name}:   CI lower (%)", v["rec25ci"][0], p["25"]["recovery_ci95"][0], 0)
        add(f"{name}:   CI upper (%)", v["rec25ci"][1], p["25"]["recovery_ci95"][1], 0)
        add(f"{name}: recovery ratio at 50% (%)", v["rec50"], p["50"]["recovery_pct"], 0)
        add(f"{name}: recovery ratio at 75% (%)", v["rec75"], p["75"]["recovery_pct"], 0)
        add(f"{name}: single-run |contribution| (points)", v["single"], k["single_run_abs_contribution_mean"])
        add(f"{name}: seed-to-seed change (points)", v["reseed"], k["reseed_abs_change_mean"])
        add(f"{name}: permutation p, single run vs reseed", v["pm"], k["single_vs_reseed_perm_p"])
        add(f"{name}: seed-mean |contribution|", v["seedmean"], k["seedmean_abs_contribution_mean"])
        add(f"{name}: expected noise of a two-run mean", v["expected"], k["expected_noise_of_two_run_mean"])
        add(f"{name}: sign agree", v["sign"][0], k["sign_agree"], 0)
        add(f"{name}: sign opposite", v["sign"][1], k["sign_opposite"], 0)
        add(f"{name}: sign zero in a seed", v["sign"][2], k["sign_zero_in_a_seed"], 0)
        add(f"{name}: smallest permutation p of a contribution", v["permmin"], k["contribution_perm_p_min"])
        add(f"{name}: contributions equivalent within 1 point (of 15)", v["equiv1"], k["contribution_tost_equiv_1pt"], 0)
        add(f"{name}: learning-curve slope per doubling", v["slope"], k["curve_slope_per_doubling"])
        add(f"{name}: learning-curve R^2", v["r2"], k["curve_r2"], 3)
        for j, lvl in enumerate([75, 50, 25]):
            add(f"{name}: n_eq at {lvl}%", v["neq"][j], k["exchange"][lvl]["n_eq"], 0)
            add(f"{name}: E best case at {lvl}%", v["Ebest"][j], k["exchange"][lvl]["E_best_case"], 1)
        add(f"{name}: E at 75%", v["E75"], k["exchange"][75]["E"], 1)
        add(f"{name}: synthetic-only accuracy min", v["so"][0], k["synthetic_only_acc_range"][0])
        add(f"{name}: synthetic-only accuracy max", v["so"][1], k["synthetic_only_acc_range"][1])
        add(f"{name}: synthetic-only retention min (%)", v["ret_so"][0], k["synthetic_only_retention_range"][0], 1)
        add(f"{name}: synthetic-only retention max (%)", v["ret_so"][1], k["synthetic_only_retention_range"][1], 1)
        add(f"{name}: backbone Spearman rho", v["rho_bb"], k["backbone_spearman_rho"])
        add(f"{name}: backbone exact p", v["p_bb"], k["backbone_spearman_exact_p"], 3)
        for j, key in enumerate(["fixed", "new", "reseed_fixed", "reseed_new"]):
            add(f"{name}: churn {key}", v["churn"][j], k["churn"][key], 0)
        add(f"{name}: oracle gain min", v["oracle_gain"][0], k["oracle_gain_range"][0], 2 if name == "Caltech-44" else 1)
        add(f"{name}: oracle gain max", v["oracle_gain"][1], k["oracle_gain_range"][1], 2 if name == "Caltech-44" else 1)
        add(f"{name}: best epoch of 25R", v["ep25"], k["best_epoch_25R_mean"], 1)
        add(f"{name}: val. change over last 3 epochs, 25R", v["last3"], k["val_range_last3_25R_mean"])
    # retention ranges quoted in the abstract (both tasks together)
    r25m = [c["retention_range"]["25R/75S"], i["retention_range"]["25R/75S"]]
    r25c = [c["retention_range"]["25R"], i["retention_range"]["25R"]]
    add("Abstract: retention at 75% synthetic, min (%)", 96.1, min(r[0] for r in r25m), 1)
    add("Abstract: retention at 75% synthetic, max (%)", 99.6, max(r[1] for r in r25m), 1)
    add("Abstract: retention of 25R, min (%)", 97.3, min(r[0] for r in r25c), 1)
    add("Abstract: retention of 25R, max (%)", 99.5, max(r[1] for r in r25c), 1)
    cc = c["class_correlations"]
    add("Caltech-44: fidelity vs replacement rho at 25%", 0.53, cc[25]["rho_fidelity_replacement"])
    add("Caltech-44: partial rho (replacement) at 25%", 0.61, cc[25]["partial_rho_replacement"])
    add("Caltech-44: fidelity vs contribution rho at 25%", 0.26, cc[25]["rho_fidelity_contribution"])
    add("Caltech-44: fidelity vs contribution rho at 50%", 0.03, cc[50]["rho_fidelity_contribution"])
    add("Caltech-44: fidelity vs contribution rho at 75%", 0.09, cc[75]["rho_fidelity_contribution"])
    add("Caltech-44: p of fidelity vs contribution at 25%", 0.093, cc[25]["p_contribution"], 3)
    add("Caltech-44: partial rho (contribution) at 25%", 0.38, cc[25]["partial_rho_contribution"])
    add("Caltech-44: partial p (contribution) at 25%", 0.012, cc[25]["partial_p_contribution"], 3)
    add("Caltech-44: classes gained at 25%", 21, c["classes_gained_at_25"], 0)
    add("Caltech-44: classes lost at 25%", 16, c["classes_lost_at_25"], 0)
    # comparisons with 100R (image-level permutation test, Holm over 35)
    sig_c, sig_i = c["vs100R_significant_holm"], i["vs100R_significant_holm"]
    for lab, pv in [("75R/25S", 0), ("50R/50S", 2), ("25R/75S", 3), ("75R", 0), ("50R", 1), ("25R", 3), ("100S", 5)]:
        add(f"Caltech-44: models differing from 100R after Holm, {lab}", pv, sig_c[lab], 0)
    for lab, pv in [("75R/25S", 0), ("50R/50S", 0), ("25R/75S", 0), ("75R", 0), ("50R", 0), ("25R", 1), ("100S", 2)]:
        add(f"Intel-5: models differing from 100R after Holm, {lab}", pv, sig_i[lab], 0)
    for lab, pv in [("75R/25S", 5), ("50R/50S", 3), ("25R/75S", 0), ("75R", 5), ("50R", 3), ("25R", 0)]:
        add(f"Caltech-44: equivalent to 100R within 1 point, {lab}", pv, c["vs100R_equiv_1pt"][lab], 0)
    rows_i = {(r[0], r[1]): r[3] for r in i["vs100R_all_rows"]}
    add("Intel-5: Holm p, EfficientNet-B0 25R vs 100R", 0.026, rows_i[("25R", "EfficientNet-B0")], 3)
    add("Intel-5: Holm p, EfficientNet-B0 25R/75S vs 100R", 1.00, rows_i[("25R/75S", "EfficientNet-B0")])
    add("Intel-5: uncorrected p, EfficientNet-B0 25R/75S vs 100R", 0.038, i["vs100R_uncorrected"][("25R/75S", "EfficientNet-B0")], 3)
    add("Caltech-44: smallest single-seed McNemar p, seed 42", 0.18, c["mcnemar_min_s42"])
    add("Intel-5: smallest single-seed McNemar p, both seeds", 0.17, min(i["mcnemar_min_s42"], i["mcnemar_min_s100"]))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--caltech", required=True, help="Caltech-44 results folder")
    ap.add_argument("--intel", required=True, help="Intel-5 results folder")
    ap.add_argument("--out", default="verify_out", help="output folder")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    K = {}
    for name, root in [("caltech44", a.caltech), ("intel5", a.intel)]:
        print(f"Analysing {name} from {root} ...", flush=True)
        K[name], _, _ = analyse(name, root, os.path.join(a.out, name))
    lines = ["Verification report: paper value vs value recomputed from the saved results", "=" * 96]
    n_ok = 0
    rows = paper_checks(K)
    for desc, paper, value, d in rows:
        ok = round(float(value) + 0.0, d) == round(float(paper), d) or abs(float(value) - float(paper)) <= 0.5 * 10 ** (-d) + 1e-9
        n_ok += ok
        lines.append(f"{'OK   ' if ok else 'CHECK'} {desc:<62} paper {paper:>9}   recomputed {value:>10.4f}")
    lines.append("=" * 96)
    lines.append(f"{n_ok} of {len(rows)} values agree at the precision printed in the paper.")
    for name in K:
        k = K[name]
        lines.append(f"[{name}] max |accuracy from predictions - metrics.json| = {k['max_abs_diff_acc_vs_metrics_json']:.2e}")
        lines.append(f"[{name}] comparisons with 100R significant after Holm (image-level permutation test): "
                     f"{k['vs100R_significant_holm']}  (smallest possible Holm p = {k['vs100R_holm_p_floor']:.4f})")
        lines.append(f"[{name}] single-seed McNemar tests with p < 0.05 (uncorrected): {k['mcnemar_single_seed_significant']}")
    rep = "\n".join(lines)
    open(os.path.join(a.out, "verification_report.txt"), "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
