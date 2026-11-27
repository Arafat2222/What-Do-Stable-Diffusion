# Where each result of the paper comes from

All paths are relative to `results/`. Files under `analysis/` are produced by the scripts in `src/analysis/` from the per-run folders in `caltech44/` and `intel5/`. The same files are written for both tasks, with `<task>` = `caltech44` or `intel5`.

## Main article

| Paper item | Source file(s) | Script |
|---|---|---|
| Accuracy tables (Caltech-44 and Intel-5, mean and seed SD) | `analysis/verify_out/<task>/accuracy_seed_mean.csv`, `accuracy_seed_sd.csv` | `verify_stats.py` |
| Retention, paired tests and TOST against 100R | `analysis/verify_out/<task>/comparisons_with_100R.csv` | `verify_stats.py` |
| Decomposition table (removal cost, synthetic contribution, replacement effect) | `analysis/verify_out/<task>/decomposition.csv` | `verify_stats.py` |
| Pooled contribution, recovery ratio, exchange rate | `analysis/verify_out/<task>/key_numbers.json`, `exchange_rate.csv` | `verify_stats.py` |
| Learning curve of the real data (slope per doubling, R²) | `analysis/verify_out/<task>/key_numbers.json` | `verify_stats.py` |
| Seed baseline, sign agreement | `analysis/verify_out/<task>/seed_noise.csv`, `key_numbers.json` | `verify_stats.py` |
| Prediction churn and complementarity | `analysis/verify_out/<task>/churn.csv`, `complementarity.csv` | `verify_stats.py` |
| Synthetic-only results | `analysis/verify_out/<task>/synthetic_only.csv` | `verify_stats.py` |
| Class-level fidelity and correlations | `analysis/verify_out/<task>/per_class.csv`, `per_class_correlations.csv` | `verify_stats.py` |
| Training dynamics, ECE, optimiser steps | `analysis/verify_out/<task>/dynamics.csv` | `verify_stats.py` |
| Sensitivity table (MDE, power, Bayes factors, heterogeneity, mixed model, meta-analysis) | `analysis/extra_stats_out/<task>/1_2_mde_power_bayes.csv`, `3_meta_within_task.csv`, `4_mixed_logistic.csv`, `analysis/extra_stats_out/meta_analysis.csv`, `extra_stats_report.txt` | `extra_stats.py` |
| Image-quality table and figure | `analysis/image_quality_out/<task>/task_image_quality.json`, `image_quality_report.txt` | `image_quality.py` |
| Every value quoted in the text | `analysis/verify_out/verification_report.txt` (paper value vs recomputed value) | `verify_stats.py` |

## Supplementary material

| Item | Source file(s) |
|---|---|
| Table S1, image counts | `caltech44/00_run_info/image_counts_per_class.csv` |
| Tables S2, S3 and S10, all metrics of every run | `<task>/99_summary/01_all_runs_all_metrics.csv` (also each run's `metrics.json`) |
| Table S4, learning-curve fit per model and per-seed contributions | `analysis/verify_out/caltech44/accuracy_seed_mean.csv`, `decomposition.csv` |
| Table S5, seed-to-seed variation | `analysis/verify_out/caltech44/seed_noise.csv`, `churn.csv` |
| Tables S7, S8 and S12, macro-F1, MCC and other metrics | `<task>/99_summary/04_table_*.csv`, `01_all_runs_all_metrics.csv` |
| Table S11, Intel-5 decomposition | `analysis/verify_out/intel5/decomposition.csv` |
| Table S13, Intel-5 class accuracy | `analysis/verify_out/intel5/per_class.csv` |
| Tables S14 and S15, sensitivity per share and ranking stability | `analysis/extra_stats_out/<task>/1_2_mde_power_bayes.csv`, `5a_ranking_stability.csv` |
| Table S16, image quality against class results | `analysis/image_quality_out/caltech44/correlations_with_class_results.csv` |
| Table S17, image quality per class | `analysis/image_quality_out/<task>/per_class_image_quality.csv` |
| Validation and training curves (Figs. S1 and S4) | `<task>/99_summary/02_all_runs_training_history.csv`, each run's `history.csv` |

## Per-run files

| File | Content |
|---|---|
| `metrics.json` | Accuracy with 95% Wilson interval, top-5 accuracy, macro and weighted F1, precision, recall, balanced accuracy, MCC, Cohen's κ, ROC-AUC, log loss, ECE (15 bins), best epoch, generalisation gap, run time |
| `history.csv` | Learning rates, training and validation loss and accuracy, and validation macro-F1 per epoch |
| `val_predictions.csv` | For every validation image: true class, predicted class, correct flag, confidence, probability of the true class, top-5 hit |
| `per_class_metrics.csv`, `confusion_matrix.csv` | Class-level precision, recall and F1, and the confusion matrix |
