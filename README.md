# What Do Stable Diffusion v1.5 Images Really Add When They Replace Real Training Data?

Code, per-run results and analysis outputs for the paper
*"What Do Stable Diffusion v1.5 Images Really Add When They Replace Real Training Data? Evidence from Object and Scene Classification"* (under review).

> This repository is anonymised for double-blind review. Author names, affiliations and the final repository link are withheld.

## What the study does

When a fixed-size training set has part of its real images replaced by synthetic ones, two things change at once: real images are removed and synthetic images are added. This study separates the two effects. Each real–synthetic mixture is compared with a **matched reduced-real control**, which holds exactly the same real images but no synthetic ones:

| Quantity | Definition |
|---|---|
| Removal cost | `Acc(rR) − Acc(100R)` |
| Synthetic contribution | `Acc(rR/(100−r)S) − Acc(rR)` |
| Replacement effect | `Acc(rR/(100−r)S) − Acc(100R)` = removal cost + synthetic contribution |

The study also reports a pooled recovery ratio, a real-image exchange rate on the real-data learning curve, and a comparison with seed-to-seed variation.

**Setup.**

- **Generator:** Stable Diffusion v1.5.
- **Models:** five pretrained backbones (EfficientNet-B0, ConvNeXtV2-T, InceptionNeXt-T, SwinV2-S, EVA-02-B).
- **Tasks:** Caltech-44 (44 object classes from Caltech-256) and Intel-5 (five scene classes).
- **Training sets:** eight per task.
- **Seeds:** two (42 and 100).
- **Total:** 160 runs.

## Main results (recomputed from the files in `results/`)

| | Caltech-44 | Intel-5 |
|---|---|---|
| Retention at 75% synthetic (25R/75S vs 100R) | 96.1–99.3% | 98.5–99.6% |
| Retention of the matched control (25R vs 100R) | 97.3–99.3% | 97.4–99.5% |
| Mean synthetic contribution, all shares | −0.03 points [−0.38, 0.31] | +0.16 points [−0.20, 0.52] |
| Recovery ratio, all shares | −3.4% | 26% |
| Synthetic-only accuracy (best model) | 97.43% | 96.22% |
| Smallest detectable pooled effect (80% power) | 0.48 points | 0.50 points |
| Synthetic images: recall of the real variety (DINOv2) | 0.24 | 0.22 |

The reduced-real controls lose about as much as the mixtures, although they contain no synthetic images. The synthetic images are learnable but largely redundant alongside real data.

## Repository layout

```
src/
  generation/
    intel5_split.py               80/20 stratified split of the Intel images (seed 42)
    intel5_generate.py            Stable Diffusion v1.5 images for Intel-5 (prompt protocol of the paper)
    intel5_make_sets.py           nested real subsets and the three fixed-size mixtures for Intel-5
    caltech44_generate_missing.py Stable Diffusion v1.5 images for Caltech-44 (same prompt banks and settings)
    caltech44_make_mixtures.py    the three fixed-size mixtures for Caltech-44
  training/
    run_experiment_caltech44.py   trains 5 models x 8 sets x 2 seeds and writes every run to results/
    run_experiment_intel5.py      the same for Intel-5 (identical code, other folders)
  analysis/
    verify_stats.py               recomputes every number in the paper from the saved runs
    extra_stats.py                sensitivity analyses: MDE and power, Bayes factors, meta-analysis,
                                  mixed-effects model, ranking stability, per-class F1
    image_quality.py              FID, KID, precision/recall/density/coverage, diversity, CLIP agreement
  figures/
    overview_figure.py            the study overview figure (Fig. 1)
results/
  caltech44/  intel5/
    00_run_info/                  config.json, system_info.json, image_counts_per_class.csv, train_log.txt
    01_RealAll_100R-0S/<model>/seed42|seed100/
        metrics.json              all metrics of the run
        history.csv               per-epoch training and validation curves
        val_predictions.csv       prediction for every validation image
        per_class_metrics.csv, confusion_matrix.csv
    ... 02 to 08 (one folder per training set)
    99_summary/                   tables over all 80 runs of the task
  analysis/
    verify_out/                   outputs of verify_stats.py, incl. verification_report.txt
    extra_stats_out/              outputs of extra_stats.py
    image_quality_out/            outputs of image_quality.py
docs/
  RESULTS.md                      where each table and number of the paper comes from
  DATA.md                         datasets, folder layout and how the training sets are built
```

Model weights (`*.pth`) and per-image probability files are not included; every reported number can be recomputed from the files above.

## Reproducing the statistics (CPU only, a few minutes)

```bash
pip install -r requirements-analysis.txt
python src/analysis/verify_stats.py --caltech results/caltech44 --intel results/intel5 --out verify_out
python src/analysis/extra_stats.py  --caltech results/caltech44 --intel results/intel5 --out extra_stats_out
```

`verify_out/verification_report.txt` lists each value printed in the paper next to the recomputed value; all 151 agree. The output matches `results/analysis/` up to floating-point rounding, with differences below 0.001 in the iterative mixed-effects fit.

## Reproducing the full experiment (GPU)

1. Create the environment: `conda env create -f environment.yml && conda activate synreal`.
2. Download the data and build the folders as described in [docs/DATA.md](docs/DATA.md). Paths are set with environment variables (`CALTECH44_ROOT`, `INTEL5_ROOT`, `OUTPUT_ROOT`, `INTEL5_RESULTS`) and default to `data/` and `outputs/`.
3. Generate the synthetic images (`src/generation/*_generate*.py`). The settings are Stable Diffusion v1.5, fp16, 20 denoising steps, guidance 7.5, 512 × 512 pixels, safety checker off and one random seed per image.
4. Build the training sets (`intel5_make_sets.py`, `caltech44_make_mixtures.py`).
5. Train and analyse:
   ```bash
   python src/training/run_experiment_caltech44.py      # --stage train | analyze
   python src/training/run_experiment_intel5.py
   ```
   Runs can be interrupted and resumed, and finished runs are skipped.
6. Run `src/analysis/image_quality.py` for the image-quality analysis (needs the image folders).

The original runs used one NVIDIA RTX 4090 (24 GB), Python 3.11, PyTorch 2.5.1 and timm 1.0.12 (`results/*/00_run_info/system_info.json`). cuDNN autotuning was on, so retraining gives the same results only up to run-to-run noise.

## Synthetic images

All 4,782 Caltech-44 and 1,958 Intel-5 synthetic images are released with the article. **[Link withheld for review.]**

## License

Code: MIT (see `LICENSE`). Caltech-256 and the Intel scene images keep their own licenses; they are not redistributed here.
