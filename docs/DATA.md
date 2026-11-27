# Data

Neither dataset is redistributed here. Download them from their original sources.

## Caltech-44 (object classification)

- **Source:** Caltech-256 object category dataset (Griffin, Holub and Perona, 2007), https://resolver.caltech.edu/CaltechAUTHORS:CNS-TR-2007-001.
- **Classes:** 44 categories, drawn at random from the 256 object categories:
  airplanes, ak47, bat, bear, bonsai, brain, bulldozer, butterfly, cactus, camel, cockroach, computer_keyboard, computer_monitor, computer_mouse, conch, cormorant, crab, dog, duck, electric_guitar, elephant, fighter, fire_truck, frog, goat, goldfish, goose, grasshopper, helicopter, horse, kangaroo, knife, motorbikes, mushroom, octopus, owl, palm-tree, penguin, tomato, umbrella, watch, waterfall, watermelon, zebra.
- **Split:** 80% training and 20% validation per class (stratified, seed 42). This gives 5,113 training and 1,301 validation images.
- **Synthetic pool (`AllSyn`):** 4,782 Stable Diffusion v1.5 images.
- **Image counts:** the counts per class and per training set are in `results/caltech44/00_run_info/image_counts_per_class.csv`.
- **Validation files:** the exact validation images are listed in the `file` column of every `val_predictions.csv`.

## Intel-5 (scene classification)

- **Source:** Intel image dataset, Kaggle version, https://www.kaggle.com/datasets/rahmasleam/intel-image-dataset.
- **Classes:** buildings, forest, mountain, sea and street. Glacier is left out.
- **Split:** `src/generation/intel5_split.py` makes an 80/20 per-class split with seed 42. This gives 1,958 training and 489 validation images.
- **Synthetic pool (`SynAll`, copied to `AllSyn`):** 1,958 images, the same number per class as the real training set.

## Folder layout expected by the scripts

```
data/caltech44/            (or $CALTECH44_ROOT)        data/intel5/   (or $INTEL5_ROOT)
  RealAll/<class>/           real training images        RealAll/  Val/  SynAll/
  Val/<class>/               real validation images      Real75/ Real50/ Real25/
  AllSyn/<class>/            synthetic pool              Real75Syn25/ Real50Syn50/ Real25Syn75/
  Real75/ Real50/ Real25/    nested real subsets         AllSyn/
  Real75Syn25/ Real50Syn50/ Real25Syn75/  mixtures
```

**Nested real subsets.** The subsets are nested: `Real25 ⊂ Real50 ⊂ Real75 ⊂ RealAll`. For Intel-5, `intel5_make_sets.py` builds them with seed 42 and per-class rounding.

**Mixtures.** A mixture `RealXXSynYY` holds every image of `RealXX` plus `|RealAll| − |RealXX|` synthetic images per class. Every mixture therefore has exactly the size of `RealAll`. The synthetic images are nested as well, taken from one fixed random order per class (seed 42), and their file names start with `syn_`.

**Image counts per set.**

| Set | Caltech-44 (real + synthetic) | Intel-5 (real + synthetic) |
|---|---|---|
| 100R | 5,113 + 0 | 1,958 + 0 |
| 75R/25S | 3,820 + 1,293 | 1,468 + 490 |
| 50R/50S | 2,548 + 2,565 | 979 + 979 |
| 25R/75S | 1,265 + 3,848 | 490 + 1,468 |
| 75R / 50R / 25R | 3,820 / 2,548 / 1,265 | 1,468 / 979 / 490 |
| 100S | 0 + 4,782 | 0 + 1,958 |
| Validation | 1,301 | 489 |
