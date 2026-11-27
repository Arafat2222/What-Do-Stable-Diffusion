r"""
Split the Intel Image dataset into 80% train and 20% validation, per class.

  Source : data/intel5/Intel_Image_Dataset
  Train  : data/intel5/RealAll     (80%)
  Val    : data/intel5/Val         (20%)

Works with the usual Kaggle layout (seg_train/seg_train/<class>, seg_test/seg_test/<class>,
seg_pred/...) and with a plain <class>/ layout. All labelled images of a class are pooled
(seg_train + seg_test) and then split 80/20 at random (seed 42), separately for every
class, so both splits keep the class balance. The unlabelled seg_pred folder is ignored.

Set EXCLUDE_CLASSES (e.g. ["glacier"]) to leave classes out.
Set POOL_TRAIN_TEST = False to split only the images under seg_train.
"""

import os
import random
import shutil
from collections import defaultdict

SRC = os.environ.get("INTEL5_SOURCE", "data/intel5/Intel_Image_Dataset")
TRAIN_OUT = os.path.join(os.environ.get("INTEL5_ROOT", "data/intel5"), "RealAll")
VAL_OUT = os.path.join(os.environ.get("INTEL5_ROOT", "data/intel5"), "Val")

TRAIN_FRACTION = 0.80
SEED = 42
EXCLUDE_CLASSES = ["glacier"]  # the paper uses five classes and leaves out glacier
POOL_TRAIN_TEST = True        # True: seg_train + seg_test together; False: seg_train only
IGNORE_DIRS = {"seg_pred", "pred", "__macosx"}
CLEAR_OUTPUT = True           # empty the class folders in RealAll / Val before copying
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def is_img(f):
    return os.path.splitext(f)[1].lower() in IMG_EXT


def collect():
    """class name -> list of image paths (from every labelled leaf folder)."""
    per_class = defaultdict(list)
    for root, dirs, files in os.walk(SRC):
        parts = {p.lower() for p in os.path.relpath(root, SRC).split(os.sep)}
        if parts & IGNORE_DIRS:
            continue
        if not POOL_TRAIN_TEST and any("test" in p for p in parts):
            continue
        imgs = [f for f in files if is_img(f)]
        if not imgs or root == SRC:
            continue
        cls = os.path.basename(root)
        if cls.lower() in {e.lower() for e in EXCLUDE_CLASSES}:
            continue
        per_class[cls] += [os.path.join(root, f) for f in sorted(imgs)]
    return per_class


def copy_all(paths, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    used = set(os.listdir(out_dir))
    for p in paths:
        name = os.path.basename(p)
        if name in used:                                   # same file name in seg_train and seg_test
            src_tag = os.path.relpath(p, SRC).split(os.sep)[0]
            stem, ext = os.path.splitext(name)
            name = f"{src_tag}_{stem}{ext}"
            k = 1
            while name in used:
                name = f"{src_tag}_{stem}_{k}{ext}"; k += 1
        shutil.copy2(p, os.path.join(out_dir, name))
        used.add(name)


def main():
    if not os.path.isdir(SRC):
        print("Source folder not found:", SRC); return
    per_class = collect()
    if not per_class:
        print("No labelled class folders with images were found under", SRC); return

    rng = random.Random(SEED)
    print(f"{'class':15s}{'total':>8s}{'train':>8s}{'val':>8s}")
    tot_tr = tot_va = 0
    for cls in sorted(per_class):
        imgs = per_class[cls][:]
        rng.shuffle(imgs)
        n_tr = round(len(imgs) * TRAIN_FRACTION)
        tr, va = imgs[:n_tr], imgs[n_tr:]
        for out, part in [(TRAIN_OUT, tr), (VAL_OUT, va)]:
            d = os.path.join(out, cls)
            if CLEAR_OUTPUT and os.path.isdir(d):
                shutil.rmtree(d)
            copy_all(part, d)
        tot_tr += len(tr); tot_va += len(va)
        print(f"{cls:15s}{len(imgs):8d}{len(tr):8d}{len(va):8d}")
    print("-" * 39)
    print(f"{'TOTAL':15s}{tot_tr + tot_va:8d}{tot_tr:8d}{tot_va:8d}")
    print(f"\nTrain -> {TRAIN_OUT}\nVal   -> {VAL_OUT}")


if __name__ == "__main__":
    main()