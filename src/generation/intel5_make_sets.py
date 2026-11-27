r"""
Build the Intel training sets exactly like Caltech-44 in the paper.

Inputs (not changed):
  data/intel5/RealAll   real training images (80 %)
  data/intel5/SynAll    synthetic images, same count per class as RealAll
  data/intel5/Val       real validation images (not touched)

Outputs (in data/intel5):
  Real75, Real50, Real25                 nested real subsets: Real25 ⊂ Real50 ⊂ Real75 ⊂ RealAll
  Real75Syn25, Real50Syn50, Real25Syn75  all images of RealXX + (|RealAll| - |RealXX|) synthetic
                                         images per class, so every mixture has the size of RealAll;
                                         synthetic images nested as well (one fixed order per class)
  AllSyn                                 copy of SynAll (set COPY_ALLSYN = False to skip and use
                                         'SynAll' as the folder name in the training script)

Synthetic files get the prefix "syn_" (the training script counts them by this prefix).
Every output class folder is emptied before it is filled, so the script can be re-run.
"""

import os
import random
import shutil

ROOT = os.environ.get("INTEL5_ROOT", "data/intel5")
REAL_ALL = os.path.join(ROOT, "RealAll")
SYN_ALL = os.path.join(ROOT, "SynAll")

SEED = 42
FRACTIONS = {"Real75": 0.75, "Real50": 0.50, "Real25": 0.25}
MIXES = {"Real75Syn25": "Real75", "Real50Syn50": "Real50", "Real25Syn75": "Real25"}
COPY_ALLSYN = True
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder)
                  if os.path.splitext(f)[1].lower() in IMG_EXT and os.path.isfile(os.path.join(folder, f)))


def class_dirs(root):
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def fresh_dir(path):
    if os.path.isdir(path):
        shutil.rmtree(path)
    os.makedirs(path)


def main():
    classes = class_dirs(REAL_ALL)
    syn_classes = set(class_dirs(SYN_ALL)) if os.path.isdir(SYN_ALL) else set()
    print("Classes:", classes)

    # ---------- check: SynAll must have at least as many images as RealAll ----------
    real = {c: list_images(os.path.join(REAL_ALL, c)) for c in classes}
    syn = {c: list_images(os.path.join(SYN_ALL, c)) for c in classes}
    problems = []
    for c in classes:
        if c not in syn_classes:
            problems.append(f"{c}: folder missing in SynAll")
        elif len(syn[c]) < len(real[c]) - round(len(real[c]) * min(FRACTIONS.values())):
            problems.append(f"{c}: SynAll has {len(syn[c])}, needs at least {len(real[c]) - round(len(real[c]) * min(FRACTIONS.values()))}")
    if problems:
        print("STOPPED - not enough synthetic images:")
        for p in problems:
            print("  -", p)
        return

    # ---------- 1. nested real subsets ----------
    subsets = {k: {} for k in FRACTIONS}
    for c in classes:
        order = real[c][:]
        random.Random(f"{SEED}-real-{c}").shuffle(order)
        for name, frac in FRACTIONS.items():
            subsets[name][c] = order[:round(len(order) * frac)]       # prefixes -> nested
    for name in FRACTIONS:
        for c in classes:
            out = os.path.join(ROOT, name, c); fresh_dir(out)
            for f in subsets[name][c]:
                shutil.copy2(os.path.join(REAL_ALL, c, f), os.path.join(out, f))

    # ---------- 2. mixtures ----------
    syn_order = {}
    for c in classes:
        o = syn[c][:]
        random.Random(f"{SEED}-syn-{c}").shuffle(o)
        syn_order[c] = o
    report = []
    for mix, sub in MIXES.items():
        tot_r = tot_s = 0
        for c in classes:
            out = os.path.join(ROOT, mix, c); fresh_dir(out)
            reals = subsets[sub][c]
            need = len(real[c]) - len(reals)
            for f in reals:
                shutil.copy2(os.path.join(REAL_ALL, c, f), os.path.join(out, f))
            for f in syn_order[c][:need]:
                shutil.copy2(os.path.join(SYN_ALL, c, f), os.path.join(out, "syn_" + f))
            n_out = len(list_images(out))
            report.append((mix, c, len(real[c]), len(reals), need, n_out))
            tot_r += len(reals); tot_s += need
        print(f"{mix:12s}: real {tot_r} + synthetic {tot_s} = {tot_r + tot_s}  "
              f"(synthetic share {100 * tot_s / (tot_r + tot_s):.1f}%)")

    # ---------- 3. AllSyn ----------
    if COPY_ALLSYN:
        for c in classes:
            out = os.path.join(ROOT, "AllSyn", c); fresh_dir(out)
            for f in syn[c][:len(real[c])]:
                shutil.copy2(os.path.join(SYN_ALL, c, f), os.path.join(out, f))

    # ---------- 4. check ----------
    print("\nImages per class")
    sets = ["RealAll"] + list(FRACTIONS) + list(MIXES) + (["AllSyn"] if COPY_ALLSYN else ["SynAll"]) + ["Val"]
    print(f"{'class':12s}" + "".join(f"{s:>13s}" for s in sets))
    totals = {s: 0 for s in sets}
    for c in classes:
        row = []
        for s in sets:
            n = len(list_images(os.path.join(ROOT, s, c))); totals[s] += n; row.append(n)
        print(f"{c:12s}" + "".join(f"{n:13d}" for n in row))
    print(f"{'TOTAL':12s}" + "".join(f"{totals[s]:13d}" for s in sets))
    bad = [r for r in report if r[5] != r[2]]
    print("\nOK - every mixture has the class sizes of RealAll." if not bad else
          "\nPROBLEM - " + "; ".join(f"{m}/{c}: {n} vs {t}" for m, c, t, _, _, n in bad))


if __name__ == "__main__":
    main()