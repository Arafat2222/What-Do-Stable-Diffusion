r"""
Fill the mixed folders from the real subsets + AllSyn.

For every class c:
    Real25Syn75/c = all of Real25/c + (|RealAll/c| - |Real25/c|) images from AllSyn/c
    Real50Syn50/c = all of Real50/c + (|RealAll/c| - |Real50/c|) images from AllSyn/c
    Real75Syn25/c = all of Real75/c + (|RealAll/c| - |Real75/c|) images from AllSyn/c

So every mixture has exactly the same number of images per class as RealAll.

Synthetic images are taken from one fixed random order per class (seed 42), so the
sets are nested: the synthetic images in Real75Syn25 are also in Real50Syn50, and
those are also in Real25Syn75.

Synthetic files are saved with the prefix "syn_" so they never overwrite a real
file with the same name and are easy to recognise.
"""

import os
import re
import random
import shutil

ROOT = os.environ.get("CALTECH44_ROOT", "data/caltech44")

REAL_ALL = os.path.join(ROOT, "RealAll")
ALL_SYN  = os.path.join(ROOT, "AllSyn")

# output folder : real subset used for it
MIXES = {
    "Real25Syn75": "Real25",
    "Real50Syn50": "Real50",
    "Real75Syn25": "Real75",
}

SEED = 42
OVERWRITE = True   # True: empty each class folder of a mixture before filling it
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def norm(name):
    name = re.sub(r"^\d+[._\-\s]*", "", name.strip())
    return re.sub(r"[^a-z0-9]", "", name.lower())


def list_images(folder):
    if not os.path.isdir(folder):
        return []
    return sorted(f for f in os.listdir(folder)
                  if os.path.splitext(f)[1].lower() in IMG_EXT
                  and os.path.isfile(os.path.join(folder, f)))


def class_map(root):
    """normalised name -> real folder name"""
    return {norm(d): d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))}


def main():
    real_all = class_map(REAL_ALL)
    syn_all = class_map(ALL_SYN)
    print(f"RealAll classes: {len(real_all)} | AllSyn classes: {len(syn_all)}")

    missing_syn = sorted(real_all[k] for k in real_all if k not in syn_all)
    if missing_syn:
        print("WARNING - classes in RealAll but not in AllSyn (skipped):", missing_syn)

    # one fixed shuffled order of synthetic images per class -> nested mixtures
    rng = random.Random(SEED)
    syn_order = {}
    for k in sorted(real_all):
        if k in syn_all:
            imgs = list_images(os.path.join(ALL_SYN, syn_all[k]))
            rng.shuffle(imgs)
            syn_order[k] = imgs

    for mix, real_sub in MIXES.items():
        sub_root = os.path.join(ROOT, real_sub)
        sub_map = class_map(sub_root)
        out_root = os.path.join(ROOT, mix)
        os.makedirs(out_root, exist_ok=True)

        print("\n" + "=" * 78)
        print(f"{mix}  =  {real_sub}  +  AllSyn")
        print("=" * 78)
        print(f"{'class':28s}{'RealAll':>8s}{real_sub:>8s}{'need syn':>10s}{'syn avail':>11s}{'total':>8s}")

        tot_real = tot_syn = tot_target = 0
        problems = []
        for k in sorted(real_all):
            if k not in syn_order:
                continue
            cls = real_all[k]                                   # output uses RealAll names
            target = len(list_images(os.path.join(REAL_ALL, cls)))
            sub_dir = os.path.join(sub_root, sub_map[k]) if k in sub_map else None
            real_imgs = list_images(sub_dir) if sub_dir else []
            need = max(target - len(real_imgs), 0)
            syn_imgs = syn_order[k][:need]
            if len(syn_imgs) < need:
                problems.append(f"{cls}: needs {need} synthetic, only {len(syn_imgs)} available")
            if sub_dir is None:
                problems.append(f"{cls}: not found in {real_sub}")

            out_dir = os.path.join(out_root, cls)
            if OVERWRITE and os.path.isdir(out_dir):
                shutil.rmtree(out_dir)
            os.makedirs(out_dir, exist_ok=True)

            for f in real_imgs:
                shutil.copy2(os.path.join(sub_dir, f), os.path.join(out_dir, f))
            for f in syn_imgs:
                shutil.copy2(os.path.join(ALL_SYN, syn_all[k], f), os.path.join(out_dir, "syn_" + f))

            total = len(list_images(out_dir))
            if total != target:
                problems.append(f"{cls}: has {total} images, RealAll has {target}")
            tot_real += len(real_imgs); tot_syn += len(syn_imgs); tot_target += target
            print(f"{cls[:27]:28s}{target:8d}{len(real_imgs):8d}{need:10d}{len(syn_order[k]):11d}{total:8d}")

        share = 100 * tot_syn / max(tot_real + tot_syn, 1)
        print("-" * 78)
        print(f"TOTAL: real {tot_real} + synthetic {tot_syn} = {tot_real + tot_syn} "
              f"(RealAll {tot_target}) -> synthetic share {share:.1f}%")
        if problems:
            print("PROBLEMS:")
            for p in problems:
                print("  -", p)
        else:
            print("OK - every class matches RealAll.")


if __name__ == "__main__":
    main()