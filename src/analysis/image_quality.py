r"""
image_quality.py
================
How good, how diverse and how "new" are the Stable Diffusion images compared with the real
training images?  Feature-space analysis of the synthetic pool, per class and per task.
No model is trained: fixed pretrained networks are only used to extract image features.

For every class it compares three image sets:
    RealAll  real training images
    AllSyn   all synthetic images (the synthetic pool)
    Val      real validation images (held out)  -> "real vs real" reference scale
"Val vs RealAll" tells how far two independent sets of REAL images of the same class are apart,
so every synthetic number can be read against what is normal for real data.

Usage (run inside the same conda environment as the training code)
-----------------------------------------------------------------------------
    python src/analysis/image_quality.py                  both tasks, folders as set in TASKS below
    python src/analysis/image_quality.py --task intel5    one task only

    Folders (set in TASKS near the top of this file):
        Caltech-44  data/caltech44   (RealAll, AllSyn, Val)
        Intel-5     data/intel5               (RealAll, AllSyn, Val)
        results     image_quality_out/<task>
    If verify_out/<task>/per_class.csv exists (written by verify_stats.py), the script also
    correlates the image-quality measures with the class-level results of the paper.
    Optional: --syn_dir / --real_dir / --val_dir for other folder names, --batch, --workers,
    --no_clip to skip the CLIP measures, --max_per_class to subsample very large classes.

Requirements: torch, torchvision, timm, numpy, pandas, scipy, pillow (all used for training).
Optional: open_clip_torch or transformers (for the CLIP measures; skipped if neither is installed).
The first run downloads the pretrained weights (Inception-v3, DINOv2, CLIP) once.
Features are cached in <out>/<task>/features_*.npz, so a second run is fast.

Feature extractors (none of them is one of the five classifiers of the paper)
----------------------------------------------------------------------------
  Inception-v3 (torchvision, ImageNet weights), 2048-d pool features, 299 x 299 input
      -> FID and KID, the standard generative-image measures.
  DINOv2 ViT-B/14 (timm, self-supervised, no labels), 768-d features, 224 x 224 input
      -> precision, recall, density, coverage, diversity, nearest-neighbour distances.
         Recommended for evaluating generated images (Stein et al., NeurIPS 2023).
  CLIP ViT-B/32 (optional)
      -> image-text agreement with "a photo of a <class>" and zero-shot class accuracy.
Images are resized (shorter side) and centre-cropped for feature extraction.

Measures and formulas (per class; also for the whole task)
----------------------------------------------------------
X = real training features, Y = synthetic features, V = real validation features.
  FID   = |mu_X - mu_Y|^2 + Tr(S_X + S_Y - 2 (S_X S_Y)^(1/2))  (Inception; whole task only,
          because a 2048-d covariance needs thousands of images).
  KID   = unbiased MMD^2 with the polynomial kernel k(a,b) = (a.b/d + 1)^3 (Binkowski et al. 2018),
          x 1000. Unbiased for small sets, so it is also given per class. Computed with Inception
          and with DINOv2 features.
  Precision, recall, density, coverage (Naeem et al. 2020), k = 5 nearest neighbours, on
          L2-normalised DINOv2 features:
          r_j = distance of real j to its 5th nearest real neighbour (its "ball").
          precision = share of synthetic images inside at least one real ball   (realism/fidelity)
          recall    = share of real images inside at least one synthetic ball (5-NN among synthetic)
          density   = (1/k) * mean number of real balls that contain a synthetic image
          coverage  = share of real images whose ball contains at least one synthetic image
          High precision/density with low coverage = synthetic images sit inside a small part of
          the real distribution (typical, but not new, content).
  Diversity = mean pairwise cosine distance (1 - cos) between images of the same class, for real
          and synthetic images; ratio = synthetic / real (< 1: less varied than real photos).
  Novelty  = median cosine distance from each synthetic image to its nearest real training image;
          the same for each validation image ("real vs real" reference). Smaller than the real
          reference: synthetic images are closer to the training data than new real photos are.
  Duplicate rate = share of synthetic images whose nearest real training image has cosine
          similarity >= 0.95 (near copies).
  CLIP score = 100 * cos(image, text "a photo of a <class>"); CLIP zero-shot accuracy = share of
          images whose most similar class text is the correct class (an independent judge of
          whether the generator drew the right class).
  Low-level statistics (on 256-pixel copies): sharpness (variance of the Laplacian), brightness,
          RMS contrast, colourfulness (Hasler & Suesstrunk 2003).
Correlations: Spearman (exact ties kept) between each class-level measure and the class results
          of the paper (generator fidelity = 100S class accuracy, synthetic contribution and
          replacement effect at 25/50/75% real).
"""
import argparse
import json
import os
import re
import sys
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy import linalg
from scipy.stats import spearmanr

# ---------------------------------------------------------------- your folders (change here if needed)
TASKS = {
    "caltech44": {"data_root": os.environ.get("CALTECH44_ROOT", "data/caltech44"),
                  "per_class_csv": "verify_out/caltech44/per_class.csv"},
    "intel5":    {"data_root": os.environ.get("INTEL5_ROOT", "data/intel5"),
                  "per_class_csv": "verify_out/intel5/per_class.csv"},
}
OUT_DIR = os.environ.get("IMAGE_QUALITY_OUT", "image_quality_out")
# ----------------------------------------------------------------------------------------------

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
K_NN = 5
DUP_SIM = 0.95


# ============================================================================ files
def norm(name):
    name = re.sub(r"^\d+[._\-\s]*", "", name.strip())
    return re.sub(r"[^a-z0-9]", "", name.lower())


def class_folders(root):
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def list_images(folder):
    return sorted(os.path.join(folder, f) for f in os.listdir(folder)
                  if os.path.splitext(f)[1].lower() in IMG_EXT)


def collect(root, class_names, max_per_class, seed=0):
    found = {norm(d): d for d in class_folders(root)}
    paths, labels = [], []
    rng = np.random.default_rng(seed)
    for i, c in enumerate(class_names):
        if norm(c) not in found:
            print(f"  WARNING: class '{c}' not found in {root}")
            continue
        p = list_images(os.path.join(root, found[norm(c)]))
        if max_per_class and len(p) > max_per_class:
            p = sorted(rng.choice(p, max_per_class, replace=False).tolist())
        paths += p
        labels += [i] * len(p)
    return paths, np.array(labels, int)


def prompt_name(c):
    """Folder name -> words for CLIP, e.g. '001.ak47' -> 'ak47', 'fighter-jet' -> 'fighter jet'."""
    c = re.sub(r"^\d+[._\-\s]*", "", c)
    c = re.sub(r"-\d+$", "", c)
    return re.sub(r"[_\-]+", " ", c).strip()


# ============================================================================ features
def extract(paths, model_name, device, batch, workers):
    import torch
    from torch.utils.data import DataLoader, Dataset
    import torchvision.transforms as T

    if model_name == "inception":
        import torchvision
        net = torchvision.models.inception_v3(weights=torchvision.models.Inception_V3_Weights.IMAGENET1K_V1,
                                              aux_logits=True)
        net.fc = torch.nn.Identity()
        size = 299
    else:
        import timm
        net = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=True, num_classes=0, img_size=224)
        size = 224
    net.eval().to(device)
    tf = T.Compose([T.Resize(size, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(size), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    class DS(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            return tf(Image.open(paths[i]).convert("RGB"))

    out = []
    with torch.no_grad():
        for x in DataLoader(DS(), batch_size=batch, num_workers=workers):
            with torch.autocast(device_type=device.split(":")[0], dtype=torch.float16, enabled=device.startswith("cuda")):
                f = net(x.to(device))
            out.append(f.float().cpu().numpy())
    return np.concatenate(out)


def clip_features(paths, texts, device, batch, workers):
    """Image and text embeddings from CLIP ViT-B/32 (open_clip, else transformers). None if unavailable."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    try:
        import open_clip
        model, _, prep = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        tok = open_clip.get_tokenizer("ViT-B-32")
        model.eval().to(device)
        enc_img = lambda x: model.encode_image(x)
        with torch.no_grad():
            t = model.encode_text(tok(texts).to(device)).float()
    except Exception:
        try:
            from transformers import CLIPModel, CLIPProcessor
            model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval().to(device)
            proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            prep = lambda im: proc(images=im, return_tensors="pt")["pixel_values"][0]
            enc_img = lambda x: model.get_image_features(pixel_values=x)
            with torch.no_grad():
                t = model.get_text_features(**proc(text=texts, return_tensors="pt", padding=True).to(device)).float()
        except Exception as e:
            print(f"  CLIP not available ({type(e).__name__}); CLIP measures skipped.")
            return None, None

    class DS(Dataset):
        def __len__(self):
            return len(paths)

        def __getitem__(self, i):
            return prep(Image.open(paths[i]).convert("RGB"))

    out = []
    with torch.no_grad():
        for x in DataLoader(DS(), batch_size=batch, num_workers=workers):
            out.append(enc_img(x.to(device)).float().cpu().numpy())
    return np.concatenate(out), t.cpu().numpy()


# ============================================================================ measures
def l2n(a):
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def fid(x, y):
    mu1, mu2 = x.mean(0), y.mean(0)
    s1, s2 = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    if isinstance(covmean, tuple):          # older SciPy versions return (sqrtm, error)
        covmean = covmean[0]
    covmean = np.real(covmean)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def kid(x, y):
    """Unbiased MMD^2 with cubic polynomial kernel, x 1000."""
    d = x.shape[1]
    kxx = (x @ x.T / d + 1) ** 3
    kyy = (y @ y.T / d + 1) ** 3
    kxy = (x @ y.T / d + 1) ** 3
    m, n = len(x), len(y)
    mmd = ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1))
           - 2 * kxy.mean())
    return 1000 * float(mmd)


def pdist(a, b):
    d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.maximum(d, 0))


def prdc(real, fake, k=K_NN):
    """Precision, recall, density, coverage (Naeem et al. 2020)."""
    k_r = min(k, len(real) - 1)
    k_f = min(k, len(fake) - 1)
    drr = pdist(real, real)
    dff = pdist(fake, fake)
    drf = pdist(real, fake)                                        # real x fake
    r_real = np.sort(drr, axis=1)[:, k_r]                          # column 0 is the point itself
    r_fake = np.sort(dff, axis=1)[:, k_f]
    inside = drf <= r_real[:, None]                                # real ball j contains fake i
    return {"precision": float(inside.any(0).mean()),
            "recall": float((drf <= r_fake[None, :]).any(1).mean()),
            "density": float(inside.sum(0).mean() / k_r),
            "coverage": float((drf.min(1) <= r_real).mean())}


def diversity(f):
    if len(f) < 2:
        return np.nan
    s = f @ f.T
    n = len(f)
    return float(1 - (s.sum() - np.trace(s)) / (n * (n - 1)))


def nn_cos_dist(query, ref):
    return 1 - (query @ ref.T).max(1)


def image_stats(path):
    im = Image.open(path).convert("RGB")
    im.thumbnail((256, 256))
    a = np.asarray(im, dtype=np.float32)
    g = a @ np.array([0.299, 0.587, 0.114], np.float32)
    lap = (-4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:])
    rg = a[..., 0] - a[..., 1]
    yb = 0.5 * (a[..., 0] + a[..., 1]) - a[..., 2]
    colourful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    return lap.var(), g.mean(), g.std(), colourful


def spear(x, y):
    x, y = np.round(np.asarray(x, float), 9), np.round(np.asarray(y, float), 9)
    ok = ~(np.isnan(x) | np.isnan(y))
    if ok.sum() < 4:
        return np.nan, np.nan
    r = spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue)


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="all", help="caltech44, intel5 or all (default: both)")
    ap.add_argument("--data_root", default=None, help="only needed to override the folder in TASKS")
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--real_dir", default="RealAll")
    ap.add_argument("--syn_dir", default="AllSyn")
    ap.add_argument("--val_dir", default="Val")
    ap.add_argument("--per_class_csv", default=None)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max_per_class", type=int, default=0, help="0 = use all images")
    ap.add_argument("--no_clip", action="store_true")
    a = ap.parse_args()
    tasks = list(TASKS) if a.task == "all" else [a.task]
    for t in tasks:
        b = argparse.Namespace(**vars(a))
        b.task = t
        if t in TASKS:
            b.data_root = a.data_root or TASKS[t]["data_root"]
            b.per_class_csv = a.per_class_csv or TASKS[t]["per_class_csv"]
        if not b.data_root or not os.path.isdir(b.data_root):
            sys.exit(f"Data folder not found for {t}: {b.data_root}")
        run_task(b)
        print()


def run_task(a):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = os.path.join(a.out, a.task)
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    val_root = os.path.join(a.data_root, a.val_dir)
    classes = class_folders(val_root)
    print(f"Task {a.task}: {len(classes)} classes, device {device}")

    sets = {}
    for key, d in [("real", a.real_dir), ("syn", a.syn_dir), ("val", a.val_dir)]:
        p, l = collect(os.path.join(a.data_root, d), classes, a.max_per_class)
        sets[key] = (p, l)
        print(f"  {key:<4} {d:<8} {len(p):>6} images")

    # ---- features (cached) ----
    feats = {}
    for fname in ["inception", "dinov2"]:
        cache = os.path.join(out, f"features_{fname}.npz")
        if os.path.exists(cache):
            z = np.load(cache)
            if all(len(z[k]) == len(sets[k][0]) for k in sets):
                feats[fname] = {k: z[k] for k in sets}
                print(f"  {fname}: loaded from cache")
                continue
        print(f"  extracting {fname} features ...", flush=True)
        feats[fname] = {k: extract(sets[k][0], fname, device, a.batch, a.workers) for k in sets}
        np.savez_compressed(cache, **feats[fname])
    clip_ok = False
    if not a.no_clip:
        cache = os.path.join(out, "features_clip.npz")
        texts = [f"a photo of a {prompt_name(c)}" for c in classes]
        if os.path.exists(cache):
            z = np.load(cache)
            clipf, clipt, clip_ok = {k: z[k] for k in sets}, z["text"], True
        else:
            print("  extracting CLIP features ...", flush=True)
            clipf, clipt = {}, None
            for k in sets:
                f, t = clip_features(sets[k][0], texts, device, a.batch, a.workers)
                if f is None:
                    break
                clipf[k], clipt = f, t
            else:
                clip_ok = True
                np.savez_compressed(cache, text=clipt, **clipf)

    # ---- low-level statistics ----
    stats = {}
    for k in sets:
        cache = os.path.join(out, f"imagestats_{k}.npy")
        if os.path.exists(cache) and len(np.load(cache)) == len(sets[k][0]):
            stats[k] = np.load(cache)
        else:
            print(f"  image statistics: {k} ...", flush=True)
            stats[k] = np.array([image_stats(p) for p in sets[k][0]])
            np.save(cache, stats[k])

    inc = feats["inception"]
    dno = {k: l2n(v) for k, v in feats["dinov2"].items()}
    if clip_ok:
        cimg = {k: l2n(v) for k, v in clipf.items()}
        ctxt = l2n(clipt)

    # ---- per class ----
    rows = []
    for ci, c in enumerate(classes):
        m = {k: sets[k][1] == ci for k in sets}
        if min(m[k].sum() for k in sets) < 3:
            continue
        r = {"class": c, "n_real": int(m["real"].sum()), "n_syn": int(m["syn"].sum()), "n_val": int(m["val"].sum())}
        X, Y, V = (inc[k][m[k]] for k in ("real", "syn", "val"))
        r["KID_incep_syn"] = kid(X, Y)
        r["KID_incep_val"] = kid(X, V)
        Xd, Yd, Vd = (dno[k][m[k]] for k in ("real", "syn", "val"))
        r["KID_dino_syn"] = kid(Xd, Yd)
        r["KID_dino_val"] = kid(Xd, Vd)
        for k_, F in [("syn", Yd), ("val", Vd)]:
            for mk, mv in prdc(Xd, F).items():
                r[f"{mk}_{k_}"] = mv
        r["diversity_real"] = diversity(Xd)
        r["diversity_syn"] = diversity(Yd)
        r["diversity_val"] = diversity(Vd)
        r["diversity_ratio_syn_real"] = r["diversity_syn"] / r["diversity_real"]
        nn_s, nn_v = nn_cos_dist(Yd, Xd), nn_cos_dist(Vd, Xd)
        r["nn_dist_syn_to_real_median"] = float(np.median(nn_s))
        r["nn_dist_val_to_real_median"] = float(np.median(nn_v))
        r["novelty_ratio_syn_val"] = r["nn_dist_syn_to_real_median"] / r["nn_dist_val_to_real_median"]
        r["duplicate_rate_syn"] = float((1 - nn_s >= DUP_SIM).mean())
        r["duplicate_rate_val"] = float((1 - nn_v >= DUP_SIM).mean())
        if clip_ok:
            for k_ in ("real", "syn", "val"):
                sims = cimg[k_][m[k_]] @ ctxt.T
                r[f"clip_score_{k_}"] = float(100 * sims[:, ci].mean())
                r[f"clip_zeroshot_acc_{k_}"] = float(100 * (sims.argmax(1) == ci).mean())
        for j, nm in enumerate(["sharpness", "brightness", "contrast", "colourfulness"]):
            r[f"{nm}_real"] = float(np.median(stats["real"][m["real"], j]))
            r[f"{nm}_syn"] = float(np.median(stats["syn"][m["syn"], j]))
        rows.append(r)
    pc = pd.DataFrame(rows)
    pc.to_csv(os.path.join(out, "per_class_image_quality.csv"), index=False)

    # ---- whole task ----
    W = {"task": a.task, "classes": len(classes),
         "n_real": len(sets["real"][0]), "n_syn": len(sets["syn"][0]), "n_val": len(sets["val"][0]),
         "FID_incep_syn_vs_real": fid(inc["real"], inc["syn"]),
         "FID_incep_val_vs_real": fid(inc["real"], inc["val"]),
         "FD_dino_syn_vs_real": fid(dno["real"], dno["syn"]),
         "FD_dino_val_vs_real": fid(dno["real"], dno["val"])}
    for col in pc.columns[4:]:
        W[f"mean_class_{col}"] = float(pc[col].mean())
    if clip_ok:
        for k_ in ("real", "syn", "val"):
            sims = cimg[k_] @ ctxt.T
            W[f"clip_zeroshot_acc_{k_}_all"] = float(100 * (sims.argmax(1) == sets[k_][1]).mean())
    W["note_FID"] = ("FID needs many images; with fewer than ~2,000 images per set it is biased upwards, so compare "
                     "syn-vs-real only with the val-vs-real reference of the same task.")
    json.dump(W, open(os.path.join(out, "task_image_quality.json"), "w"), indent=1)

    # ---- correlations with the paper's class results ----
    corr = None
    if a.per_class_csv and os.path.exists(a.per_class_csv):
        res = pd.read_csv(a.per_class_csv, index_col=0)
        res.index = [norm(i) for i in res.index]
        pc["_k"] = [norm(c) for c in pc["class"]]
        mrg = pc.merge(res, left_on="_k", right_index=True, how="inner")
        targets = [t for t in ["100S", "contribution_25", "contribution_50", "contribution_75",
                               "replacement_25", "replacement_50", "replacement_75"] if t in mrg]
        measures = ["KID_dino_syn", "KID_incep_syn", "precision_syn", "density_syn", "coverage_syn", "recall_syn",
                    "diversity_ratio_syn_real", "novelty_ratio_syn_val", "duplicate_rate_syn"]
        if clip_ok:
            measures += ["clip_score_syn", "clip_zeroshot_acc_syn"]
        corr = []
        for ms in measures:
            for t in targets:
                rho, p = spear(mrg[ms], mrg[t])
                corr.append({"measure": ms, "class_result": t, "spearman_rho": rho, "p": p, "n_classes": len(mrg)})
        corr = pd.DataFrame(corr)
        corr.to_csv(os.path.join(out, "correlations_with_class_results.csv"), index=False)
        pc.drop(columns="_k", inplace=True)

    # ---- report ----
    L = [f"Image quality of the synthetic pool: {a.task}", "=" * 72,
         f"images: real train {W['n_real']}, synthetic {W['n_syn']}, real validation {W['n_val']}; "
         f"{len(pc)} classes analysed; runtime {(time.time()-t0)/60:.1f} min", "",
         "Whole task (synthetic vs real train | reference: real validation vs real train)",
         f"  FID (Inception)        {W['FID_incep_syn_vs_real']:8.2f} | {W['FID_incep_val_vs_real']:8.2f}",
         f"  FD  (DINOv2)           {W['FD_dino_syn_vs_real']:8.3f} | {W['FD_dino_val_vs_real']:8.3f}", "",
         "Mean over classes (synthetic | real validation reference)"]
    for nm, s_, v_ in [("KID x1000 (Inception)", "KID_incep_syn", "KID_incep_val"),
                       ("KID x1000 (DINOv2)", "KID_dino_syn", "KID_dino_val"),
                       ("precision", "precision_syn", "precision_val"), ("recall", "recall_syn", "recall_val"),
                       ("density", "density_syn", "density_val"), ("coverage", "coverage_syn", "coverage_val"),
                       ("diversity (1-cos)", "diversity_syn", "diversity_val"),
                       ("nearest-real distance", "nn_dist_syn_to_real_median", "nn_dist_val_to_real_median"),
                       ("near-duplicate rate", "duplicate_rate_syn", "duplicate_rate_val")]:
        L.append(f"  {nm:<24}{pc[s_].mean():9.3f} | {pc[v_].mean():9.3f}")
    L.append(f"  diversity ratio synthetic / real train: {pc['diversity_ratio_syn_real'].mean():.3f} "
             f"(range {pc['diversity_ratio_syn_real'].min():.3f}-{pc['diversity_ratio_syn_real'].max():.3f})")
    if clip_ok:
        L.append(f"  CLIP score              {pc['clip_score_syn'].mean():9.2f} | {pc['clip_score_val'].mean():9.2f} "
                 f"(real train {pc['clip_score_real'].mean():.2f})")
        L.append(f"  CLIP zero-shot acc. %   {W['clip_zeroshot_acc_syn_all']:9.2f} | {W['clip_zeroshot_acc_val_all']:9.2f} "
                 f"(real train {W['clip_zeroshot_acc_real_all']:.2f})")
    L.append("  low-level (median, synthetic | real train): " + ", ".join(
        f"{nm} {pc[f'{nm}_syn'].mean():.1f} | {pc[f'{nm}_real'].mean():.1f}"
        for nm in ["sharpness", "brightness", "contrast", "colourfulness"]))
    L += ["", "Classes with the lowest precision (least realistic synthetic images):",
          "  " + ", ".join(f"{r['class']} {r['precision_syn']:.2f}" for _, r in pc.nsmallest(5, "precision_syn").iterrows()),
          "Classes with the lowest coverage (synthetic images miss most of the real variety):",
          "  " + ", ".join(f"{r['class']} {r['coverage_syn']:.2f}" for _, r in pc.nsmallest(5, "coverage_syn").iterrows())]
    if corr is not None:
        L += ["", "Spearman correlation with the class results of the paper (p in brackets):"]
        piv = corr.pivot(index="measure", columns="class_result", values="spearman_rho")
        pp = corr.pivot(index="measure", columns="class_result", values="p")
        cols = list(piv.columns)
        L.append("  " + f"{'measure':<28}" + "".join(f"{c:>20}" for c in cols))
        for ms in piv.index:
            L.append("  " + f"{ms:<28}" + "".join(f"{piv.loc[ms, c]:>11.2f} ({pp.loc[ms, c]:.3f})" for c in cols))
    L += ["", "Reading guide: compare every synthetic number with the real-validation reference. Synthetic images",
          "that are realistic but redundant show high precision/density, coverage and recall below the reference,",
          "diversity ratio below 1 and a nearest-real distance below the validation reference."]
    rep = "\n".join(L)
    open(os.path.join(out, "image_quality_report.txt"), "w", encoding="utf-8").write(rep)
    print(rep)


if __name__ == "__main__":
    main()
