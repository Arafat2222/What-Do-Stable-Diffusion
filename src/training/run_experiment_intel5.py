r"""
FULL EXPERIMENT: real vs synthetic training data on Intel scenes (5 classes)
================================================================

Trains 5 models x 8 training sets (x seeds) and evaluates every run on the same
real validation set, then runs the complete statistical analysis.

Training sets (data/intel5):
    RealAll      100% real                    -> reference (baseline)
    Real75Syn25   75% real + 25% synthetic    -> replacement (fixed budget)
    Real50Syn50   50% real + 50% synthetic
    Real25Syn75   25% real + 75% synthetic
    Real75        75% real only               -> reduced-real controls
    Real50        50% real only                  (what happens if the removed
    Real25        25% real only                   real images are NOT replaced)
    AllSyn         0% real, synthetic only    -> synthetic-only reference
Validation: Val (real images only, never used for training)

Usage (Anaconda Prompt, env "synreal"):
    python src/training/run_experiment_intel5.py              # train everything, then analyse
    python src/training/run_experiment_intel5.py --stage train
    python src/training/run_experiment_intel5.py --stage analyze   # only the statistics/figures

Stopping and restarting is safe at any time (Ctrl+C, power cut, crash):
  - finished runs are skipped (their metrics.json exists);
  - an unfinished run continues from checkpoint_last.pth, saved after every
    epoch (model, optimizer, scheduler, history, best epoch, random states).

Output: outputs/intel5/Results
    00_run_info/                system / GPU info, config, image counts, log, errors
    01_RealAll_100R-0S/<Model>/seed42/    one folder per run (see train_one_run)
    ...
    08_AllSyn_0R-100S/<Model>/seed42/
    99_summary/                 all CSV tables + figures for the paper
"""

import os
import sys
import re
import json
import time
import math
import random
import argparse
import platform
import traceback
from datetime import datetime

import numpy as np
import pandas as pd

# =====================================================================
# 1. CONFIGURATION
# =====================================================================
DATA_ROOT = os.environ.get("INTEL5_ROOT", "data/intel5")
VAL_DIR = os.path.join(DATA_ROOT, "Val")
SAVE_ROOT = os.environ.get("INTEL5_ROOT", "data/intel5")
RESULTS = os.environ.get("INTEL5_RESULTS", "outputs/intel5/Results")

# (output folder name, training folder, real %, synthetic %, group)
SETTINGS = [
    ("01_RealAll_100R-0S",       "RealAll",     100,   0, "mixture"),
    ("02_Real75Syn25_75R-25S",   "Real75Syn25",  75,  25, "mixture"),
    ("03_Real50Syn50_50R-50S",   "Real50Syn50",  50,  50, "mixture"),
    ("04_Real25Syn75_25R-75S",   "Real25Syn75",  25,  75, "mixture"),
    ("05_Real75only_75R-0S",     "Real75",       75,   0, "real_only"),
    ("06_Real50only_50R-0S",     "Real50",       50,   0, "real_only"),
    ("07_Real25only_25R-0S",     "Real25",       25,   0, "real_only"),
    ("08_AllSyn_0R-100S",        "AllSyn",        0, 100, "syn_only"),
]
BASELINE = "RealAll"

# display name : (library, model id)   -- same five models as the paper
MODELS = {
    "EfficientNet-B0": ("torchvision", "efficientnet_b0"),
    "ConvNeXtV2-T":    ("timm", "convnextv2_tiny.fcmae_ft_in1k"),
    "InceptionNeXt-T": ("timm", "inception_next_tiny.sail_in1k"),
    "SwinV2-S":        ("timm", "swinv2_cr_small_224.sw_in1k"),
    "EVA-02-B":        ("timm", "eva02_base_patch14_224.mim_in22k"),
}

# One seed = one run per model and training set (40 runs).
# For a stronger paper use three seeds, e.g. [42, 123, 2026] (120 runs, ~3x time).
SEEDS = [42, 100]            # same two seeds as Caltech-44

# shared training configuration (identical for every run)
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 15
UNFREEZE_EPOCH = 5           # 1-5 head only, 6-15 last two blocks unfrozen
LR_HEAD = 1e-3
LR_BACKBONE = 1e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.4
PLATEAU_FACTOR = 0.5
PLATEAU_PATIENCE = 2
USE_AMP = True               # mixed precision: ~2x faster on RTX 4090, same for all runs
NUM_WORKERS = 0              # set 0 if the DataLoader hangs on Windows
SAVE_WEIGHTS = True          # best_model.pth per run (~0.02-0.35 GB each)
KEEP_CHECKPOINT = False      # delete checkpoint_last.pth when a run finishes (saves disk)
SHOW_BATCH_BAR = True        # live progress bar per epoch in the terminal
ALLOW_CPU = False            # stop if no GPU is found

# analysis
EQ_MARGINS = (1.0, 2.0)      # equivalence margins in accuracy points (TOST)
N_BOOT = 2000                # paired bootstrap resamples
ECE_BINS = 15
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

INFO_DIR = os.path.join(RESULTS, "00_run_info")
SUMMARY_DIR = os.path.join(RESULTS, "99_summary")


# =====================================================================
# 2. SMALL UTILITIES (no torch needed)
# =====================================================================
def log(msg):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    os.makedirs(INFO_DIR, exist_ok=True)
    with open(os.path.join(INFO_DIR, "train_log.txt"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def norm(name):
    """'001.AK-47' -> 'ak47' so folder names with small differences still match."""
    name = re.sub(r"^\d+[._\-\s]*", "", name.strip())
    return re.sub(r"[^a-z0-9]", "", name.lower())


def list_images(folder):
    return sorted(f for f in os.listdir(folder)
                  if os.path.splitext(f)[1].lower() in IMG_EXT
                  and os.path.isfile(os.path.join(folder, f)))


def class_folders(root):
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


def collect_samples(root, class_names):
    """List (path, label) using the class order of Val. Folders are matched by
    normalised name, so 'watch' in one folder and 'Watch' in another still agree."""
    found = {norm(d): d for d in class_folders(root)}
    samples, missing = [], []
    for idx, cname in enumerate(class_names):
        k = norm(cname)
        if k not in found:
            missing.append(cname)
            continue
        d = os.path.join(root, found[k])
        samples += [(os.path.join(d, f), idx) for f in list_images(d)]
    return samples, missing


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


def ece_score(probs, labels, n_bins=ECE_BINS):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return 100 * e


def _renorm(p):
    p = np.clip(p.astype(np.float64), 1e-7, 1)
    return p / p.sum(1, keepdims=True)


def compute_metrics(labels, probs, n_classes):
    """Every evaluation metric from the validation probabilities."""
    from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                                 balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score,
                                 log_loss, roc_auc_score, top_k_accuracy_score)
    probs = _renorm(probs)
    pred = probs.argmax(1)
    n = len(labels)
    k = int((pred == labels).sum())
    lo, hi = wilson(k, n)
    m = {
        "val_n": n, "val_correct": k,
        "accuracy": 100 * accuracy_score(labels, pred),
        "accuracy_ci95_lo": lo, "accuracy_ci95_hi": hi,
        "error_rate": 100 - 100 * accuracy_score(labels, pred),
        "top5_accuracy": 100 * top_k_accuracy_score(labels, probs, k=5, labels=range(n_classes)),
        "macro_precision": 100 * precision_score(labels, pred, average="macro", zero_division=0),
        "macro_recall": 100 * recall_score(labels, pred, average="macro", zero_division=0),
        "macro_f1": 100 * f1_score(labels, pred, average="macro", zero_division=0),
        "weighted_f1": 100 * f1_score(labels, pred, average="weighted", zero_division=0),
        "balanced_accuracy": 100 * balanced_accuracy_score(labels, pred),
        "mcc": 100 * matthews_corrcoef(labels, pred),
        "cohen_kappa": 100 * cohen_kappa_score(labels, pred),
        "log_loss": log_loss(labels, _renorm(probs), labels=range(n_classes)),
        "ece": ece_score(probs, labels),
        "mean_confidence": 100 * probs.max(1).mean(),
    }
    try:
        m["roc_auc_macro_ovr"] = 100 * roc_auc_score(labels, probs, multi_class="ovr",
                                                    average="macro", labels=range(n_classes))
    except Exception:
        m["roc_auc_macro_ovr"] = np.nan
    return m


# =====================================================================
# 3. GPU CHECK + PRE-FLIGHT (called from main)
# =====================================================================
def check_gpu():
    import torch
    info = {"python": sys.version.split()[0], "platform": platform.platform(),
            "torch": torch.__version__, "cuda_available": torch.cuda.is_available()}
    try:
        import timm, torchvision, sklearn
        info.update(timm=timm.__version__, torchvision=torchvision.__version__, sklearn=sklearn.__version__)
    except Exception:
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu_name=p.name, gpu_memory_GB=round(p.total_memory / 1024**3, 1),
                    cuda_version=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    gpu_count=torch.cuda.device_count())
        x = torch.randn(1024, 1024, device="cuda")
        torch.cuda.synchronize(); _ = (x @ x).sum().item()   # quick sanity test on the GPU
        info["gpu_test"] = "passed"
        log(f"GPU OK: {p.name} | {info['gpu_memory_GB']} GB | CUDA {torch.version.cuda} | torch {torch.__version__}")
    else:
        log("WARNING: no CUDA GPU found.")
        if not ALLOW_CPU:
            log("Stopping. Install the CUDA build of PyTorch or set ALLOW_CPU = True.")
            sys.exit(1)
    return info


def preflight(sys_info):
    os.makedirs(INFO_DIR, exist_ok=True)
    os.makedirs(SUMMARY_DIR, exist_ok=True)

    if not os.path.isdir(VAL_DIR):
        log(f"ERROR: validation folder not found: {VAL_DIR}"); sys.exit(1)
    class_names = class_folders(VAL_DIR)
    log(f"Validation: {len(class_names)} classes")

    counts = {"class": class_names}
    val_s, _ = collect_samples(VAL_DIR, class_names)
    counts["Val"] = np.bincount([l for _, l in val_s], minlength=len(class_names))
    ok_settings = []
    for out_name, folder, rp, sp, grp in SETTINGS:
        root = os.path.join(DATA_ROOT, folder)
        if not os.path.isdir(root):
            log(f"ERROR: training folder missing, setting skipped: {root}")
            continue
        s, missing = collect_samples(root, class_names)
        if missing:
            log(f"ERROR: {folder} has no folder for {missing} -> setting skipped")
            continue
        c = np.bincount([l for _, l in s], minlength=len(class_names))
        if (c == 0).any():
            log(f"ERROR: {folder} has empty classes {[class_names[i] for i in np.where(c == 0)[0]]} -> skipped")
            continue
        counts[folder] = c
        n_syn = sum(1 for p, _ in s if os.path.basename(p).startswith("syn_"))
        log(f"  {folder:12s}: {len(s):5d} images ({n_syn} with 'syn_' prefix)")
        ok_settings.append((out_name, folder, rp, sp, grp))

    df = pd.DataFrame(counts)
    tot = df.drop(columns="class").sum().to_frame().T
    tot.insert(0, "class", "TOTAL")
    pd.concat([df, tot]).to_csv(os.path.join(INFO_DIR, "image_counts_per_class.csv"), index=False)

    config = {k: v for k, v in globals().items()
              if k.isupper() and isinstance(v, (int, float, str, list, tuple, dict, bool))}
    config["started"] = datetime.now().isoformat(timespec="seconds")
    json.dump(config, open(os.path.join(INFO_DIR, "config.json"), "w"), indent=2, default=str)
    json.dump(sys_info, open(os.path.join(INFO_DIR, "system_info.json"), "w"), indent=2)

    # download all pretrained weights first, so a missing download fails now and not at 3 a.m.
    import timm
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    import torch
    for name, (lib, mid) in MODELS.items():
        try:
            m, _, _, _ = build_model(name, len(class_names), torch.device("cpu"))
            with torch.no_grad():
                out = m.eval()(torch.zeros(2, 3, IMG_SIZE, IMG_SIZE))
            assert out.shape == (2, len(class_names)), f"wrong output shape {tuple(out.shape)}"
            del m
            log(f"  weights + forward test OK: {name}")
        except Exception as e:
            log(f"ERROR: model {name} failed the test: {e}"); sys.exit(1)
    return class_names, ok_settings


# =====================================================================
# 4. DATA + MODEL (torch)
# =====================================================================
def make_torch_parts():
    """Defined inside a function so that --stage analyze works without torch."""
    import torch
    import torch.nn as nn
    from torch.utils.data import Dataset
    from PIL import Image

    class ImageListDataset(Dataset):
        def __init__(self, samples, transform):
            self.samples, self.transform = samples, transform
        def __len__(self):
            return len(self.samples)
        def __getitem__(self, i):
            p, y = self.samples[i]
            with Image.open(p) as im:
                img = im.convert("RGB")
            return self.transform(img), y

    class TimmClassifier(nn.Module):
        """timm backbone -> pooled pre-logit features -> Dropout + Linear head.

        Most timm models give pooled features with num_classes=0. InceptionNeXt has an
        MLP head (fc1 -> norm -> fc2); with num_classes=0 its fc2 has 0 outputs, so for
        such models the pretrained head is kept and its pre-logit output is used."""
        def __init__(self, model_id, n_classes):
            super().__init__()
            import timm
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self.backbone = timm.create_model(model_id, pretrained=True, num_classes=0)
            self.use_prelogits = False
            dim = self._feature_dim()
            if dim == 0:                                   # MLP head (InceptionNeXt)
                self.backbone = timm.create_model(model_id, pretrained=True)
                self.use_prelogits = True
                dim = self._feature_dim()
            self.feature_dim = dim
            self.classifier = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(dim, n_classes))

        def features(self, x):
            if self.use_prelogits:
                return self.backbone.forward_head(self.backbone.forward_features(x), pre_logits=True)
            return self.backbone(x)

        @torch.no_grad()
        def _feature_dim(self):
            was = self.backbone.training
            self.backbone.eval()
            d = self.features(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)).shape[-1]
            self.backbone.train(was)
            return d

        def forward(self, x):
            return self.classifier(self.features(x))

    return ImageListDataset, TimmClassifier


# Windows DataLoader workers must be able to pickle the dataset class,
# so it is created once at import time when torch is available.
try:
    ImageListDataset, TimmClassifier = make_torch_parts()
except ImportError:
    ImageListDataset = TimmClassifier = None


def build_model(model_name, n_classes, device):
    import torch.nn as nn
    import timm
    from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
    lib, mid = MODELS[model_name]
    if lib == "torchvision":
        w = EfficientNet_B0_Weights.DEFAULT
        model = efficientnet_b0(weights=w)
        model.classifier = nn.Sequential(nn.Dropout(DROPOUT),
                                         nn.Linear(model.classifier[1].in_features, n_classes))
        mean, std = list(w.transforms().mean), list(w.transforms().std)
        tail = [model.features[-2], model.features[-1]]
    else:
        model = TimmClassifier(mid, n_classes)
        cfg = timm.data.resolve_model_data_config(model.backbone)
        mean, std = list(cfg["mean"]), list(cfg["std"])
        bb = model.backbone
        blocks = [b for st in bb.stages for b in st.blocks] if hasattr(bb, "stages") else list(bb.blocks)
        tail = blocks[-2:]
        for nm in ["norm", "fc_norm"]:
            m = getattr(bb, nm, None)
            if isinstance(m, nn.Module) and any(True for _ in m.parameters()):
                tail.append(m)
        if hasattr(bb, "head") and isinstance(getattr(bb.head, "norm", None), nn.Module):
            tail.append(bb.head.norm)
    for p in model.parameters():
        p.requires_grad = False
    for p in model.classifier.parameters():
        p.requires_grad = True
    return model.to(device), tail, mean, std


def make_loaders(train_samples, val_samples, mean, std, seed):
    import torch
    from torch.utils.data import DataLoader
    from torchvision import transforms
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(), transforms.Normalize(mean, std)])
    g = torch.Generator(); g.manual_seed(seed)
    kw = dict(num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=NUM_WORKERS > 0)
    tl = DataLoader(ImageListDataset(train_samples, train_tf), batch_size=BATCH_SIZE,
                    shuffle=True, generator=g, **kw)
    vl = DataLoader(ImageListDataset(val_samples, val_tf), batch_size=BATCH_SIZE * 2,
                    shuffle=False, **kw)
    return tl, vl, g


def set_seed(seed):
    import torch
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# =====================================================================
# 5. ONE RUN
# =====================================================================
def train_one_run(setting, model_name, seed, class_names, val_samples, device):
    """
    Saves in Results/<setting>/<model>/seed<seed>/ :
      history.csv               per-epoch loss, accuracy, macro-F1, learning rates, time
      metrics.json              all final metrics at the best epoch
      per_class_metrics.csv     precision / recall / F1 / accuracy / support per class
      val_predictions.csv       one row per validation image (true, pred, confidence)
      val_probabilities.npy     full softmax matrix (for paired tests / calibration)
      confusion_matrix.csv      raw counts
      confusion_matrix.png, training_curves.png
      best_model.pth            (if SAVE_WEIGHTS)
      checkpoint_last.pth       resume point, deleted when the run finishes
    """
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from sklearn.metrics import f1_score, precision_recall_fscore_support, confusion_matrix
    from tqdm import tqdm

    out_name, folder, real_pct, syn_pct, group = setting
    run_dir = os.path.join(RESULTS, out_name, model_name, f"seed{seed}")
    if os.path.exists(os.path.join(run_dir, "metrics.json")):
        log(f"[skip] {out_name} | {model_name} | seed {seed} (already finished)")
        return
    os.makedirs(run_dir, exist_ok=True)
    n_classes = len(class_names)

    train_samples, _ = collect_samples(os.path.join(DATA_ROOT, folder), class_names)
    train_counts = np.bincount([l for _, l in train_samples], minlength=n_classes)
    n_syn = sum(1 for p, _ in train_samples if os.path.basename(p).startswith("syn_")) \
        if folder != "AllSyn" else len(train_samples)

    set_seed(seed)
    model, tail, mean, std = build_model(model_name, n_classes, device)
    tl, vl, gen = make_loaders(train_samples, val_samples, mean, std, seed)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"===== {out_name} | {model_name} | seed {seed} | train {len(train_samples)} imgs "
        f"({n_syn} synthetic) | {n_params/1e6:.1f} M params")

    cw = 1.0 / train_counts
    cw = cw / cw.sum() * n_classes                       # normalised inverse-frequency weights
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32, device=device))
    amp_on = USE_AMP and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on)

    def make_opt(phase2):
        if phase2:
            for m in tail:
                for p in m.parameters():
                    p.requires_grad = True
            tail_params = [p for m in tail for p in m.parameters()]
            opt = optim.Adam([{"params": tail_params, "lr": LR_BACKBONE},
                              {"params": model.classifier.parameters(), "lr": LR_HEAD}],
                             weight_decay=WEIGHT_DECAY)
        else:
            opt = optim.Adam(model.classifier.parameters(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
        sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=PLATEAU_FACTOR,
                                                   patience=PLATEAU_PATIENCE)
        return opt, sch

    optimizer, scheduler = make_opt(False)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    # ---- resume from checkpoint if this run was interrupted ----
    ckpt_path = os.path.join(run_dir, "checkpoint_last.pth")
    hist, best = [], {"acc": -1.0}
    start_epoch, prev_minutes = 1, 0.0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)   # RNG states must stay on CPU
        model.load_state_dict(ck["model"])
        if ck["epoch"] > UNFREEZE_EPOCH:
            optimizer, scheduler = make_opt(True)
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        hist, best = ck["hist"], ck["best"]
        gen.set_state(ck["loader_rng"])
        random.setstate(ck["py_rng"]); np.random.set_state(ck["np_rng"])
        torch.set_rng_state(ck["torch_rng"])
        if device.type == "cuda" and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng"])
        start_epoch, prev_minutes = ck["epoch"] + 1, ck.get("minutes", 0.0)
        log(f"  RESUMING from checkpoint: epoch {ck['epoch']} done, best so far "
            f"{best['acc']:.2f}% (epoch {best.get('epoch')})")

    t_start = time.time()
    for epoch in range(start_epoch, EPOCHS + 1):
        t_ep = time.time()
        if epoch == UNFREEZE_EPOCH + 1:
            optimizer, scheduler = make_opt(True)
            n_tail = sum(p.numel() for m in tail for p in m.parameters())
            log(f"  epoch {epoch}: last two blocks unfrozen ({n_tail/1e6:.2f} M params)")

        # ---- train ----
        model.train()
        tr_loss, tr_correct, tr_n = 0.0, 0, 0
        bar = tqdm(tl, desc=f"  ep {epoch:2d}/{EPOCHS} train", leave=False, ncols=110,
                   disable=not SHOW_BATCH_BAR)
        for x, y in bar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_on):
                out = model(x)
                loss = criterion(out, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            tr_loss += loss.item() * y.size(0)
            tr_correct += (out.argmax(1) == y).sum().item()
            tr_n += y.size(0)
            bar.set_postfix(loss=f"{tr_loss/tr_n:.4f}", acc=f"{100*tr_correct/tr_n:.2f}%")

        # ---- validate ----
        model.eval()
        va_loss, probs_l, labels_l = 0.0, [], []
        with torch.no_grad():
            for x, y in tqdm(vl, desc=f"  ep {epoch:2d}/{EPOCHS} val  ", leave=False, ncols=110,
                             disable=not SHOW_BATCH_BAR):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_on):
                    out = model(x)
                    loss = criterion(out, y)
                va_loss += loss.item() * y.size(0)
                probs_l.append(torch.softmax(out.float(), 1).cpu().numpy())
                labels_l.append(y.cpu().numpy())
        probs = np.concatenate(probs_l); labels = np.concatenate(labels_l)
        pred = probs.argmax(1)
        va_acc = 100 * (pred == labels).mean()
        va_f1 = 100 * f1_score(labels, pred, average="macro", zero_division=0)
        scheduler.step(va_acc)

        row = {"epoch": epoch, "phase": "head_only" if epoch <= UNFREEZE_EPOCH else "last2_unfrozen",
               "lr_backbone": optimizer.param_groups[0]["lr"] if epoch > UNFREEZE_EPOCH else 0.0,
               "lr_head": optimizer.param_groups[-1]["lr"],
               "train_loss": tr_loss / tr_n, "train_acc": 100 * tr_correct / tr_n,
               "val_loss": va_loss / len(labels), "val_acc": va_acc, "val_macro_f1": va_f1,
               "epoch_seconds": round(time.time() - t_ep, 1)}
        hist.append(row)
        flag = ""
        if va_acc > best["acc"]:
            best = {"acc": va_acc, "epoch": epoch, "probs": probs, "labels": labels, "row": row}
            if SAVE_WEIGHTS:
                torch.save(model.state_dict(), os.path.join(run_dir, "best_model.pth"))
            flag = "  <- best"
        elapsed = (time.time() - t_start) / 60
        eta = elapsed / (epoch - start_epoch + 1) * (EPOCHS - epoch)
        log(f"  ep {epoch:2d}/{EPOCHS} | train {row['train_loss']:.4f}/{row['train_acc']:.2f}% | "
            f"val {row['val_loss']:.4f}/{va_acc:.2f}% F1 {va_f1:.2f} | lr {row['lr_head']:.1e} | "
            f"{row['epoch_seconds']}s | run ETA {eta:.1f} min{flag}")

        # ---- checkpoint after every epoch (written safely: temp file, then rename) ----
        ck = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
              "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
              "hist": hist, "best": best, "loader_rng": gen.get_state(),
              "py_rng": random.getstate(), "np_rng": np.random.get_state(),
              "torch_rng": torch.get_rng_state(),
              "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
              "minutes": prev_minutes + (time.time() - t_start) / 60}
        torch.save(ck, ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)

    minutes = prev_minutes + (time.time() - t_start) / 60
    probs, labels = best["probs"], best["labels"]
    pred = probs.argmax(1)

    # ---- metrics ----
    m = {"setting": out_name, "train_folder": folder, "group": group,
         "real_pct": real_pct, "syn_pct": syn_pct, "model": model_name, "seed": seed,
         "n_train": len(train_samples), "n_train_synthetic": n_syn,
         "params_M": round(n_params / 1e6, 2),
         "best_epoch": best["epoch"],
         "train_acc_at_best": best["row"]["train_acc"], "train_loss_at_best": best["row"]["train_loss"],
         "val_loss_at_best": best["row"]["val_loss"],
         "final_epoch_val_acc": hist[-1]["val_acc"]}
    m.update(compute_metrics(labels, probs, n_classes))
    m["generalisation_gap"] = m["train_acc_at_best"] - m["accuracy"]
    m["train_minutes"] = round(minutes, 1)
    m["peak_gpu_memory_GB"] = round(torch.cuda.max_memory_allocated() / 1024**3, 2) if device.type == "cuda" else 0

    # ---- files ----
    pd.DataFrame(hist).to_csv(os.path.join(run_dir, "history.csv"), index=False)
    np.save(os.path.join(run_dir, "val_probabilities.npy"), probs.astype(np.float32))
    pd.DataFrame({"file": [os.path.relpath(p, VAL_DIR) for p, _ in val_samples],
                  "true_idx": labels, "true": [class_names[i] for i in labels],
                  "pred_idx": pred, "pred": [class_names[i] for i in pred],
                  "correct": (pred == labels).astype(int),
                  "confidence": probs.max(1), "prob_true_class": probs[np.arange(len(labels)), labels],
                  "top5_hit": [int(l in np.argsort(-p)[:5]) for p, l in zip(probs, labels)]}
                 ).to_csv(os.path.join(run_dir, "val_predictions.csv"), index=False)
    pr, rc, f1, sup = precision_recall_fscore_support(labels, pred, labels=range(n_classes), zero_division=0)
    cm = confusion_matrix(labels, pred, labels=range(n_classes))
    pd.DataFrame({"class": class_names, "n_train": train_counts, "support_val": sup,
                  "correct": np.diag(cm), "accuracy": 100 * np.diag(cm) / np.maximum(sup, 1),
                  "precision": 100 * pr, "recall": 100 * rc, "f1": 100 * f1}
                 ).to_csv(os.path.join(run_dir, "per_class_metrics.csv"), index=False)
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(os.path.join(run_dir, "confusion_matrix.csv"))
    json.dump(m, open(os.path.join(run_dir, "metrics.json"), "w"), indent=2, default=float)
    save_run_plots(hist, cm, class_names, run_dir, f"{model_name} | {folder} | seed {seed}")
    if not KEEP_CHECKPOINT and os.path.exists(ckpt_path):
        os.remove(ckpt_path)

    log(f"  DONE {out_name} | {model_name}: acc {m['accuracy']:.2f}% [{m['accuracy_ci95_lo']:.2f}, "
        f"{m['accuracy_ci95_hi']:.2f}] | macro-F1 {m['macro_f1']:.2f} | MCC {m['mcc']:.2f} | "
        f"best ep {m['best_epoch']} | {minutes:.1f} min")

    del model, optimizer, tl, vl
    import gc; gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def save_run_plots(hist, cm, class_names, run_dir, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    h = pd.DataFrame(hist)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for a, (tr, va, lab) in zip(ax, [("train_loss", "val_loss", "Loss"), ("train_acc", "val_acc", "Accuracy (%)")]):
        a.plot(h["epoch"], h[tr], "o-", ms=3, label="Train")
        a.plot(h["epoch"], h[va], "o-", ms=3, label="Validation")
        a.axvline(UNFREEZE_EPOCH + 0.5, color="grey", ls="--", lw=0.8)
        a.set_xlabel("Epoch"); a.set_ylabel(lab); a.grid(alpha=0.3); a.legend()
    fig.suptitle(title); fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "training_curves.png"), dpi=200); plt.close(fig)

    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names))); ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=90, fontsize=7); ax.set_yticklabels(class_names, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title + " (row-normalised)")
    fig.colorbar(im, fraction=0.04); fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "confusion_matrix.png"), dpi=200); plt.close(fig)


# =====================================================================
# 6. ANALYSIS (all tables + figures for the paper)
# =====================================================================
def load_runs():
    rows, hists, pcs = [], [], []
    for out_name, *_ in SETTINGS:
        for model_name in MODELS:
            for seed in SEEDS:
                d = os.path.join(RESULTS, out_name, model_name, f"seed{seed}")
                f = os.path.join(d, "metrics.json")
                if not os.path.exists(f):
                    continue
                m = json.load(open(f)); m["run_dir"] = d
                rows.append(m)
                h = pd.read_csv(os.path.join(d, "history.csv"))
                h.insert(0, "seed", seed); h.insert(0, "model", model_name); h.insert(0, "train_folder", m["train_folder"])
                hists.append(h)
                p = pd.read_csv(os.path.join(d, "per_class_metrics.csv"))
                p.insert(0, "seed", seed); p.insert(0, "model", model_name); p.insert(0, "train_folder", m["train_folder"])
                pcs.append(p)
    if not rows:
        return None, None, None
    return pd.DataFrame(rows), pd.concat(hists, ignore_index=True), pd.concat(pcs, ignore_index=True)


def correct_vector(run_dir):
    return pd.read_csv(os.path.join(run_dir, "val_predictions.csv"))["correct"].values.astype(float)


def paired_compare(ca, cb, rng):
    """A vs B on the same validation images. Returns diff (A-B, points), bootstrap CIs,
    exact McNemar p and TOST equivalence decisions."""
    from scipy.stats import binomtest
    n = len(ca)
    diff = 100 * (ca.mean() - cb.mean())
    idx = rng.integers(0, n, size=(N_BOOT, n))
    boot = 100 * (ca[idx].mean(1) - cb[idx].mean(1))
    b = int(((ca == 1) & (cb == 0)).sum())    # A right, B wrong
    c = int(((ca == 0) & (cb == 1)).sum())    # A wrong, B right
    p = 1.0 if b + c == 0 else binomtest(min(b, c), b + c, 0.5).pvalue
    lo90, hi90 = np.percentile(boot, [5, 95])
    lo95, hi95 = np.percentile(boot, [2.5, 97.5])
    r = {"diff_points": diff, "ci95_lo": lo95, "ci95_hi": hi95, "ci90_lo": lo90, "ci90_hi": hi90,
         "only_A_correct": b, "only_B_correct": c, "mcnemar_exact_p": p}
    for d in EQ_MARGINS:
        r[f"equivalent_within_{d:g}pt"] = bool(lo90 > -d and hi90 < d)
    return r


def holm(pvals):
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for i, k in enumerate(order):
        run = max(run, (m - i) * p[k]); adj[k] = min(run, 1.0)
    return adj


def analyze():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import linregress, spearmanr

    os.makedirs(SUMMARY_DIR, exist_ok=True)
    df, hist, pc = load_runs()
    if df is None:
        log("No finished runs found - nothing to analyse."); return
    log(f"Analysing {len(df)} finished runs")
    rng = np.random.default_rng(0)
    S = os.path.join

    # ---- 1. all runs, all metrics ----
    first = ["setting", "train_folder", "group", "real_pct", "syn_pct", "model", "seed", "n_train",
             "n_train_synthetic", "accuracy", "accuracy_ci95_lo", "accuracy_ci95_hi", "top5_accuracy",
             "macro_f1", "weighted_f1", "macro_precision", "macro_recall", "balanced_accuracy", "mcc",
             "cohen_kappa", "roc_auc_macro_ovr", "log_loss", "ece", "mean_confidence",
             "best_epoch", "train_acc_at_best", "generalisation_gap", "train_minutes", "peak_gpu_memory_GB"]
    cols = [c for c in first if c in df.columns] + [c for c in df.columns if c not in first and c != "run_dir"]
    df[cols].to_csv(S(SUMMARY_DIR, "01_all_runs_all_metrics.csv"), index=False)
    hist.to_csv(S(SUMMARY_DIR, "02_all_runs_training_history.csv"), index=False)
    pc.to_csv(S(SUMMARY_DIR, "03_all_runs_per_class_metrics.csv"), index=False)

    # ---- 2. wide accuracy table (models x training sets), mean over seeds ----
    order = [f for _, f, *_ in SETTINGS]
    for metric in ["accuracy", "macro_f1", "mcc", "balanced_accuracy"]:
        w = df.pivot_table(index="model", columns="train_folder", values=metric, aggfunc="mean")
        w = w.reindex(index=[m for m in MODELS if m in w.index], columns=[o for o in order if o in w.columns])
        w.round(2).to_csv(S(SUMMARY_DIR, f"04_table_{metric}_model_x_trainset.csv"))

    # ---- 3. seed aggregate (mean +- sd) ----
    agg = df.groupby(["train_folder", "model"]).agg(
        n_seeds=("seed", "nunique"), acc_mean=("accuracy", "mean"), acc_sd=("accuracy", "std"),
        f1_mean=("macro_f1", "mean"), f1_sd=("macro_f1", "std"),
        mcc_mean=("mcc", "mean"), mcc_sd=("mcc", "std")).reset_index()
    agg.to_csv(S(SUMMARY_DIR, "05_seed_mean_sd.csv"), index=False)

    # ---- 4. retention + paired tests vs RealAll (same model, same seed) ----
    base = df[df.train_folder == BASELINE].set_index(["model", "seed"])
    rows = []
    for _, r in df[df.train_folder != BASELINE].iterrows():
        key = (r.model, r.seed)
        if key not in base.index:
            continue
        b = base.loc[key]
        res = paired_compare(correct_vector(r.run_dir), correct_vector(b.run_dir), rng)
        rows.append({"train_folder": r.train_folder, "group": r.group, "real_pct": r.real_pct,
                     "syn_pct": r.syn_pct, "model": r.model, "seed": r.seed,
                     "acc": r.accuracy, "acc_RealAll": b.accuracy,
                     "retention_pct": 100 * r.accuracy / b.accuracy,
                     "error_ratio": (100 - r.accuracy) / max(100 - b.accuracy, 1e-9),
                     "macro_f1_diff": r.macro_f1 - b.macro_f1, **res})
    vs = pd.DataFrame(rows)
    if len(vs):
        vs["mcnemar_p_holm"] = holm(vs["mcnemar_exact_p"])
        vs.to_csv(S(SUMMARY_DIR, "06_retention_and_paired_tests_vs_RealAll.csv"), index=False)

    # ---- 5. value of the synthetic images: mixture vs the same real subset alone ----
    pairs = [("Real75Syn25", "Real75"), ("Real50Syn50", "Real50"), ("Real25Syn75", "Real25")]
    rows = []
    idx = df.set_index(["train_folder", "model", "seed"])
    for mix, real in pairs:
        for model in MODELS:
            for seed in SEEDS:
                if (mix, model, seed) in idx.index and (real, model, seed) in idx.index:
                    a, b = idx.loc[(mix, model, seed)], idx.loc[(real, model, seed)]
                    res = paired_compare(correct_vector(a.run_dir), correct_vector(b.run_dir), rng)
                    rows.append({"mixture": mix, "real_only": real, "model": model, "seed": seed,
                                 "acc_mixture": a.accuracy, "acc_real_only": b.accuracy,
                                 "gain_from_synthetic_points": res["diff_points"],
                                 "macro_f1_gain": a.macro_f1 - b.macro_f1,
                                 **{k: v for k, v in res.items() if k != "diff_points"}})
    av = pd.DataFrame(rows)
    if len(av):
        av["mcnemar_p_holm"] = holm(av["mcnemar_exact_p"])
        av.to_csv(S(SUMMARY_DIR, "07_synthetic_added_value_mixture_vs_realonly.csv"), index=False)

    # ---- 6. slopes: accuracy vs synthetic share (mixtures) and vs real share (real-only) ----
    rows = []
    for model in MODELS:
        for seed in SEEDS:
            d = df[(df.model == model) & (df.seed == seed)]
            mix = d[d.group.isin(["mixture"])]
            ro = d[(d.group == "real_only") | (d.train_folder == BASELINE)]
            for name, sub, x in [("replace_with_synthetic", mix, "syn_pct"), ("remove_real_only", ro, "real_pct")]:
                if len(sub) >= 3:
                    lr_ = linregress(sub[x], sub.accuracy)
                    slope = lr_.slope * 25 * (-1 if name == "remove_real_only" else 1)
                    rows.append({"model": model, "seed": seed, "curve": name,
                                 "slope_points_per_25pct": slope, "r2": lr_.rvalue ** 2,
                                 "p_value": lr_.pvalue, "n_points": len(sub)})
    sl = pd.DataFrame(rows)
    if len(sl):
        sl.to_csv(S(SUMMARY_DIR, "08_slopes_accuracy_per_25pct.csv"), index=False)

    # ---- 7. per-class change vs RealAll (mean over models and seeds) ----
    pb = pc[pc.train_folder == BASELINE][["model", "seed", "class", "accuracy"]].rename(columns={"accuracy": "acc_RealAll"})
    pcm = pc[pc.train_folder != BASELINE].merge(pb, on=["model", "seed", "class"])
    pcm["change_points"] = pcm["accuracy"] - pcm["acc_RealAll"]
    pcs = pcm.pivot_table(index="class", columns="train_folder", values="change_points", aggfunc="mean")
    pcs = pcs[[o for o in order if o in pcs.columns]]
    sort_col = "Real25Syn75" if "Real25Syn75" in pcs else pcs.columns[0]
    pcs.sort_values(sort_col).round(2).to_csv(S(SUMMARY_DIR, "09_per_class_change_vs_RealAll.csv"))
    if "Real25Syn75" in pcs:
        size = pc[(pc.train_folder == BASELINE)].groupby("class")["n_train"].first()
        bacc = pb.groupby("class")["acc_RealAll"].mean()
        rho_s, p_s = spearmanr(pcs["Real25Syn75"], size.reindex(pcs.index))
        rho_b, p_b = spearmanr(pcs["Real25Syn75"], bacc.reindex(pcs.index))
        pd.DataFrame([{"vs": "class size (RealAll train images)", "spearman_rho": rho_s, "p": p_s},
                      {"vs": "RealAll accuracy of the class", "spearman_rho": rho_b, "p": p_b}]
                     ).to_csv(S(SUMMARY_DIR, "10_per_class_change_correlations.csv"), index=False)

    # ---- 8. ranking agreement between training sets ----
    w = df.pivot_table(index="model", columns="train_folder", values="accuracy", aggfunc="mean")
    w.rank(ascending=False).corr(method="spearman").round(2).to_csv(S(SUMMARY_DIR, "11_model_rank_correlation_between_trainsets.csv"))

    # ---- 9. paper-ready short summary ----
    lines = [f"Runs analysed: {len(df)} | models: {df.model.nunique()} | training sets: {df.train_folder.nunique()} | seeds: {df.seed.nunique()}"]
    if len(vs):
        for f in [o for o in order if o != BASELINE and o in set(vs.train_folder)]:
            s = vs[vs.train_folder == f]
            lines.append(f"{f:12s}: retention {s.retention_pct.min():.2f}-{s.retention_pct.max():.2f}% | "
                         f"diff {s.diff_points.min():+.2f} to {s.diff_points.max():+.2f} pts | "
                         + " | ".join(f"equiv@{d:g}pt {int(s[f'equivalent_within_{d:g}pt'].sum())}/{len(s)}" for d in EQ_MARGINS)
                         + f" | McNemar p<0.05 (Holm) {int((s.mcnemar_p_holm < 0.05).sum())}/{len(s)}")
    if len(av):
        for mix in av.mixture.unique():
            s = av[av.mixture == mix]
            lines.append(f"Synthetic added in {mix}: gain {s.gain_from_synthetic_points.min():+.2f} to "
                         f"{s.gain_from_synthetic_points.max():+.2f} pts (mean {s.gain_from_synthetic_points.mean():+.2f}); "
                         f"significant (Holm) {int((s.mcnemar_p_holm < 0.05).sum())}/{len(s)}")
    open(S(SUMMARY_DIR, "00_key_findings.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    for l in lines:
        log(l)

    # ---- 10. figures ----
    colors = ["#2a78d6", "#e8743b", "#19a979", "#945ecf", "#d64550"]
    mcol = {m: colors[i % len(colors)] for i, m in enumerate(MODELS)}
    g = df.groupby(["train_folder", "real_pct", "syn_pct", "group", "model"]).accuracy.agg(["mean", "std"]).reset_index()

    # Fig A: accuracy vs real share: replacement (solid) vs removal (dashed)
    fig, axes = plt.subplots(1, len(MODELS), figsize=(3.2 * len(MODELS), 3.4), sharey=True)
    for ax, model in zip(np.atleast_1d(axes), MODELS):
        d = g[g.model == model]
        mix = d[d.group == "mixture"].sort_values("real_pct")
        ro = pd.concat([d[d.group == "real_only"], d[d.train_folder == BASELINE]]).sort_values("real_pct")
        ax.errorbar(mix.real_pct, mix["mean"], yerr=mix["std"].fillna(0), fmt="o-", color=mcol[model],
                    lw=2, ms=5, capsize=3, label="real + synthetic (fixed size)")
        ax.errorbar(ro.real_pct, ro["mean"], yerr=ro["std"].fillna(0), fmt="s--", color=mcol[model],
                    lw=1.5, ms=4, capsize=3, alpha=0.6, label="real only (smaller)")
        so = d[d.group == "syn_only"]
        if len(so):
            ax.plot(so.real_pct, so["mean"], "x", color="black", ms=8, label="synthetic only")
        ax.set_title(model, fontsize=10); ax.set_xlabel("Real images kept (%)")
        ax.set_xticks([0, 25, 50, 75, 100]); ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Validation accuracy (%)")
    np.atleast_1d(axes)[0].legend(fontsize=7, loc="lower right")
    fig.tight_layout(); fig.savefig(S(SUMMARY_DIR, "fig_A_accuracy_vs_real_share.png"), dpi=300)
    fig.savefig(S(SUMMARY_DIR, "fig_A_accuracy_vs_real_share.pdf")); plt.close(fig)

    # Fig B: retention heatmap
    if len(vs):
        h = vs.pivot_table(index="model", columns="train_folder", values="retention_pct", aggfunc="mean")
        h = h.reindex(index=[m for m in MODELS if m in h.index], columns=[o for o in order if o in h.columns])
        fig, ax = plt.subplots(figsize=(1.3 * h.shape[1] + 2, 0.6 * h.shape[0] + 1.5))
        im = ax.imshow(h.values, cmap="Blues", vmin=max(h.values.min() - 1, 0), vmax=100)
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                v = h.values[i, j]
                ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if v < (h.values.min() + 100) / 2 else "black")
        ax.set_xticks(range(h.shape[1])); ax.set_xticklabels(h.columns, rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(h.shape[0])); ax.set_yticklabels(h.index, fontsize=8)
        ax.set_title("Retention of RealAll accuracy (%)"); fig.colorbar(im, fraction=0.03)
        fig.tight_layout(); fig.savefig(S(SUMMARY_DIR, "fig_B_retention_heatmap.png"), dpi=300)
        fig.savefig(S(SUMMARY_DIR, "fig_B_retention_heatmap.pdf")); plt.close(fig)

    # Fig C: gain from adding synthetic images (mixture - real only) with 95% CI
    if len(av):
        a = av.groupby(["mixture", "model"]).agg(g=("gain_from_synthetic_points", "mean"),
                                                lo=("ci95_lo", "mean"), hi=("ci95_hi", "mean")).reset_index()
        mixes = [m for m, _ in pairs if m in set(a.mixture)]
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        w_ = 0.8 / len(MODELS)
        for i, model in enumerate(MODELS):
            d = a[a.model == model].set_index("mixture").reindex(mixes)
            x = np.arange(len(mixes)) + (i - (len(MODELS) - 1) / 2) * w_
            ax.bar(x, d.g, w_, color=mcol[model], label=model)
            ax.errorbar(x, d.g, yerr=[d.g - d.lo, d.hi - d.g], fmt="none", ecolor="black", lw=0.8, capsize=2)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(len(mixes)))
        ax.set_xticklabels([f"{m}\nvs {r}" for m, r in pairs if m in mixes], fontsize=8)
        ax.set_ylabel("Accuracy gain from synthetic (points)"); ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7, ncol=3); fig.tight_layout()
        fig.savefig(S(SUMMARY_DIR, "fig_C_gain_from_synthetic.png"), dpi=300)
        fig.savefig(S(SUMMARY_DIR, "fig_C_gain_from_synthetic.pdf")); plt.close(fig)

    # Fig D: per-class change at 25R/75S (worst 15 classes)
    if "Real25Syn75" in pcs:
        s = pcs["Real25Syn75"].sort_values().head(15)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.barh(s.index[::-1], s.values[::-1], color="#d64550")
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("Accuracy change vs RealAll (points), mean of models")
        ax.set_title("Most affected classes at 25R/75S"); ax.grid(axis="x", alpha=0.3)
        fig.tight_layout(); fig.savefig(S(SUMMARY_DIR, "fig_D_worst_classes_25R75S.png"), dpi=300)
        fig.savefig(S(SUMMARY_DIR, "fig_D_worst_classes_25R75S.pdf")); plt.close(fig)

    log(f"Analysis saved in {SUMMARY_DIR}")


# =====================================================================
# 7. MAIN
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "train", "analyze"], default="all")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    log("=" * 70)
    log(f"Stage: {args.stage} | results: {RESULTS}")

    if args.stage in ("all", "train"):
        import torch
        sys_info = check_gpu()                                   # GPU check
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        class_names, settings = preflight(sys_info)
        val_samples, _ = collect_samples(VAL_DIR, class_names)
        total = len(settings) * len(MODELS) * len(SEEDS)
        log(f"Planned runs: {len(settings)} training sets x {len(MODELS)} models x {len(SEEDS)} seeds = {total}")

        errors = []
        k = 0
        for seed in SEEDS:
            for setting in settings:
                for model_name in MODELS:
                    k += 1
                    log(f"---- run {k}/{total} ----")
                    try:
                        train_one_run(setting, model_name, seed, class_names, val_samples, device)
                    except Exception as e:                      # one failed run must not stop the night
                        log(f"ERROR in {setting[0]} | {model_name} | seed {seed}: {e}")
                        errors.append({"setting": setting[0], "model": model_name, "seed": seed,
                                       "error": str(e), "traceback": traceback.format_exc()})
                        if device.type == "cuda":
                            torch.cuda.empty_cache()
        if errors:
            pd.DataFrame(errors).to_csv(os.path.join(INFO_DIR, "errors.csv"), index=False)
            log(f"{len(errors)} run(s) failed - see 00_run_info/errors.csv; rerun to retry them.")

    if args.stage in ("all", "analyze"):
        analyze()
    log("Finished.")


if __name__ == "__main__":
    main()