"""
Graphical abstract / overview figure (icon style).
  question  ->  1 Data  ->  2 Training sets  ->  3 Fine-tuning  ->  4 Evaluation  ->  findings
Usage:       python src/figures/overview_figure.py --out figures      (puts real thumbnails in step 1)
             python src/figures/overview_figure.py --no-thumbs        (drawn scene icons only)
"""
import os, glob, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, Rectangle, FancyArrowPatch, Polygon, Circle, Ellipse, Wedge, Arc)

ROOTS = {"caltech44": os.environ.get("CALTECH44_ROOT", "data/caltech44"), "intel5": os.environ.get("INTEL5_ROOT", "data/intel5")}
SHOW_REAL = [("caltech44", "airplanes"), ("intel5", "forest"), ("intel5", "street")]
SHOW_SYN = [("caltech44", "airplanes"), ("intel5", "sea"), ("intel5", "mountain")]

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="figures")
ap.add_argument("--no-thumbs", action="store_true")
ap.add_argument("--photos", default=None, help="folder with real1-3, syn1-3, val1-3 image files")
ap.add_argument("--caltech", default=None); ap.add_argument("--intel", default=None)
args = ap.parse_args()
if args.caltech: ROOTS['caltech44'] = args.caltech
if args.intel: ROOTS['intel5'] = args.intel
os.makedirs(args.out, exist_ok=True)

plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 6,
                     "pdf.fonttype": 42, "axes.linewidth": 0.5})
BLACK = "#000000"
# ---- main colours (change here) ----
REAL = "#A506B8"     # real images
SYN = "#A60361"      # synthetic images
GREEN, GOLD = "#1baf7a", "#eda100"
CALTECH = "#E08E0B"   # Caltech-44 dataset icon
INTEL = "#127C8C"     # Intel-5 dataset icon


def mix(c1, c2, t):
    a = np.array(matplotlib.colors.to_rgb(c1)); b = np.array(matplotlib.colors.to_rgb(c2))
    return matplotlib.colors.to_hex((1 - t) * a + t * b)


def light(c, t): return mix(c, "#ffffff", t)
def dark(c, t): return mix(c, "#000000", t)


PURPLE = mix(REAL, SYN, 0.5)
REAL_L, SYN_L = light(REAL, 0.82), light(SYN, 0.85)
GREY, GREY_L, LINE = "#8a8985", "#e4e3df", "#c9c7c1"
MC = [REAL, SYN, GREEN, GOLD, "#5d6d7e"]
BANNER = None
DOT = (0, (2.2, 1.6))

FW, FH = 7.16, 5.0
YM = 100 * FH / FW
fig = plt.figure(figsize=(FW, FH))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, YM); ax.axis("off")


def T(x, y, s, size=5.6, **kw):
    kw.setdefault("color", BLACK); kw.setdefault("va", "center"); kw.setdefault("ha", "center"); kw.setdefault("zorder", 9)
    return ax.text(x, y, s, fontsize=size, **kw)


def P(patch):
    ax.add_patch(patch); return patch


def arrow(p, q, c=GREY, lw=1.0, hw=1.8, hl=2.6, z=6, rad=0):
    P(FancyArrowPatch(p, q, arrowstyle=f"-|>,head_length={hl},head_width={hw}", mutation_scale=1, color=c, lw=lw,
                      zorder=z, shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def rbox(x, y, w, h, fc, ec="none", lw=0.6, r=0.8, z=3, ls="-"):
    return P(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=z, ls=ls))


# ================================================================== ICONS
def camera(cx, cy, w, c=BLACK, z=7):
    h = 0.62 * w
    rbox(cx - w / 2, cy - h / 2, w, h, c, r=0.18 * w, z=z)
    rbox(cx - 0.18 * w, cy + h / 2 - 0.05 * w, 0.36 * w, 0.16 * w, c, r=0.05 * w, z=z)
    P(Circle((cx, cy - 0.02 * w), 0.21 * w, fc="white", ec="none", zorder=z + .1))
    P(Circle((cx, cy - 0.02 * w), 0.13 * w, fc=c, ec="none", zorder=z + .2))
    P(Circle((cx + 0.32 * w, cy + 0.15 * w), 0.045 * w, fc="white", ec="none", zorder=z + .1))


def sparkle(cx, cy, r, c=SYN, z=8):
    pts = []
    for k in range(8):
        a = np.pi / 2 + k * np.pi / 4
        rr = r if k % 2 == 0 else r * 0.3
        pts.append([cx + rr * np.cos(a), cy + rr * np.sin(a) * (1.0)])
    P(Polygon(pts, fc=c, ec="white", lw=0.4, zorder=z))


def database(cx, cy, w, h, c, dark, z=6):
    e = 0.3 * w
    for k in range(3):
        y0 = cy - h / 2 + k * h / 3
        P(Rectangle((cx - w / 2, y0), w / 2, h / 3 - 0.25, fc=c, ec="none", zorder=z + k * .1))
        P(Rectangle((cx, y0), w / 2, h / 3 - 0.25, fc=dark, ec="none", zorder=z + k * .1))
        P(Wedge((cx, y0), w / 2, 180, 270, fc=c, ec="none", zorder=z + k * .1, width=None) if False else
          Ellipse((cx, y0), w, e, fc=dark, ec="none", zorder=z + k * .1 - .01))
        P(Ellipse((cx, y0 + h / 3 - 0.25), w, e, fc=c, ec="white", lw=0.6, zorder=z + k * .1 + .05))
    P(Ellipse((cx - 0.15 * w, cy + h / 2 - 0.25 + 0.03 * w), 0.35 * w, 0.08 * w, fc="white", alpha=0.45, ec="none", zorder=z + 1))


def document(x, y, w, h, z=6):
    f = 0.28 * w
    P(Polygon([[x, y], [x + w, y], [x + w, y + h - f], [x + w - f, y + h], [x, y + h]], fc="white", ec=BLACK, lw=0.7, zorder=z))
    P(Polygon([[x + w - f, y + h], [x + w - f, y + h - f], [x + w, y + h - f]], fc=GREY_L, ec=BLACK, lw=0.6, zorder=z + .1))
    for i, ww in enumerate([0.55, 0.7, 0.62, 0.45]):
        ax.plot([x + 0.15 * w, x + (0.15 + ww) * w], [y + h * (0.72 - 0.17 * i)] * 2, color=GREY, lw=0.8, zorder=z + .2,
                solid_capstyle="round")


def unet(x, y, w, h, z=6):
    rbox(x, y, w, h, light(SYN, 0.93), SYN, lw=0.8, r=0.8, z=z)
    hs = [0.78, 0.58, 0.38, 0.58, 0.78]
    bw = w / 7.2
    for i, hh in enumerate(hs):
        xx = x + 0.55 * bw + i * 1.33 * bw
        P(Rectangle((xx, y + h * (1 - hh) - 0.12 * h + 0.05 * h), bw, hh * h * 0.82, fc=SYN, ec="none", alpha=0.45 + 0.1 * (i == 2), zorder=z + .1))
    ax.plot([x + 0.9 * bw, x + w - 0.9 * bw], [y + 0.86 * h] * 2, color=SYN, lw=0.6, ls=(0, (1.5, 1)), zorder=z + .2)


def snowflake(cx, cy, r, c=REAL, z=8):
    for a in [0, 60, 120]:
        t = np.deg2rad(a)
        ax.plot([cx - r * np.cos(t), cx + r * np.cos(t)], [cy - r * np.sin(t), cy + r * np.sin(t)], color=c, lw=0.9, zorder=z,
                solid_capstyle="round")
        for sgn in [1, -1]:
            px, py = cx + sgn * 0.6 * r * np.cos(t), cy + sgn * 0.6 * r * np.sin(t)
            for d in [35, -35]:
                tt = t + np.deg2rad(d) + (np.pi if sgn < 0 else 0)
                ax.plot([px, px + 0.35 * r * np.cos(tt)], [py, py + 0.35 * r * np.sin(tt)], color=c, lw=0.7, zorder=z)


def flame(cx, cy, r, z=8):
    t = np.linspace(0, 2 * np.pi, 60)
    for sc, col in [(1.0, SYN), (0.55, GOLD)]:
        xs = cx + sc * r * 0.62 * np.sin(t)
        ys = cy - sc * r * 0.25 + sc * r * (0.55 * -np.cos(t)) + sc * r * 0.55 * np.clip(-np.cos(t), 0, 1) ** 2 * 0.9
        ys = np.where(np.cos(t) < 0, cy - sc * r * 0.25 + sc * r * 1.15 * (-np.cos(t)) ** 1.6, cy - sc * r * 0.25 - sc * r * 0.55 * np.cos(t))
        P(Polygon(np.c_[xs, ys], fc=col, ec="none", zorder=z + (0.1 if sc < 1 else 0)))


def magnifier(cx, cy, r, z=9):
    P(Circle((cx, cy), r, fc=(1, 1, 1, 0.35), ec=BLACK, lw=1.2, zorder=z))
    t = np.deg2rad(-45)
    ax.plot([cx + r * np.cos(t), cx + 2.0 * r * np.cos(t)], [cy + r * np.sin(t), cy + 2.0 * r * np.sin(t)], color=BLACK,
            lw=2.4, zorder=z, solid_capstyle="round")


def gpu(cx, cy, w, z=6):
    h = 0.5 * w
    rbox(cx - w / 2, cy - h / 2, w, h, "#3a3a38", r=0.1 * w, z=z)
    for k in [-0.22, 0.22]:
        P(Circle((cx + k * w, cy), 0.17 * w, fc="#6b6a66", ec="white", lw=0.4, zorder=z + .1))
        for a in range(0, 360, 60):
            t = np.deg2rad(a)
            ax.plot([cx + k * w, cx + k * w + 0.15 * w * np.cos(t)], [cy, cy + 0.15 * w * np.sin(t)], color="#2a2a28", lw=0.5, zorder=z + .2)
    for i in range(6):
        P(Rectangle((cx - 0.4 * w + i * 0.13 * w, cy - h / 2 - 0.08 * w), 0.08 * w, 0.08 * w, fc=GOLD, ec="none", zorder=z))


def check_icon(cx, cy, r, c=GREEN, z=8):
    P(Circle((cx, cy), r, fc=c, ec="none", zorder=z))
    ax.plot([cx - 0.45 * r, cx - 0.1 * r, cx + 0.5 * r], [cy, cy - 0.38 * r, cy + 0.4 * r], color="white", lw=1.3, zorder=z + .1,
            solid_capstyle="round", solid_joinstyle="round")


def bin_icon(cx, cy, s, z=8):
    P(Polygon([[cx - 0.32 * s, cy + 0.3 * s], [cx + 0.32 * s, cy + 0.3 * s], [cx + 0.25 * s, cy - 0.5 * s], [cx - 0.25 * s, cy - 0.5 * s]],
              fc=REAL, ec="none", zorder=z))
    rbox(cx - 0.42 * s, cy + 0.33 * s, 0.84 * s, 0.11 * s, REAL, r=0.03 * s, z=z)
    rbox(cx - 0.12 * s, cy + 0.42 * s, 0.24 * s, 0.09 * s, REAL, r=0.03 * s, z=z)
    for dx in [-0.12, 0, 0.12]:
        ax.plot([cx + dx * s, cx + dx * s * 0.85], [cy + 0.18 * s, cy - 0.38 * s], color="white", lw=0.7, zorder=z + .1)


def compare_icon(xl, xr, y, z=8):
    """mixture <-> control comparison: double arrow with a delta disc"""
    ax.annotate("", xy=(xr, y), xytext=(xl, y), arrowprops=dict(arrowstyle="<|-|>,head_length=0.35,head_width=0.2",
                color=SYN, lw=1.0, shrinkA=0, shrinkB=0), zorder=z)
    cx = (xl + xr) / 2
    P(Circle((cx, y), 1.25, fc="white", ec=SYN, lw=0.9, zorder=z + .1))
    T(cx, y + 0.05, "Δ", 6.4, fontweight="bold", color=SYN, zorder=z + .2)


def gauge_icon(cx, cy, r, z=8):
    """meter with the needle at zero"""
    segs = [(180, 120, REAL), (120, 60, "#d6d4ce"), (60, 0, SYN)]
    for a0, a1, c in segs:
        P(Wedge((cx, cy), r, a1, a0, width=0.38 * r, fc=c, ec="white", lw=0.5, zorder=z))
    ax.plot([cx, cx], [cy, cy + 0.85 * r], color=BLACK, lw=1.3, zorder=z + .2, solid_capstyle="round")
    P(Circle((cx, cy), 0.16 * r, fc=BLACK, ec="none", zorder=z + .3))
    T(cx, cy - 0.45 * r, "0", 5.0, fontweight="bold")


def scale_icon(cx, cy, s, z=8, c=BLACK):
    ax.plot([cx, cx], [cy - 0.45 * s, cy + 0.38 * s], color=c, lw=1.0, zorder=z)
    ax.plot([cx - 0.28 * s, cx + 0.28 * s], [cy - 0.45 * s] * 2, color=c, lw=1.2, zorder=z)
    ax.plot([cx - 0.48 * s, cx + 0.48 * s], [cy + 0.32 * s] * 2, color=c, lw=1.0, zorder=z)
    for k, col in [(-1, REAL), (1, SYN)]:
        px = cx + k * 0.48 * s
        ax.plot([px, px - 0.16 * s], [cy + 0.32 * s, cy - 0.02 * s], color=c, lw=0.5, zorder=z)
        ax.plot([px, px + 0.16 * s], [cy + 0.32 * s, cy - 0.02 * s], color=c, lw=0.5, zorder=z)
        P(Wedge((px, cy - 0.02 * s), 0.2 * s, 180, 360, fc=col, ec="none", zorder=z))
    P(Circle((cx, cy + 0.4 * s), 0.06 * s, fc=c, ec="none", zorder=z))


def target_icon(cx, cy, r, z=8):
    for k, c in enumerate([SYN, "white", SYN, "white", SYN]):
        P(Circle((cx, cy), r * (1 - 0.2 * k), fc=c, ec="none", zorder=z + 0.01 * k))
    arrow((cx + 1.3 * r, cy + 1.0 * r), (cx + 0.05 * r, cy + 0.05 * r), c=BLACK, lw=0.8, hw=1.0, hl=1.4, z=z + 1)


def cluster_icon(cx, cy, r, z=8):
    rr = np.random.default_rng(2)
    p = rr.normal(0, 0.42 * r, (40, 2)); q = rr.normal(0, 0.14 * r, (25, 2)) + [0.15 * r, 0.1 * r]
    P(Circle((cx, cy), r, fc="white", ec=GREY, lw=0.6, zorder=z - .1))
    ax.scatter(cx + np.clip(p[:, 0], -.85 * r, .85 * r), cy + np.clip(p[:, 1], -.85 * r, .85 * r), s=1.2, color=REAL, lw=0, zorder=z)
    ax.scatter(cx + q[:, 0], cy + q[:, 1], s=1.2, color=SYN, lw=0, zorder=z + .1)


def bulb(cx, cy, r, z=8):
    P(Circle((cx, cy + 0.15 * r), r, fc=GOLD, ec="none", zorder=z))
    rbox(cx - 0.45 * r, cy - 1.25 * r, 0.9 * r, 0.55 * r, GREY, r=0.1 * r, z=z)
    for a in range(0, 360, 45):
        t = np.deg2rad(a)
        if 200 < a < 340: continue
        ax.plot([cx + 1.35 * r * np.cos(t), cx + 1.75 * r * np.cos(t)], [cy + .15 * r + 1.35 * r * np.sin(t), cy + .15 * r + 1.75 * r * np.sin(t)], color=GOLD, lw=0.8, zorder=z)



# ---------------- 3D helpers
def _face(o, u, v):
    return lambda a, b: (o[0] + a * u[0] + b * v[0], o[1] + a * u[1] + b * v[1])


def iso_cube(cx, cy, a, top, left, right, z=7, ec="white", lw=0.4):
    dx, dy = a * 0.866, a * 0.5
    Ft, Fb = (cx, cy), (cx, cy - a)
    Lt, Lb = (cx - dx, cy + dy), (cx - dx, cy + dy - a)
    Rt, Rb = (cx + dx, cy + dy), (cx + dx, cy + dy - a)
    Bt = (cx, cy + 2 * dy)
    P(Polygon([Ft, Rt, Bt, Lt], fc=top, ec=ec, lw=lw, zorder=z, joinstyle="round"))
    P(Polygon([Ft, Lt, Lb, Fb], fc=left, ec=ec, lw=lw, zorder=z, joinstyle="round"))
    P(Polygon([Ft, Rt, Rb, Fb], fc=right, ec=ec, lw=lw, zorder=z, joinstyle="round"))
    return dict(top=_face(Ft, (Rt[0] - Ft[0], Rt[1] - Ft[1]), (Lt[0] - Ft[0], Lt[1] - Ft[1])),
                left=_face(Fb, (Lb[0] - Fb[0], Lb[1] - Fb[1]), (0, a)),
                right=_face(Fb, (Rb[0] - Fb[0], Rb[1] - Fb[1]), (0, a)))


PIPS = {1: [(.5, .5)], 2: [(.27, .27), (.73, .73)], 3: [(.25, .25), (.5, .5), (.75, .75)],
        4: [(.27, .27), (.73, .27), (.27, .73), (.73, .73)], 5: [(.25, .25), (.75, .25), (.5, .5), (.25, .75), (.75, .75)],
        6: [(.27, .22), (.27, .5), (.27, .78), (.73, .22), (.73, .5), (.73, .78)]}


def dice(cx, cy, s, c=BLACK, z=7, n=5):
    """3D die; s = overall size"""
    a = s * 0.62
    f = iso_cube(cx, cy + 0.1 * s, a, "#ffffff", "#e6e4df", "#cfccc5", z=z, ec=BLACK, lw=0.6)
    tt = np.linspace(0, 2 * np.pi, 16)
    for face, k in [("top", n), ("left", 3 if n != 3 else 1), ("right", 2 if n != 2 else 4)]:
        for (u, v) in PIPS[k]:
            P(Polygon([f[face](u + .09 * np.cos(t), v + .09 * np.sin(t)) for t in tt], fc=c, ec="none", zorder=z + .1))


def ai_badge(cx, cy, r, z=9):
    rbox(cx - r, cy - 0.75 * r, 2 * r, 1.5 * r, SYN, "white", lw=0.5, r=0.35 * r, z=z)
    T(cx, cy, "AI", 4.6, color="white", fontweight="bold", zorder=z + .1)


def stack_cubes(cx, cy, a, z=6):
    cols = [(REAL, dark(REAL, 0.2), dark(REAL, 0.38)), (SYN, dark(SYN, 0.2), dark(SYN, 0.38)), (GREEN, "#138a60", "#0f6e4c")]
    pos = [(-1, 0), (1, 0), (0, 0.0)]
    dx, dy = a * 0.866, a * 0.5
    iso_cube(cx - dx, cy - dy, a, *cols[0], z=z)
    iso_cube(cx + dx, cy - dy, a, *cols[1], z=z)
    iso_cube(cx, cy - 2 * dy, a, *cols[2], z=z + .2)
    iso_cube(cx, cy - 2 * dy + a, a, GOLD and "#f4b400", "#c98f00", "#a87700", z=z + .4)

# ------------------------------------------------------------------ scene tiles
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
_used = set()


def _square(path):
    from PIL import Image
    im = Image.open(path).convert("RGB"); w, h = im.size; s = min(w, h)
    return np.asarray(im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((160, 160)))


def load(task, cls, sub, k=0):
    """1) --photos folder: real1.jpg, syn1.jpg, val1.jpg ... (k = 1, 2, 3)
       2) dataset folders: class folder whose name contains `cls`; else any class folder"""
    if args.no_thumbs:
        return None
    try:
        import PIL  # noqa
    except ImportError:
        return None
    if args.photos and k:
        tag = {"RealAll": "real", "AllSyn": "syn", "Val": "val"}[sub]
        hits = [f for f in glob.glob(os.path.join(args.photos, f"{tag}{k}.*")) if f.lower().endswith(IMG_EXT)]
        if hits:
            return _square(hits[0])
    base = os.path.join(ROOTS[task], sub)
    if not os.path.isdir(base):
        return None
    dirs = sorted(d for d in glob.glob(os.path.join(base, "*")) if os.path.isdir(d))
    pick = [d for d in dirs if cls.lower().replace("_", "") in os.path.basename(d).lower().replace("_", "").replace("-", "")]
    pick += [d for d in dirs if d not in pick]
    for d in pick:
        fs = sorted(f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(IMG_EXT))
        fs = [f for f in fs if f not in _used]
        if fs:
            f = fs[len(fs) // 3]; _used.add(f)
            return _square(f)
    return None


def scene(x, y, s, kind, frame, img=None, z=5, badge=None):
    if img is not None:
        ax.imshow(img, extent=(x, x + s, y, y + s), zorder=z, aspect="auto")
    else:
        sky = np.linspace(0, 1, 30)[:, None] * np.ones((1, 2))
        ax.imshow(sky, extent=(x, x + s, y, y + s), cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
            "s", ["#f4f8fc", "#bcd6f2"]), zorder=z, aspect="auto", origin="lower")
        g = lambda px, py: [x + px * s, y + py * s]
        if kind == "plane":
            P(Polygon([g(0, 0), g(1, 0), g(1, .2), g(0, .2)], fc="#9fb59a", ec="none", zorder=z + .1))
            P(Ellipse(g(.5, .58), .72 * s, .13 * s, fc="#e9edf2", ec="#5b6570", lw=.4, zorder=z + .3))
            P(Polygon([g(.42, .58), g(.62, .58), g(.36, .28)], fc="#c8cfd8", ec="#5b6570", lw=.4, zorder=z + .2))
            P(Polygon([g(.42, .6), g(.6, .6), g(.38, .86)], fc="#c8cfd8", ec="#5b6570", lw=.4, zorder=z + .2))
            P(Polygon([g(.15, .6), g(.24, .6), g(.12, .78)], fc="#c8cfd8", ec="#5b6570", lw=.4, zorder=z + .2))
        elif kind == "forest":
            P(Polygon([g(0, 0), g(1, 0), g(1, .22), g(0, .22)], fc="#6f9a5a", ec="none", zorder=z + .1))
            for px, hh, col in [(.15, .55, "#2f6b3a"), (.38, .7, "#245a30"), (.62, .6, "#2f6b3a"), (.85, .72, "#245a30")]:
                P(Polygon([g(px - .13, .18), g(px + .13, .18), g(px, .18 + hh)], fc=col, ec="none", zorder=z + .2))
        elif kind == "city":
            P(Polygon([g(0, 0), g(1, 0), g(1, .14), g(0, .14)], fc="#7d7c78", ec="none", zorder=z + .1))
            for px, ww, hh, col in [(.06, .22, .62, "#8d96a3"), (.3, .2, .8, "#6f7a88"), (.53, .18, .5, "#a3abb6"), (.73, .22, .7, "#7f8997")]:
                P(Rectangle(g(px, .14), ww * s, hh * s, fc=col, ec="none", zorder=z + .2))
                for wy in np.arange(.22, .14 + hh - .05, .1):
                    for wx in [px + .05, px + ww - .09]:
                        P(Rectangle(g(wx, wy), .04 * s, .05 * s, fc="#f6e7a8", ec="none", zorder=z + .3))
        elif kind == "sea":
            P(Circle(g(.72, .72), .1 * s, fc="#f7c948", ec="none", zorder=z + .1))
            P(Rectangle(g(0, 0), s, .45 * s, fc="#3f86c6", ec="none", zorder=z + .2))
            for wy in [.12, .24, .36]:
                xx = np.linspace(0.05, .95, 30)
                ax.plot(x + xx * s, y + (wy + .02 * np.sin(xx * 20)) * s, color="white", lw=.5, zorder=z + .3)
        elif kind == "mountain":
            P(Polygon([g(-.0, .1), g(.38, .78), g(.75, .1)], fc="#6b7b8c", ec="none", zorder=z + .1))
            P(Polygon([g(.3, .1), g(.66, .64), g(1, .1)], fc="#56677a", ec="none", zorder=z + .2))
            P(Polygon([g(.3, .66), g(.38, .78), g(.46, .66)], fc="white", ec="none", zorder=z + .3))
            P(Rectangle(g(0, 0), s, .12 * s, fc="#7d9a6a", ec="none", zorder=z + .3))
    P(Rectangle((x, y), s, s, fc="none", ec=frame, lw=1.1, zorder=z + .5))
    if badge == "syn":
        ai_badge(x + s - 0.1 * s, y + s - 0.05 * s, 0.24 * s, z=z + .7)


# ================================================================== layout
TOP = YM - 0.6
# research question bar
rbox(0.6, TOP - 5.4, 98.8, 5.0, "white", BLACK, lw=0.8, r=1.2, z=2, ls=DOT)
P(Circle((4.0, TOP - 2.9), 1.6, fc="white", ec=BLACK, lw=1.0, zorder=3))
T(4.0, TOP - 2.9, "?", 8.5, fontweight="bold")
T(51.0, TOP - 2.9, "What do Stable Diffusion images really add when they replace real training images?",
  8.0, fontweight="bold")

C_TOP, C_BOT = TOP - 6.6, 19.0
cols = [(0.6, 24.2), (25.8, 49.4), (51.0, 74.6), (76.2, 99.4)]
titles = ["Data", "Training sets", "Fine-tuning", "Evaluation"]
for k, ((x0, x1), t) in enumerate(zip(cols, titles)):
    rbox(x0, C_BOT, x1 - x0, C_TOP - C_BOT, "white", BLACK, lw=0.8, r=1.4, z=1, ls=DOT)
    P(Circle((x0 + 2.8, C_TOP - 2.3), 1.3, fc="white", ec=BLACK, lw=0.9, zorder=3))
    T(x0 + 2.8, C_TOP - 2.3, str(k + 1), 6.8, fontweight="bold")
    T((x0 + x1) / 2 + 1.2, C_TOP - 2.3, t, 7.8, fontweight="bold")
for (a0, a1), (b0, b1) in zip(cols[:-1], cols[1:]):
    xm = (a1 + b0) / 2
    P(Polygon([[xm - 0.9, 38.5], [xm + 0.9, 40.5], [xm - 0.9, 42.5]], fc=GREY, ec="none", zorder=7))

# ------------------------------------------------------------------ 1 DATA
x0 = cols[0][0]
y = C_TOP - 9.6
database(x0 + 5.0, y, 3.4, 4.2, light(CALTECH, 0.1), dark(CALTECH, 0.2))
T(x0 + 7.6, y + 0.9, "Caltech-44", 5.8, ha="left", fontweight="bold"); T(x0 + 7.6, y - 1.1, "44 object classes", 5.2, ha="left")
database(x0 + 5.0, y - 6.3, 3.4, 4.2, light(INTEL, 0.1), dark(INTEL, 0.2))
T(x0 + 7.6, y - 5.1, "Intel-5", 5.8, ha="left", fontweight="bold"); T(x0 + 7.6, y - 7.1, "5 scene classes", 5.2, ha="left")
# real photos
yr = y - 15.0
camera(x0 + 3.4, yr + 2.6, 3.6)
for i, (kind, (task, cls)) in enumerate(zip(["plane", "forest", "city"], SHOW_REAL)):
    scene(x0 + 6.2 + i * 5.6, yr, 5.0, kind, REAL, load(task, cls, "RealAll", i + 1))
T(x0 + 12.0, yr - 1.4, "Real photos  (80% train, 20% validation)", 5.2)
# generation
yg = yr - 10.8
document(x0 + 1.6, yg + 0.4, 3.6, 4.6)
arrow((x0 + 5.6, yg + 2.7), (x0 + 6.9, yg + 2.7), c=BLACK, lw=0.8, hw=1.2, hl=1.8)
unet(x0 + 7.2, yg + 0.3, 6.6, 4.8)
T(x0 + 10.5, yg + 5.9, "SD v1.5", 5.6, fontweight="bold")
arrow((x0 + 14.2, yg + 2.7), (x0 + 15.5, yg + 2.7), c=BLACK, lw=0.8, hw=1.2, hl=1.8)
scene(x0 + 15.9, yg + 1.6, 3.6, "sea", SYN, load(*SHOW_SYN[1], "AllSyn", 2))
scene(x0 + 17.4, yg + 0.1, 3.6, "plane", SYN, load(*SHOW_SYN[0], "AllSyn", 1), z=5.8)
scene(x0 + 18.9, yg - 1.4, 3.6, "mountain", SYN, load(*SHOW_SYN[2], "AllSyn", 3), z=6.6, badge="syn")
T(x0 + 1.6, yg - 3.4, "Prompt → 512 px image, 20 steps,", 5.2, ha="left")
T(x0 + 1.6, yg - 5.2, "CFG 7.5, no filtering", 5.2, ha="left")

# ------------------------------------------------------------------ 2 TRAINING SETS
x0 = cols[1][0]
CELL = 1.36


def grid(x, y, r, s, lab, bold=False):
    nr, ns = int(round(r * 16)), int(round(s * 16)); k = 0
    for i in range(4):
        for j in range(4):
            if k < nr: fc, ec, ls = REAL, "white", "-"
            elif k < nr + ns: fc, ec, ls = SYN, "white", "-"
            else: fc, ec, ls = "white", "#a9a8a3", (0, (1.4, 1))
            P(Rectangle((x + j * CELL, y + (3 - i) * CELL), CELL, CELL, fc=fc, ec=ec, lw=0.5, ls=ls, zorder=5)); k += 1
    T(x + 2 * CELL, y - 1.0, lab, 5.6, fontweight="bold" if bold else "normal")


gxL, gxR = x0 + 3.6, x0 + 14.6
rows = [C_TOP - 11.6, C_TOP - 21.8, C_TOP - 30.4, C_TOP - 39.0]
grid(gxL, rows[0], 1, 0, "100R  all real", True)
grid(gxR, rows[0], 0, 15 / 16, "100S  all synthetic")
T(gxL + 2.7, rows[1] + 7.0, "Mixtures", 5.8, fontweight="bold")
T(gxR + 2.7, rows[1] + 7.0, "Controls", 5.8, fontweight="bold")
for yy, rr in zip(rows[1:], [75, 50, 25]):
    grid(gxL, yy, rr / 100, 1 - rr / 100, f"{rr}R/{100 - rr}S")
    grid(gxR, yy, rr / 100, 0, f"{rr}R")
    compare_icon(gxL + 5.7, gxR - 0.3, yy + 2.8)
    T((gxL + 5.4 + gxR) / 2, yy + 0.9, "Δsyn", 5.2, fontweight="bold")
# legend
ly = C_BOT + 1.6
for i, (fc, ec, ls, lab) in enumerate([(REAL, "none", "-", "real"), (SYN, "none", "-", "synthetic"),
                                        ("white", "#a9a8a3", (0, (1.4, 1)), "removed")]):
    xx = x0 + 1.6 + i * 7.6
    P(Rectangle((xx, ly - 0.6), 1.2, 1.2, fc=fc, ec=ec, lw=0.5, ls=ls, zorder=5))
    T(xx + 1.7, ly, lab, 5.2, ha="left")

# ------------------------------------------------------------------ 3 FINE-TUNING
x0 = cols[2][0]
yc = C_TOP - 17.0
scene(x0 + 1.2, yc - 0.6, 3.8, "plane", REAL, load("caltech44", "airplanes", "RealAll", 1))
scene(x0 + 2.2, yc - 1.8, 3.8, "sea", SYN, load("intel5", "sea", "AllSyn", 2), z=6, badge="syn")
bx = x0 + 7.6
for i, h in enumerate([10.0, 8.6, 7.2, 5.8, 4.6]):
    fc = "#dcdad5" if i < 3 else GREEN
    P(Polygon([[bx, yc - h / 2], [bx + 1.3, yc - h / 2 + 0.6], [bx + 1.3, yc + h / 2 + 0.6], [bx, yc + h / 2]],
              fc=fc, ec="white", lw=0.5, zorder=5))
    P(Rectangle((bx - 0.8, yc - h / 2), 0.8, h, fc=fc, ec="white", lw=0.5, zorder=5.1, alpha=0.85))
    bx += 2.1
arrow((x0 + 6.2, yc), (x0 + 6.7, yc), c=BLACK, lw=0.7, hw=1.0, hl=1.4)
for yy in [yc + 2.4, yc, yc - 2.4]:
    ax.plot([bx - 0.4, x0 + 20.4], [yc, yy], color=LINE, lw=0.4, zorder=4.5)
    P(Circle((x0 + 21.0, yy), 0.65, fc=GOLD, ec="white", lw=0.3, zorder=6))
snowflake(x0 + 9.9, yc + 7.4, 1.4)
T(x0 + 9.9, yc + 9.6, "frozen", 5.2)
flame(x0 + 15.6, yc + 7.0, 1.4)
T(x0 + 15.6, yc + 9.6, "fine-tuned", 5.2)
T(x0 + 12.0, yc - 6.6, "5 + 10 epochs, Adam, 224 px", 5.2)
# backbones
yb = yc - 10.4
for i, (n, c) in enumerate(zip(["EfficientNet-B0", "ConvNeXtV2-T", "InceptionNeXt-T", "SwinV2-S", "EVA-02-B"], MC)):
    yy = yb - i * 2.1
    rbox(x0 + 2.6, yy - 0.75, 1.5, 1.5, c, r=0.35, z=6)
    T(x0 + 5.0, yy, n, 5.6, ha="left")
# seeds + runs
dice(x0 + 17.6, yb - 2.0, 3.6, n=5)
dice(x0 + 21.0, yb - 3.2, 3.6, n=2)
T(x0 + 19.4, yb - 6.3, "2 seeds", 5.4)
stack_cubes(x0 + 4.4, C_BOT + 4.6, 1.6)
T(x0 + 8.4, C_BOT + 4.4, "160 runs", 7.4, ha="left", fontweight="bold")
T(x0 + 8.4, C_BOT + 2.1, "5 models × 8 sets ×\n2 seeds × 2 tasks", 4.9, ha="left", linespacing=1.1)

# ------------------------------------------------------------------ 4 EVALUATION
x0 = cols[3][0]
ye = C_TOP - 12.4
for i, kind in enumerate(["forest", "city", "plane"]):
    scene(x0 + 1.4 + i * 0.9, ye - 1.0 - i * 0.9 + 1.8, 4.4, kind, "#55534f",
          load(["intel5", "intel5", "caltech44"][i], ["forest", "street", "airplanes"][i], "Val", i + 1), z=5 + i * 0.5)
magnifier(x0 + 6.3, ye + 0.6, 1.4)
T(x0 + 4.2, ye - 4.0, "real validation", 5.2)
arrow((x0 + 8.9, ye + 0.6), (x0 + 10.0, ye + 0.6), c=BLACK, lw=0.7, hw=1.0, hl=1.4)
r2 = np.random.default_rng(3)
for i in range(5):
    for j in range(10):
        ok = r2.random() > 0.1
        P(Rectangle((x0 + 10.4 + j * 1.2, ye - 2.4 + i * 1.2), 1.02, 1.02, fc="#d3d1cb" if ok else BLACK, ec="none", zorder=5))
T(x0 + 16.4, ye - 4.0, "per-image right / wrong", 5.2)
# metric pills
for i, m in enumerate(["Acc", "F1", "MCC", "ECE", "Churn"]):
    xx = x0 + 1.4 + i * 4.4
    rbox(xx, ye - 8.4, 3.8, 2.2, "white", BLACK, lw=0.6, r=1.0, z=6)
    T(xx + 1.9, ye - 7.3, m, 5.2, fontweight="bold")

# six method icons
cw, ch = 7.0, 7.4
cx = [x0 + 0.9, x0 + 8.4, x0 + 15.9]
cy = [ye - 18.6, ye - 28.4]
lab = [["Decomposition", "Permutation", "Bootstrap, TOST"], ["Exchange rate", "Seed baseline", "Image quality"]]
for r in range(2):
    for c in range(3):
        rbox(cx[c], cy[r], cw, ch, "white", "#9b9a96", lw=0.6, r=0.7, z=4, ls=DOT)
        T(cx[c] + cw / 2, cy[r] - 1.1, lab[r][c], 5.0)


def inset(x, y, w, h):
    a = fig.add_axes([x / 100, y / YM, w / 100, h / YM]); a.patch.set_alpha(0)
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_linewidth(0.5); s.set_color(BLACK)
    return a


# decomposition triangle
x, y = cx[0], cy[0]
A, R, Mx = (x + 1.4, y + 5.8), (x + 3.5, y + 1.4), (x + 5.6, y + 5.8)
for p, c in [(A, REAL), (R, light(REAL, 0.5)), (Mx, PURPLE)]:
    P(Circle(p, 0.8, fc=c, ec="white", lw=0.4, zorder=7))
arrow((A[0] + 0.9, A[1]), (Mx[0] - 0.9, Mx[1]), c=BLACK, lw=0.7, hw=1.1, hl=1.7, z=7)
arrow((A[0] + 0.4, A[1] - 0.8), (R[0] - 0.45, R[1] + 0.7), c=GREY, lw=0.7, hw=1.1, hl=1.7, z=7)
arrow((R[0] + 0.45, R[1] + 0.7), (Mx[0] - 0.4, Mx[1] - 0.8), c=SYN, lw=0.9, hw=1.1, hl=1.7, z=7)
# permutation
a = inset(cx[1] + 0.7, cy[0] + 0.8, cw - 1.4, ch - 1.6)
a.hist(np.random.default_rng(1).normal(0, 1, 20000), bins=36, color="#cfcdc7", lw=0); a.axvline(0.3, color=SYN, lw=1.1)
for s in ["top", "right", "left"]: a.spines[s].set_visible(False)
# bootstrap forest + TOST band
a = inset(cx[2] + 0.7, cy[0] + 0.8, cw - 1.4, ch - 1.6)
a.axvspan(-1, 1, color="#e3f3ec", lw=0); a.axvline(0, color=BLACK, lw=0.5, ls=(0, (2, 1.5)))
for i, (e, c) in enumerate(zip([-0.2, 0.15, -0.05, 0.3, 0.05], MC)):
    a.plot([e - .45, e + .45], [i, i], color=c, lw=0.9); a.plot(e, i, "o", ms=2.2, color=c)
a.set_xlim(-1.4, 1.4); a.set_ylim(-.8, 4.8)
for s in ["top", "right", "left"]: a.spines[s].set_visible(False)
# exchange rate
a = inset(cx[0] + 0.8, cy[1] + 0.8, cw - 1.5, ch - 1.6)
n = np.linspace(1, 4, 50); a.plot(n, np.log(n), color=REAL, lw=1.1)
a.plot([1.5, 2.4], [np.log(1.5)] * 2, color=SYN, lw=.9, ls=(0, (2, 1))); a.plot(2.4, np.log(2.4), "o", ms=2.2, color=SYN)
a.plot([2.4, 2.4], [0, np.log(2.4)], color=SYN, lw=.6, ls=(0, (2, 1))); a.set_ylim(0, 1.5)
for s in ["top", "right"]: a.spines[s].set_visible(False)
# seed baseline
x, y = cx[1], cy[1]
dice(x + 1.7, y + 5.0, 2.4, n=5); dice(x + 3.1, y + 3.0, 2.4, n=2)
T(x + 5.7, y + 5.4, "≈", 9, fontweight="bold")
T(x + 5.6, y + 1.5, "Δsyn", 4.6, fontweight="bold")
# image quality clouds
a = inset(cx[2] + 0.7, cy[1] + 0.8, cw - 1.4, ch - 1.6)
r4 = np.random.default_rng(9)
p = r4.normal(0, 1, (110, 2)); q = r4.normal(0, .42, (70, 2)) + [.35, .2]
a.scatter(p[:, 0], p[:, 1], s=1.4, color=REAL, lw=0, alpha=.8); a.scatter(q[:, 0], q[:, 1], s=1.4, color=SYN, lw=0)
for s in a.spines.values(): s.set_visible(False)

# ------------------------------------------------------------------ FINDINGS
rbox(0.6, 0.6, 98.8, 16.6, "white", BLACK, lw=0.8, r=1.4, z=1, ls=DOT)
T(2.0, 15.0, "Key findings  (Caltech-44 / Intel-5)", 6.6, ha="left", fontweight="bold")
items = [(check_icon, "96–99.6%", "accuracy kept\nat 75% synthetic"),
         (bin_icon, "97–99.5%", "kept by simply\nremoving real images"),
         (gauge_icon, "Δsyn ≈ 0", "−0.03 / +0.16 points,\nnone significant"),
         (dice, "≈ seed noise", "0.29 vs 0.24 points;\nsign agreed 5 of 15"),
         (target_icon, "82–97%", "accuracy with\nsynthetic images only"),
         (cluster_icon, "22–24%", "of real variety\n(recall)")]
w_item = 12.3
for i, (fn, big, small) in enumerate(items):
    x = 1.6 + i * w_item
    icx, icy = x + 2.2, 7.6
    if fn is check_icon: fn(icx, icy, 1.7)
    elif fn is bin_icon: fn(icx, icy, 3.6)
    elif fn is gauge_icon: fn(icx, icy - 0.8, 2.5)
    elif fn is dice: fn(icx - 1.1, icy + 0.7, 2.5, n=5); fn(icx + 0.6, icy - 0.5, 2.5, n=2)
    elif fn is target_icon: fn(icx - 0.3, icy - 0.3, 1.7)
    else: fn(icx, icy, 1.8)
    T(x + 4.4, 9.4, big, 6.9, ha="left", fontweight="bold")
    T(x + 4.4, 5.2, small, 4.9, ha="left", linespacing=1.15)
rbox(76.2, 2.0, 22.2, 11.4, "white", SYN, lw=1.0, r=1.0, z=3, ls=DOT)
bulb(79.4, 8.4, 1.5)
T(89.0, 9.4, "Informative", 8.2, fontweight="bold")
T(89.0, 6.6, "but redundant", 8.2, fontweight="bold")
T(87.3, 3.6, "Use a reduced-real control and a seed baseline", 4.8)

for ext in ("pdf", "png"):
    fig.savefig(os.path.join(args.out, f"fig0_overview.{ext}"), dpi=600 if ext == "pdf" else 300)
print("saved", os.path.join(args.out, "fig0_overview.pdf"))
