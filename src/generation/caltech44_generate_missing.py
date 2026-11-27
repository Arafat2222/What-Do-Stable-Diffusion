r"""
Generate only the synthetic images that are missing in AllSyn, so that
caltech44_make_mixtures.py can fill every class of Real25Syn75 / Real50Syn50 / Real75Syn25.

For every class:  needed = max over mixtures (|RealAll| - |RealXX|)   (= Real25Syn75 need)
                  missing = needed - (images already in AllSyn)

In the original run this was:
    horse 62, motorbikes 379, mushroom 21, watch 20   -> 482 images in total
(the script recomputes it from the folders, so it is always up to date)

Same generator settings as the original AllSyn images:
Stable Diffusion v1.5, fp16, 20 steps, guidance 7.5, same negative prompt,
safety checker off, same prompt banks. The image size is copied from the images
already in AllSyn/<class>, so the new images match the old ones.

New files are named <class>_gen_0000.png ... and never overwrite existing files.
Run it again after an interruption: it only generates what is still missing.

After it finishes, run caltech44_make_mixtures.py again.
"""

import os
import re
import random
import torch
from PIL import Image
from diffusers import StableDiffusionPipeline

# =========================================================
# 1) CONFIG
# =========================================================
ROOT = os.environ.get("CALTECH44_ROOT", "data/caltech44")
REAL_ALL = os.path.join(ROOT, "RealAll")
ALL_SYN = os.path.join(ROOT, "AllSyn")
REAL_SUBSETS = ["Real25", "Real50", "Real75"]

# the old "runwayml/stable-diffusion-v1-5" repo was removed from Hugging Face;
# this is the official copy of the same weights. A local folder path also works.
MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

SEED = 2026                    # different from earlier runs -> new images
BATCH_SIZE = 4                 # reduce to 1-2 if you run out of GPU memory
NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 7.5
DEFAULT_SIZE = 512             # used only if a class folder in AllSyn is empty
EXTRA_MARGIN = 0               # set e.g. 5 to generate a few spare images per class

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32

NEGATIVE_PROMPT = (
    "high resolution, 4k, 8k, ultra hd, overly sharp, watermark, text, logo, "
    "extra limbs, duplicate, deformed, distorted, cropped, unrealistic, noisy"
)

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# =========================================================
# 2) CLASS LABELS + CATEGORIES (folder name -> text label)
# =========================================================
OBJECT_LABELS = {
    "airplanes": "airplane", "ak47": "AK-47 rifle", "bat": "bat animal", "bear": "bear",
    "bonsai": "bonsai tree", "brain": "human brain anatomical model", "bulldozer": "bulldozer",
    "butterfly": "butterfly", "cactus": "cactus", "camel": "camel", "cockroach": "cockroach",
    "computer_keyboard": "computer keyboard", "computer_monitor": "computer monitor",
    "computer_mouse": "computer mouse", "conch": "conch shell", "cormorant": "cormorant bird",
    "crab": "crab", "dog": "dog", "duck": "duck", "electric_guitar": "electric guitar",
    "elephant": "elephant", "fighter": "fighter jet", "fire_truck": "fire truck", "frog": "frog",
    "goat": "goat", "goldfish": "goldfish", "goose": "goose", "grasshopper": "grasshopper",
    "helicopter": "helicopter", "horse": "horse", "kangaroo": "kangaroo", "knife": "knife",
    "motorbikes": "motorbike", "mushroom": "mushroom", "octopus": "octopus", "owl": "owl",
    "palm-tree": "palm tree", "penguin": "penguin", "tomato": "tomato", "umbrella": "umbrella",
    "watch": "wristwatch", "waterfall": "waterfall", "watermelon": "watermelon", "zebra": "zebra",
}

CATEGORY_MAP = {
    "airplanes": "aircraft", "fighter": "aircraft", "helicopter": "aircraft",
    "bulldozer": "vehicle", "fire_truck": "vehicle", "motorbikes": "vehicle",
    "ak47": "tool_object", "knife": "tool_object",
    "electric_guitar": "indoor_object", "computer_keyboard": "indoor_object",
    "computer_monitor": "indoor_object", "computer_mouse": "indoor_object", "watch": "indoor_object",
    "umbrella": "object_general",
    "bat": "animal", "bear": "animal", "camel": "animal", "cockroach": "animal", "cormorant": "animal",
    "crab": "animal", "dog": "animal", "duck": "animal", "elephant": "animal", "frog": "animal",
    "goat": "animal", "goldfish": "animal", "goose": "animal", "grasshopper": "animal",
    "horse": "animal", "kangaroo": "animal", "octopus": "animal", "owl": "animal",
    "penguin": "animal", "zebra": "animal", "butterfly": "animal",
    "bonsai": "plant", "cactus": "plant", "mushroom": "plant", "palm-tree": "plant",
    "tomato": "plant", "watermelon": "plant",
    "conch": "nature_object", "waterfall": "landscape", "brain": "medical",
}

ENVIRONMENTS = {
    "aircraft": ["flying in a clear sky with soft daylight", "parked on a runway in foggy weather",
                 "at dusk in a dark moody atmosphere", "in soft haze with slightly blurred distant background",
                 "under cloudy clear visibility conditions", "on a runway at night with dim lighting",
                 "in misty air with cinematic mood", "with motion blur in a realistic flight scene"],
    "vehicle": ["on a dark road with low light", "in foggy weather on rough ground",
                "in clear daylight with realistic shadows", "with slightly blurred background on an outdoor road",
                "in a dim industrial yard", "during overcast weather with soft haze",
                "at night with dramatic low lighting", "with shallow depth of field and clear subject focus"],
    "animal": ["in a dark natural environment", "in foggy weather with soft diffused light",
               "in clear daylight with natural background", "with blurred background and clear subject focus",
               "at night with moody cinematic lighting", "near water in misty conditions",
               "in low light with realistic texture", "in a wildlife scene with shallow depth of field"],
    "plant": ["in a dark garden environment", "in foggy outdoor weather",
              "in clear daylight with natural background", "with blurred background and soft focus around the subject",
              "in low light with dramatic shadows", "with water droplets in misty weather",
              "under soft cloudy daylight", "in a minimal setting with clear subject visibility"],
    "indoor_object": ["on a desk in dark room lighting", "in foggy glass-window atmosphere",
                      "in clear indoor daylight", "with blurred background in a realistic setup",
                      "under dim studio lighting", "on a dark background with clear object focus",
                      "in low light cinematic mood", "with shallow depth of field and soft blur"],
    "tool_object": ["on a dark textured surface", "in foggy cinematic atmosphere", "in clear studio lighting",
                    "with blurred background and sharp subject", "under low light with realistic shadows",
                    "on a table in dim indoor lighting", "in moody close-up photography style",
                    "with shallow depth of field and clear object details"],
    "object_general": ["in a dark environment with dramatic shadows", "in foggy weather with soft diffused light",
                       "in clear lighting with realistic detail", "with blurred background and focused subject",
                       "under low light cinematic mood", "with shallow depth of field", "in a misty atmosphere",
                       "with clear visibility and natural texture"],
    "nature_object": ["on a dark beach surface", "in foggy coastal weather",
                      "in clear daylight near natural surroundings", "with blurred background and realistic texture",
                      "under low light near water", "in a misty shoreline atmosphere",
                      "with shallow depth of field and clear subject", "in dim natural lighting"],
    "landscape": ["in dark moody forest atmosphere", "in foggy weather with dense mist",
                  "in clear daylight with natural scenery", "with soft blur from water motion",
                  "under overcast low light conditions", "in a cinematic misty landscape",
                  "with clear foreground and hazy background", "in dim natural lighting with realistic details"],
    "medical": ["on a dark laboratory table", "in foggy glass-room atmosphere", "in clear studio lighting",
                "with blurred background in a research setup", "under low light with dramatic shadows",
                "in a dim museum display", "with shallow depth of field and clear structure",
                "in soft diffused lighting"],
}

STYLE_PHRASES = ["realistic photo", "natural realistic photograph",
                 "professional realistic image", "subject-focused realistic photo"]
COMPOSITION_PHRASES = ["single individual object", "centered composition", "subject clearly visible",
                       "isolated main subject", "prominent foreground subject"]
QUALITY_PHRASES = ["realistic texture", "natural lighting", "soft details",
                   "clear subject focus", "slight background blur", "normal resolution"]


# =========================================================
# 3) HELPERS
# =========================================================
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
    if not os.path.isdir(root):
        return {}
    return {norm(d): d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))}


def label_for(folder):
    key = norm(folder)
    for k, v in OBJECT_LABELS.items():
        if norm(k) == key:
            return v, CATEGORY_MAP.get(k, "object_general")
    return folder.replace("_", " ").replace("-", " "), "object_general"


def build_prompt(rng, label, category):
    style = rng.choice(STYLE_PHRASES)
    env = rng.choice(ENVIRONMENTS[category])
    comp = rng.choice(COMPOSITION_PHRASES)
    q1, q2 = rng.sample(QUALITY_PHRASES, 2)
    return f"{style} of a {label}, {env}, {comp}, {q1}, {q2}"


def size_of_existing(folder):
    imgs = list_images(folder)
    if not imgs:
        return DEFAULT_SIZE, DEFAULT_SIZE
    with Image.open(os.path.join(folder, imgs[0])) as im:
        w, h = im.size
    return (w // 8) * 8, (h // 8) * 8            # SD needs multiples of 8


def compute_plan():
    real_all = class_map(REAL_ALL)
    syn_all = class_map(ALL_SYN)
    subsets = {s: class_map(os.path.join(ROOT, s)) for s in REAL_SUBSETS}
    plan = []
    for k in sorted(real_all):
        cls = real_all[k]
        total = len(list_images(os.path.join(REAL_ALL, cls)))
        needs = []
        for s, m in subsets.items():
            n_real = len(list_images(os.path.join(ROOT, s, m[k]))) if k in m else 0
            needs.append(total - n_real)
        needed = max(needs) + EXTRA_MARGIN
        syn_folder = syn_all.get(k, cls)               # create with RealAll name if missing
        have = len(list_images(os.path.join(ALL_SYN, syn_folder)))
        if needed > have:
            plan.append((syn_folder, needed - have, have, needed))
    return plan


# =========================================================
# 4) MAIN
# =========================================================
def main():
    plan = compute_plan()
    if not plan:
        print("Nothing to generate - AllSyn already has enough images for every class.")
        return

    print("Images to generate:")
    for cls, missing, have, needed in plan:
        print(f"  {cls:22s} have {have:4d}  need {needed:4d}  -> generate {missing}")
    print(f"  TOTAL: {sum(p[1] for p in plan)} images\n")

    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=DTYPE, safety_checker=None)
    pipe = pipe.to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()

    for cls, missing, have, needed in plan:
        out_dir = os.path.join(ALL_SYN, cls)
        os.makedirs(out_dir, exist_ok=True)
        width, height = size_of_existing(out_dir)
        label, category = label_for(cls)
        rng = random.Random(f"{SEED}-{cls}-{have}")   # new stream after a restart -> no duplicates
        print(f"[{cls}] label='{label}' category={category} size={width}x{height} -> {missing} images")

        idx, done = 0, 0
        while done < missing:
            n = min(BATCH_SIZE, missing - done)
            prompts = [build_prompt(rng, label, category) for _ in range(n)]
            gens = [torch.Generator(device=DEVICE).manual_seed(rng.randint(0, 2**31 - 1)) for _ in range(n)]
            with torch.inference_mode():
                images = pipe(prompts, negative_prompt=[NEGATIVE_PROMPT] * n,
                              num_inference_steps=NUM_INFERENCE_STEPS, guidance_scale=GUIDANCE_SCALE,
                              height=height, width=width, generator=gens).images
            for img in images:
                while os.path.exists(os.path.join(out_dir, f"{cls}_gen_{idx:04d}.png")):
                    idx += 1                                   # never overwrite
                img.save(os.path.join(out_dir, f"{cls}_gen_{idx:04d}.png"))
                idx += 1
            done += n
            print(f"   {done}/{missing}")

    print("\nDone. Now run caltech44_make_mixtures.py again.")


if __name__ == "__main__":
    main()
