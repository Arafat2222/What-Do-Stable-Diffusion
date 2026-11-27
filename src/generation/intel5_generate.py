r"""
Generate Stable Diffusion v1.5 images for the Intel scene task so that SynAll has
exactly as many images per class as RealAll.

  Real (count reference) : data/intel5/RealAll
  Synthetic (output)     : data/intel5/SynAll      (created if missing)
  Classes                : buildings, forest, mountain, sea, street

Same generator settings as the Caltech-44 images in the paper:
Stable Diffusion v1.5, fp16, 512 x 512, 20 steps, guidance 7.5, safety checker off,
one random seed per image, same template, same style / quality phrases and the same
negative prompt. Only the label and the environment phrases are scene-specific.

Only the missing images are generated, so the script can be stopped and restarted.
Files are named <class>_gen_0000.png ... and never overwrite existing files.
"""

import os
import random
import torch
from diffusers import StableDiffusionPipeline

# =========================================================
# 1) CONFIG
# =========================================================
REAL_DIR = os.path.join(os.environ.get("INTEL5_ROOT", "data/intel5"), "RealAll")
SYN_DIR = os.path.join(os.environ.get("INTEL5_ROOT", "data/intel5"), "SynAll")
CLASSES = ["buildings", "forest", "mountain", "sea", "street"]

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"   # or a local folder path
SEED = 2026
BATCH_SIZE = 4                  # lower to 1-2 if GPU memory runs out
NUM_INFERENCE_STEPS = 20
GUIDANCE_SCALE = 7.5
WIDTH = HEIGHT = 512

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEVICE == "cuda" else torch.float32
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

NEGATIVE_PROMPT = (
    "high resolution, 4k, 8k, ultra hd, overly sharp, watermark, text, logo, "
    "extra limbs, duplicate, deformed, distorted, cropped, unrealistic, noisy"
)

# =========================================================
# 2) PROMPT BANKS (same template as the paper)
#    {style} of a {label}, {environment}, {composition}, {quality1}, {quality2}
# =========================================================
LABELS = {
    "buildings": "group of city buildings",
    "forest": "forest",
    "mountain": "mountain landscape",
    "sea": "sea view",
    "street": "city street",
}

ENVIRONMENTS = {
    "buildings": ["in clear daylight with realistic shadows", "in foggy weather with soft haze",
                  "at dusk with dim lighting", "under an overcast sky",
                  "with slightly blurred background", "at night with city lights",
                  "in misty morning air", "with shallow depth of field and clear facade details"],
    "forest": ["in clear daylight with sunlight through the trees", "in foggy weather with dense mist",
               "in a dark moody atmosphere", "under soft cloudy daylight",
               "with slightly blurred background foliage", "in low light with realistic texture",
               "in misty morning conditions", "with clear foreground trees and hazy background"],
    "mountain": ["in clear daylight with a blue sky", "in foggy weather with low clouds",
                 "at dusk in a dark moody atmosphere", "under overcast low light conditions",
                 "in soft haze with a blurred distant background", "with snow-covered peaks in soft light",
                 "in a cinematic misty landscape", "with clear foreground and hazy background"],
    "sea": ["in clear daylight with calm water", "in foggy coastal weather",
            "at dusk with dim lighting over the water", "under an overcast sky",
            "with soft blur from wave motion", "in a misty shoreline atmosphere",
            "in low light near the horizon", "with clear horizon and natural texture"],
    "street": ["in clear daylight with realistic shadows", "in foggy weather with soft diffused light",
               "at night with dim street lighting", "under an overcast sky",
               "with slightly blurred background traffic", "in misty morning air",
               "in low light with realistic texture", "with shallow depth of field and clear road details"],
}

STYLE_PHRASES = ["realistic photo", "natural realistic photograph",
                 "professional realistic image", "subject-focused realistic photo"]
COMPOSITION_PHRASES = ["wide scene view", "centered composition", "scene clearly visible",
                       "natural scene layout", "prominent main scene"]
QUALITY_PHRASES = ["realistic texture", "natural lighting", "soft details",
                   "clear subject focus", "slight background blur", "normal resolution"]


def build_prompt(rng, cls):
    style = rng.choice(STYLE_PHRASES)
    env = rng.choice(ENVIRONMENTS[cls])
    comp = rng.choice(COMPOSITION_PHRASES)
    q1, q2 = rng.sample(QUALITY_PHRASES, 2)
    return f"{style} of a {LABELS[cls]}, {env}, {comp}, {q1}, {q2}"


def count_images(folder):
    if not os.path.isdir(folder):
        return 0
    return sum(1 for f in os.listdir(folder)
               if os.path.splitext(f)[1].lower() in IMG_EXT and os.path.isfile(os.path.join(folder, f)))


# =========================================================
# 3) MAIN
# =========================================================
def main():
    plan = []
    print(f"{'class':12s}{'real':>8s}{'synthetic':>11s}{'to generate':>13s}")
    for cls in CLASSES:
        need = count_images(os.path.join(REAL_DIR, cls))
        have = count_images(os.path.join(SYN_DIR, cls))
        todo = max(need - have, 0)
        print(f"{cls:12s}{need:8d}{have:11d}{todo:13d}")
        if need == 0:
            print(f"  WARNING: no real images found for '{cls}' in {REAL_DIR}")
        if todo > 0:
            plan.append((cls, todo, have))
    total = sum(p[1] for p in plan)
    print(f"TOTAL to generate: {total}\n")
    if not plan:
        print("Nothing to generate - SynAll already matches RealAll.")
        return

    print("GPU:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "none (CPU, very slow)")
    pipe = StableDiffusionPipeline.from_pretrained(MODEL_ID, torch_dtype=DTYPE, safety_checker=None).to(DEVICE)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()

    for cls, todo, have in plan:
        out_dir = os.path.join(SYN_DIR, cls)
        os.makedirs(out_dir, exist_ok=True)
        rng = random.Random(f"{SEED}-{cls}-{have}")        # new stream after a restart
        print(f"[{cls}] label='{LABELS[cls]}' -> {todo} images")
        idx, done = 0, 0
        while done < todo:
            n = min(BATCH_SIZE, todo - done)
            prompts = [build_prompt(rng, cls) for _ in range(n)]
            gens = [torch.Generator(device=DEVICE).manual_seed(rng.randint(0, 2**31 - 1)) for _ in range(n)]
            with torch.inference_mode():
                images = pipe(prompts, negative_prompt=[NEGATIVE_PROMPT] * n,
                              num_inference_steps=NUM_INFERENCE_STEPS, guidance_scale=GUIDANCE_SCALE,
                              height=HEIGHT, width=WIDTH, generator=gens).images
            for img in images:
                while os.path.exists(os.path.join(out_dir, f"{cls}_gen_{idx:04d}.png")):
                    idx += 1
                img.save(os.path.join(out_dir, f"{cls}_gen_{idx:04d}.png"))
                idx += 1
            done += n
            if done % 100 < n or done == todo:
                print(f"   {done}/{todo}")

    print("\nDone. Final counts:")
    for cls in CLASSES:
        print(f"  {cls:12s} real {count_images(os.path.join(REAL_DIR, cls)):6d}   "
              f"synthetic {count_images(os.path.join(SYN_DIR, cls)):6d}")


if __name__ == "__main__":
    main()