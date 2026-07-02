import csv
import json
from pathlib import Path

import torch
from diffusers import StableDiffusion3Pipeline


MODEL_ID = "stabilityai/stable-diffusion-3.5-medium"

BASE_PROMPTS_PATH = Path("data/base_prompts.json")
PROMPT_SPLITS_PATH = Path("data/prompt_splits.json")

#OUTPUT_DIR = Path("data/generated/sd35_negative_v1")
OUTPUT_DIR = Path("data/generated/sd35_negative_debug")
IMAGES_DIR = OUTPUT_DIR / "images"
METADATA_PATH = OUTPUT_DIR / "metadata.csv"

NEGATIVE_PROMPT = (
    "blurry, low quality, distorted, deformed, bad anatomy, bad hands, "
    "extra fingers, missing fingers, artifacts, unrealistic skin"
)

NUM_SEEDS = 1
WIDTH = 512
HEIGHT = 512
NUM_INFERENCE_STEPS = 40
GUIDANCE_SCALE = 4.5

FIELDNAMES = [
    "image_path",
    "prompt_id",
    "seed",
    "condition",
    "label",
    "split",
    "base_prompt",
    "negative_prompt",
]


def load_existing_metadata_paths():
    if not METADATA_PATH.exists():
        return set()

    existing = set()

    with METADATA_PATH.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            existing.add(row["image_path"])

    return existing


def append_metadata_row(row: dict):
    file_exists = METADATA_PATH.exists()

    with METADATA_PATH.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    with BASE_PROMPTS_PATH.open("r", encoding="utf-8") as f:
        prompts = json.load(f)
    prompts = prompts[:2]
    with PROMPT_SPLITS_PATH.open("r", encoding="utf-8") as f:
        prompt_splits = json.load(f)

    existing_metadata_paths = load_existing_metadata_paths()

    pipe = StableDiffusion3Pipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
    )
    pipe = pipe.to("cuda")

    for item in prompts:
        prompt_id = item["prompt_id"]
        base_prompt = item["base_prompt"]
        split = prompt_splits[str(prompt_id)]

        for seed in range(NUM_SEEDS):
            conditions = [
                {
                    "condition": "no_negative",
                    "label": 0,
                    "negative_prompt": "",
                },
                {
                    "condition": "with_negative",
                    "label": 1,
                    "negative_prompt": NEGATIVE_PROMPT,
                },
            ]

            for condition_info in conditions:
                condition = condition_info["condition"]
                label = condition_info["label"]
                negative_prompt = condition_info["negative_prompt"]

                filename = f"p{prompt_id:04d}_s{seed:04d}_{condition}.png"
                image_path = IMAGES_DIR / filename
                rel_image_path = str(Path("images") / filename)

                if not image_path.exists():
                    generator = torch.Generator(device="cuda").manual_seed(seed)

                    image = pipe(
                        prompt=base_prompt,
                        negative_prompt=negative_prompt,
                        generator=generator,
                        width=WIDTH,
                        height=HEIGHT,
                        num_inference_steps=NUM_INFERENCE_STEPS,
                        guidance_scale=GUIDANCE_SCALE,
                    ).images[0]

                    image.save(image_path)
                    print(f"Saved image: {image_path}")
                else:
                    print(f"Skipping existing image: {image_path}")

                if rel_image_path not in existing_metadata_paths:
                    row = {
                        "image_path": rel_image_path,
                        "prompt_id": prompt_id,
                        "seed": seed,
                        "condition": condition,
                        "label": label,
                        "split": split,
                        "base_prompt": base_prompt,
                        "negative_prompt": negative_prompt,
                    }

                    append_metadata_row(row)
                    existing_metadata_paths.add(rel_image_path)
                    print(f"Added metadata: {rel_image_path}")
                else:
                    print(f"Metadata already exists: {rel_image_path}")

    print(f"Done. Metadata saved to {METADATA_PATH}")


if __name__ == "__main__":
    main()