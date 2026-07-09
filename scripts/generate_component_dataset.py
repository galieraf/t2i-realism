import argparse
import csv
import json
from pathlib import Path

import torch
from diffusers import StableDiffusion3Pipeline


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_existing_metadata_paths(metadata_path: Path) -> set[str]:
    if not metadata_path.exists():
        return set()

    existing = set()

    with metadata_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            existing.add(row["image_path"])

    return existing


def append_metadata_row(metadata_path: Path, fieldnames: list[str], row: dict):
    file_exists = metadata_path.exists()

    with metadata_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def validate_components_config(config: dict):
    components = config["components"]
    combinations = config["combinations"]

    if not components:
        raise ValueError("components list is empty.")

    component_names = [component["name"] for component in components]

    if len(component_names) != len(set(component_names)):
        raise ValueError("Component names must be unique.")

    for component in components:
        if component["type"] not in {"positive", "negative"}:
            raise ValueError(
                f"Unsupported component type for {component['name']}: {component['type']}"
            )

    for combination in combinations:
        if len(combination) != len(components):
            raise ValueError(
                f"Combination {combination} has length {len(combination)}, "
                f"but expected {len(components)}."
            )

        if any(bit not in {"0", "1"} for bit in combination):
            raise ValueError(f"Combination must contain only 0/1 bits: {combination}")


def build_prompts(base_prompt: str, components: list[dict], combination: str):
    positive_parts = [base_prompt]
    negative_parts = []
    active_components = []
    labels = {}

    for component, bit in zip(components, combination):
        component_name = component["name"]
        component_type = component["type"]
        component_text = component["text"]

        is_active = int(bit)
        labels[f"label_{component_name}"] = is_active

        if is_active:
            active_components.append(component_name)

            if component_type == "positive":
                positive_parts.append(component_text)
            elif component_type == "negative":
                negative_parts.append(component_text)

    positive_prompt = ", ".join(positive_parts)
    negative_prompt = ", ".join(negative_parts)

    return positive_prompt, negative_prompt, active_components, labels


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        type=str,
        default="stabilityai/stable-diffusion-3.5-medium",
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default="data/prompts/base_prompts.json",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="data/prompts/prompt_splits.json",
    )
    parser.add_argument(
        "--components",
        type=str,
        default="data/prompts/prompt_components_v1.json",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="data/generated/sd35_components_v1",
    )
    parser.add_argument("--num_seeds", type=int, default=1)
    parser.add_argument("--seed_start", type=int, default=0)
    parser.add_argument("--limit_prompts", type=int, default=None)

    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--num_inference_steps", type=int, default=40)
    parser.add_argument("--guidance_scale", type=float, default=4.5)

    args = parser.parse_args()

    prompts_path = Path(args.prompts)
    splits_path = Path(args.splits)
    components_path = Path(args.components)

    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    metadata_path = output_dir / "metadata.csv"

    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_json(prompts_path)
    prompt_splits = load_json(splits_path)
    components_config = load_json(components_path)

    validate_components_config(components_config)

    components = components_config["components"]
    combinations = components_config["combinations"]

    if args.limit_prompts is not None:
        prompts = prompts[: args.limit_prompts]

    label_fields = [f"label_{component['name']}" for component in components]

    fieldnames = [
        "image_path",
        "prompt_id",
        "seed",
        "split",
        "combination_id",
        "active_components",
        "base_prompt",
        "positive_prompt",
        "negative_prompt",
    ] + label_fields

    existing_metadata_paths = load_existing_metadata_paths(metadata_path)

    print(f"Model: {args.model}")
    print(f"Prompts: {len(prompts)}")
    print(f"Combinations: {len(combinations)}")
    print(f"Seeds per prompt: {args.num_seeds}")
    print(f"Expected images: {len(prompts) * len(combinations) * args.num_seeds}")
    print(f"Output dir: {output_dir}")

    pipe = StableDiffusion3Pipeline.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
    )
    pipe = pipe.to("cuda")

    total = len(prompts) * len(combinations) * args.num_seeds
    done = 0

    for item in prompts:
        prompt_id = int(item["prompt_id"])
        base_prompt = item["base_prompt"]
        split = prompt_splits[str(prompt_id)]

        for seed_offset in range(args.num_seeds):
            seed = args.seed_start + seed_offset

            for combination in combinations:
                positive_prompt, negative_prompt, active_components, labels = build_prompts(
                    base_prompt=base_prompt,
                    components=components,
                    combination=combination,
                )

                filename = f"p{prompt_id:04d}_s{seed:04d}_c{combination}.png"
                image_path = images_dir / filename
                rel_image_path = str(Path("images") / filename)

                if not image_path.exists():
                    generator = torch.Generator(device="cuda").manual_seed(seed)

                    image = pipe(
                        prompt=positive_prompt,
                        negative_prompt=negative_prompt,
                        generator=generator,
                        width=args.width,
                        height=args.height,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=args.guidance_scale,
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
                        "split": split,
                        "combination_id": combination,
                        "active_components": ";".join(active_components),
                        "base_prompt": base_prompt,
                        "positive_prompt": positive_prompt,
                        "negative_prompt": negative_prompt,
                    }

                    row.update(labels)

                    append_metadata_row(
                        metadata_path=metadata_path,
                        fieldnames=fieldnames,
                        row=row,
                    )

                    existing_metadata_paths.add(rel_image_path)
                    print(f"Added metadata: {rel_image_path}")
                else:
                    print(f"Metadata already exists: {rel_image_path}")

                done += 1
                print(f"Progress: {done}/{total}")

    print(f"Done. Metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()