from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

from PIL import Image, UnidentifiedImageError


MODEL_ID = "CompVis/stable-diffusion-v1-4"
FIELDNAMES = [
    "image_path",
    "prompt_id",
    "seed",
    "split",
    "base_prompt_id",
    "modifier_name",
    "modifier_text",
    "base_prompt",
    "prompt",
    "model",
]


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_prompts(prompts: object) -> list[dict]:
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("The prompts file must contain a non-empty JSON list.")

    required_fields = {
        "prompt_id",
        "base_prompt_id",
        "modifier_name",
        "modifier_text",
        "base_prompt",
        "prompt",
    }
    prompt_ids = []

    for index, item in enumerate(prompts):
        if not isinstance(item, dict):
            raise ValueError(f"Prompt at index {index} must be a JSON object.")

        missing = required_fields - item.keys()
        if missing:
            raise ValueError(
                f"Prompt at index {index} is missing fields: {sorted(missing)}"
            )

        try:
            prompt_id = int(item["prompt_id"])
        except (TypeError, ValueError) as error:
            raise ValueError(f"Prompt at index {index} has an invalid prompt_id.") from error

        try:
            base_prompt_id = int(item["base_prompt_id"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Prompt at index {index} has an invalid base_prompt_id."
            ) from error

        if prompt_id < 0:
            raise ValueError(f"Prompt at index {index} has a negative prompt_id.")
        if base_prompt_id < 0:
            raise ValueError(f"Prompt at index {index} has a negative base_prompt_id.")
        if not isinstance(item["prompt"], str) or not item["prompt"].strip():
            raise ValueError(f"Prompt at index {index} has empty prompt text.")
        prompt_ids.append(prompt_id)

    if len(prompt_ids) != len(set(prompt_ids)):
        raise ValueError("prompt_id values must be unique.")

    return prompts


def validate_splits(prompt_splits: object, prompts: list[dict]):
    if not isinstance(prompt_splits, dict):
        raise ValueError("The splits file must contain a JSON object.")

    valid_splits = {"train", "val", "test"}
    missing_ids = []
    for item in prompts:
        prompt_id = str(item["prompt_id"])
        if prompt_id not in prompt_splits:
            missing_ids.append(prompt_id)
        elif prompt_splits[prompt_id] not in valid_splits:
            raise ValueError(
                f"Prompt {prompt_id} has invalid split {prompt_splits[prompt_id]!r}."
            )

    if missing_ids:
        preview = ", ".join(missing_ids[:10])
        raise ValueError(f"Splits are missing prompt IDs: {preview}")


def load_existing_metadata_paths(
    metadata_path: Path, seed_offset: int
) -> set[str]:
    if not metadata_path.exists():
        return set()

    with metadata_path.open("r", encoding="utf-8", newline="") as file:
        fcntl.flock(file, fcntl.LOCK_SH)
        if os.fstat(file.fileno()).st_size == 0:
            return set()
        reader = csv.DictReader(file)
        if reader.fieldnames != FIELDNAMES:
            raise ValueError(
                f"Unexpected columns in {metadata_path}. Expected {FIELDNAMES}, "
                f"found {reader.fieldnames}."
            )
        existing_paths = set()
        for row_number, row in enumerate(reader, start=2):
            if not row.get("image_path"):
                continue

            try:
                prompt_id = int(row["prompt_id"])
                base_prompt_id = int(row["base_prompt_id"])
                seed = int(row["seed"])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid prompt ID or seed in {metadata_path} row {row_number}."
                ) from error

            # Multiple offsets share this CSV; validate each row using its own seed.
            row_seed_offset = seed - base_prompt_id
            expected_path = str(
                Path("images") / f"p{prompt_id:04d}_s{seed:04d}.png"
            )
            if (
                prompt_id < 0 or base_prompt_id < 0 or row_seed_offset < 0
                or row["image_path"] != expected_path
            ):
                raise ValueError(
                    f"Inconsistent image path or seed in {metadata_path} row {row_number}."
                )

            if row_seed_offset == seed_offset:
                existing_paths.add(row["image_path"])

        return existing_paths


def append_metadata_row(metadata_path: Path, row: dict):
    # Lock header creation and the entire row, including the buffered flush.
    with metadata_path.open("a", encoding="utf-8", newline="") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        write_header = os.fstat(file.fileno()).st_size == 0
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        file.flush()


@contextmanager
def seed_offset_lock(output_dir: Path, seed_offset: int):
    # Distinct offsets can run together. The same offset must have only one writer
    # so that image temporary paths and cached metadata membership stay exclusive.
    # Keep the lock file in place: unlinking it could let jobs lock different inodes.
    lock_path = output_dir / f".seed_offset_{seed_offset}.lock"
    with lock_path.open("a") as file:
        try:
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(
                f"Another generator is already using --seed-offset {seed_offset} "
                f"in {output_dir}. Wait for that job to finish."
            ) from error
        yield


def image_is_complete(image_path: Path, expected_size: tuple[int, int]) -> bool:
    if not image_path.is_file():
        return False

    try:
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            return image.size == expected_size
    except (OSError, UnidentifiedImageError):
        return False


def save_image_atomically(image, image_path: Path):
    temporary_path = image_path.with_suffix(image_path.suffix + ".tmp")
    image.save(temporary_path, format="PNG")
    os.replace(temporary_path, image_path)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate the Stable Diffusion 1.4 prompt-v2 image dataset."
    )
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--prompts", default="data/prompts/prompts_v2.json")
    parser.add_argument("--splits", default="data/prompts/prompt_splits_v2.json")
    parser.add_argument("--output-dir", default="data/generated/SD1.4_prompt_v2")
    parser.add_argument(
        "--seed-offset",
        type=int,
        default=1000,
        help="Each seed is base_prompt_id plus this value.",
    )
    parser.add_argument("--limit-prompts", type=int, default=None)
    parser.add_argument(
        "--batch-size", type=int, default=2,
        help="Number of pending images generated per pipeline call (default: 2).",
    )
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--num-inference-steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=7.5)
    parser.add_argument("--disable-safety-checker", action="store_true",
                        help="Save generated images without the pipeline's NSFW checker.")
    return parser.parse_args()


def main():
    args = parse_args()

    if args.seed_offset < 0:
        raise ValueError("--seed-offset must be non-negative.")
    if args.limit_prompts is not None and args.limit_prompts < 1:
        raise ValueError("--limit-prompts must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with seed_offset_lock(output_dir, args.seed_offset):
        generate_dataset(args)


def generate_dataset(args):
    prompts_path = Path(args.prompts)
    splits_path = Path(args.splits)
    output_dir = Path(args.output_dir)
    images_dir = output_dir / "images"
    metadata_path = output_dir / "metadata.csv"

    prompts = validate_prompts(load_json(prompts_path))
    prompt_splits = load_json(splits_path)
    validate_splits(prompt_splits, prompts)

    if args.limit_prompts is not None:
        prompts = prompts[: args.limit_prompts]

    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    existing_metadata_paths = load_existing_metadata_paths(
        metadata_path, args.seed_offset
    )

    print(f"Model: {args.model}")
    print(f"Prompts/images: {len(prompts)}")
    print(f"Batch size: {args.batch_size}")
    print(f"Seed rule: base_prompt_id + {args.seed_offset}")
    print(f"Output directory: {output_dir}")

    def record_metadata(index, row):
        relative_image_path = row["image_path"]
        if relative_image_path not in existing_metadata_paths:
            append_metadata_row(metadata_path, row)
            existing_metadata_paths.add(relative_image_path)
            print(f"[{index}/{len(prompts)}] Added metadata: {relative_image_path}")

    pending = []
    for index, item in enumerate(prompts, start=1):
        prompt_id = int(item["prompt_id"])
        seed = int(item["base_prompt_id"]) + args.seed_offset
        filename = f"p{prompt_id:04d}_s{seed:04d}.png"
        image_path = images_dir / filename
        relative_image_path = str(Path("images") / filename)
        row = {
            "image_path": relative_image_path,
            "prompt_id": prompt_id,
            "seed": seed,
            "split": prompt_splits[str(item["prompt_id"])],
            "base_prompt_id": item["base_prompt_id"],
            "modifier_name": item["modifier_name"],
            "modifier_text": item["modifier_text"],
            "base_prompt": item["base_prompt"],
            "prompt": item["prompt"],
            "model": args.model,
        }

        if (prompt_id not in getattr(args, "force_prompt_ids", ())
                and image_is_complete(image_path, (args.width, args.height))):
            print(f"[{index}/{len(prompts)}] Skipping existing image: {image_path}")
            record_metadata(index, row)
        else:
            pending.append((index, row))

    print(f"Images to generate: {len(pending)}; skipped: {len(prompts) - len(pending)}")
    if pending:
        import torch
        from diffusers import StableDiffusionPipeline

        load_started = perf_counter()
        load_options = {"torch_dtype": torch.float16}
        if getattr(args, "disable_safety_checker", False):
            load_options.update(safety_checker=None, requires_safety_checker=False)
            print("Pipeline safety checker: disabled")
        pipe = StableDiffusionPipeline.from_pretrained(
            args.model,
            **load_options,
        ).to("cuda")
        print(f"Pipeline loaded in {perf_counter() - load_started:.2f}s")

        torch.cuda.synchronize()
        generation_started = perf_counter()
        num_batches = (len(pending) + args.batch_size - 1) // args.batch_size
        for batch_number, start in enumerate(range(0, len(pending), args.batch_size), start=1):
            batch = pending[start : start + args.batch_size]
            batch_started = perf_counter()
            # Separate generators preserve each base prompt seed, even across batches.
            generators = [
                torch.Generator(device="cuda").manual_seed(row["seed"])
                for _, row in batch
            ]
            pipeline_started = perf_counter()
            pipeline_output = pipe(
                prompt=[row["prompt"] for _, row in batch],
                generator=generators,
                width=args.width,
                height=args.height,
                num_inference_steps=args.num_inference_steps,
                guidance_scale=args.guidance_scale,
            )
            images = pipeline_output.images
            safety_flags = getattr(pipeline_output, "nsfw_content_detected", None)
            if safety_flags is not None and len(safety_flags) != len(images):
                raise RuntimeError("Pipeline NSFW flags do not match the image batch.")
            torch.cuda.synchronize()
            pipeline_seconds = perf_counter() - pipeline_started
            if len(images) != len(batch):
                raise RuntimeError(f"Expected {len(batch)} images, received {len(images)}.")

            for batch_index, ((index, row), image) in enumerate(zip(batch, images)):
                image_path = output_dir / row["image_path"]
                save_image_atomically(image, image_path)
                callback = getattr(args, "image_result_callback", None)
                if callback is not None:
                    flag = None if safety_flags is None else safety_flags[batch_index]
                    callback(row, None if flag is None else bool(flag))
                print(f"[{index}/{len(prompts)}] Saved image: {image_path}")
                record_metadata(index, row)

            batch_seconds = perf_counter() - batch_started
            print(
                f"Batch {batch_number}/{num_batches}: {len(batch)} images; "
                f"pipeline={pipeline_seconds:.2f}s; "
                f"total including save/metadata={batch_seconds:.2f}s; "
                f"{batch_seconds / len(batch):.2f}s/image"
            )

        generation_seconds = perf_counter() - generation_started
        print(
            f"Generated {len(pending)} images in {generation_seconds:.2f}s; "
            f"average={generation_seconds / len(pending):.2f}s/image "
            "(including save/metadata, excluding model load and existing-file checks)"
        )

    print(f"Done. Metadata saved to {metadata_path}")


if __name__ == "__main__":
    main()
