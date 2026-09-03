from __future__ import annotations

import argparse
import json
from pathlib import Path


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_base_prompts(base_prompts: object) -> list[dict]:
    if not isinstance(base_prompts, list) or not base_prompts:
        raise ValueError("The base-prompts file must contain a non-empty JSON list.")

    base_prompt_ids = []
    for index, item in enumerate(base_prompts):
        if not isinstance(item, dict):
            raise ValueError(f"Base prompt at index {index} must be a JSON object.")
        if "prompt_id" not in item or "base_prompt" not in item:
            raise ValueError(
                f"Base prompt at index {index} must contain prompt_id and base_prompt."
            )
        if not isinstance(item["base_prompt"], str) or not item["base_prompt"].strip():
            raise ValueError(f"Base prompt at index {index} has empty text.")
        base_prompt_ids.append(item["prompt_id"])

    if len(base_prompt_ids) != len(set(base_prompt_ids)):
        raise ValueError("Base prompt_id values must be unique.")

    return base_prompts


def validate_components(config: object) -> list[dict]:
    if not isinstance(config, dict) or not isinstance(config.get("components"), list):
        raise ValueError("The components file must contain a components JSON list.")

    components = config["components"]
    if not components:
        raise ValueError("The components list must not be empty.")

    names = []
    for index, component in enumerate(components):
        if not isinstance(component, dict):
            raise ValueError(f"Component at index {index} must be a JSON object.")

        name = component.get("name")
        text = component.get("text")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Component at index {index} has an invalid name.")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Component {name!r} has empty text.")
        names.append(name)

    if len(names) != len(set(names)):
        raise ValueError("Component names must be unique.")

    return components


def build_prompts(base_prompts: list[dict], components: list[dict]) -> list[dict]:
    """Create one plain and one single-modifier prompt for each base prompt."""
    prompts = []

    for base_item in base_prompts:
        base_prompt_id = base_item["prompt_id"]
        base_prompt = base_item["base_prompt"].strip()
        variants = [("none", "")] + [
            (component["name"], component["text"].strip())
            for component in components
        ]

        for modifier_name, modifier_text in variants:
            prompt_id = len(prompts)
            prompt = (
                base_prompt
                if modifier_name == "none"
                else f"{base_prompt}, {modifier_text}"
            )

            prompts.append(
                {
                    "prompt_id": prompt_id,
                    "base_prompt_id": base_prompt_id,
                    "base_prompt": base_prompt,
                    "modifier_name": modifier_name,
                    "modifier_text": modifier_text,
                    "prompt": prompt,
                }
            )

    return prompts


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Expand every base prompt into one plain prompt and one prompt per "
            "individual modifier. No modifier combinations are created."
        )
    )
    parser.add_argument(
        "--base-prompts",
        default="data/prompts/base_prompts.json",
        help="Input JSON containing the base prompts.",
    )
    parser.add_argument(
        "--components",
        default="data/prompts/prompt_components_v2.json",
        help="Input JSON containing the modifiers.",
    )
    parser.add_argument(
        "--output",
        default="data/prompts/prompts_v2.json",
        help="Output path for the expanded prompt list.",
    )
    args = parser.parse_args()

    base_prompts_path = Path(args.base_prompts)
    components_path = Path(args.components)
    output_path = Path(args.output)

    base_prompts = validate_base_prompts(load_json(base_prompts_path))
    components = validate_components(load_json(components_path))
    prompts = build_prompts(base_prompts, components)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(prompts, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(f"Base prompts: {len(base_prompts)}")
    print(f"Variants per base prompt: {len(components) + 1}")
    print(f"Total prompts: {len(prompts)}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
