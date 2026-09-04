## Prompt-component classifier

`scripts/train_prompt_component_classifier.py` trains a six-output multi-label
ViT-B/16 classifier. It reads `image_path` and `modifier_name` from generated
image metadata, treating `none` as six absent components. The default
preprocessing is resize to 384x384, ImageNet normalization, and random
horizontal flipping.

Run one experiment per image-generation model, using a separate output
directory for each run:

```bash
.venv/bin/python scripts/train_prompt_component_classifier.py \
	--metadata data/generated/FLUX.2_klein_9B_prompt_v2/metadata.csv \
	--image-root data/generated/FLUX.2_klein_9B_prompt_v2 \
	--output-dir outputs/flux2_klein_prompt_components

.venv/bin/python scripts/train_prompt_component_classifier.py \
	--metadata data/generated/SD1.4_prompt_v2/metadata.csv \
	--image-root data/generated/SD1.4_prompt_v2 \
	--output-dir outputs/sd14_prompt_components

.venv/bin/python scripts/train_prompt_component_classifier.py \
	--metadata data/generated/SD3.5_prompt_v2/metadata.csv \
	--image-root data/generated/SD3.5_prompt_v2 \
	--output-dir outputs/sd35_prompt_components
```

Use `--dry-run` first to validate metadata and image paths without loading
pretrained weights. Use `--no-horizontal-flip` when left/right orientation is
semantically important. Each run stores `best_model.pt`, `config.json`,
`history.csv`, `test_metrics.json`, and `test_per_label_metrics.csv`.

Submit a GPU training job through Slurm by passing the classifier arguments
after the batch script. Add `--smoke-test` to run one tiny epoch and verify
weight loading, forward/backward training, checkpointing, and metric output:

```bash
sbatch scripts/train_prompt_component_classifier.sbatch \
	--metadata data/generated/SD3.5_prompt_v2/metadata.csv \
	--image-root data/generated/SD3.5_prompt_v2 \
	--output-dir outputs/sd35_prompt_components_smoke \
	--smoke-test
```

The current v2 datasets contain either no modifier or one modifier per prompt,
so this model measures component presence but cannot learn interactions between
multiple simultaneous components until combination prompts are generated.
