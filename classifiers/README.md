# Prompt-component classification

## Prompt-component classifier

`classifiers/train_prompt_component_classifier.py` trains a six-output multi-label
ViT-B/16 classifier. It reads `image_path` and `modifier_name` from generated
image metadata, treating `none` as six absent components. The default
preprocessing is resize to 384x384, ImageNet normalization, and random
horizontal flipping.

Run one experiment per image-generation model, using a separate output
directory for each run:

```bash
.venv/bin/python classifiers/train_prompt_component_classifier.py \
	--metadata data/generated/FLUX.2_klein_9B_prompt_v2/metadata.csv \
	--image-root data/generated/FLUX.2_klein_9B_prompt_v2 \
	--output-dir outputs/flux2_klein_prompt_components

.venv/bin/python classifiers/train_prompt_component_classifier.py \
	--metadata data/generated/SD1.4_prompt_v2/metadata.csv \
	--image-root data/generated/SD1.4_prompt_v2 \
	--output-dir outputs/sd14_prompt_components

.venv/bin/python classifiers/train_prompt_component_classifier.py \
	--metadata data/generated/SD3.5_prompt_v2/metadata.csv \
	--image-root data/generated/SD3.5_prompt_v2 \
	--output-dir outputs/sd35_prompt_components
```

Use `--dry-run` first to validate metadata and image paths without loading
pretrained weights. Use `--no-horizontal-flip` when left/right orientation is
semantically important. Each run stores `best_model.pt`, `config.json`, and
`history.csv` with aggregate train/validation metrics for every epoch.
The best checkpoint (selected by validation macro-F1) is evaluated on validation
and test data, producing `val_metrics.json`, `test_metrics.json`,
`val_per_label_metrics.csv`, `test_per_label_metrics.csv`, and
`val_confusion_matrices.png` / `test_confusion_matrices.png`.
Use a new output directory for each retraining run; reusing one overwrites
the checkpoint, history, and reports.
Both classifiers default to at most 50 epochs (`--epochs`), with early stopping
after 5 consecutive epochs without improvement in validation F1
(`--early-stopping-patience`). Final reports use the best checkpoint.

Reported metrics:

- F1 per component and macro/micro F1, plus precision and recall.
- Accuracy per component; `hamming_accuracy` is the fraction of correct binary
  decisions, while `exact_match_accuracy` requires all components of an image
  to be correct.
- Balanced accuracy per component, `(sensitivity + specificity) / 2`, and
  its unweighted component mean, `macro_balanced_accuracy`.
- AU-ROC and equal-error rate (EER) per component, with macro (unweighted
  component mean) and micro (all image/component pairs pooled) aggregates.
  Both use probabilities before thresholding. EER is the intersection of
  FPR and FNR using linear interpolation along the empirical ROC, with tied
  scores grouped together; lower is better. It does not change the decision
  threshold used for F1, accuracy, or confusion matrices (`--threshold`, default
  0.5).
- One 2x2 confusion matrix per component in JSON and PNG, with true labels on
  rows and predicted labels on columns: `[[TN, FP], [FN, TP]]`. Scalar counts
  and positive/negative support are also included in the per-component CSV.

If a component has only one target class in a split, its AU-ROC, EER, and
balanced accuracy are recorded as JSON `null` (empty CSV cells) and excluded
from their macro averages. `valid_binary_labels` records how many components
contributed; if none do, those macro averages are also `null`. Undefined
precision, recall, and F1 use zero. Training metrics accumulate predictions
made during parameter updates; validation/test metrics evaluate fixed weights.

Run the metric and reporting checks without a GPU or pretrained weights:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_prompt_component_classifier.py'
```

Submit a GPU training job through Slurm by passing the classifier arguments
after the batch script. Add `--smoke-test` to run one tiny epoch and verify
weight loading, forward/backward training, checkpointing, and metric output:

```bash
sbatch jobs/classifiers/train_prompt_component_classifier.sbatch \
	--metadata data/generated/SD3.5_prompt_v2/metadata.csv \
	--image-root data/generated/SD3.5_prompt_v2 \
	--output-dir outputs/sd35_prompt_components_smoke \
	--smoke-test
```

The current v2 datasets contain either no modifier or one modifier per prompt,
so this model measures component presence but cannot learn interactions between
multiple simultaneous components until combination prompts are generated.

## Binary classifier for one component

`classifiers/train_binary_prompt_component_classifier.py` trains a separate
ViT-B/16 with one output: `0` = no modifier, `1` = only the chosen component.
Select the component with `--component` (one of the names in
`data/prompts/prompt_components_v2.json`). For example:

```bash
.venv/bin/python classifiers/train_binary_prompt_component_classifier.py \
  --component lighting \
  --metadata data/generated/SD3.5_prompt_v2/metadata.csv \
  --image-root data/generated/SD3.5_prompt_v2 \
  --output-dir outputs/sd35_binary_lighting \
  --dry-run
```

Remove `--dry-run` to train locally, or submit a GPU job:

```bash
sbatch jobs/classifiers/train_binary_prompt_component_classifier.sbatch \
  --component lighting \
  --metadata data/generated/SD3.5_prompt_v2/metadata.csv \
  --image-root data/generated/SD3.5_prompt_v2 \
  --output-dir outputs/sd35_binary_lighting
```

Use a separate output directory for each component, generator, and retraining
run. Other training options are shared with the multi-label script.

The script reads the existing metadata; no separate dataset preparation is
needed. It requires `base_prompt_id` and either `modifier_name` or the full
set of component `label_*` columns. Images with other components, including
combinations containing the selected component, are excluded. Existing splits
are preserved and checked for base-prompt leakage. If all split values are
absent, the full metadata is grouped and split before selecting the two classes.
Partially specified or unknown split values are rejected.

Every retained base prompt must have a baseline/selected-component pair with
matching `seed` and `model` when those fields are supplied. Missing or duplicate
members of a pair produce an error, rather than silently changing the class
balance. Only image paths used by the run are checked. `--dry-run` prints class
counts and validates paths without loading weights. `--smoke-test` selects up
to two complete pairs per split. `--max-train-images`, `--max-val-images`, and
`--max-test-images` also select whole pairs (odd limits round down; minimum 2).

The model uses BCE loss and a probability threshold of 0.5 by default. The best
checkpoint is selected by **validation F1 for the positive class**. Reports and
history include `f1`, `auroc`, `accuracy`, `balanced_accuracy`, and `eer`, plus
the shared aggregate fields. With one output, `macro_f1`/`micro_f1` equal the
positive-class F1; they are not an average of F1 for classes 0 and 1. Balanced
accuracy equals accuracy because both classes have equal support. Metrics use
all batches of a split together; AU-ROC and EER use unthresholded probabilities.
Validation/test confusion matrices use `[[TN, FP], [FN, TP]]` and are saved in
JSON and PNG. Checkpoint and report filenames match the multi-label script.

`selected_metadata.csv` records exactly which images, labels, and splits were
used. `config.json` records the selected component and class counts per split.

Run both classifier test suites without downloading weights:

```bash
.venv/bin/python -m unittest discover -s tests -p 'test*prompt_component_classifier.py'
```
