# LAION-Face experiment plan for BLIP recaptioning and image regeneration

This plan records the project review on 23 October 2026. At the time of review,
captioning, generation, dependency installation, and metric recalculation
were pending.

The revised workflow has been implemented. [BLIP_README.md](../../experiments/laion_face/BLIP_README.md)
documents the commands and file formats. For the new plots, use two distances:
from each generated image to its source photograph and to the modifier-free
BLIP caption of that photograph. Use the original LAION captions for the
original experiment's plots.

The goal is to measure how replacing the original LAION text with descriptions
from `Salesforce/blip-image-captioning-base` affects similarity to real photos,
text correspondence, and the effect of each modifier. The primary comparison
holds the photograph, generator, modifier, seed, and generation settings fixed
while changing the caption source.

1. **Freeze the original experiment and comparison protocol.**

   Use exactly the 1,000 records in `data/laion_face_keep1k_v1` in their saved
   order. Read the frozen selection through `load_experiment()` and verify the
   photographs' SHA-256 hashes. Preserve the original `sample_id`,
   `base_prompt_id`, `image_path`, `sha256`, record order, and modifier
   snapshot. Use the recorded gallery decisions from the frozen selection.

   At review time, all three original `generation_status.json` files reported
   `complete=true`, and each metadata file contained 7,000 rows. FID/KID,
   precision/recall, and CLIP distances were already saved. Before reusing
   results, verify that their manifests and hashes match the current images
   and protocol.

   Generate **21,000 new images** from the 1,000 BLIP captions, seven variants,
   and three generators, with 7,000 images per generator. The original images
   serve as the control when their configuration and source data match.

   The seven variants are `none`, `detail_quality`, `lighting`,
   `photographic_style`, `human_anatomy`, `filename_cue`, and
   `photographic_imperfections`. Each prompt consists of the caption alone
   or `caption + ", " + modifier_text`.

   The saved `run_config.json` files confirm the settings below. Use those
   files as the source for batch size, dtype, offload, scheduler and engine
   parameters, and package versions.

   | Generator | Model | Size | Steps | CFG | Dtype |
   | --- | --- | --- | --- | --- | --- |
   | SD1.4 | CompVis/stable-diffusion-v1-4 | 512×512 | 50 | 7.5 | FP16 |
   | SD3.5 | stabilityai/stable-diffusion-3.5-medium | 512×512 | 40 | 4.5 | BF16 |
   | FLUX.2_klein_9B | black-forest-labs/FLUX.2-klein-9B | 512×512 | 4 | 1.0 | BF16 |

   All three runs used batch size 2 and `seed = base_prompt_id + 1000`. FLUX
   uses model CPU offload. The existing run in `SD1.4` used a disabled safety
   checker. Pass `--disable-safety-checker` to reproduce that run and specify
   `--output-dir` if needed because the flag changes the default directory name.
   The same numeric seed can produce different latent noise across architectures.

2. **Verify BLIP and prepare a dedicated captioning job.**

   The selected checkpoint is BLIP with ViT-base trained for COCO image
   captioning. It can generate captions with or without a text prefix. For
   this experiment, feed the original photograph alone so the model writes
   an independent description. [Model card](https://huggingface.co/Salesforce/blip-image-captioning-base).

   Use `BlipProcessor` and `BlipForConditionalGeneration` directly. Transformers
   v5 removed the `image-to-text` pipeline, and the project used version 5.12.1
   at review time. [Loading instructions](https://huggingface.co/Salesforce/blip-image-captioning-base#usage).

   The checkpoint's main branch offered its weights in a `pytorch_model.bin`
   file of about 990 MB. That version of Transformers requires PyTorch 2.6 or
   newer to load the file, and the main project uses 2.5.1+cu124. Create a separate
   captioning environment with pinned, compatible versions of PyTorch and
   Transformers and verify it with a short run. Keep the generation environment
   for experimental comparability. Use the loader's supported PyTorch versions.
   The local check is `check_torch_load_is_safe()` in
   `.venv/lib/python3.12/site-packages/transformers/utils/import_utils.py`.
   [Checkpoint files](https://huggingface.co/Salesforce/blip-image-captioning-base/tree/main).

   Record the resolved commit SHA for the model and processor/tokenizer, hashes
   of downloaded files, package versions, device, dtype, and decoding settings.
   Use the same immutable revision for every `from_pretrained()` call. Verify
   access to the weights and generate one caption before submitting the full job.

   Start the pilot with `do_sample=False`, `num_beams=3`,
   `num_return_sequences=1`, `max_new_tokens=50`, and `length_penalty=1.0`.
   Freeze the final configuration after the pilot. Generate one caption per
   photo without selecting among alternatives by their later metric scores.
   Use `eval()` and `torch.inference_mode()`. Reproducibility applies to the
   recorded settings and environment. Captions can differ across devices or
   dtypes.

   Read the full RGB photograph from disk and pass it to the standard processor.
   The processor handles resizing and normalization, and its configuration sets
   the size to 384. [Preprocessor configuration](https://huggingface.co/Salesforce/blip-image-captioning-base/blob/main/preprocessor_config.json).

3. **Implement resumable captioning.**

   The new `caption_laion_face_blip.py` accepts `--reference-dir`,
   `--output-dir`, `--model`, `--revision`, `--device`, `--dtype`,
   `--batch-size`, decoding options, `--max-images`, `--offline`, and
   `--dry-run`. The dedicated `caption_blip.sbatch` uses the captioning
   environment.

   `--dry-run` validates the source snapshot, paths, IDs, and hashes without
   loading weights or writing results. `--max-images` limits a pilot so the
   same run can continue to all 1,000 photographs.

   Write `run_config.json`, `captions.jsonl`, `status.json`, and
   `caption_audit.csv` under `data/captions/laion_face_keep1k_blip_base_v1/`.
   For each photo, record `sample_id`, `base_prompt_id`, image path and hash,
   `original_caption`, `blip_caption`, output token count, whether decoding
   reached the token limit, and status or error. Save the text decoded with
   `skip_special_tokens=True` and document any further transformations.

   Write completed records atomically. Use a lock and resume missing IDs
   when the configuration matches. Fail on missing or duplicate IDs and
   record any retries. Only a successful BLIP caption counts toward
   completion, so retry failed or empty captions.

   Audit caption lengths, empty and duplicate captions, token-limit hits,
   and examples of missed objects or context. The same caption may occur for
   different photographs. Record these cases in the audit. Review 30–50
   predetermined photographs and their captions without changing the source
   selection. Measure throughput and VRAM use in the pilot to choose batch
   size and the Slurm time limit.

4. **Build the derived experiment snapshot.**

   The new `prepare_laion_face_blip_experiment.py` accepts
   `--source-experiment`, `--captions-dir`, `--output-dir`, and `--dry-run`.
   It builds `data/laion_face_keep1k_blip_base_v1/` from the source snapshot
   and completed captioning results. Require one successful BLIP caption
   and a matching photograph hash for each source ID.

   Keep `selection.json`, `kept_pool.jsonl`, `metadata.csv`, and
   `prompts/{base_prompts,prompts_v2,prompt_splits_v2,components}.json`. In
   the derived `metadata.csv`, put the BLIP text in `caption` and preserve
   the original LAION text in `original_caption`. Set `caption_source=blip`.
   The existing `build_prompt_files()` can then build 7,000 prompts.
   Preserve `kept_pool.jsonl` as the original snapshot of all accepted
   records. Read photographs in place via `source_dataset`.

   Save a copy of the final captions and captioning configuration inside the
   derived snapshot. Add an optional `caption_provenance` block to
   `selection.json` with the source, parent selection and hash, hash of the
   ID and photo sequence, model and revision, and hashes of captioning
   artifacts. Keep the existing required file set in `artifact_sha256` to
   match the loader's exact check against `ARTIFACTS`. Extend
   `load_experiment()` to validate the optional block while continuing to
   support the original schema v1.

   Write `selection.json` atomically after the other files. On subsequent
   runs, validate and reuse an existing complete snapshot. Require a
   complete caption set before finalizing the experiment. Any later change
   to captions or decoding requires a new experiment directory.

5. **Reuse the existing generators.**

   Pass the new `--experiment-dir` to `generate_laion_face.py` and the
   existing `generate_{sd14,sd35,flux2}.sbatch` launchers. Reuse their
   resume, locking, prompt validation, token audit, and metadata handling.

   Save the new images to `data/generated/laion_face_keep1k_blip_base_v1/512/<RUN>/`.
   Set explicit output paths for the chosen run names. Match records across
   the two experiments by `sample_id`, `base_prompt_id`, generator, modifier,
   and seed. Verify the parent snapshot before comparing results.

   Start with dry runs for all three generators and a pilot of 10 complete
   groups with 70 images per generator. Then continue to 7,000 images per
   generator. Repeat the token audit for the new prompts on every tokenizer
   stream. The original experiment recorded 137 truncated prompts in the
   SD1.4 CLIP stream and both SD3.5 CLIP streams. Compare the counts of
   `full`, `partial`, and `missing` modifiers, since shorter BLIP captions
   may leave more room for the modifier.

6. **Compute FID/KID and k-NN precision/recall using the same protocol.**

   Run the existing evaluators with explicit `--reference-dir`, generated
   image directories, and separate `--output-dir` paths. Use the new paths
   in BLIP documentation and job wrappers.

   For FID/KID, retain clean-fid/Inception-v3, clean mode, full RGB images,
   and the existing preprocessing. Compare each generator and modifier
   separately against the same real photos. For KID, retain seed 42,
   100 subsets, and subset size `min(1000, n_images)`. Interpret KID
   alongside FID for the 1,000-photo sample.

   For precision/recall, retain k-NN on unnormalized VGG16 FC2-ReLU features
   with primary `k=3`, the same preprocessing, and the same reference
   photos. Use matching values for any additional k in both experiments.
   These metrics compare image distributions and yield one precision and
   recall estimate per comparison and value of k.

   Validate full coverage before filtering. The primary comparison uses
   all 1,000 IDs when the new run is complete and has no blocked images,
   matching the original run. Missing images stop the primary calculation.

   If the new run has blocked images, create an explicit common manifest
   of eligible IDs for the compared runs and categories, exclude complete
   caption groups, and recompute both experiments on that common set.
   Record the reasons and counts separately. Keep these conditional
   results separate from the original full-set scores. The current
   `--safety-peer-dir` works with matching selection and prompt hashes
   because of `validate_groups()`. An extension must validate each run
   against its own snapshot and then verify the common IDs and photographs.

   Retain 100 stability repeats with sampling fraction 0.8 for
   precision/recall. Use the same ID subsamples for LAION and BLIP, with
   the full reference held fixed. Report the subsampling percentiles
   as a measure of stability. Label these as subsampling percentiles.

   Reuse cached reference features when hashes and the full feature
   protocol match. Set the shared `--cache-dir` explicitly. Inception,
   VGG, and CLIP use separate caches. Changes to the selection or
   settings generate a new cache key.

7. **Compute two distances for the new images.**

   Use the original OpenAI CLIP ViT-B/32 and cosine distance between
   normalized embeddings. Let `R_i` be the original photograph, `B_i` its
   BLIP caption, and `G(m,c,i)` the image produced by generator `m` with
   modifier `c`.

   For each new image, save:

   - `d(G, R_i)`, the distance to its source photograph.
   - `d(G, B_i)`, the distance to the source photograph's BLIP caption.

   Use `d(a,b) = 1 - dot(normalize(a), normalize(b))` with the modifier-free
   BLIP caption. Write one row per matched G/R/B triple with
   `distance_generated_real_image`, `distance_generated_caption`, and
   `caption_source=blip`. The complete run contains 21,000 rows.

   Label the plot's Y axis with the real photo's BLIP caption as the text
   target. Continue reading existing CSVs with
   `distance_generated_original_caption` as LAION results. Share real-image
   and caption embeddings across generators after checking hashes and
   protocol. The token audit accounts for CLIP's 77-token limit.

8. **Compare experiments and plot the saved results.**

   The new `compare_laion_face_caption_experiments.py` takes an explicit
   mapping between the original and new runs. It checks parent selection,
   IDs, images, generation settings, evaluation protocol, and sample
   membership before saving tables and plot data. This stage uses saved
   results.

   Compute three separate effects:

   - `caption_delta = metric(BLIP, c) - metric(LAION, c)` for each category.
   - `modifier_delta(s,c) = metric(s,c) - metric(s,none)` within each source.
   - `interaction_delta = modifier_delta(BLIP,c) - modifier_delta(LAION,c)`.

   Lower FID/KID means smaller distance. Higher precision/recall means
   higher precision/recall. The original and new image-to-text distances
   use different target descriptions, so analyze them within each source.

   Save PNG and PDF versions of the following:

   - Scatter plots with X = `d(G,R)` and Y = `d(G,B)` for all 21 generator
     and category combinations in the new experiment, with shared axis limits.
   - FID/KID and precision/recall by generator and modifier, with baselines
     and caption deltas.
   - Modifier and interaction deltas for FID/KID and precision/recall.
   - Truncation audits for the new captions and generation prompts.

   Keep Pearson r, Spearman rho, OLS, and R² for the scatter plots, along
   with sample sizes and counts of flagged or truncated prompts. The
   regression describes the association between distances. Interpret the
   two axes on their respective scales. Recompute FID and precision/recall
   for each subsample because they describe distributions. Reject comparisons
   when sample membership differs.

9. **Verify the implementation before the full experiment.**

   Add CPU tests with a mock captioner for partial runs and resume,
   changed photographs, revisions or settings, missing or duplicate IDs,
   empty captions, preservation of parent IDs and original text, support
   for the original snapshot, and rejection of incomplete caption sets.
   Use synthetic inputs and mock inference in unit tests.

   Use synthetic embeddings to check that joins match captions and
   photographs, labels refer to BLIP, metric inputs use the modifier-free
   caption, and the comparison rejects an incorrect parent or different
   samples.

   Run the affected tests for the LAION experiment, CLIP distances,
   precision/recall, and safety, followed by a small GPU integration pilot.
   The 10-photo pilot verifies the workflow. Compute the main FID and
   precision/recall results after full coverage. The execution order is
   captioning, freezing prompts, generation, evaluation, and finally
   plots and comparison.

   Analysis requires 1,000 captions, 7,000 new prompts, 21,000 new images,
   valid metrics with an explicit common reference, a comparison with the
   original experiment, both CLIP distances for the new images, and
   correctly labeled plots. With one caption and one seed per photograph,
   the protocol estimates results for the selected BLIP and generator
   settings. Seed-to-seed variability is outside its scope.

## File changes

| File | Planned work |
| --- | --- |
| New `caption_laion_face_blip.py` | BLIP inference, provenance, resume, and audit |
| New `caption_blip.sbatch` and `requirements-blip.txt` | Dedicated captioning job and environment |
| New `prepare_laion_face_blip_experiment.py` | Derived snapshot with the frozen photo selection |
| `laion_face_experiment.py` | Validate optional caption provenance and support the original snapshots |
| `generate_laion_face.py` and existing engines | Reuse through the existing arguments and verify generation settings |
| `evaluate_laion_face_fid.py`, `precision_recall_data.py`, and the precision/recall evaluator | Reuse protocols and add a common ID manifest if needed |
| `evaluate_laion_face_clip_distances.py` and `clip_distance_utils.py` | Distances to source photos and BLIP captions, with a shared embedding cache |
| `plot_laion_face_clip_distances.py` | Group by caption source, label axes correctly, and support the original CSV |
| New `compare_laion_face_caption_experiments.py` | Validate comparability and save delta tables and plot data |
| Affected `*.sbatch`, `README.md`, and `tests/` files | Explicit paths, launch commands, and tests for the new workflow |

Implement the captioner and check its environment first. Then build the derived
snapshot, run the generation pilot, and update the CLIP and comparison tools
and their tests. Run the full experiment after these checks, then compute the
metrics and prepare the report.
