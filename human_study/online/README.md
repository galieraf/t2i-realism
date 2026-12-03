# Online image-perception pilot

The existing questionnaire now uses a Python WSGI backend and SQLite. The visual
layout and instructions remain based on `../prototype/dist/`. It is an online
application, not a static-site export. **No public deployment is active yet.**
The release is `pilot-2026-11-v3` (study and sample), phase `pilot`.

## Run and reproduce

From the repository root, using Python 3.12 and Pillow 12.2.0 (the project venv):

```bash
.venv/bin/python human_study/online/prepare.py
.venv/bin/python human_study/online/metrics.py
.venv/bin/python human_study/online/server.py --database /tmp/study-preview.sqlite3 --port 8080
```

Open `http://127.0.0.1:8080`, optionally `/?lang=cs`. `/tmp` is only for a
throwaway preview. The production database must be on persistent local/block
storage, outside the code/public tree. The default cluster Python 3.6 is too old;
use the project Python 3.12. Runtime code needs Python >=3.10 with Gunicorn.
`prototype/serve.py` and `prototype/prepare_assets.py` forward to the online app.

`sample_manifest.json` is the frozen **private** provenance. `build/` contains
ignored derived PNG assets and a private server copy of the manifest. Preparation
uses no metrics. Changing the sample or preparation requires a new sample version;
do not overwrite a live pilot release. Keep the pilot database and release intact
when beginning the main collection, and give the main study its own phase/version.
If upgrading an active instance, retain every asset referenced by old attempts.

## Local review of every selected image

The survey assigns only ten tasks per attempt. To inspect the entire frozen pool
as a researcher, run a separate loopback-only gallery:

```bash
.venv/bin/python human_study/online/review.py --port 8081
```

Open `http://127.0.0.1:8081`: 120 baseline/modified pairs and 60 real/generated
pairs, grouped by generator and condition, with scene/seed and original captions.
Click an image to view its prepared 512×512 PNG. Labels reveal the research
conditions and real photos; this gallery is separate from the participant API
and must remain a researcher preview.

When running on the cluster, forward ports 8080 and 8081 in VS Code's Ports panel,
or run this on your own computer while both preview processes run on the cluster:

```bash
ssh -N -L 8080:127.0.0.1:8080 -L 8081:127.0.0.1:8081 galieraf@login4.rci.cvut.cz
```

Then open both localhost URLs on your own computer. Preview answers use the
separate database chosen with `--database`; they are not actual recruitment data.

## Frozen selection and screening

Random seed: **20261103**, Python `random.Random`, sorted metadata IDs then
shuffle; one random matched seed per scene. The final pilot uses **all 1000 scenes
(base_prompt_id 0–999)** from each generator's **prompt_v3** directory, with scene 0
reserved for instruction/demo. The temporary v2 restriction to 0–199 is removed.
Selection does not inspect metric scores or image beauty. The 60 identification
pairs remain frozen independently in `identification_pool.json`, unchanged from
v1/v2. Inputs and their SHA-256 hashes are recorded in `metadata_sources`.

- Preference pool: 20 scenes per cell, 120 matched baseline/modified pairs,
  240 images. Cells: FLUX.2 klein 9B × detail_quality / photographic_imperfections;
  SD3.5 Medium × human_anatomy / photographic_style;
  SD1.4 × lighting / filename_cue. Scene IDs are distinct across the entire pool.
  Sources: `data/generated/{GENERATOR}_prompt_v3/{metadata.csv,images/}`.
- Identification: 10 pairs per generator × condition, 60 pairs, 120 images.
  Generators: FLUX.2 klein 9B, SD3.5, SD1.4; conditions: none (baseline) and
  photographic_imperfections. All 60 source scenes are distinct.
  Sources: `data/generated/laion_face_keep1k_blip_base_v1/512/{GENERATOR}/`
  joined to `data/laion_face_keep1k_blip_base_v1/metadata.csv` and
  `captioning/captions.jsonl`. Each join checks base_prompt_id, caption_source=blip,
  exact common caption, sample_id, and original-photo SHA-256. Actual source-photo
  root comes from the frozen `selection.json`, not from a guessed generated path.
- Each manifest asset records source path, original checksum, displayed checksum,
  size and dimensions. The pair records retain scene, seed, generator, modifier,
  experiment, source-photo ID and the common base prompt.
- Both sides of every pair use EXIF orientation, a **centered square crop**, RGB,
  LANCZOS resize to 512×512, and a fresh pixel buffer saved as PNG (compression 6).
  No inherited metadata, padding, stretching, face-aware crop, retouching, or
  watermark removal. All 240 preference originals are already 512×512; this
  conversion preserves their RGB pixels. Both sides use the same UI and zoom.
- Exclude undecodable/truncated files, multi-photo/product-inset collages,
  obvious stock/photographer watermarks or floating promotional graphics on
  **either side**. Ordinary text physically in the scene and clothing prints are
  allowed. Do not exclude poor anatomy, blur, weak correspondence, unattractive
  generations, unusual crops, or failed realism. Inspect both prepared images;
  record decisions before looking at metrics, then take the next random candidate.
- `photo_review.json` records visual screening keyed by source sample and the
  reviewed generated-file checksum. Seven candidates were excluded: six source
  photos (watermarks/collage/promotional badge) and one watermarked generation.
  Final 60 pairs were reviewed using contact sheets, with suspect images and
  replacements inspected enlarged. The server refuses an unreviewed build.
- The instruction/demo pair uses prompt_v3 scene 0, seed 1000, excluded from the pool.
  It is not an outcome trial. Its instruction explicitly asks to select B.

The review is a recorded visual eligibility check, not an automated guarantee
that every small watermark is detectable. Center cropping can remove content;
that fixed preparation is part of this pilot's stimulus definition.

Previous v1/v2 provenance and metric tables are retained under `samples/`.
Existing browser attempts intentionally resume their original sample. To see v3,
restart the local server/gallery and explicitly start a new attempt, or use a
separate preview database. No preview service is started by the sample rebuild.

## Assignment and saving

Each attempt has 4 quality, 3 correspondence, 2 identification and 1 instruction
trial. Preference criteria share the same 120-pair pool. A serialized SQLite
transaction allocates the least-rated cells, then least-assigned cells, then
least-rated/assigned pairs, randomly breaking ties. Abandoned assignments remain
recorded but do not permanently consume rating coverage. Repeated browsers prefer
previously unassigned scenes; no outcome scene repeats within an attempt.

Task order is randomized. A/B is drawn independently per task while each cell
and criterion's global side deficit is at most 5: draws are random until a deficit
exceeds 4, then the underrepresented side is used. Two identification trials can
both have the real photo on A or both on B. All assignments are stored before
returning them and remain fixed on reload.

The server issues an HttpOnly, SameSite browser cookie containing a random bearer
credential (Secure in HTTPS mode); only its hash is stored. It is separate from
the anonymous participant ID. Attempts have separate random IDs, sequential
attempt numbers, study/sample versions and phase. Browser IDs do not prove personal
identity. No IPs are stored in the study database or app access logs; nginx uses
IP transiently for rate limiting, not person identification.

Every A/B selection, edit, navigation, image error, language change and explicit
feedback submission creates a durable FIFO event in browser storage and is posted
immediately. Feedback typing stays in a separate per-attempt browser draft until
Submit feedback is clicked. Navigation, language changes and pagehide do not send
draft text. Submitted feedback uses the same durable queue and acknowledgement;
further edits remain drafts until submitted again. Before this UI change, typing
was autosaved and intermediate feedback versions remain in historical events.
The server commits the state and revision history together before acknowledging.
Event IDs make retries idempotent, even when an acknowledgement was lost. A reload
replays pending events and restores the same assignments and answers. The visible
status distinguishes online acknowledgement from queued offline saving. Temporary
failures retry every 4 seconds and on reconnection. Browser storage/cookies must
remain enabled; clearing them can break continuity. An explicit new attempt waits
for the previous queue to be acknowledged and preserves the old attempt.

Use one tab per browser during the pilot. Competing tabs fail with a revision
conflict rather than overwriting one another. Conflicting offline events are
preserved in localStorage `image-study-online-v1`; an operator can recover them
before clearing the queue. Initial loading requires a connection; this is not an
offline-first installed application. Keep the page open until “Saved online”.

Server validation accepts A/B only for assigned trials, validates state shape and
limits, and requires all ten answers for completion. Consent, client timestamps,
server receipt times, cumulative foreground task durations, image-error flags,
answer history and feedback are retained. Server receipt times are authoritative;
client clocks/durations are supporting evidence. There are no automatic exclusions.
Research labels, side keys and the control answer do not appear in public JSON.
Quality trials omit prompt text; correspondence trials show only the original
English prompt. The task overview also omits research labels.

## Export, backup and analysis

There is deliberately **no HTTP admin/export endpoint**. A Unix account with read
access to the private database can export; participants cannot access it. Exports
contain participant IDs but omit browser credential hashes. Choose a new output
filename (existing exports are never overwritten).

```bash
/opt/image-study/venv/bin/python /opt/image-study/human_study/online/server.py \
  --database /var/lib/image-study/responses.sqlite3 --export /private/pilot-export.json
/opt/image-study/venv/bin/python /opt/image-study/human_study/online/server.py \
  --database /var/lib/image-study/responses.sqlite3 --backup /private/pilot-backup.sqlite3
/opt/image-study/venv/bin/python /opt/image-study/human_study/online/analyze.py \
  /private/pilot-export.json /private/pilot-tables
```

Export takes one consistent database read snapshot. It includes all attempts,
assignments, latest states, every acknowledged revision and the exact frozen
manifest associated with each attempt. Backups use SQLite's online backup API;
do not copy a live `.sqlite3` file with ordinary `cp`.

`deploy/image-study-backup.timer` makes hourly consistent snapshots with integrity
checks and 30-day local retention. The administrator must additionally copy these
private backups off-host (encrypted institutional backup storage) and monitor timer
failures. At most one hour of newly acknowledged responses is lost if the entire
primary disk fails between successful snapshots; reduce the interval if needed.

Restore: stop this service, preserve the damaged DB for diagnosis, verify the
backup with `PRAGMA integrity_check`, restore it to the configured private DB path,
set ownership `image-study:image-study` and mode 0600, restart, and verify an existing
browser resumes its assignment and answers. Restore the matching release/assets
as well. Restoring an older snapshot can produce revision conflicts for newer
client queues; preserve those queues for reconciliation rather than discarding them.

`pair_metrics.csv` reserves 840 preference metric rows (120 pairs × 7 metrics).
Scores are joined **only** from `outputs/image_scores_prompt_v3/`, by exact
generator/experiment, image filename, scene, seed and modifier. As of 2026-11-15,
480 rows are available: FG-IAA Pairwise, HPSv3 Base, LAION aesthetics and CLIP Base
(120 pairs each). FG-IAA Solo, M3 quality and M3 correspondence have no published
v3 per-image tables yet, so their 360 rows explicitly say `missing` and have no
delta. No prompt_v2 scores are substituted; missing scores do not prevent taking
the pilot. When the v3 evaluators finish, rerun `metrics.py` then `package.py` to
refresh the analysis tables/bundle without changing the frozen sample or answers.
This workflow does not start, stop or modify evaluator jobs/caches.

FG-IAA Pairwise uses its own pair-conditioned baseline, with image paths checked.
`metric_sources.json` records exact table checksums, experiment/sample version and
unavailable source paths. The 60 BLIP authenticity rows still explicitly say
`not_calculated_on_these_images`; prompt_v3 scores do not describe those images.

`analyze.py` writes long responses, metric agreement/disagreement, per-pair human
rates and descriptive cell/criterion summaries. The long tables retain participant
and pair IDs, so use crossed participant/pair effects or participant-and-pair
resampling for uncertainty. Prespecify first eligible attempt versus modeling all
repeats; never treat repeated attempts/judgments as independent people. Inspect
sensitivity to incomplete attempts, timing, image failures and the instruction
check; speed alone, one failed check or misidentifying real images does not exclude
a participant. Link pair-level metric delta magnitudes to pair-level human win
fractions, retaining sample sizes; do not correlate duplicated judgment rows as
if they were independent pairs. Compare deltas within each metric's scale.

To reproduce the aggregate figures from a frozen pilot snapshot, use
`summarize_pilot.py` from the repository root:

```bash
python human_study/online/summarize_pilot.py /private/pilot-snapshot
```

The snapshot contains `responses.json`, `tables/responses.csv` from
`analyze.py` and the matching `metric_snapshot/{pair_metrics.csv,sample_manifest.json}`.
The summary writes `metric_agreement_aggregated.csv` and `report_data.json`
beside those inputs. It also records totals for first completed attempts
per browser and for the subset that passed the attention check.

Quality uses FG-IAA Pairwise/Solo, HPSv3 Base, aesthetics and M3 quality;
correspondence uses CLIP Base and M3 correspondence Base, with HPSv3 Base secondary.
Humans do not see text in quality trials; HPSv3 still receives the original prompt.
Identification reports real-photo accuracy and generated-selected-as-real by
cell, with 50% chance level and paired composition acknowledged. It does not
validate FID or precision/recall. Main conclusions concern these six selected
generator/modifier combinations, not every modifier on all generators.

## Validation and release packaging

```bash
.venv/bin/python human_study/online/test_sample.py
.venv/bin/python human_study/online/test_server.py
# In an environment with Playwright and its Chromium installed:
.venv/bin/python human_study/online/test_browser.py
.venv/bin/python human_study/online/package.py
```

Tests use disposable SQLite databases. HTTP tests cover immediate partial saving,
edits, duplicate retries, membership/answer validation, unauthorized requests,
private-file denial, reload, completion, feedback, new attempts, restart, export,
backup restoration, assets and 200 concurrent allocations. Chromium tests cover
consent, outage+reload retry, stable sides, edits, completion, feedback, repeat
attempts, EN/CS, zoom, image errors and widths 375/390/720. See `VERIFICATION.md`.

The private tarball in `build/` contains application code, prepared images, frozen
provenance and deployment templates, with a SHA-256 sidecar. It contains no response
database or user-modified LAION scripts. Transfer privately, extract under
`/opt/image-study`, and follow `DEPLOYMENT.md`. Never serve the tarball or repository
with a generic static web server.
