# Verification — pilot-2026-11-v3

Original application/browser checks: 2026-11-03 on login4.rci.cvut.cz.
Sample checks and HTTP integration were repeated for v2 on 2026-11-12 and
for the final all-scenes prompt_v3 pool on 2026-11-15.
All test servers use temporary loopback listeners and SQLite databases under `/tmp`.
Test responses are not pilot participant data. Browser/Gunicorn results below
refer to the previously tested, unchanged application interface and entrypoint.

## Final V3 pool (2026-11-15)

- Each v3 generator directory has all 35,000 files referenced by metadata,
  covering 1000 scenes (0–999), 5 seeds and 7 variants. Every metadata prompt
  matches canonical `prompts_v3.json`; zero missing files or prompt mismatches.
- 120 distinct outcome scenes, 20 matched baseline/modified pairs per original
  cell, sampled without consulting scores. All generators draw from the full
  scene range; 89 selected scenes exceed 199. All 240 preference source paths
  belong to their generator's `_prompt_v3` directory.
- Instruction/demo also uses v3, scene 0 and seed 1000, excluded from outcome pairs.
- All 60 BLIP identification pair records, source paths/checksums and prepared
  assets are identical to the previous releases. BLIP/LAION source data, review
  decisions and frozen identification pool are not edited.
- `test_sample.py` checks v3-only paths, unchanged counts, uniqueness, full-range
  use, instruction separation, exact BLIP identity, and all 362 prepared PNGs.
- V1/v2 manifest/metric snapshots and previous deployment archives are retained.
  Existing attempts resume their old stimuli; explicitly create a new attempt
  or separate preview database to use the v3 pool.
- Current v3 metric snapshot: 480 available pair/metric rows (FG-IAA Pairwise,
  HPSv3 Base, aesthetics, CLIP Base); 360 missing (FG-IAA Solo and both M3 aspects).
  Missing v3 outputs are not replaced with old v2 scores. BLIP authenticity stays
  unavailable. No evaluator jobs, user-modified evaluators or caches are changed.
- Reproducibility: two builds match the frozen manifest. New deployment archive
  includes the v3 assets and retains older provenance separately.

## Data

- Two independent rebuilds reproduced the frozen manifest exactly; preparation
  now refuses a changed manifest with the same sample version.
- 120 preference pairs: exactly 20 distinct scenes per specified cell, one matched
  scene/seed per pair, baseline and modified common base prompts checked.
- 60 identification pairs: exactly 10 per specified cell, source-photo/caption/
  generation joins and original-photo checksums checked during preparation.
- Seven recorded visual exclusions, all replaced using the same random queue.
  Final prepared real/generation pairs screened for collages and obvious watermarks.
- All 362 prepared assets (360 study + 2 instruction/demo) verified by SHA-256,
  PNG format, RGB mode, 512×512 dimensions and empty image metadata.
- All 240 preference sources are already 512×512. Pixel-by-pixel equality of
  displayed RGB images and originals was verified; metrics join the exact original files and seed.
- 840 preference metric slots present: 480 scored and 360 explicitly missing.
  Sixty explicit unavailable M3 authenticity rows for BLIP identification images.

## HTTP integration

`test_server.py`: all four integration groups passed, including:

- consent/start, immediate A/B saving before navigation, unfinished state export;
- same task IDs, order, sides and answers after reload;
- answer edits and exact revision history; duplicate event retry is idempotent;
- all ten answers required for completion, later feedback save and restore;
- new attempt number/ID, same browser identity, preserved earlier attempt and
  disjoint outcome scenes on the second attempt;
- service restart with the same database, consistent private CLI export, SQLite
  backup equality, restart from the backup and resumed browser attempt;
- analytic CSV generation including failed-attention completed attempts;
- invalid choices, foreign task IDs, invalid state limits, missing consent,
  cross-origin requests, other-browser access, stale revisions rejected;
- public payload contains no research labels, seed, side key or control key;
- prompts appear only for correspondence; private files and export URLs return 404;
- frontend files and all assigned images load via HTTP.

The concurrent allocation check created 200 browser attempts using six allocation
threads. Every preference pair was assigned under **both** criteria; every
identification pair was assigned. Assignment counts per pair:

| Criterion | Minimum | Maximum |
|---|---:|---:|
| Quality | 6 | 7 |
| Correspondence | 5 | 5 |
| Identification | 6 | 7 |

No outcome scene repeated in any attempt. Global cell/criterion side deficits
were at most 5, and participants with both real photographs on A and both on B
were present. These are assignment counts, not a guarantee of completed responses:
real dropouts and repeat browsers can change achieved rating balance. The allocator
prioritizes collected-rating deficits to compensate as recruitment continues.

## Browser

`test_browser.py` passed in Chromium 156 (Playwright 1.64.1, temporary installation).
Cluster X11/Mesa/alsa shared libraries supplied missing browser dependencies;
no system packages were changed. Verified:

- consent disables Start; instructions precede Start;
- answer committed immediately; answer edited while offline, then page reloaded
  after reconnection: queued edit reaches server, assignment remains unchanged;
- A/B selection, image viewer and navigation across all ten tasks;
- completion, optional Czech feedback, reload, explicit new attempt;
- EN/CS switch; mobile widths 375/390/720, no horizontal overflow;
- both images have natural dimensions 512×512; failed image loads are saved;
- no JavaScript page exceptions.

Screenshots `build/mobile-intro.png` and `build/mobile-task.png` were visually
inspected. UI retains the agreed typography, colors, pair cards and instructions.
JavaScript syntax also passed Node checks. Mobile emulation is not a physical
Android/iOS or Safari test.

## Production entrypoint

`test_gunicorn.py` passed using pinned Gunicorn 26.2.0, one process/four threads:
health endpoint, HTTPS-origin Secure/HttpOnly/SameSite cookie, persisted attempt
identity after terminating and restarting only the temporary test process.

The deployment archive is checked against the frozen manifest and every asset
checksum before creation. It excludes response databases, credentials, model files,
and the user's unrelated LAION script changes.

## Remaining public-launch checks

No approved service VM/hostname has been supplied. DNS, external firewall, trusted
HTTPS certificate/renewal, target nginx configuration, persistent disk and systemd
boot/SSH-disconnect behavior remain to be verified on that host. Templates for the
service, reverse proxy and hourly backups are prepared; they have not been
installed on login4. `systemd-analyze verify` cannot complete here because the
configured `/opt/image-study/venv` executables are not installed; it reported no
unknown directives in the supplied units. See `DEPLOYMENT.md` for the administrator hand-off.
