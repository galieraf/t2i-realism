# Local questionnaire prototype

A self-contained design prototype of the proposed ten-task human study.
No publication, account, Node installation or external services are required.

From the repository root:

```bash
python3 human_study/prototype/serve.py
```

Open **http://127.0.0.1:8080** in your browser. Stop with Ctrl+C.
Use `--port 8081` if port 8080 is already in use.
English is the default. Czech is available in the EN/CS language switch or at
**http://127.0.0.1:8080/?lang=cs**.
The server also supports the cluster's default Python 3.6.

With the preview running, check all served files in a second terminal:

```bash
python3 human_study/prototype/serve.py --check
```

If Python runs on a remote cluster, localhost belongs to that remote machine.
Forward the port in your existing SSH or remote-development session, or run:

```bash
ssh -L 8080:127.0.0.1:8080 YOUR_CLUSTER_HOST
```

Keep the server running on that host and open http://127.0.0.1:8080 locally.
This is a preview connection, not public hosting.

## Included

- Short instructions before the start button, voluntary participation checkbox,
  progress and completion.
- Four photographic-quality comparisons, three prompt-correspondence comparisons,
  one reference-resemblance task, one reference-coverage task, and one explicit
  instruction-following check, ten tasks total.
- Real existing images, shown in full without recompression or cropping.
- English by default, with a Czech UI option. The original English descriptions
  appear only in prompt-correspondence tasks; quality is judged without text.
- Set tasks show four original images and the versions generated from their
  descriptions. Matching numbers and positions identify the same source in
  Originals, A and B.
- Balanced A/B assignments within each session, stable after refresh.
- Forced choice between A and B in every task, with no tie or undecided option.
- Image enlargement, gallery arrows, keyboard shortcuts 1–2 and Enter.
- Back navigation, browser autosave, and JSON/CSV export.
- Optional free-text feedback at the end, autosaved on input and included in
  both exports. Leaving it empty does not prevent survey completion.
- “Task overview” for supervisor review; jumping to a task marks exported data
  as review mode. No automatic scores are displayed in the respondent flow.

Answers stay in this browser's localStorage. The Python server only serves
static files and has no response API or server-side response database.
Every export is explicitly marked `prototype: true`.

## Assets and portability

Assets are already prepared in this workspace. To regenerate them:

```bash
.venv/bin/python human_study/prototype/prepare_assets.py
```

The preparation step reads the tracked `example_sources.json` manifest, verifies
hashes, and copies 40 source images byte for byte. The examples come from the
earlier random report samples. It does not run models or select by scores.
Assets are ignored by Git; rebuilding them requires the original project images,
but does not depend on generated report files.

The generated `dist/` directory is self-contained and can be copied as a unit
to another machine for preview. It contains HTML/CSS/JS, `data/study.json` and
`assets/`. Only this directory is exposed by the server, not the research repo.

## Study scope

This fixed assignment is for reviewing design and interaction. It is not the
final 120-pair study sample and does not implement participant-wide quotas,
full experimental counterbalancing or main-study data collection. The two
set tasks use matched originals rather than independently sampled reference
grids. They ask which version is closer to the originals and which preserves
their visible variety. These are source-referenced perceptual comparisons,
not validation of global FID or k-NN recall. There is no separate photorealism
question: it is part of quality.

For quality agreement, HPSv3 Base still receives its base prompt while the
human judges the image alone. Report this context difference; only the
correspondence block has a common textual target for both humans and metrics.

Exports include displayed side, criterion, condition, scene/seed, image IDs,
whether the prompt was shown, set design,
answer, accumulated on-page time, image-load error flags and attention-check
status. The check's `modified_preference` is always null; it is not an image
quality judgment. Substantive answers are binary: choosing the modified version
has `modified_preference = 1`, choosing baseline has value 0. Unanswered tasks
remain null and cannot be submitted as completed. JSON and CSV identify the
response format as `forced-choice-ab`.
Participant feedback is a top-level `feedback` string in JSON and a `feedback`
column repeated on the participant's trial rows in CSV. It is not an additional
scored task and does not affect preference or attention-check calculations.

Human preference is the proportion of modified wins, averaged over pairs within
each condition. A split near 50/50 indicates no clear directional preference
in the observed sample; it does not prove that the images are equivalent or
that individual respondents perceived a tie. There are no existing responses
to migrate; autosave continues to use the existing key.

After supervisor feedback, the same interface can be connected to a final
assignment manifest and response backend. Public hosting and data collection
have not been configured.

## Verification

The initial page, styles, scripts, study JSON and image URLs passed HTTP checks.
JavaScript syntax and the survey/state/export logic were checked in V8. A DOM
stub exercised consent, all ten tasks, language changes, completion, overview
navigation and the image viewer. This does not replace testing in a real browser:
no browser engine is available in this execution environment, so visual layout
and native browser interactions still need to be reviewed in the local preview.
