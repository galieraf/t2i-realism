# Human-study online pilot

The proposal in this document has been implemented. The existing questionnaire
now has a backend, a frozen 120-pair preference pool and 60 real-photo pairs.
Study/sample version: `pilot-2026-11-v3`; phase: `pilot`.

- [Application, sampling, persistence, export and analysis](online/README.md)
- [Hosting investigation, deployment steps and exact administrator request](online/DEPLOYMENT.md)
- [Recorded verification and remaining launch checks](online/VERIFICATION.md)
- Preference stimuli now come only from all-scenes prompt_v3 folders, sampled
  reproducibly with unchanged counts. The 60 BLIP identification pairs are unchanged.
- Missing v3 metric outputs are explicitly marked; prompt_v2 scores are not reused.
- Private frozen provenance: `online/sample_manifest.json`
- Visual eligibility decisions: `online/photo_review.json`
- Matched metric deltas: `online/pair_metrics.csv`

Public launch is pending an approved service VM/node, public HTTPS name and
persistent local database disk. The current login node has not been repurposed
as a public host. The deployment archive is generated under `online/build/`.

The ten-task structure remains 4 quality, 3 correspondence, 2 real-photo
identification and 1 explicit instruction check, followed by voluntary feedback.
Quality omits prompt text; correspondence uses the common original English prompt.
Only A/B answers are accepted. English is the default, Czech is the second language.
No collections, ties, exposed model/modifier labels or participant scoring.

Assignments, side positions and all answer revisions are retained on the server,
including unfinished attempts. Browser and attempt IDs are distinct; explicit
repeat attempts preserve prior data. Real-photo mistakes are experimental
outcomes. No automatic exclusions for timing, attention or identification errors.
FID and precision/recall are outside this survey's validation scope.
