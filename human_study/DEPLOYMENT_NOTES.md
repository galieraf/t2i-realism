# Deployment and sampling decisions for discussion

The two set tasks have been replaced and all six modifier categories are now
represented in the quality/correspondence examples, with two per generator.
Online response persistence, participant identification and new sample allocation
remain proposed backend work. The current local prototype has no response API.

## 1. Partial online saving

Create an attempt on the server before its first task and store its assigned
stimuli and A/B positions. Save each answer immediately when selected, not only
at Finish or Next. Save edits as revisions/upserts for that same attempt/trial.
Save optional feedback with a short debounce. Keep statuses such as in_progress
and completed; unfinished attempts retain their available answers.

Use local retries for temporary connection failures and show acknowledgement
of successful server saving. A page-close beacon is a supplementary flush,
not the sole saving mechanism. Server validation must accept only A/B for a
trial actually assigned to that attempt and derive correctness from its own key.

## 2. Repeating with a new sample

Separate a persistent anonymous participant/browser ID from an attempt ID.
Starting another attempt preserves earlier attempts and increments its number.
The server chooses fresh scenes where possible, respects generator/condition
quotas, and records what was shown. Reloading resumes the same assignment;
it must not silently resample. A genuinely new run is an explicit action.

The current prototype restart creates a new session and side assignment but
uses the same fixed example stimuli. It does not yet provide a new sample.

## 3. Left/right randomization

The current prototype randomizes modified A/B sides for quality/correspondence,
with counts differing by at most one within a session. The two real-photo tasks
use one real-on-A and one real-on-B assignment in randomized order. Assignment
is stable after refresh. Final assignments should be generated and retained
server-side, including the display side for every saved response.

## 4. Repeat participants and response quality

An anonymous browser ID can link attempts in the same browser, but is not
proof of personal identity: clearing storage, private mode, another browser
or device can create a new ID. Shared devices also complicate identification.
An invitation code or account provides stronger linkage if required. IP alone
must not be treated as a unique participant.

Record attempt number, per-task time, image-load failures, instruction-check
result and completion. Define quality/exclusion rules before collecting data;
inspect sensitivity to them. Speed or one failed check alone is limited evidence.
Mistakes on real-versus-generated trials must not be used to discard respondents:
those mistakes are a main outcome of the new task. Repeated attempts should not
be treated as independent people; prespecify whether the primary analysis uses
the first eligible attempt or models participant-level dependence.

For production, hide research labels and answer keys from participant payloads,
validate requests on the server and rate-limit new attempts. The prototype
manifest deliberately exposes research metadata and is not an anti-abuse system.

## 5. Implemented replacement tasks

Ten-task structure: 4 quality, 3 correspondence, 1 instruction check and
2 real-photo identification tasks. The latter ask “Which image is a real
photograph?” / “Který obrázek je skutečná fotografie?”. Each contains one
verified source photograph and one generated image. Both options use the same
square 512px RGB PNG preparation, without file metadata, cropping or retouching.

Report real-photo identification accuracy and generated-selected-as-real rate,
with uncertainty by generator/condition once an adequate sample is collected.
This paired task measures relative discriminability; its 50% chance level and
pair composition must be acknowledged. It is not a fully independent per-image
realism probability and is not a validation of distribution metrics.

The demo uses two FLUX/BLIP examples: baseline and photographic_imperfections.
They are interface examples rather than a final sampling decision.

## 6. Proposed final allocation, not yet implemented

For quality and correspondence, use six targeted comparisons covering every
modifier category once, with two categories per generator:

| Generator | Modifiers, each compared with its own baseline |
|---|---|
| FLUX.2 klein 9B | detail_quality; photographic_imperfections |
| SD3.5 Medium | human_anatomy; photographic_style |
| SD1.4 | lighting; filename_cue |

The selection contains increases, decreases and metric disagreements. Each
modifier is tested on one generator, so conclusions concern these particular
generator/modifier combinations, not effects across all generators or a
complete model ranking. All six combinations appear in the fixed prototype;
their allocation between quality and correspondence is illustrative only.
Sample 20 distinct scenes and one matched seed per condition, independently
of score differences: 120 pairs for the shared stimulus pool. Distribute both
criteria across all six conditions over participants, with no scene repeats
within an attempt. The prototype itself still has one fixed example assignment.

For real-photo identification, a focused proposal is all three generators with
two variants: baseline and photographic_imperfections, using the BLIP-caption
LAION-Face experiment. This is six cells. Two tasks per person do not mean every
person sees all cells; balance them over participants. At 200 complete attempts,
400 judgments give approximately 67 per cell before exclusions and repeat-user
adjustment. This limits detection of small differences. Freeze actual source
photo eligibility and sampling before the main study.

Keep prompt_v2 quality/correspondence results and LAION-Face identification
results distinct. The two tasks have different stimuli and outcomes.
