# M3-AGIQA v3: all aspects, base prompts

Submit from the project root after caching the pinned M3-AGIQA model snapshots
in the shared Hugging Face cache. This job uses offline mode.

```bash
sbatch jobs/evaluation/evaluate_m3_agiqa_v3.sbatch
```

The array contains nine tasks, at most three running concurrently. Each task uses
one A100, 48 GB host RAM and a 48-hour limit in `amdgpulong`. The existing inference
settings and batch size 1 are preserved. Only `base_prompt` is passed to M3.

| Array index | Aspect | Generator |
| --- | --- | --- |
| 0 | quality | SD1.4_prompt_v3 |
| 1 | quality | SD3.5_prompt_v3 |
| 2 | quality | FLUX.2_klein_9B_prompt_v3 |
| 3 | correspondence | SD1.4_prompt_v3 |
| 4 | correspondence | SD3.5_prompt_v3 |
| 5 | correspondence | FLUX.2_klein_9B_prompt_v3 |
| 6 | authenticity | SD1.4_prompt_v3 |
| 7 | authenticity | SD3.5_prompt_v3 |
| 8 | authenticity | FLUX.2_klein_9B_prompt_v3 |

Each task scores 35,000 images and saves its cache, per-image CSV, summaries and
plots under `outputs/image_scores_prompt_v3/m3_agiqa/base_prompt/<aspect>/<generator>`.
Logs are `logs/m3_v3_base_<array_job_id>_<task_id>.{out,err}`.

Previous base-prompt logs show roughly 3–4 seconds per image/aspect: approximately
30–40 GPU-hours per task and 270–360 GPU-hours overall. These are estimates from
older images, not guarantees; queue delays are additional. At three simultaneous
tasks, the ideal compute-only elapsed time is roughly 90–120 hours.

To resume only interrupted tasks after they have stopped, override the array:

```bash
# Example: restart task 4 only, reusing its saved scores.
sbatch --array=4 jobs/evaluation/evaluate_m3_agiqa_v3.sbatch
```

Do not submit duplicate tasks while their earlier instances are still running.
The CLI rejects concurrent writers to the same output directory.
