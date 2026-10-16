# Evaluation review package

Send `evaluation_review_package.zip`. Unzip it before opening its files:

- `evaluation_graphs.pdf`: 148 pages containing 699 original vector PDF plots for CLIP, FG-IAA, LAION, HPSv3, and M3-AGIQA. Page 1 explains the distributions and matched comparisons with a fixed generator, base prompt, and seed. Page 2 briefly describes the evaluators, including FG-IAA solo/pairwise. It includes all current standalone score distributions, baseline overlays, and paired-delta histograms for the three generators and all six components. Base/full appear in separate columns; FG-IAA uses solo/pairwise; LAION uses image-only scores. M3 quality, correspondence, and authenticity have separate sections.
- `classifier_results.pdf`: the classifier test result table, in a separate three-page document.
- `classifier_results.csv`: the original saved classifier summary, with its full precision and additional columns.

Use the clickable contents on pages 3–4 or the PDF bookmarks sidebar to find an evaluator, generator, or component. Each figure page also has a Contents link. The atlas uses large landscape pages; zoom to inspect plots. Its graphics are copied directly from the original PDFs, preserving their vector content. No plots are redrawn and no scores are recomputed.

In VS Code connected to the cluster, download the PDF to your computer through the remote file Explorer, then open it in your local browser or PDF reader. The cluster does not need a graphical browser. Plain VS Code does not provide an HTML page preview; the earlier HTML can be downloaded and opened locally, but it is not needed for this package.

`evaluation_graphs_manifest.json` records source PDF paths, hashes, page assignments, and coverage. `atlas_preview_page_*.png` and `classifier_preview.png` are local layout checks, not the PDF figures.

Rebuild in the project's Python environment:

```bash
.venv/bin/python -m pip install -r requirements-report.txt
MPLCONFIGDIR=/tmp/t2i-report-matplotlib .venv/bin/python scripts/build_evaluation_atlas.py --date 2026-10-11
```

The first build in this session used pypdf installed in `/tmp/t2i-report-pdf-tools`; it can be reused with `PYTHONPATH=/tmp/t2i-report-pdf-tools` while that temporary directory exists.

The earlier `supervisor_brief.pdf`, `supervisor_review.html`, and `supervisor_review_package.zip` are preserved in `previous_version/`. The corrected package above contains the requested original evaluation figures and keeps the classifier table separate.
