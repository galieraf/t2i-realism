#!/usr/bin/env python3
"""Build an offline English figure atlas and a concise PDF from saved results.

No inference, network access, or changes to evaluation outputs are performed.
"""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import sys
import textwrap
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import pandas as pd
from PIL import Image
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from image_scoring_utils import paired_score_deltas

GENERATORS = {
    "SD1.4_prompt_v2": "Stable Diffusion 1.4",
    "SD3.5_prompt_v2": "Stable Diffusion 3.5 Medium",
    "FLUX.2_klein_9B_prompt_v2": "FLUX.2 klein 9B",
}
MODELS = [
    ("Stable Diffusion 1.4", "https://huggingface.co/CompVis/stable-diffusion-v1-4",
     "A latent diffusion model generates images by iteratively denoising a compressed image representation, conditioned on CLIP text embeddings. In this experiment it generates a baseline image from each base prompt and separate images from the base prompt plus one of six modifiers, using matched seeds. Its images are evaluated by all five scoring methods; base/full scoring protocols refer to the text supplied to an evaluator, rather than two versions of this generator."),
    ("Stable Diffusion 3.5 Medium", "https://huggingface.co/stabilityai/stable-diffusion-3.5-medium",
     "This text-to-image model uses the MMDiT-X multimodal diffusion transformer to combine image and text information during generation. The experiment uses the same base scenes, six individual modifier variants, and matched seeds as the other generators. The resulting images receive aesthetic, preference, correspondence, quality, and authenticity scores; text-conditioned evaluators score each image with both the common base prompt and its actual generation prompt."),
    ("FLUX.2 klein 9B", "https://huggingface.co/black-forest-labs/FLUX.2-klein-9B",
     "A nine-billion-parameter rectified-flow transformer maps noise to an image under text conditioning; this distilled checkpoint is designed for four-step generation. Here it generates the same baseline and six single-modifier variants with matched seeds. All five evaluators are applied to its images. For CLIP, HPSv3, and M3-AGIQA, base/full denote evaluation against the base scene description or the full generation prompt, respectively."),
    ("LAION Aesthetic Predictor V1", "https://github.com/LAION-AI/aesthetic-predictor",
     "A learned linear head predicts aesthetic appeal from normalized CLIP ViT-L/14 image embeddings. The project calculates one image-only aesthetic score per image and modified-minus-baseline differences for seed-matched pairs. No text is passed to this evaluator, so base/full prompt scoring is not applicable: the prompts affect image generation only. A higher score indicates predicted aesthetic appeal, rather than a direct measurement of photorealism."),
    ("FG-IAA / FGAesQ", "https://github.com/yzc-ippl/FG-IAA",
     "FGAesQ assesses fine-grained aesthetics using CLIP ViT-B/16 features and differential image tokens, returning an expected rating on a 1–10 scale. The project includes solo scoring with one reproducible random patch sample and pairwise scoring with similarity-guided patches for each modified/baseline pair. Pairwise baseline scores depend on the comparison partner. Both protocols use images only, so there are no base/full text passes; their score differences measure aesthetic changes."),
    ("CLIP ViT-B/32 correspondence", "https://github.com/openai/CLIP",
     "CLIP encodes images and text into a shared embedding space; cosine similarity between normalized embeddings measures correspondence. Each image is scored against its common base prompt and its full generation prompt. For the no-modifier baseline these texts coincide, so its base score is reused for full-mode comparisons. The report includes raw similarity distributions and seed-matched differences for both protocols. Higher similarity measures semantic alignment, rather than visual realism."),
    ("HPSv3", "https://github.com/MizzenAI/HPSv3",
     "A Qwen2-VL-based vision-language reward model learns human preferences from image comparisons conditioned on text. The project records the raw reward mean (mu), scoring each image against its base scene description and its full generation prompt. It calculates separate score distributions and seed-matched differences for both protocols. A positive difference means increased predicted preference under that protocol; full-mode differences combine changes to the image and to the requested description."),
    ("M3-AGIQA", "https://github.com/strawhatboy/M3-AGIQA",
     "This framework uses an adapted MiniCPM vision-language model for multi-round image analysis and an xLSTM predictor to estimate human ratings. The project runs separate quality, correspondence, and authenticity checkpoints, with scores clipped to [0, 5]. All three aspects are calculated with both the base scene description and the full generation prompt, followed by seed-matched differences within each aspect/protocol. Authenticity is a perceived-realism score; the three aspects are reported separately."),
    ("ViT-B/16 component classifiers", "https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.vit_b_16.html",
     "An image-only Vision Transformer is trained separately for each generator to detect prompt-component presence. Six binary classifiers compare no modifier with one selected modifier; a six-output classifier predicts all component labels. Test F1, balanced accuracy, AUROC, EER, and confusion matrices are reported. Base/full text passes do not apply because no prompt text is fed to the classifiers. Detectability indicates a visual effect of a modifier, rather than a quality improvement."),
]
METRICS = {
    "aesthetic_score": ("LAION aesthetics", "Image only"),
    "fg_iaa_score": ("FG-IAA", "Solo"),
    "fg_pairwise": ("FG-IAA", "Pairwise"),
    "clip_sim_base": ("CLIP correspondence", "Base prompt"),
    "clip_sim_full": ("CLIP correspondence", "Full prompt"),
    "hps_base_prompt": ("HPSv3", "Base prompt"),
    "hps_full_prompt": ("HPSv3", "Full prompt"),
    **{f"m3_{aspect}_{mode}": (f"M3 {aspect}", mode.replace("_", " ").capitalize())
       for aspect in ("quality", "correspondence", "authenticity")
       for mode in ("base_prompt", "full_prompt")},
}
KINDS = {"deltas": "Paired change", "vs_baseline": "Score overlay",
         "by_category": "Score distribution", "confusion": "Confusion matrix"}
PROTOCOL = (
    "Base prompt scoring uses the same scene description for a baseline image and all its modified variants. "
    "Full prompt scoring uses each image's actual generation prompt, including its single modifier. "
    "The same generated images are used in both passes. A baseline has no modifier, so its full and base texts are identical. "
    "Full does not mean all six modifiers combined."
)
INTERPRETATION = (
    "Delta = score(modified image) − score(matched no-modifier image), calculated within one generator, metric, and protocol. "
    "Pairs match on base-prompt ID and seed; splits are pooled for image scoring. "
    "Positive delta means a higher evaluator score. Positive-delta percentage is the fraction of pairs above zero; it is not a confidence level. "
    "Score scales differ across evaluators and should not be averaged. These are descriptive results, without significance tests or confidence intervals; "
    "the five seeds for one scene are correlated observations. Aesthetic appeal, preference, semantic alignment, and perceived authenticity answer different questions."
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def collect(scores_root, classifier_root):
    means, deltas, sources = [], [], []
    for relative in ["laion_aesthetic_v1", "fg_iaa", "hps_v3"] + [
        f"m3_agiqa_jobs/{mode}/{aspect}" for mode in ("base_prompt", "full_prompts")
        for aspect in ("quality", "correspondence", "authenticity")
    ]:
        folder = scores_root / relative
        for filename, target in [("mean_scores.csv", means), ("mean_deltas.csv", deltas)]:
            path = folder / filename
            target.extend(read_csv(path))
            sources.append(path)
    # CLIP has an older summary schema; derive its pair statistics without modifying it.
    path = scores_root / "clip_correspondence/per_image_scores.csv"
    frame = pd.read_csv(path)
    frame.loc[frame.modifier_name.eq("none") & frame.clip_sim_full.isna(), "clip_sim_full"] = frame.clip_sim_base
    columns = ["clip_sim_base", "clip_sim_full"]
    for keys, group in frame.groupby(["generator", "model", "modifier_name"]):
        for metric in columns:
            values = group[metric]
            means.append(dict(zip(["generator", "model", "modifier_name"], keys),
                              metric=metric, count=len(values), mean_score=values.mean(),
                              median_score=values.median(), std_score=values.std()))
    pairs = paired_score_deltas(frame, columns)
    for keys, group in pairs.groupby(["generator", "model", "modifier_name", "metric"]):
        values = group.delta
        deltas.append(dict(zip(["generator", "model", "modifier_name", "metric"], keys),
                           pair_count=len(values), mean_delta=values.mean(), median_delta=values.median(),
                           std_delta=values.std(), win_rate=values.gt(0).mean(), tie_rate=values.eq(0).mean()))
    sources.append(path)
    pairpath = scores_root / "fg_iaa/pairwise/pair_summary.csv"
    for row in read_csv(pairpath):
        row["metric"] = "fg_pairwise"
        deltas.append(row)
    sources.append(pairpath)
    classifiers = read_csv(classifier_root / "classifier_results_summary.csv")
    sources.append(classifier_root / "classifier_results_summary.csv")
    return means, deltas, classifiers, sources


def collect_plots(scores_root, classifier_root):
    plots = []
    for path in sorted(scores_root.rglob("*.png")):
        parts = path.relative_to(scores_root).parts
        if path.parent.name not in ("deltas", "vs_baseline", "by_category"):
            continue  # Superseded grids and boxplots.
        fields = {s.split("=", 1)[0]: unquote(s.split("=", 1)[1]) for s in parts if "=" in s}
        if "generator" not in fields:
            continue
        if parts[0] == "fg_iaa":
            metric = "fg_pairwise" if "pairwise" in parts else "fg_iaa_score"
        else:
            metric = fields.get("metric")
        evaluator, protocol = METRICS[metric]
        plots.append(dict(path=path, generator=fields["generator"], evaluator=evaluator,
                          protocol=protocol, kind=KINDS[path.parent.name], category=unquote(path.stem)))
    for path in sorted(classifier_root.glob("*/*/*_confusion_matrices.png")):
        task = path.parent.name
        plots.append(dict(path=path, generator=path.parent.parent.name, evaluator="Component classifiers",
                          protocol="Test" if path.name.startswith("test") else "Validation",
                          kind=KINDS["confusion"], category=task.removeprefix("binary_") if task != "multilabel" else "all_components"))
    identities = [(p["generator"], p["evaluator"], p["protocol"], p["kind"], p["category"]) for p in plots]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate figure identities; select one evaluation snapshot")
    return plots


def embedded_image(path, max_width=1100):
    # Browser review copies; original publication figures remain untouched.
    with Image.open(path) as img:
        img = img.convert("RGB")
        img.thumbnail((max_width, max_width), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        img.save(buffer, format="WEBP", quality=85, method=4)
    return "data:image/webp;base64," + base64.b64encode(buffer.getvalue()).decode()


def label(category):
    return "No modifier" if category == "none" else category.replace("_", " ").capitalize()


def html_table(headers, rows):
    return '<div class="table-scroll"><table><thead><tr>' + ''.join(f"<th>{html.escape(h)}</th>" for h in headers) + \
        '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f"<td>{html.escape(str(v))}</td>" for v in row) + '</tr>' for row in rows) + '</tbody></table></div>'


def make_html(out, plots, means, deltas, classifiers, components, dataset, report_date):
    cards = ''.join(f'<article class="model"><h3>{html.escape(name)}</h3><p>{html.escape(desc)}</p><a href="{url}" target="_blank" rel="noopener">Official source ↗</a></article>' for name, url, desc in MODELS)
    rows = [[label(r["modifier_name"]), METRICS[r["metric"]][0], METRICS[r["metric"]][1],
             f'{float(r["mean_delta"]):+.4f}', f'{float(r["median_delta"]):+.4f}',
             f'{float(r["win_rate"]):.1%}', r["pair_count"]] for r in deltas]
    tables = ''.join(f'<details><summary>{name} — paired changes</summary>' + html_table(
        ["Modifier", "Evaluator", "Protocol", "Mean Δ", "Median Δ", "Positive Δ", "Pairs"],
        [row for row, r in zip(rows, deltas) if r["generator"] == gen]) + '</details>' for gen, name in GENERATORS.items())
    mean_tables = ''.join(f'<details><summary>{name} — absolute mean scores</summary>' + html_table(
        ["Modifier", "Evaluator", "Protocol", "Mean", "SD", "Images"],
        [[label(r["modifier_name"]), *METRICS[r["metric"]], f'{float(r["mean_score"]):.4f}',
          f'{float(r["std_score"]):.4f}', r["count"]] for r in means if r["generator"] == gen]) + '</details>' for gen, name in GENERATORS.items())
    cls_table = html_table(["Generator", "Task", "Test F1", "Balanced acc.", "AUROC", "EER"],
        [[GENERATORS[r["generator"]], label(r["task"]), *[f'{float(r[k]):.3f}' for k in
          ("test_f1", "test_balanced_accuracy", "test_auroc", "test_eer")]] for r in classifiers])
    component_table = html_table(["Component", "Text appended to base prompt"], [[label(c["name"]), c["text"]] for c in components])
    payload = []
    for i, plot in enumerate(plots):
        payload.append({k: v for k, v in plot.items() if k != "path"} | {
            "src": embedded_image(plot["path"]), "source": str(plot["path"].relative_to(ROOT))})
        if (i + 1) % 100 == 0:
            print(f"Embedded {i + 1}/{len(plots)} figures", flush=True)
    data = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    options = ''.join(f'<option value="{g}">{name}</option>' for g, name in GENERATORS.items())
    document = TEMPLATE.replace("__MODELS__", cards).replace("__COMPONENTS__", component_table).replace("__TABLES__", tables + mean_tables).replace("__CLASSIFIERS__", cls_table).replace("__DATA__", data).replace("__OPTIONS__", options).replace("__DATE__", report_date).replace("__N__", str(len(plots))).replace("__PROTOCOL__", PROTOCOL).replace("__INTERPRETATION__", INTERPRETATION).replace("__TOTAL__", f'{dataset["total"]:,}').replace("__BASES__", f'{dataset["bases"]:,}').replace("__REPLICATES__", str(dataset["replicates"])).replace("__PER_CATEGORY__", f'{dataset["per_category"]:,}')
    out.write_text(document)


TEMPLATE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Prompt modifiers — supervisor review</title><style>
:root{--ink:#172635;--muted:#546675;--accent:#176b70;--line:#dbe4e7;--paper:#fff;--bg:#f2f5f6}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.65 system-ui,sans-serif}
header{background:#17323e;color:white;padding:50px max(24px,calc((100vw - 1180px)/2)) 40px}header p{max-width:800px;color:#cfe0e6}h1{font-size:clamp(28px,4vw,45px);line-height:1.15;margin:14px 0}h2{font-size:27px;margin:0 0 18px}h3{font-size:19px;margin:0 0 12px}.eyebrow{text-transform:uppercase;letter-spacing:.14em;font-size:12px}.stats{display:flex;gap:35px;flex-wrap:wrap}.stats strong{display:block;font-size:28px}.stats span{font-size:13px;color:#cfe0e6}
nav{display:flex;gap:22px;flex-wrap:wrap;position:sticky;top:0;background:white;border-bottom:1px solid var(--line);padding:12px max(24px,calc((100vw - 1180px)/2));z-index:5}a{color:var(--accent)}nav a{text-decoration:none;font-weight:600}main{max-width:1220px;margin:auto;padding:28px 20px}section{padding:28px;background:white;border:1px solid var(--line);border-radius:12px;margin-bottom:24px;scroll-margin-top:75px}p{margin:0 0 16px}.note{background:#edf6f5;border-left:4px solid var(--accent);padding:18px}.models{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:24px}.model{padding:22px;border:1px solid var(--line);border-radius:8px}.model p{font-size:15px}.table-scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.4}th,td{padding:10px;border-bottom:1px solid var(--line);text-align:left;white-space:normal}th{background:#edf2f3}details{margin:14px 0;border:1px solid var(--line);border-radius:6px}summary{cursor:pointer;padding:14px;font-weight:600}details .table-scroll{padding:0 14px 14px}.filters{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;background:#edf2f3;padding:18px;border-radius:8px}label{font-size:13px;font-weight:600}select,input{display:block;width:100%;font:inherit;margin-top:6px;padding:9px;border:1px solid #b9c9ce;border-radius:5px;background:white}button{font:inherit;border:1px solid #b9c9ce;border-radius:5px;background:white;color:var(--ink);padding:8px 15px;cursor:pointer}button:disabled{opacity:.4;cursor:default}.toolbar{display:flex;gap:10px;align-items:center;justify-content:space-between;margin:18px 0;flex-wrap:wrap}.toolbar p{margin:0;font-size:14px;color:var(--muted)}.gallery{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.figure{margin:0;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:white}.figure button{padding:0;border:0;width:100%;display:block}.figure img{width:100%;height:auto;display:block}.figure figcaption{padding:13px;font-size:13px}.figure strong{display:block}.badge{color:var(--accent);font-weight:600}.source{font-size:11px;color:var(--muted);overflow-wrap:anywhere;margin-top:7px}dialog{border:0;border-radius:10px;padding:16px;width:96vw;max-width:1550px;max-height:96vh}dialog::backdrop{background:#132532cc}dialog img{display:block;max-width:100%;max-height:76vh;margin:auto}dialog .toolbar{margin:0 0 12px}footer{font-size:13px;color:var(--muted);text-align:center;padding:18px}.pager{display:flex;align-items:center;gap:14px}code{font-size:13px;background:#edf2f3;padding:3px 6px}#empty{padding:30px;color:var(--muted)}
@media(max-width:760px){.models,.gallery{grid-template-columns:1fr}.filters{grid-template-columns:1fr 1fr}section{padding:20px}nav{gap:14px;font-size:14px}}
@media print{nav,.filters,.toolbar,dialog,#gallery,#empty,.atlas-intro{display:none}section{break-inside:avoid;border:0}body{background:white}header{background:white;color:#172635;padding:20px}header p,.stats span{color:#546675}.models{display:block}.model{break-inside:avoid;margin-bottom:15px}details{display:block}details>*{display:block!important}a{color:#172635}}
</style></head><body>
<header><div class="eyebrow">Research results · supervisor review · __DATE__</div><h1>How prompt modifiers affect<br>generated images</h1><p>Three image generators, six individual prompt components, and complementary evaluation methods. Read the experimental protocol, then explore paired changes and score distributions.</p><div class="stats"><div><strong>__TOTAL__</strong><span>generated images</span></div><div><strong>__BASES__</strong><span>base scene descriptions</span></div><div><strong>__N__</strong><span>figures in this file</span></div></div></header>
<nav aria-label="Sections"><a href="#setup">Experiment</a><a href="#models">Models & sources</a><a href="#results">Results tables</a><a href="#atlas">Figure atlas</a><a href="#classifiers">Classifiers</a></nav>
<main><section id="setup"><h2>Experimental setup</h2><p>Each generator produces one baseline and six separate single-modifier variants for each of __BASES__ scenes, with __REPLICATES__ seed replicates per scene. This yields __PER_CATEGORY__ images per category per generator. Within a generator, each variant is compared with the baseline for the same scene and seed. Image scoring pools training, validation, and test splits.</p><p class="note">__PROTOCOL__</p><p><strong>Example base prompt:</strong> A woman waiting at a tram stop on a rainy evening<br><strong>Example full prompt:</strong> A woman waiting at a tram stop on a rainy evening, realistic lighting, natural shadows</p>__COMPONENTS__<h3 style="margin-top:24px">How to read the results</h3><p>__INTERPRETATION__</p><p>Start with <strong>Paired change</strong> figures to see how often and how much a modifier changes a score. <strong>Score overlay</strong> compares baseline and modifier distributions. <strong>Score distribution</strong> shows one category on its own. Histogram heights are percentages per bin. Base/full plots are shown beside each other, but their original axes may differ; compare tick labels and summary values.</p></section>
<section id="models"><h2>Models and evaluation methods</h2><div class="models">__MODELS__</div></section>
<section id="results"><h2>Numerical results</h2><p>Mean and median deltas are in each evaluator's original units. Positive Δ reports the fraction of matched pairs with an increased score. Absolute-score tables include the no-modifier baseline. FG-IAA pairwise uses pair-conditioned scores; its absolute means are not combined with solo scores.</p>__TABLES__</section>
<section id="atlas"><h2>Figure atlas</h2><p class="atlas-intro">All __N__ figures are embedded. This file works offline; only the official source links need internet. Select a generator and evaluator, then a component. “Compare available protocols” shows base/full or solo/pairwise beside each other. Click a plot to enlarge it or download its review image.</p><noscript><p class="note">Enable JavaScript to use the figure atlas. The descriptions and numerical tables remain available without it.</p></noscript>
<div class="filters"><label>Image generator<select id="generator">__OPTIONS__</select></label><label>Evaluator<select id="evaluator"></select></label><label>Plot type<select id="kind"></select></label><label>Component<select id="category"></select></label><label>Evaluation protocol<select id="protocol"></select></label><label>Search captions<input id="search" placeholder="e.g. lighting" type="search"></label></div>
<div class="toolbar"><p id="count" aria-live="polite"></p><button id="reset">Reset filters</button><div class="pager"><button id="prev">Previous</button><span id="page"></span><button id="next">Next</button></div></div><div id="gallery" class="gallery"></div><p id="empty" hidden>No figures match these filters.</p></section>
<section id="classifiers"><h2>Component detectability — classifier appendix</h2><p>The current classifier snapshot contains one multi-label and six binary tasks per generator. Binary F1 is for component presence; multi-label F1 is macro F1. Multi-label balanced accuracy and AUROC are macro averages; EER is lower-is-better. These results measure detectability, and do not establish whether a modifier improves realism. Test and validation confusion matrices are available in the atlas under “Component classifiers”.</p>__CLASSIFIERS__</section>
<section><h2>Scope and provenance</h2><p>This review uses saved evaluation CSVs and current standalone plots. Earlier boxplots and combined grids are superseded by the standalone figures. Archived classifier runs and exploratory generation examples are outside this snapshot. No models were rerun to prepare this document. Each atlas caption records its source plot path.</p><p>CLIP paired statistics were derived from its saved per-image scores, reusing the base score only for no-modifier full-mode baselines. HPSv3's root configuration describes the original full-only run; the saved reports also contain the subsequent base-prompt pass. Detailed source checksums and figure coverage are recorded in the companion build manifest. Model descriptions link to official sources checked on __DATE__.</p></section></main>
<footer>Prompt-component evaluation · prepared for discussion, __DATE__</footer>
<dialog id="zoom"><div class="toolbar"><strong id="zoomtitle"></strong><a id="download" download="figure.webp">Download image</a><button id="close">Close</button></div><img id="zoomimg" alt=""><p id="zoomsource" class="source"></p></dialog>
<script id="figure-data" type="application/json">__DATA__</script><script>
'use strict';
const figures=JSON.parse(document.getElementById('figure-data').textContent);
const ids=['generator','evaluator','kind','category','protocol'];
const controls=Object.fromEntries(ids.map(id=>[id,document.getElementById(id)]));
const friendly=s=>s==='none'?'No modifier':s.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase());
const order=['Base prompt','Full prompt','Image only','Solo','Pairwise','Test','Validation'];
let page=0;const pageSize=12;
function choices(id,values,allLabel){const old=controls[id].value;controls[id].replaceChildren();if(allLabel){const o=new Option(allLabel,'all');controls[id].add(o);}values.forEach(v=>controls[id].add(new Option(id==='category'?friendly(v):v,v)));if([...controls[id].options].some(o=>o.value===old))controls[id].value=old;}
function updateChoices(){let subset=figures.filter(p=>p.generator===controls.generator.value);choices('evaluator',[...new Set(subset.map(p=>p.evaluator))]);subset=subset.filter(p=>p.evaluator===controls.evaluator.value);choices('kind',[...new Set(subset.map(p=>p.kind))].sort((a,b)=>['Paired change','Score overlay','Score distribution','Confusion matrix'].indexOf(a)-['Paired change','Score overlay','Score distribution','Confusion matrix'].indexOf(b)));subset=subset.filter(p=>p.kind===controls.kind.value);choices('category',[...new Set(subset.map(p=>p.category))].sort(),'All components');choices('protocol',[...new Set(subset.map(p=>p.protocol))].sort((a,b)=>order.indexOf(a)-order.indexOf(b)),'Compare available protocols');}
function filtered(){const term=document.getElementById('search').value.trim().toLowerCase();return figures.filter(p=>ids.every(id=>controls[id].value==='all'||p[id]===controls[id].value)&&(!term||[p.evaluator,p.protocol,p.kind,friendly(p.category)].join(' ').toLowerCase().includes(term))).sort((a,b)=>a.category.localeCompare(b.category)||order.indexOf(a.protocol)-order.indexOf(b.protocol));}
function render(){const matches=filtered(),pages=Math.max(1,Math.ceil(matches.length/pageSize));page=Math.max(0,Math.min(page,pages-1));const gallery=document.getElementById('gallery');gallery.replaceChildren();matches.slice(page*pageSize,(page+1)*pageSize).forEach(p=>{const figure=document.createElement('figure');figure.className='figure';const button=document.createElement('button');button.type='button';button.title='Enlarge figure';const img=document.createElement('img');img.src=p.src;img.loading='lazy';img.alt=`${p.evaluator}, ${friendly(p.category)}, ${p.protocol}, ${p.kind}`;button.append(img);button.onclick=()=>{document.getElementById('zoomimg').src=p.src;document.getElementById('zoomimg').alt=img.alt;document.getElementById('zoomtitle').textContent=img.alt;const dl=document.getElementById('download');dl.href=p.src;dl.download=`${p.generator}_${p.evaluator}_${p.category}_${p.protocol}.webp`;document.getElementById('zoomsource').textContent=p.source;document.getElementById('zoom').showModal();};const caption=document.createElement('figcaption');const title=document.createElement('strong');title.textContent=friendly(p.category)+' · '+p.kind;const badge=document.createElement('span');badge.className='badge';badge.textContent=p.evaluator+' · '+p.protocol;const source=document.createElement('div');source.className='source';source.textContent=p.source;caption.append(title,badge,source);figure.append(button,caption);gallery.append(figure);});document.getElementById('count').textContent=`${matches.length} matching figures · ${figures.length} figures available`;document.getElementById('page').textContent=`${page+1} / ${pages}`;document.getElementById('prev').disabled=page===0;document.getElementById('next').disabled=page>=pages-1;document.getElementById('empty').hidden=matches.length>0;}
ids.forEach(id=>controls[id].addEventListener('change',()=>{page=0;updateChoices();render();}));document.getElementById('search').addEventListener('input',()=>{page=0;render();});document.getElementById('prev').onclick=()=>{page--;render();};document.getElementById('next').onclick=()=>{page++;render();};document.getElementById('close').onclick=()=>document.getElementById('zoom').close();document.getElementById('reset').onclick=()=>{controls.generator.selectedIndex=0;controls.evaluator.value='HPSv3';controls.kind.value='Paired change';controls.category.value='all';controls.protocol.value='all';document.getElementById('search').value='';page=0;updateChoices();render();};updateChoices();controls.evaluator.value='HPSv3';updateChoices();render();
</script></body></html>'''


def make_pdf(out, deltas, classifiers, components, dataset, report_date, preview_dir):
    ink, accent, muted = "#172635", "#176b70", "#546675"
    pages = 0
    with PdfPages(out, metadata={"Title": "Prompt modifiers: supervisor review", "Author": "t2i-realism research project"}) as pdf:
        def new_page(title, subtitle):
            fig = Figure(figsize=(8.27, 11.69), facecolor="white")
            fig.text(.075, .955, "PROMPT-COMPONENT EVALUATION", fontsize=9, color=accent, weight="bold")
            fig.text(.075, .918, title, fontsize=22, color=ink, weight="bold")
            fig.text(.075, .888, subtitle, fontsize=10, color=muted)
            return fig

        def paragraph(fig, text, y, size=10, width=94):
            lines = textwrap.wrap(text, width=width)
            fig.text(.075, y, "\n".join(lines), fontsize=size, color=ink, va="top", linespacing=1.55)
            return y - len(lines) * size * 1.55 / (11.69 * 72) - .022

        def save(fig):
            nonlocal pages
            pages += 1
            fig.text(.075, .038, f"Supervisor review · {report_date}", fontsize=8, color=muted)
            fig.text(.925, .038, str(pages), fontsize=8, color=muted, ha="right")
            pdf.savefig(fig)
            if pages in (1, 4, 5, 12):
                fig.savefig(preview_dir / f"preview_page_{pages}.png", dpi=110)

        fig = new_page("Prompt modifiers and image evaluation", "Experimental protocol and compact results · read before the meeting")
        y = paragraph(fig, f"The current experiment contains {dataset['total']:,} generated images from three generators: "
                      f"{dataset['bases']:,} base scenes × {dataset['replicates']} seeds × seven variants × three models. "
                      f"Each category contains {dataset['per_category']:,} images per generator. Variants contain exactly one of six modifiers, or none.", .83)
        fig.text(.075, y, "Two text protocols for the same images", fontsize=14, color=accent, weight="bold")
        y = paragraph(fig, PROTOCOL, y-.035)
        y = paragraph(fig, "Example base: A woman waiting at a tram stop on a rainy evening. "
                      "Example full: A woman waiting at a tram stop on a rainy evening, realistic lighting, natural shadows.", y)
        fig.text(.075, y, "Components tested separately", fontsize=14, color=accent, weight="bold")
        y -= .035
        for c in components:
            y = paragraph(fig, f"{label(c['name'])}: {c['text']}", y, size=9, width=100)
        y = paragraph(fig, "Reading guide: pp. 2–4 describe models and score interpretation; pp. 5–11 show paired mean-change summaries; "
                      "p. 12 reports component detectability. The accompanying HTML contains the complete figure atlas and numerical tables.", y, size=9, width=100)
        save(fig)
        for title, subset in [("Image generation models", MODELS[:3]), ("Image-only evaluation", [MODELS[3], MODELS[4], MODELS[8]]),
                              ("Evaluation with base and full text", MODELS[5:8])]:
            fig = new_page(title, "Official sources and the calculations performed in this project")
            y = .825
            for name, url, desc in subset:
                fig.text(.075, y, name, fontsize=14, color=accent, weight="bold")
                y = paragraph(fig, desc, y-.035, size=9.5, width=100)
                fig.text(.075, y, url, fontsize=8.5, color=accent, url=url)
                y -= .05
            if title.startswith("Evaluation"):
                paragraph(fig, INTERPRETATION, y, size=9, width=103)
            save(fig)
        categories = [c["name"] for c in components]
        methods = ["LAION aesthetics", "FG-IAA", "CLIP correspondence", "HPSv3", "M3 quality", "M3 correspondence", "M3 authenticity"]
        for method in methods:
            fig = new_page(method + " — mean paired changes", "Modifier minus matched no-modifier baseline · original score units")
            local = [r for r in deltas if METRICS[r["metric"]][0] == method]
            protocols = sorted({METRICS[r["metric"]][1] for r in local}, key=lambda p: ["Base prompt", "Full prompt", "Image only", "Solo", "Pairwise"].index(p))
            bound = max(abs(float(r["mean_delta"])) for r in local) * 1.28
            for i, (gen, name) in enumerate(GENERATORS.items()):
                ax = fig.add_axes([.30, .655-i*.245, .62, .17])
                ax.set_title(name, loc="left", fontsize=11, color=ink, pad=9)
                for j, protocol in enumerate(protocols):
                    values = [float(next(r["mean_delta"] for r in local if r["generator"] == gen and r["modifier_name"] == c and METRICS[r["metric"]][1] == protocol)) for c in categories]
                    yy = np.arange(len(categories)) + (j-(len(protocols)-1)/2)*.30
                    ax.barh(yy, values, height=.27 if len(protocols)>1 else .5,
                            color=[accent,"#cd7a36"][j], label=protocol)
                    for position, value in zip(yy, values):
                        ax.text(value + (bound*.015 if value>=0 else -bound*.015), position, f"{value:+.3f}", va="center", ha="left" if value>=0 else "right", fontsize=7)
                ax.set_yticks(np.arange(len(categories)), [label(c) for c in categories], fontsize=8)
                ax.invert_yaxis(); ax.set_xlim(-bound, bound); ax.axvline(0, color="#677984", lw=.8)
                ax.grid(axis="x", alpha=.15); ax.set_axisbelow(True); ax.tick_params(axis="x", labelsize=8)
                ax.spines[["top", "right", "left"]].set_visible(False)
                if i == 0:
                    ax.legend(loc="lower right", bbox_to_anchor=(1,1.12), ncol=len(protocols), fontsize=8, frameon=False)
            paragraph(fig, f"Each bar summarizes {dataset['per_category']:,} matched pairs. These are descriptive averages; no confidence intervals "
                      "or significance tests are shown. Inspect the HTML delta histograms and positive-delta percentages for the spread and consistency of changes.", .115, size=9, width=104)
            save(fig)
        fig = new_page("Component detectability", "Held-out test results · F1 is higher-is-better; EER is lower-is-better")
        rows = []
        for gen, name in GENERATORS.items():
            for r in classifiers:
                if r["generator"] == gen:
                    rows.append([name.replace("Stable Diffusion", "SD"), label(r["task"]).replace("Binary ", ""),
                                 *[f'{float(r[k]):.3f}' for k in ("test_f1", "test_balanced_accuracy", "test_auroc", "test_eer")]])
        ax = fig.add_axes([.06, .30, .89, .55]); ax.axis("off")
        table = ax.table(cellText=rows, colLabels=["Generator", "Task", "F1", "Bal. acc.", "AUROC", "EER"],
                         colWidths=[.25,.31,.11,.11,.11,.11], cellLoc="left", loc="upper center")
        table.auto_set_font_size(False); table.set_fontsize(7.7); table.scale(1,1.65)
        for (r,c), cell in table.get_celld().items():
            cell.set_edgecolor("#dbe4e7")
            if r == 0: cell.set_facecolor("#edf2f3"); cell.set_text_props(weight="bold")
        paragraph(fig, "Binary F1 refers to the positive class. Multi-label F1, balanced accuracy, AUROC, and EER are macro averages. "
                  "A higher detection score shows that a modifier leaves a detectable visual signature; it does not measure improved image quality. "
                  "All test and validation confusion matrices are embedded in the HTML appendix.", .235, size=9, width=104)
        paragraph(fig, "Provenance: saved scoring CSVs and classifier snapshot 20260913_191522. CLIP pairs were recomputed from saved scores, "
                  "with identical baseline text reused for full mode. Original plots and results were not changed. Official sources were checked on "
                  + report_date + ". The accompanying manifest records the source checksums and figure coverage.", .12, size=8, width=116)
        save(fig)
    return pages


def validate_dataset():
    total = 0
    for gen in GENERATORS:
        frame = pd.read_csv(ROOT / "data/generated" / gen / "metadata.csv")
        keys = ["base_prompt_id", "seed", "modifier_name"]
        if frame.duplicated(keys).any():
            raise ValueError(f"Duplicate generated-image identity in {gen}")
        sizes = frame.groupby(["base_prompt_id", "seed"]).modifier_name.nunique()
        if not sizes.eq(7).all():
            raise ValueError(f"Incomplete seven-variant seed groups in {gen}")
        counts = frame.groupby("modifier_name").size()
        repeats = frame.groupby(["base_prompt_id", "modifier_name"]).seed.nunique()
        if counts.nunique() != 1 or repeats.nunique() != 1:
            raise ValueError(f"Unbalanced categories/seeds in {gen}")
        current = dict(bases=frame.base_prompt_id.nunique(), replicates=int(repeats.iloc[0]), per_category=int(counts.iloc[0]))
        if total and current != dataset:
            raise ValueError("Generator datasets differ in size")
        dataset = current
        total += len(frame)
    return dataset | {"total": total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports/supervisor_review/previous_version")
    parser.add_argument("--date", default=date.today().isoformat(), help="Date displayed in the review")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    scores_root = ROOT / "outputs/image_scores"
    classifier_root = ROOT / "outputs/20260913_191522"
    components = json.loads((ROOT / "data/prompts/prompt_components_v2.json").read_text())["components"]
    dataset = validate_dataset()
    means, deltas, classifiers, sources = collect(scores_root, classifier_root)
    plots = collect_plots(scores_root, classifier_root)
    expected = {(gen, metric, c["name"]) for gen in GENERATORS for metric in METRICS for c in components}
    actual = {(r["generator"], r["metric"], r["modifier_name"]) for r in deltas}
    if actual != expected or len(deltas) != len(expected):
        raise ValueError("Incomplete or duplicate summary coverage")
    if any(int(r["pair_count"]) != dataset["per_category"] for r in deltas):
        raise ValueError("Summary pair counts differ from the dataset")
    expected_plots = set()
    for gen, metric, category in expected:
        evaluator, protocol = METRICS[metric]
        expected_plots.add((gen, evaluator, protocol, "Paired change", category))
        expected_plots.add((gen, evaluator, protocol, "Score overlay", category))
    for gen in GENERATORS:
        for metric in METRICS:
            if metric.startswith("fg_"):
                continue
            evaluator, protocol = METRICS[metric]
            for category in ["none"] + [c["name"] for c in components]:
                expected_plots.add((gen, evaluator, protocol, "Score distribution", category))
        for protocol in ("Test", "Validation"):
            for category in ["all_components"] + [c["name"] for c in components]:
                expected_plots.add((gen, "Component classifiers", protocol, "Confusion matrix", category))
    if {(p["generator"], p["evaluator"], p["protocol"], p["kind"], p["category"]) for p in plots} != expected_plots:
        raise ValueError("Incomplete figure coverage")
    for name, rows in [("paired_changes", deltas), ("absolute_scores", means)]:
        pd.DataFrame(rows).to_csv(args.output_dir / f"{name}.csv", index=False)
    pages = make_pdf(args.output_dir / "supervisor_brief.pdf", deltas, classifiers, components, dataset, args.date, args.output_dir)
    make_html(args.output_dir / "supervisor_review.html", plots, means, deltas, classifiers, components, dataset, args.date)
    sources += list(scores_root.rglob("run_config.json")) + [ROOT / "data/generated" / g / "metadata.csv" for g in GENERATORS]
    manifest = dict(date=args.date, dataset=dataset, pdf_pages=pages, figure_count=len(plots),
                    embedded_figure_format="WebP quality 85, maximum dimension 1100 px; originals preserved",
                    figure_coverage=dict(Counter(f'{p["evaluator"]} / {p["protocol"]} / {p["kind"]}' for p in plots)),
                    sources=[dict(path=str(p.relative_to(ROOT)), sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],
                    figures=[dict(source=str(p["path"].relative_to(ROOT)), **{k:v for k,v in p.items() if k!="path"}) for p in plots])
    (args.output_dir / "build_manifest.json").write_text(json.dumps(manifest, indent=2))
    with zipfile.ZipFile(args.output_dir / "supervisor_review_package.zip", "w", zipfile.ZIP_DEFLATED) as package:
        for name in ("supervisor_brief.pdf", "supervisor_review.html"):
            package.write(args.output_dir / name, name)
    print(f"Built {pages}-page PDF and HTML with {len(plots)} figures in {args.output_dir}")
    for name in ["supervisor_brief.pdf", "supervisor_review.html", "supervisor_review_package.zip"]:
        p = args.output_dir / name
        print(f"{p.name}: {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
