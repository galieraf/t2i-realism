"""Inference adapter for the pinned upstream M3-AGIQA source; no imports load weights.

The upstream model, preprocessing, prompts and score clipping are reused.
Only unused training imports and zero-on-error handling are removed in memory.
Source: https://github.com/strawhatboy/M3-AGIQA (MIT).
"""
from __future__ import annotations

import ast
import gc
import importlib
import math
from pathlib import Path
import sys
import types

SOURCE_REVISION = "555c1af790004117fc0308e13ba8f125f7e22e9c"
BASE_MODEL = "openbmb/MiniCPM-Llama3-V-2_5"
PREDICTOR_REPO = "strawhat/m3-agiqa-predictor-checkpoints"
HF_REVISIONS = {
    BASE_MODEL: "fd7f352fac0e06d0d818b23f98e3ec8c64267a57",
    PREDICTOR_REPO: "49757ed7d6b3df6a427e30ef852f3430edc9a760",
    "strawhat/minicpm2.5-aigciqa-20k-ft": "b7172e9b2680d23089a7a9dfc89ee08ea96efbff",
    "strawhat/minicpm2.5-agiqa-3k-corr-ft": "d6109d817dff33d315c841b43f1a7e21e6c664dc",
    "strawhat/minicpm2.5-aigciqa2023-auth-ft": "8bb9ceb049941b5abfc5264eba33d62b25a12fc9",
}
ASPECTS = ("quality", "correspondence", "authenticity")
PROMPT_FIELDS = {"full_prompt": "prompt", "base_prompt": "base_prompt"}


def metric_columns(aspects, prompt_modes):
    if not aspects or len(set(aspects)) != len(aspects) or not set(aspects) <= set(ASPECTS):
        raise ValueError(f"Choose distinct aspects from {ASPECTS}")
    if (not prompt_modes or len(set(prompt_modes)) != len(prompt_modes)
            or not set(prompt_modes) <= set(PROMPT_FIELDS)):
        raise ValueError(f"Choose distinct prompt modes from {tuple(PROMPT_FIELDS)}")
    return [f"m3_{aspect}_{mode}" for aspect in aspects for mode in prompt_modes]


def inference_source(source, *, filename):
    """Remove imports unused by xLSTM inference; make upstream image errors fatal."""
    tree = ast.parse(source, filename=filename)
    unused = {"torchtune.modules", "mamba_ssm", "wrapper"}
    tree.body = [node for node in tree.body
                 if not (isinstance(node, ast.ImportFrom) and node.module in unused)]
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "analyze_single_image":
            for child in ast.walk(node):
                if isinstance(child, ast.ExceptHandler):
                    child.body = [ast.copy_location(ast.Raise(), child)]
    return ast.fix_missing_locations(tree)


def _load_adapted_module(name, path):
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(getattr(existing, "__file__", "")).resolve() != path:
            raise ImportError(f"Unrelated module {name!r} is loaded; restart this kernel")
        if not getattr(existing, "_m3_inference_adapter", False):
            raise ImportError(f"Unadapted {name!r} is already loaded; restart this kernel")
        return existing
    module = types.ModuleType(name)
    module.__file__ = str(path)
    module.__package__ = name.rpartition(".")[0]
    module._m3_inference_adapter = True
    sys.modules[name] = module
    try:
        exec(compile(inference_source(path.read_text(), filename=str(path)), str(path), "exec"),
             module.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return module


def load_upstream(repo):
    repo = Path(repo).resolve()
    # Upstream uses generic top-level names. Reject collisions with other scorers.
    for name in ("models", "dataset", "utils", "constants"):
        existing = sys.modules.get(name)
        if existing is not None:
            locations = list(getattr(existing, "__path__", []))
            if getattr(existing, "__file__", None):
                locations.append(existing.__file__)
            if not locations or any(not Path(p).resolve().is_relative_to(repo) for p in locations):
                raise ImportError(f"Unrelated {name!r} is loaded; restart the M3-AGIQA kernel")
    sys.path.insert(0, str(repo))
    importlib.import_module("models")
    minicpm = _load_adapted_module("models.MiniCPM", repo / "models/MiniCPM.py")
    api = _load_adapted_module("inference_e2e", repo / "inference_e2e.py")
    return minicpm, api


def validate_head_keys(incompatible):
    # Lightning checkpoints deliberately omit the frozen MiniCPM/LoRA backbone.
    missing_head = [key for key in incompatible.missing_keys if not key.startswith("model.")]
    if missing_head or incompatible.unexpected_keys:
        raise ValueError(f"Predictor checkpoint mismatch: missing={missing_head}, "
                         f"unexpected={incompatible.unexpected_keys}")


class AspectScorer:
    """Load one aspect lazily, reuse it across images/protocols, then free its GPU memory."""

    def __init__(self, repo, aspect, offline=False):
        if aspect not in ASPECTS:
            raise ValueError(aspect)
        self.repo = Path(repo).resolve()
        self.aspect = aspect
        self.offline = offline
        self.model = None
        self.tokenizer = None
        self.base_tokenizer = None

    def _load(self):
        import torch
        from huggingface_hub import snapshot_download, hf_hub_download
        from transformers import AutoModel, AutoTokenizer

        self.minicpm, self.api = load_upstream(self.repo)
        adapter_id = self.api.get_mllm_checkpoint_for_aspect(self.aspect)
        config_path = self.repo / self.api.get_config_path_for_aspect(self.aspect)
        self.config = self.api.load_config(str(config_path))
        # YAML files include stale training paths and, for correspondence, a quality adapter.
        # Use the aspect-specific adapters selected by the official end-to-end script.
        base_path = snapshot_download(BASE_MODEL, revision=HF_REVISIONS[BASE_MODEL],
                                      local_files_only=self.offline,
                                      allow_patterns=["*.json", "*.py", "*.safetensors"])
        adapter_path = snapshot_download(adapter_id, revision=HF_REVISIONS[adapter_id],
                                         local_files_only=self.offline,
                                         allow_patterns=["*.json", "*.py", "*.safetensors"])
        self.config.update(stage="predict", model="minicpm-xlstm", pooler="mean",
                           pretrained_checkpoint=adapter_path)
        checkpoint = hf_hub_download(
            PREDICTOR_REPO, self.api.get_predictor_model_checkpoints(PREDICTOR_REPO, self.aspect),
            revision=HF_REVISIONS[PREDICTOR_REPO], local_files_only=self.offline)
        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
        self.base_tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)

        def load_pinned_base(name, **kwargs):
            if name != BASE_MODEL:
                raise ValueError(f"Unexpected backbone: {name}")
            return AutoModel.from_pretrained(base_path, **kwargs)

        original_auto_model = self.minicpm.AutoModel
        try:
            self.minicpm.AutoModel = types.SimpleNamespace(from_pretrained=load_pinned_base)
            # This constructor loads MiniCPM and its LoRA exactly once for this aspect.
            self.model = self.minicpm.MiniCPMIQA_xLSTMHeader(self.config)
        finally:
            self.minicpm.AutoModel = original_auto_model
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = payload["state_dict"]
        # Remove the outer Lightning Wrapper prefix, retaining the model's own prefixes.
        state = {key.removeprefix("model."): value for key, value in state.items()
                 if key.startswith("model.")}
        validate_head_keys(self.model.load_state_dict(state, strict=False))
        del state, payload
        self.model.eval().requires_grad_(False).cuda()

    def _predict(self, batch):
        import torch
        x, y = batch
        result = self.model(x, y)
        # Validate before upstream clipping: NaN/inf must never become a valid 0 or 5.
        if result.numel() != 1 or not torch.isfinite(result).all().item():
            raise ValueError("M3-AGIQA returned a nonfinite or nonscalar prediction")
        return result

    def score_batch(self, batch, prompt_mode):
        import torch
        if prompt_mode not in PROMPT_FIELDS:
            raise ValueError(prompt_mode)
        if self.model is None:
            self._load()
        column = f"m3_{self.aspect}_{prompt_mode}"
        values = []
        original_tokenizer = self.api.AutoTokenizer
        # Predictor preprocessing requests the same tokenizer for every image; reuse it.
        self.api.AutoTokenizer = types.SimpleNamespace(
            from_pretrained=lambda *args, **kwargs: self.base_tokenizer)
        # The upstream helper calls predictor.eval() before invoking the predictor.
        class Predictor:
            def eval(inner_self):
                return inner_self

            def __call__(inner_self, item):
                return self._predict(item)

        try:
            for row in batch.itertuples(index=False):
                torch.manual_seed(42)
                torch.cuda.manual_seed_all(42)
                try:
                    # Match the upstream 16-mixed training configuration for the FP16 backbone
                    # and FP32 regression layers. xLSTM manages its internal kernel dtype.
                    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                        result = self.api.analyze_single_image(
                            self.model.model, self.tokenizer, Predictor(), self.config,
                            row.resolved_image_path, getattr(row, PROMPT_FIELDS[prompt_mode]),
                            self.aspect)
                    score = float(result["score"])
                    if not math.isfinite(score):
                        raise ValueError("Nonfinite M3-AGIQA score")
                    values.append(score)
                except Exception as error:
                    raise RuntimeError(f"M3-AGIQA {self.aspect}/{prompt_mode} failed: "
                                       f"{row.resolved_image_path}") from error
        finally:
            self.api.AutoTokenizer = original_tokenizer
        return {column: values}

    def close(self):
        self.model = self.tokenizer = self.base_tokenizer = None
        gc.collect()
        if "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()


def score_aspects(data, aspects, prompt_modes, repo, output_dir, config, *, offline=False):
    """Keep one technical cache per metric and return a single wide per-image table."""
    from image_scoring_utils import score_dataset
    metric_columns(aspects, prompt_modes)
    result = data.copy()
    for aspect in aspects:
        scorer = AspectScorer(repo, aspect, offline=offline)
        try:
            for mode in prompt_modes:
                column = f"m3_{aspect}_{mode}"
                scored = score_dataset(
                    data, lambda batch: scorer.score_batch(batch, mode), [column],
                    Path(output_dir) / ".cache" / column,
                    {**config, "aspect": aspect, "prompt_mode": mode},
                    batch_size=1, export_scores=False)
                result = result.merge(scored[["sample_key", column]], on="sample_key",
                                      how="left", validate="one_to_one")
        finally:
            scorer.close()
    return result
