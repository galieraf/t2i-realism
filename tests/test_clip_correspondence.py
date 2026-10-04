"""Verify raw cosine scores, full-text selection, cache resume and reports on CPU."""
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate_clip_correspondence import CorrespondenceScorer, save_reports, tokenize_texts
from image_scoring_utils import score_dataset


class FakeModel:
    image_calls = 0

    def encode_text(self, tokens):
        return tokens

    def encode_image(self, inputs):
        self.image_calls += len(inputs)
        return torch.tensor([[3., 4.]] * len(inputs))


class ClipTests(unittest.TestCase):
    def test_cosine_selection_resume_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = root / "image.png"
            Image.new("RGB", (8, 8)).save(image)
            data = pd.DataFrame([
                dict(generator="g", model="m", modifier_name=modifier, base_prompt="base",
                     prompt=prompt, sample_key=modifier, resolved_image_path=str(image))
                for modifier, prompt in [("none", "base"), ("lighting", "full")]
            ])
            seen = []

            def tokenize(texts, truncate):
                self.assertFalse(truncate)
                seen.extend(texts)
                return torch.tensor([[1., 0.] if t == "base" else [0., 2.] for t in texts])

            tokens = tokenize_texts(data, tokenize)
            self.assertEqual(seen, ["base", "full"])
            model = FakeModel()
            scorer = CorrespondenceScorer(model, lambda image: torch.zeros(3, 8, 8), tokens, "cpu", 2)
            frames = []
            for modifier, columns in [("none", ["clip_sim_base"]),
                                      ("lighting", ["clip_sim_base", "clip_sim_full"])]:
                subset = data[data.modifier_name.eq(modifier)]
                frames.append(score_dataset(subset, scorer, columns, root / modifier, {}, export_scores=False))
                score_dataset(subset, scorer, columns, root / modifier, {}, export_scores=False)
            self.assertEqual(model.image_calls, 2)
            scored = pd.concat(frames, ignore_index=True)
            self.assertAlmostEqual(scored.loc[0, "clip_sim_base"], 0.6)
            self.assertTrue(pd.isna(scored.loc[0, "clip_sim_full"]))
            self.assertAlmostEqual(scored.loc[1, "clip_sim_full"], 0.8)
            summary = save_reports(scored, root)
            baseline = summary.loc[summary.modifier_name.eq("none")].iloc[0]
            self.assertEqual(baseline.full_count, 0)
            self.assertTrue(pd.isna(baseline.clip_sim_full_mean))
            self.assertEqual(len(list(root.rglob("*_boxplot.png"))), 2)
            self.assertEqual(len(list(root.rglob("*_boxplot.pdf"))), 2)

    def test_overlong_text_is_not_truncated(self):
        import clip
        data = pd.DataFrame([dict(base_prompt="word " * 100, prompt="word " * 100,
                                  modifier_name="none")])
        with self.assertRaisesRegex(ValueError, "77-token"):
            tokenize_texts(data, clip.tokenize)


if __name__ == "__main__":
    unittest.main()
