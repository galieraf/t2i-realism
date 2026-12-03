"""Check that the CLI preserves normalized embeddings and the raw linear score."""
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
from evaluate_laion_aesthetic import AestheticScorer


class AestheticTests(unittest.TestCase):
    def test_normalization_linear_head_and_rgb(self):
        class Model:
            def encode_image(self, images):
                return torch.tensor([[3., 4.], [0., 2.]], dtype=torch.float16)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "image.png"
            Image.new("L", (8, 8)).save(path)
            def preprocess(image):
                self.assertEqual(image.mode, "RGB")
                return torch.zeros(3, 8, 8)
            head = torch.nn.Linear(2, 1)
            with torch.no_grad():
                head.weight.copy_(torch.tensor([[2., 3.]]))
                head.bias.fill_(-5.)
            scorer = AestheticScorer(Model(), preprocess, head, "cpu")
            scores = scorer(pd.DataFrame({"resolved_image_path": [path, path]}))
            self.assertEqual(list(scores), ["aesthetic_score"])
            self.assertAlmostEqual(scores["aesthetic_score"][0], -1.4, places=5)
            self.assertAlmostEqual(scores["aesthetic_score"][1], -2., places=5)


if __name__ == "__main__":
    unittest.main()
