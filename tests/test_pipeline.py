import importlib.util
from pathlib import Path
import unittest
import numpy as np
import yaml

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_AUDIO = importlib.util.find_spec("soundfile") is not None
HAS_TQDM = importlib.util.find_spec("tqdm") is not None
HAS_MIR = importlib.util.find_spec("mir_eval") is not None
HAS_MADMOM = importlib.util.find_spec("madmom") is not None


def config():
    return yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())


@unittest.skipUnless(HAS_TORCH, "PyTorch unavailable")
class TestFrames(unittest.TestCase):
    def test_hook_and_probe(self):
        import torch
        from torch import nn
        from src.models import extract_frame_embeddings, make_probe

        class Pool(nn.Module):
            def forward(self, x):
                return x.mean(1)

        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.audio_pool = Pool()

            def forward(self, audio):
                nodes = torch.arange(150, dtype=audio.dtype).reshape(1, 150, 1)
                return self.audio_pool(nodes.expand(len(audio), -1, 128))

        c = config()
        model = MockModel()
        x = extract_frame_embeddings(model, torch.zeros(1, 1, 48000), c, "with_chord_beat")
        self.assertEqual(tuple(x.shape), (1, 150, 128))
        self.assertEqual(float(x[0, 80, 0]), 80)
        self.assertEqual(tuple(make_probe(c)(x.clone()).shape), (1, 150))
        self.assertEqual(len(model.audio_pool._forward_pre_hooks), 0)

    def test_frame_layout(self):
        import torch
        from src.models import frame_matrix
        x = torch.randn(2, 128, 75)
        self.assertEqual(tuple(frame_matrix(x, 2, 75, 128).shape), (2, 75, 128))
        with self.assertRaises(ValueError):
            frame_matrix(torch.randn(2, 128), 2, 75, 128)


@unittest.skipUnless(HAS_TORCH and HAS_AUDIO and HAS_TQDM, "Training deps unavailable")
class TestPadding(unittest.TestCase):
    def test_padding_not_in_loss(self):
        import torch
        from src.dataset import collate_frames
        from src.train import masked_bce
        rows = [
            (torch.ones(2, 128), torch.tensor([1., 0.]), np.array([0.1]), "a", 0.2),
            (torch.ones(3, 128), torch.tensor([0., 1., 0.]), np.array([0.1]), "b", 0.3)
        ]
        x, y, mask, lengths, *_ = collate_frames(rows)
        self.assertEqual(lengths.tolist(), [2, 3])
        self.assertEqual(mask.sum().item(), 5)
        logits = torch.zeros_like(y)
        logits[0, 2] = 1000
        loss = masked_bce(logits, y, mask, torch.nn.BCEWithLogitsLoss())
        self.assertAlmostEqual(loss.item(), np.log(2), places=5)


@unittest.skipUnless(HAS_MIR, "mir_eval unavailable")
class TestMetric(unittest.TestCase):
    def test_tolerance(self):
        from src.evaluate import score_beats
        self.assertEqual(score_beats([1.0], [1.019], .02), 1)
        self.assertEqual(score_beats([1.0], [1.021], .02), 0)


@unittest.skipUnless(HAS_MADMOM and HAS_MIR, "DBN or mir_eval unavailable")
class TestDBN(unittest.TestCase):
    def test_synthetic_pulse_train(self):
        from src.evaluate import make_decoder, evaluate_track
        c = config()
        times = np.arange(0.5, 9.9, 0.5)
        activations = np.full(750, 0.01, dtype=np.float32)
        indices = np.floor(times * 75 + .5).astype(int)
        activations[indices] = 0.99
        f1, predictions = evaluate_track(make_decoder(c), activations, times, 10, c)
        self.assertTrue(np.all(np.diff(predictions) > 0))
        self.assertGreater(f1, .8)


if __name__ == "__main__":
    unittest.main()
