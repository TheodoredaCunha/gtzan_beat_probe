"""Tests for frame concatenation, feature-mode selection, and compact global cache."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import yaml
from src.main import select_modes

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_AUDIO = importlib.util.find_spec("soundfile") is not None
HAS_TQDM = importlib.util.find_spec("tqdm") is not None


def config():
    return yaml.safe_load((Path(__file__).parents[1] / "config.yaml").read_text())


class TestModeSelection(unittest.TestCase):
    def test_three_experiments(self):
        self.assertEqual(select_modes("without_chord_beat", "both", "pool_input"), ["audio"])
        self.assertEqual(select_modes("with_chord_beat", "both", "pool_input"),
                         ["audio", "audio_projected"])
        self.assertEqual(select_modes("with_chord_beat", "audio_projected", "pool_input"),
                         ["audio_projected"])
        self.assertEqual(select_modes("with_chord_beat", "audio", "pool_input"), ["audio"])

    def test_reject_unavailable_projection(self):
        for variant, source in (("without_chord_beat", "pool_input"),
                                ("encodec", "encoder_latents"),
                                ("with_chord_beat", "encoder_latents")):
            with self.assertRaises(ValueError):
                select_modes(variant, "audio_projected", source)


@unittest.skipUnless(HAS_TORCH, "PyTorch unavailable")
class TestGlobalProjection(unittest.TestCase):
    def test_same_forward_projection_and_shape(self):
        import torch
        from torch import nn
        from src.models import extract_frame_embeddings, make_probe
        class MockPool(nn.Module):
            def forward(self, x):
                return x.mean(dim=1)

        class MockModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.audio_pool = MockPool()
                self.calls = 0

            def forward(self, audio):
                self.calls += 1
                frames = torch.arange(150, dtype=audio.dtype).reshape(1, 150, 1)
                frames = frames.expand(len(audio), -1, 128)
                pooled = self.audio_pool(frames)
                return {"audio_embedding": pooled, "projected_embedding": pooled * 2}

        c = config()
        model = MockModel()
        frames, z = extract_frame_embeddings(model, torch.zeros(2, 1, 48000), c,
                                              "with_chord_beat", need_projected=True)
        self.assertEqual(model.calls, 1)
        self.assertEqual(tuple(frames.shape), (2, 150, 128))
        self.assertEqual(tuple(z.shape), (2, 128))
        self.assertTrue(torch.all(z == 149.0))
        self.assertEqual(len(model.audio_pool._forward_pre_hooks), 0)
        c["probe"]["feature_mode"] = "audio_projected"
        joined = torch.cat((frames, z[:, None, :].expand(-1, frames.shape[1], -1)), dim=-1)
        self.assertEqual(tuple(make_probe(c)(joined.clone()).shape), (2, 150))
        c["probe"]["feature_mode"] = "audio"
        self.assertEqual(tuple(make_probe(c)(frames.clone()).shape), (2, 150))

    def test_missing_output_fails(self):
        import torch
        from torch import nn
        from src.models import extract_frame_embeddings
        class MissingProjection(nn.Module):
            def __init__(self):
                super().__init__()
                self.audio_pool = nn.Identity()

            def forward(self, audio):
                return {"audio_embedding": self.audio_pool(torch.zeros(len(audio), 150, 128)).mean(1)}

        with self.assertRaisesRegex(KeyError, "Missing global projection"):
            extract_frame_embeddings(MissingProjection(), torch.zeros(1, 1, 48000),
                                     config(), "with_chord_beat", need_projected=True)


@unittest.skipUnless(HAS_TORCH and HAS_AUDIO and HAS_TQDM, "Audio pipeline deps unavailable")
class TestGlobalDatasetCache(unittest.TestCase):
    def test_concatenation_and_labels(self):
        import torch
        from src.dataset import FrameDataset, collate_frames
        from src.splits import Track
        c = config()
        track = Track("blues.00000", "blues", 2., (.5, 1.))
        frames = torch.arange(150 * 128, dtype=torch.float32).reshape(150, 128)
        z = torch.arange(128, dtype=torch.float32)
        records = {track.track_id: (frames, 2., z)}
        c["probe"]["feature_mode"] = "audio"
        old = FrameDataset([track], records, c)
        c["probe"]["feature_mode"] = "audio_projected"
        new = FrameDataset([track], records, c)
        x, y, *rest = new[0]
        self.assertEqual(tuple(x.shape), (150, 256))
        self.assertTrue(torch.equal(x[:, :128], old[0][0]))
        self.assertTrue(torch.equal(x[:, 128:], z.expand(150, -1)))
        self.assertTrue(torch.equal(y, old[0][1]))
        _, _, mask, lengths, *_ = collate_frames([new[0]])
        self.assertEqual(int(mask.sum()), 150)
        self.assertEqual(lengths.tolist(), [150])
        # Stored per-track features remain 128-dimensional, not duplicated.
        self.assertEqual(tuple(new.items[0][0].shape), (150, 128))

    def test_reuse_existing_frame_cache_and_add_global_projection(self):
        import torch
        import soundfile as sf
        from src.features import extract_split, identity, cache_file, projected_identity
        from src.splits import Track
        c = config()
        c["dataset"]["num_workers"] = 0
        info = {"experiment_variant": "with_chord_beat", "model_id": "mock",
                "subfolder": "with_chord_beat/stage2_best", "revision": "a" * 40}
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            wav = root / "blues.00000.wav"
            sf.write(wav, np.zeros(48000, dtype=np.float32), 24000)
            track = Track("blues.00000", "blues", 2., (.5, 1.), wav)
            cache = root / "cache"
            x_original = torch.ones(1, 150, 128)
            x_recomputed = torch.zeros(1, 150, 128)
            z = torch.full((1, 128), 3.0)
            with patch("src.features.extract_frame_embeddings",
                       side_effect=[x_original, (x_recomputed, z)]) as extract:
                first = extract_split(None, [track], c, device, info, cache, "train")
                old_file = cache_file(cache, identity(track, c, info))
                old_bytes = old_file.read_bytes()
                second = extract_split(None, [track], c, device, info, cache, "train", need_projected=True)
                third = extract_split(None, [track], c, device, info, cache, "train", need_projected=True)
                self.assertEqual(extract.call_count, 2)
                self.assertEqual(old_file.read_bytes(), old_bytes)
                self.assertTrue(torch.equal(first[track.track_id][0], second[track.track_id][0]))
                self.assertTrue(torch.equal(second[track.track_id][2], third[track.track_id][2]))
                self.assertEqual(tuple(third[track.track_id][2].shape), (128,))
                projection_file = cache_file(cache, projected_identity(identity(track, c, info), c))
                self.assertTrue(projection_file.exists())


if __name__ == "__main__":
    unittest.main()
