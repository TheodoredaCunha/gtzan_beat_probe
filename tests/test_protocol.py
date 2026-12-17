import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from src.labels import make_labels, cropped_beats
from src.splits import read_manifests, MANIFEST_NAMES
from src.evaluate import decode_track


class TestProtocol(unittest.TestCase):
    def test_manifest_and_no_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for i, filename in enumerate(MANIFEST_NAMES.values()):
                row = {"audio_path": f"data/GTZAN/genres/blues/blues.{i:05}.wav",
                       "label": {"beat": [0.3, 0.8], "downbeat": [0.3]}, "duration": 1.0}
                (folder / filename).write_text(json.dumps(row) + "\n")
            partitions = read_manifests(folder)
            self.assertEqual(partitions["valid"][0].track_id, "blues.00001")
            self.assertEqual(partitions["valid"][0].beats, (0.3, 0.8))
            (folder / MANIFEST_NAMES["test"]).write_bytes((folder / MANIFEST_NAMES["train"]).read_bytes())
            with self.assertRaisesRegex(ValueError, "leakage"):
                read_manifests(folder)

    def test_smoothing_and_grid(self):
        y = make_labels([0.5], 100, 75)
        self.assertEqual(np.flatnonzero(y).tolist(), [37, 38, 39])
        self.assertEqual(np.flatnonzero(make_labels([0], 3, 75)).tolist(), [0, 1])
        self.assertEqual(np.flatnonzero(make_labels([0.1], 15, 75, 0, 0.02)).tolist(), [6])
        np.testing.assert_array_equal(cropped_beats([0.2, 1.0], 1.0), [0.2])

    def test_decoder_offset_and_bounds(self):
        seen = []
        def decoder(x):
            seen.append(x.shape)
            return np.array([0, 0.5, 1.0])
        np.testing.assert_allclose(decode_track(decoder, [0.1, 0.2, 0.3], 1.0, 0.01), [.01, .51])
        self.assertEqual(seen, [(3,)])


if __name__ == "__main__":
    unittest.main()
