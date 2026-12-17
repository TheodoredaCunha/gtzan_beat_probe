"""Full-waveform loading and variable-length frame batching."""
import math
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from torch.utils.data import Dataset

from .labels import make_labels, cropped_beats


def read_audio(path, target_sr):
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if not len(audio):
        raise ValueError(f"Empty waveform: {path}")
    mono = audio.mean(axis=1)
    duration = len(mono) / sr
    if sr != target_sr:
        divisor = math.gcd(sr, target_sr)
        mono = resample_poly(mono, target_sr // divisor, sr // divisor)
    if not np.isfinite(mono).all():
        raise ValueError(f"Non-finite audio: {path}")
    return torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32)).unsqueeze(0), duration


class AudioDataset(Dataset):
    def __init__(self, tracks, sample_rate):
        self.tracks, self.sample_rate = tracks, sample_rate

    def __len__(self):
        return len(self.tracks)

    def __getitem__(self, i):
        track = self.tracks[i]
        audio, duration = read_audio(track.path, self.sample_rate)
        return track.track_id, audio, duration


class FrameDataset(Dataset):
    def __init__(self, tracks, cached, config):
        self.items = []
        self.projections = []
        self.feature_mode = config["probe"].get("feature_mode", "audio")
        if self.feature_mode not in ("audio", "audio_projected"):
            raise ValueError(f"Unknown concrete feature mode: {self.feature_mode}")
        model = config["model"]
        fps = config["dataset"]["sample_rate"] / model["hop_samples"]
        for track in tracks:
            record = cached[track.track_id]
            features, duration = record[:2]
            if self.feature_mode == "audio_projected":
                if len(record) != 3:
                    raise ValueError(f"Global projection unavailable for {track.track_id}.")
                z = record[2]
                if tuple(z.shape) != (int(model.get("projected_embedding_dim", 128)),):
                    raise ValueError(f"Invalid projection shape for {track.track_id}: {tuple(z.shape)}")
                self.projections.append(z)
            else:
                self.projections.append(None)
            beats = cropped_beats(track.beats, duration)
            labels = make_labels(beats, len(features), fps,
                                 config["probe"]["label_smoothing_frames"],
                                 model["frame_offset_seconds"])
            self.items.append((features, torch.from_numpy(labels), beats, track.track_id, duration))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        features, *rest = self.items[index]
        z = self.projections[index]
        if z is not None:
            # Repeat only in the current fetched sample: no T-by-D global
            # projection is stored in the cache or duplicated in dataset RAM.
            features = torch.cat((features, z.to(features.dtype).unsqueeze(0).expand(len(features), -1)), dim=-1)
        return (features, *rest)


def collate_frames(rows):
    feats, labels, beats, ids, durations = zip(*rows)
    lengths = torch.tensor([len(f) for f in feats], dtype=torch.long)
    x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True)
    y = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True)
    mask = torch.arange(x.shape[1])[None, :] < lengths[:, None]
    return x, y, mask, lengths, beats, ids, durations
