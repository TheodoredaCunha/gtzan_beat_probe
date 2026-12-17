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
        model = config["model"]
        fps = config["dataset"]["sample_rate"] / model["hop_samples"]
        for track in tracks:
            features, duration = cached[track.track_id]
            beats = cropped_beats(track.beats, duration)
            labels = make_labels(beats, len(features), fps,
                                 config["probe"]["label_smoothing_frames"],
                                 model["frame_offset_seconds"])
            self.items.append((features, torch.from_numpy(labels), beats, track.track_id, duration))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate_frames(rows):
    feats, labels, beats, ids, durations = zip(*rows)
    lengths = torch.tensor([len(f) for f in feats], dtype=torch.long)
    x = torch.nn.utils.rnn.pad_sequence(feats, batch_first=True)
    y = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True)
    mask = torch.arange(x.shape[1])[None, :] < lengths[:, None]
    return x, y, mask, lengths, beats, ids, durations
