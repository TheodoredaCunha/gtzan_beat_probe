"""Cache full-track frozen features; keys include immutable model and audio identity."""
import hashlib
import json
import os
import re
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from .dataset import AudioDataset
from .models import extract_frame_embeddings


def identity(track, config, model_info):
    stat = track.path.stat()
    m = config["model"]
    # No label/probe hyperparameters in feature cache. Labels regenerated every run.
    return {
        "schema": "gtzan-beat-frames-v1",
        "model": model_info, "track": track.track_id, "path": str(track.path),
        "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
        "sample_rate": config["dataset"]["sample_rate"], "hop_samples": m["hop_samples"],
        "frame_source": m["frame_source"], "pool_module": m["pool_module"],
        "encoder_module": m["encoder_module"], "embedding_dim": m["embedding_dim"],
        "normalize_embeddings": m["normalize_embeddings"],
        "dtype": config["results"]["cache_dtype"],
    }


def cache_file(folder, key):
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    return Path(folder) / key["model"]["experiment_variant"] / f"{key['track']}-{digest[:24]}.pt"


def extract_split(backbone, tracks, config, device, model_info, cache_dir, split):
    m, settings = config["model"], config["results"]
    dtype = {"float16": torch.float16, "float32": torch.float32}[settings["cache_dtype"]]
    resolved = model_info.get("revision") or ""
    enabled = settings["cache_features"] and bool(re.fullmatch(r"[0-9a-fA-F]{40}", resolved))
    if settings["cache_features"] and not enabled:
        print("Cache disabled: no immutable model revision available.")
    dataset = AudioDataset(tracks, config["dataset"]["sample_rate"])
    keys = {t.track_id: identity(t, config, model_info) for t in tracks}
    outputs = {}
    missing = []
    for i, track in enumerate(tracks):
        key = keys[track.track_id]
        path = cache_file(cache_dir, key)
        if enabled and path.exists():
            try:
                saved = torch.load(path, map_location="cpu", weights_only=True)
                x, duration = saved["features"], float(saved["duration"])
                if (saved["identity"] == key and x.ndim == 2 and len(x) > 0
                        and x.shape[1] == m["embedding_dim"] and x.dtype == dtype
                        and duration > 0 and torch.isfinite(x).all()):
                    outputs[track.track_id] = (x, duration)
                    continue
            except Exception as exc:
                print(f"Rebuilding invalid cache {path.name}: {exc}")
        missing.append(i)
    print(f"{split}: {len(outputs)} cached, {len(missing)} to extract")
    if missing:
        loader = DataLoader(Subset(dataset, missing), batch_size=1, shuffle=False,
                            num_workers=config["dataset"]["num_workers"],
                            pin_memory=device.type == "cuda")
        for ids, audio, durations in tqdm(loader, desc=f"Frame extraction [{split}]"):
            tid = ids[0]
            x = extract_frame_embeddings(backbone, audio.to(device, non_blocking=True),
                                         config, model_info["experiment_variant"])
            x = x.squeeze(0).to(device="cpu", dtype=dtype).contiguous().clone()
            duration = durations.item()
            if not torch.isfinite(x).all():
                raise RuntimeError(f"Nonfinite cached precision features: {tid}")
            outputs[tid] = (x, duration)
            if enabled:
                key = keys[tid]
                path = cache_file(cache_dir, key)
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_suffix(f".{os.getpid()}.tmp")
                try:
                    torch.save({"identity": key, "features": x, "duration": duration}, temp)
                    temp.replace(path)
                finally:
                    temp.unlink(missing_ok=True)
    if set(outputs) != set(keys):
        raise RuntimeError("Extracted track identities differ from manifest.")
    return outputs
