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


def projected_identity(frame_key, config):
    """Separate compact global cache; legacy frame-cache keys remain unchanged."""
    m = config["model"]
    return {**frame_key, "schema": "gtzan-beat-global-projection-v1",
            "projected_embedding_key": m.get("projected_embedding_key", "projected_embedding"),
            "projected_embedding_dim": int(m.get("projected_embedding_dim", 128))}


def read_cached(folder, key, enabled, dtype, dim, rank):
    path = cache_file(folder, key)
    if not enabled or not path.exists():
        return None
    try:
        saved = torch.load(path, map_location="cpu", weights_only=True)
        x, duration = saved["features"], float(saved["duration"])
        if (saved["identity"] == key and x.ndim == rank and x.shape[-1] == dim
                and x.numel() > 0 and x.dtype == dtype and duration > 0
                and torch.isfinite(x).all()):
            return x, duration
    except Exception as exc:
        print(f"Rebuilding invalid cache {path.name}: {exc}")
    return None


def write_cached(folder, key, x, duration, enabled):
    if not enabled:
        return
    path = cache_file(folder, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    try:
        torch.save({"identity": key, "features": x, "duration": duration}, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def extract_split(backbone, tracks, config, device, model_info, cache_dir, split, need_projected=False):
    m, settings = config["model"], config["results"]
    if need_projected and (model_info["experiment_variant"] != "with_chord_beat"
                           or m["frame_source"] != "pool_input"):
        raise ValueError("Global projection requires with_chord_beat and pool_input.")
    dtype = {"float16": torch.float16, "float32": torch.float32}[settings["cache_dtype"]]
    resolved = model_info.get("revision") or ""
    enabled = settings["cache_features"] and bool(re.fullmatch(r"[0-9a-fA-F]{40}", resolved))
    if settings["cache_features"] and not enabled:
        print("Cache disabled: no immutable model revision available.")
    dataset = AudioDataset(tracks, config["dataset"]["sample_rate"])
    keys = {t.track_id: identity(t, config, model_info) for t in tracks}
    frames, projections = {}, {}
    missing = []
    for i, track in enumerate(tracks):
        tid = track.track_id
        x = read_cached(cache_dir, keys[tid], enabled, dtype, m["embedding_dim"], 2)
        if x is not None:
            frames[tid] = x
        if need_projected:
            z = read_cached(cache_dir, projected_identity(keys[tid], config), enabled,
                            dtype, int(m.get("projected_embedding_dim", 128)), 1)
            if z is not None:
                projections[tid] = z
        if x is None or (need_projected and (z is None or x[1] != z[1])):
            missing.append(i)
    print(f"{split}: {len(tracks) - len(missing)} fully cached, {len(missing)} to extract")
    if missing:
        loader = DataLoader(Subset(dataset, missing), batch_size=1, shuffle=False,
                            num_workers=config["dataset"]["num_workers"],
                            pin_memory=device.type == "cuda")
        for ids, audio, durations in tqdm(loader, desc=f"Frame extraction [{split}]"):
            tid = ids[0]
            result = extract_frame_embeddings(backbone, audio.to(device, non_blocking=True),
                                              config, model_info["experiment_variant"],
                                              need_projected=need_projected)
            x, z = result if need_projected else (result, None)
            duration = durations.item()
            key = keys[tid]
            # If the legacy frame cache is valid, keep its exact contents.
            # Extract missing global projections from a complete track forward.
            if tid not in frames or frames[tid][1] != duration:
                x = x.squeeze(0).to(device="cpu", dtype=dtype).contiguous().clone()
                if not torch.isfinite(x).all():
                    raise RuntimeError(f"Nonfinite cached precision frame features: {tid}")
                frames[tid] = (x, duration)
                write_cached(cache_dir, key, x, duration, enabled)
            if need_projected and (tid not in projections or projections[tid][1] != duration):
                z = z.squeeze(0).to(device="cpu", dtype=dtype).contiguous().clone()
                if not torch.isfinite(z).all():
                    raise RuntimeError(f"Nonfinite cached precision global projection: {tid}")
                projections[tid] = (z, duration)
                write_cached(cache_dir, projected_identity(key, config), z, duration, enabled)
    if set(frames) != set(keys):
        raise RuntimeError("Extracted track identities differ from manifest.")
    if not need_projected:
        return frames
    if set(projections) != set(keys) or any(frames[t][1] != projections[t][1] for t in keys):
        raise RuntimeError("Global projection cache is inconsistent with frame cache.")
    return {tid: (*frames[tid], projections[tid][0]) for tid in keys}
