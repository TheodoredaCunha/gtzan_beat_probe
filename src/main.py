"""MusicConRec beat tracking: MARBLE manifests, cached frames, shallow probes."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import yaml

from .splits import MANIFEST_NAMES, read_manifests, bind_audio, save_manifest
from .reporting import save_json, save_csv


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "config.yaml")
    p.add_argument("--variant", choices=["without_chord_beat", "with_chord_beat", "both", "encodec"])
    p.add_argument("--probe", choices=["mlp", "linear"])
    p.add_argument("--features", "--feature-mode", dest="features",
                   choices=["audio", "audio_projected", "both"],
                   help="Frame-only, frames + global projection, or both")
    p.add_argument("--frame-source", choices=["pool_input", "encoder_latents"])
    p.add_argument("--selection", choices=["f1", "loss"], help="Validation checkpoint criterion")
    p.add_argument("--epochs", type=int)
    p.add_argument("--device", help="auto, cpu, cuda, cuda:0 ...")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--check-dataset", action="store_true", help="Validate manifests/audio without loading model")
    p.add_argument("--extract-only", action="store_true", help="Build feature caches without training")
    return p.parse_args()


def load_config(args):
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for arg, section, key in (
        ("variant", "model", "experiment_variant"), ("probe", "probe", "architecture"),
        ("frame_source", "model", "frame_source"), ("selection", "probe", "selection"),
        ("epochs", "probe", "epochs"), ("features", "probe", "feature_mode")
    ):
        value = getattr(args, arg)
        if value is not None:
            config[section][key] = value
    config["probe"].setdefault("feature_mode", "audio")
    config["model"].setdefault("projected_embedding_key", "projected_embedding")
    config["model"].setdefault("projected_embedding_dim", 128)
    if args.device:
        config["device"] = args.device
    if args.no_cache:
        config["results"]["cache_features"] = False
    for section, key in [("dataset", "sample_rate"), ("model", "hop_samples"), ("model", "embedding_dim"),
                         ("model", "projected_embedding_dim"),
                         ("probe", "epochs"), ("probe", "batch_size"), ("probe", "hidden_dim")]:
        if int(config[section][key]) != config[section][key] or config[section][key] < 1:
            raise ValueError(f"{section}.{key} must be a positive integer.")
    if config["dataset"]["sample_rate"] != 24000 or config["model"]["hop_samples"] != 320:
        raise ValueError("This project targets the 24 kHz, 320-sample hop MusicConRec/EnCodec encoder.")
    if config["probe"]["label_smoothing_frames"] < 0 or config["evaluation"]["tolerance_seconds"] <= 0:
        raise ValueError("Invalid smoothing or evaluation tolerance.")
    return config


def select_modes(variant, selection, frame_source):
    if selection == "audio":
        return ["audio"]
    if selection not in ("audio_projected", "both"):
        raise ValueError(f"Unknown feature mode: {selection}")
    if variant == "with_chord_beat" and frame_source == "pool_input":
        return ["audio", "audio_projected"] if selection == "both" else ["audio_projected"]
    if variant in ("without_chord_beat", "encodec") and selection == "both":
        return ["audio"]
    raise ValueError("audio_projected requires --variant with_chord_beat and --frame-source pool_input. "
                     "To run all three MusicConRec experiments, use --variant both --features both.")


def main():
    args = parse_args()
    config = load_config(args)
    chosen = config["model"]["experiment_variant"]
    variants = ["without_chord_beat", "with_chord_beat"] if chosen == "both" else [chosen]
    if any(v not in {"without_chord_beat", "with_chord_beat", "encodec"} for v in variants):
        raise ValueError(f"Unknown variant: {chosen}")
    mode_plan = {v: select_modes(v, config["probe"]["feature_mode"], config["model"]["frame_source"])
                 for v in variants}
    print("Experiments:", mode_plan)
    base = args.config.resolve().parent
    data = config["dataset"]
    folder = (base / data["manifest_dir"]).resolve()
    published = read_manifests(folder)
    print("Published manifest counts:", {k: len(v) for k, v in published.items()})
    partitions, errors = bind_audio(published, (base / data["root"]).resolve(),
                                    data["duration_tolerance_seconds"], data["skip_unavailable"])
    print("Usable tracks:", {k: len(v) for k, v in partitions.items()})
    if errors:
        print(f"WARNING: {len(errors)} excluded tracks; not the full published benchmark.")
    if args.check_dataset:
        for e in errors:
            print(e)
        return

    import torch
    from .dataset import FrameDataset
    from .evaluate import make_decoder
    from .features import extract_split
    from .models import load_backbone, probe_input_dim
    from .train import train_probe, set_seed

    if not args.extract_only:
        # Fail fast on installation problems, before extracting a large dataset.
        make_decoder(config)
        import mir_eval
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if config["device"] == "auto" else config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    print("Device:", device)
    results = (base / config["results"]["root"]).resolve()
    if args.extract_only and not config["results"]["cache_features"]:
        raise ValueError("--extract-only requires feature caching.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    source_file = folder / "source.json"
    source = json.loads(source_file.read_text()) if source_file.exists() else {}
    manifest_info = {"source": source, "sha256": {
        k: hashlib.sha256((folder / filename).read_bytes()).hexdigest()
        for k, filename in MANIFEST_NAMES.items()}}
    rows = []
    for variant in variants:
        set_seed(config["seed"])
        modes = mode_plan[variant]
        run_cfg = copy.deepcopy(config)
        run_cfg["model"]["experiment_variant"] = variant
        if len(modes) == 1:
            run_cfg["probe"]["feature_mode"] = modes[0]
        run_dir = results / variant / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        save_manifest(run_dir / "split_manifest.csv", partitions)
        save_json(run_dir / "excluded_tracks.json", errors)
        save_json(run_dir / "manifest_source.json", manifest_info)
        (run_dir / "config.yaml").write_text(yaml.safe_dump(run_cfg, sort_keys=False), encoding="utf-8")
        backbone, model_info = load_backbone(run_cfg, variant, device)
        print(f"Model: {model_info}")
        save_json(run_dir / "model_source.json", model_info)
        if args.extract_only:
            import re
            if not re.fullmatch(r"[0-9a-fA-F]{40}", model_info.get("revision") or ""):
                raise ValueError("--extract-only requires an immutable model revision to cache safely.")
        cached = {}
        for split, tracks in partitions.items():
            frames = extract_split(backbone, tracks, run_cfg, device, model_info,
                                   results / "feature_cache", split,
                                   need_projected="audio_projected" in modes)
            if not args.extract_only:
                cached[split] = frames
            del frames
        del backbone
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if args.extract_only:
            print(f"Extraction complete: {run_dir}")
            continue
        variant_rows = []
        for mode in modes:
            mode_cfg = copy.deepcopy(run_cfg)
            mode_cfg["probe"]["feature_mode"] = mode
            # Preserve the original single-experiment results layout. Separate
            # multiple probes when both feature modes run together.
            output = run_dir if len(modes) == 1 else run_dir / mode
            if output != run_dir:
                output.mkdir()
                save_manifest(output / "split_manifest.csv", partitions)
                save_json(output / "excluded_tracks.json", errors)
                save_json(output / "manifest_source.json", manifest_info)
                save_json(output / "model_source.json", model_info)
                (output / "config.yaml").write_text(yaml.safe_dump(mode_cfg, sort_keys=False), encoding="utf-8")
            extracted = {split: FrameDataset(tracks, cached[split], mode_cfg)
                         for split, tracks in partitions.items()}
            metadata = {**model_info, "run_id": run_id, "device": str(device), "task": "beat_tracking",
                        "feature_mode": mode, "input_dim": probe_input_dim(mode_cfg),
                        "manifest_sha256": manifest_info["sha256"], "excluded_track_count": len(errors)}
            print(f"Training {variant} / {mode}: {metadata['input_dim']} features per frame")
            metrics = train_probe(extracted, mode_cfg, device, output, metadata)
            summary = {k: metrics[k] for k in (
                "experiment_variant", "subfolder", "frame_source", "feature_mode", "input_dim",
                "architecture", "fps", "tolerance_seconds", "best_epoch", "best_valid_beat_f1",
                "test_beat_f1", "train_tracks", "valid_tracks", "test_tracks", "excluded_track_count")}
            save_csv(output / "summary.csv", [summary])
            save_json(output / "summary.json", [summary])
            rows.append(summary)
            variant_rows.append(summary)
            if len(variants) > 1:
                comparison = results / "comparisons" / run_id
                comparison.mkdir(parents=True, exist_ok=True)
                save_csv(comparison / "summary.csv", rows)
                save_json(comparison / "summary.json", rows)
            del extracted
            print(f"Results: {output}")
        save_csv(run_dir / "summary.csv", variant_rows)
        save_json(run_dir / "summary.json", variant_rows)
        del cached


if __name__ == "__main__":
    main()
