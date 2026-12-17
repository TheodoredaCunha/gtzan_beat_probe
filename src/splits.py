"""Use the published beat-task manifests, not generated random splits."""
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
import csv
import json
import math
import re

MANIFEST_NAMES = {s: f"GTZANBeatTracking.{hf}.jsonl"
                  for s, hf in (("train", "train"), ("valid", "val"), ("test", "test"))}
GENRES = ("blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock")


@dataclass(frozen=True)
class Track:
    track_id: str
    genre: str
    duration: float
    beats: tuple
    path: Path | None = None


def track_id(audio_path):
    stem = PurePosixPath(str(audio_path).replace("\\", "/")).stem
    if not re.fullmatch(r"(?:" + "|".join(GENRES) + r")\.\d{5}", stem):
        raise ValueError(f"Unexpected GTZAN track identifier: {audio_path}")
    return stem


def read_manifests(folder):
    partitions = {}
    seen = set()
    for split, filename in MANIFEST_NAMES.items():
        path = Path(folder) / filename
        if not path.exists():
            raise FileNotFoundError(f"{path} missing. Run python prepare_dataset.py.")
        tracks = []
        for i, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                tid = track_id(row["audio_path"])
                duration = float(row["duration"])
                beats = tuple(sorted(float(t) for t in row["label"]["beat"]))
                if not math.isfinite(duration) or duration <= 0:
                    raise ValueError("Invalid duration")
                if not all(math.isfinite(t) and t >= 0 for t in beats):
                    raise ValueError("Invalid beat timestamp")
                if len(set(beats)) != len(beats):
                    raise ValueError("Duplicate beat timestamps")
                if tid in seen:
                    raise ValueError(f"Duplicate track / split leakage: {tid}")
            except (ValueError, TypeError, KeyError) as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc
            seen.add(tid)
            tracks.append(Track(tid, tid.split(".")[0], duration, beats))
        if not tracks:
            raise ValueError(f"Empty split: {split}")
        partitions[split] = tracks
    return partitions


def bind_audio(partitions, root, tolerance=0.05, skip_unavailable=False):
    """Resolve canonical IDs independently of source directory names or extensions."""
    from dataclasses import replace
    import soundfile as sf

    root = Path(root)
    by_id = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".au", ".wav", ".flac", ".ogg"}:
            continue
        try:
            tid = track_id(path.name)
        except ValueError:
            continue
        by_id.setdefault(tid, []).append(path.resolve())
    resolved, errors = {}, []
    for split, tracks in partitions.items():
        resolved[split] = []
        for t in tracks:
            try:
                paths = list(dict.fromkeys(by_id.get(t.track_id, [])))
                if len(paths) != 1:
                    raise ValueError(f"Expected one audio file; found {len(paths)}: {paths}")
                info = sf.info(paths[0])
                if abs(info.duration - t.duration) > tolerance:
                    raise ValueError(f"Audio duration {info.duration:.4f}s differs from manifest {t.duration:.4f}s")
                if t.beats and t.beats[-1] > info.duration:
                    print(
                        f"Warning: {t.track_id} contains out-of-range "
                        "beat annotations. These will be ignored."
                    )
                resolved[split].append(replace(t, path=paths[0]))
            except (ValueError, OSError, RuntimeError) as exc:
                errors.append({"track": t.track_id, "split": split, "reason": str(exc)})
    if errors and not skip_unavailable:
        preview = "\n".join(f"{e['split']} {e['track']}: {e['reason']}" for e in errors[:8])
        raise RuntimeError(f"{len(errors)} missing/invalid tracks.\n{preview}\n"
                           "Fix the dataset or explicitly enable skip_unavailable.")
    if any(not rows for rows in resolved.values()):
        raise RuntimeError("At least one usable split is empty.")
    return resolved, errors


def save_manifest(path, partitions):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["track", "split", "genre", "audio_path", "duration", "num_beats"])
        for split, tracks in partitions.items():
            for t in tracks:
                writer.writerow([t.track_id, split, t.genre, t.path, t.duration, len(t.beats)])
