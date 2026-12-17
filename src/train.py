"""Train only the shallow probe; select the checkpoint on validation, test once."""
import random
from collections import defaultdict

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .dataset import collate_frames
from .evaluate import evaluate_track, make_decoder
from .models import make_probe, probe_input_dim
from .reporting import save_csv, save_history, save_json


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loader(dataset, config, device, shuffle=False):
    return DataLoader(dataset, batch_size=config["probe"]["batch_size"],
                      shuffle=shuffle, num_workers=0, collate_fn=collate_frames,
                      pin_memory=device.type == "cuda",
                      generator=torch.Generator().manual_seed(config["seed"]))


def masked_bce(logits, labels, mask, criterion):
    if logits.shape != labels.shape or labels.shape != mask.shape or not mask.any():
        raise ValueError("Logits/label/mask mismatch or no valid frames.")
    return criterion(logits[mask], labels[mask])


def positive_weight(dataset, config, device):
    value = config["probe"].get("pos_weight")
    if value is None:
        return None
    if value == "auto":
        positive = sum(float(row[1].sum()) for row in dataset.items)
        count = sum(len(row[1]) for row in dataset.items)
        if not 0 < positive < count:
            raise ValueError("Both positive and negative training frames are required.")
        value = (count - positive) / positive
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError("pos_weight must be positive or null.")
    return torch.tensor(value, dtype=torch.float32, device=device)


def run_epoch(probe, loader, device, criterion, title, config, optimizer=None, decoder=None):
    training = optimizer is not None
    probe.train(training)
    total_loss, total_frames = 0.0, 0
    rows = []
    for x, y, mask, lengths, refs, ids, durations in tqdm(loader, desc=title, leave=False):
        x = x.to(device, dtype=torch.float32, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = probe(x)
            loss = masked_bce(logits, y, mask, criterion)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite probe loss.")
            if training:
                loss.backward()
                optimizer.step()
        count = int(mask.sum())
        total_loss += loss.item() * count
        total_frames += count
        if decoder is not None:
            activations = logits.detach().sigmoid().cpu().numpy()
            for i, tid in enumerate(ids):
                # Critical: do not decode padded frames or concatenate tracks.
                f1, times = evaluate_track(decoder, activations[i, :int(lengths[i])],
                                           refs[i], durations[i], config)
                rows.append({"track": tid, "genre": tid.split(".")[0],
                             "f1": f1, "num_reference_beats": len(refs[i]),
                             "num_predicted_beats": len(times),
                             "reference_beats": refs[i].tolist(), "predicted_beats": times.tolist()})
    if not total_frames:
        raise ValueError("Empty loader.")
    row = {"loss": total_loss / total_frames}
    if decoder is not None:
        row.update(beat_f1=float(np.mean([r["f1"] for r in rows])), tracks=rows)
    return row


def train_probe(datasets, config, device, output, metadata):
    set_seed(config["seed"])
    p = config["probe"]
    probe = make_probe(config).to(device)
    weight = positive_weight(datasets["train"], config, device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.Adam(probe.parameters(), lr=p["learning_rate"], weight_decay=p["weight_decay"])
    loaders = {k: make_loader(ds, config, device, shuffle=(k == "train")) for k, ds in datasets.items()}
    decoder = make_decoder(config)
    select_f1 = p["selection"] == "f1"
    history, best, best_state, best_epoch = [], None, None, None
    for epoch in range(1, p["epochs"] + 1):
        train = run_epoch(probe, loaders["train"], device, criterion, f"{epoch} train", config,
                          optimizer=optimizer)
        valid = run_epoch(probe, loaders["valid"], device, criterion, f"{epoch} valid", config,
                          decoder=decoder if select_f1 else None)
        row = {"epoch": epoch, "train_loss": train["loss"], "valid_loss": valid["loss"]}
        if select_f1:
            row["valid_beat_f1"] = valid["beat_f1"]
        history.append(row)
        save_csv(output / "history.csv", history)
        score = (valid["beat_f1"], -valid["loss"]) if select_f1 else (-valid["loss"],)
        if best is None or score > best:
            best, best_epoch = score, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in probe.state_dict().items()}
            torch.save({"probe_state_dict": best_state, "best_epoch": epoch,
                        "config": config, "metadata": metadata}, output / "probe_best.pt")
        msg = f"Epoch {epoch:02d}/{p['epochs']} | train BCE {train['loss']:.5f} | valid BCE {valid['loss']:.5f}"
        if select_f1:
            msg += f" | valid beat F1 {valid['beat_f1']:.4f}"
        print(msg)
    if best_state is None:
        raise RuntimeError("No probe checkpoint saved.")
    probe.load_state_dict(best_state)
    valid = run_epoch(probe, loaders["valid"], device, criterion, "Best validation", config, decoder=decoder)
    test = run_epoch(probe, loaders["test"], device, criterion, "Held-out test", config, decoder=decoder)
    metrics = {
        **metadata, "architecture": p["architecture"], "embedding_dim": config["model"]["embedding_dim"],
        "frame_source": config["model"]["frame_source"],
        "feature_mode": p.get("feature_mode", "audio"),
        "input_dim": probe_input_dim(config),
        "fps": config["dataset"]["sample_rate"] / config["model"]["hop_samples"],
        "tolerance_seconds": config["evaluation"]["tolerance_seconds"],
        "best_epoch": best_epoch, "selection": p["selection"],
        "pos_weight": weight.item() if weight is not None else None,
        "best_valid_beat_f1": valid["beat_f1"], "best_valid_loss": valid["loss"],
        "test_beat_f1": test["beat_f1"], "test_loss": test["loss"],
        "train_tracks": len(datasets["train"]), "valid_tracks": len(datasets["valid"]),
        "test_tracks": len(datasets["test"]),
    }
    genre_scores = defaultdict(list)
    for row in test["tracks"]:
        genre_scores[row["genre"]].append(row["f1"])
    save_csv(output / "per_genre.csv", [{"genre": k, "tracks": len(v), "beat_f1": float(np.mean(v))}
                                       for k, v in sorted(genre_scores.items())])
    for split, result in (("valid", valid), ("test", test)):
        save_json(output / f"{split}_predictions.json", result["tracks"])
        save_csv(output / f"{split}_per_track.csv", [
            {k: v for k, v in row.items() if k not in {"reference_beats", "predicted_beats"}}
            for row in result["tracks"]])
    save_history(output, history)
    save_json(output / "metrics.json", metrics)
    print(f"Test F1: {test['beat_f1']:.4f} | {len(test['tracks'])} tracks")
    return metrics
