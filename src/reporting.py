"""Save per-variant logs, checkpoints, reference/predicted events and metrics."""
from pathlib import Path
import csv
import json


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_history(output, history):
    save_csv(output / "history.csv", history)
    save_json(output / "history.json", history)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2 if "valid_beat_f1" in history[0] else 1,
                             figsize=(10, 4), squeeze=False)
    ax = axes[0, 0]
    for split in ("train", "valid"):
        ax.plot(epochs, [r[f"{split}_loss"] for r in history], label=split)
    ax.set(xlabel="Epoch", ylabel="Masked BCE loss", title="Probe loss")
    ax.legend()
    if "valid_beat_f1" in history[0]:
        ax = axes[0, 1]
        ax.plot(epochs, [r["valid_beat_f1"] for r in history])
        ax.set(xlabel="Epoch", ylabel="Beat F1", title="Validation beat F1", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=150)
    plt.close(fig)
