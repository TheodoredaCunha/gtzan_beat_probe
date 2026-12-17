"""Offline DBN decoding and per-track beat F-measure, with no test tuning."""
import collections
import collections.abc

import numpy as np


def make_decoder(config):
    # madmom 0.16.1 predates modern Python and NumPy. Local compatibility
    # aliases for its imports; NumPy <2 is also pinned for compiled extensions.
    for name in ("MutableSequence", "MutableMapping", "Mapping", "Sequence", "Iterable"):
        if not hasattr(collections, name):
            setattr(collections, name, getattr(collections.abc, name))
    for name, typ in (("float", float), ("int", int), ("bool", bool), ("complex", complex),
                      ("object", object)):
        if name not in np.__dict__:
            setattr(np, name, typ)
    try:
        from madmom.features.beats import DBNBeatTrackingProcessor
    except ImportError as exc:
        raise RuntimeError("madmom could not be imported. Follow the README installation steps.") from exc
    fps = config["dataset"]["sample_rate"] / config["model"]["hop_samples"]
    return DBNBeatTrackingProcessor(fps=fps, online=False, **config["evaluation"]["dbn"])


def score_beats(reference, predicted, tolerance=0.02):
    import mir_eval
    return float(mir_eval.beat.f_measure(np.asarray(reference, dtype=np.float64),
                                         np.asarray(predicted, dtype=np.float64),
                                         f_measure_threshold=tolerance))


def decode_track(decoder, activation, duration, offset=0.0):
    activation = np.asarray(activation, dtype=np.float32)
    if activation.ndim != 1 or not np.isfinite(activation).all():
        raise ValueError("Expected one finite 1-D beat activation sequence")
    times = np.asarray(decoder(activation), dtype=np.float64) + offset
    return times[(times >= 0) & (times < duration)]


def evaluate_track(decoder, activation, ref, duration, config):
    times = decode_track(decoder, activation, duration, config["model"]["frame_offset_seconds"])
    f1 = score_beats(ref, times, config["evaluation"]["tolerance_seconds"])
    return f1, times
