"""Beat label generation on the exact frame grid."""
import numpy as np


def make_labels(beat_times, num_frames, fps, smoothing=1, offset=0.0):
    if num_frames < 1 or fps <= 0 or smoothing < 0:
        raise ValueError("Invalid frame grid or smoothing")
    y = np.zeros(num_frames, dtype=np.float32)
    for t in beat_times:
        idx = int(np.floor((t - offset) * fps + 0.5))
        # Ignore annotations outside representable frame cells (e.g. just past audio end).
        # Valid boundary events can be clipped only when within half a frame.
        if idx < 0 or idx >= num_frames:
            continue
        y[max(0, idx - smoothing):min(num_frames, idx + smoothing + 1)] = 1
    return y


def cropped_beats(beat_times, duration):
    # Tiny metadata/resampling differences must not create labels outside actual audio.
    return np.asarray([t for t in beat_times if 0 <= t < duration], dtype=np.float64)
