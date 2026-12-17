"""Frozen backbones and shallow, frame-wise probes."""
import torch
from torch import nn


class BeatTrackingProbe(nn.Module):
    def __init__(self, input_dim=128, hidden_dim=512, dropout=0.2, architecture="mlp"):
        super().__init__()
        if architecture == "linear":
            self.net = nn.Linear(input_dim, 1)
        elif architecture == "mlp":
            self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                     nn.Dropout(dropout), nn.Linear(hidden_dim, 1))
        else:
            raise ValueError(f"Unknown probe architecture: {architecture}")

    def forward(self, x):
        return self.net(x).squeeze(-1)


def make_probe(config):
    m, p = config["model"], config["probe"]
    return BeatTrackingProbe(m["embedding_dim"], p["hidden_dim"], p["dropout"], p["architecture"])


def load_backbone(config, variant, device):
    m = config["model"]
    if variant == "encodec":
        if m["frame_source"] != "encoder_latents":
            raise ValueError("Original EnCodec baseline requires --frame-source encoder_latents.")
        from encodec import EncodecModel
        backbone = EncodecModel.encodec_model_24khz()
        # Version used in this run is recorded. Cache is disabled for this
        # special source unless a verified weights checksum is available.
        source = {"model_id": "facebook/encodec_24khz (encodec package)",
                  "subfolder": None, "revision": None,
                  "experiment_variant": variant}
    else:
        from transformers import AutoModel
        from huggingface_hub import HfApi
        subfolder = m[f"{variant}_subfolder"]
        revision = m.get("revision")
        # Resolve a moving branch to a commit before loading, when possible.
        try:
            revision = HfApi().model_info(m["model_id"], revision=revision).sha
        except Exception as exc:
            print(f"Could not resolve model revision online: {exc}")
        backbone = AutoModel.from_pretrained(
            m["model_id"], subfolder=subfolder, revision=revision,
            trust_remote_code=m["trust_remote_code"])
        commit = getattr(backbone.config, "_commit_hash", None) or revision
        # Cache only for a resolved immutable SHA, not e.g. 'main'.
        source = {"model_id": m["model_id"], "subfolder": subfolder, "revision": commit,
                  "experiment_variant": variant}
        configured_sr = getattr(backbone.config, "sample_rate", None)
        if configured_sr is not None and int(configured_sr) != config["dataset"]["sample_rate"]:
            raise ValueError(f"Model sample_rate={configured_sr}, check configuration.")
    backbone.to(device).eval().requires_grad_(False)
    return backbone, source


def frame_matrix(value, batch_size, expected_frames, dim):
    """Validate layout against the configured sample/hop ratio, not guess axes."""
    if not torch.is_tensor(value):
        raise TypeError("Frame tensor is not a torch.Tensor.")
    shape = tuple(value.shape)
    if shape == (batch_size, expected_frames, dim):
        if dim == expected_frames:
            raise ValueError("Ambiguous frame shape (T == D); use a longer test clip.")
        return value
    if shape == (batch_size, dim, expected_frames):
        return value.transpose(1, 2)
    raise ValueError(f"Frame tensor shape {shape}; expected (B,T,D) or (B,D,T) with "
                     f"B={batch_size}, T={expected_frames}, D={dim}. "
                     "Check hook, hop_samples, embedding_dim and checkpoint implementation.")


@torch.inference_mode()
def extract_frame_embeddings(backbone, audio, config, variant):
    """Extract the full chronological sequence; do not mean/attention pool frames."""
    m = config["model"]
    expected = (audio.shape[-1] + m["hop_samples"] - 1) // m["hop_samples"]
    if m["frame_source"] == "pool_input":
        # Hook the exact input to the existing pooling layer. The HF repository
        # need not be edited. A failed shape check is preferable to guessed frames.
        try:
            module = backbone.get_submodule(m["pool_module"])
        except AttributeError as exc:
            raise RuntimeError(f"Pooling module {m['pool_module']!r} not found. "
                               "Inspect model.named_modules() and set model.pool_module.") from exc
        calls = []

        def capture(_module, args, kwargs):
            candidates = [x for x in (*args, *kwargs.values())
                          if torch.is_tensor(x) and x.ndim == 3]
            if len(candidates) != 1:
                raise RuntimeError("Pooling input did not contain exactly one rank-3 frame tensor.")
            calls.append(candidates[0])

        handle = module.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            backbone(audio)
        finally:
            handle.remove()
        if len(calls) != 1:
            raise RuntimeError(f"Expected one audio_pool invocation; saw {len(calls)}. "
                               "Do not use pooled clip embeddings for beat tracking.")
        value = calls[0]
    elif m["frame_source"] == "encoder_latents":
        name = "encoder" if variant == "encodec" else m["encoder_module"]
        try:
            encoder = backbone.get_submodule(name)
        except AttributeError as exc:
            raise RuntimeError(f"Encoder module {name!r} not found; update model.encoder_module.") from exc
        value = encoder(audio)
    else:
        raise ValueError(f"Unknown frame source: {m['frame_source']}")
    result = frame_matrix(value, len(audio), expected, int(m["embedding_dim"])).float()
    if m["normalize_embeddings"]:
        result = torch.nn.functional.normalize(result, dim=-1)
    if not torch.isfinite(result).all():
        raise ValueError("Non-finite frame embeddings.")
    return result
