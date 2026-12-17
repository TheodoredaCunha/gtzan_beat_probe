# MusicConRec — GTZAN beat tracking probe

A standalone evaluation project structured like the MusicConRec GTZAN genre
and GiantSteps key probe projects. The task is binary frame-level beat
classification, not downbeat classification or tempo regression. MusicConRec
stays frozen; only the small downstream probe is trained.

## Protocol

- Dataset: original GTZAN audio + GTZAN Rhythm timestamps, using the **published
  beat-task train/val/test JSONL manifests** in
  [m-a-p/GTZAN](https://huggingface.co/datasets/m-a-p/GTZAN/tree/main).
  The [upstream conversion script](https://huggingface.co/datasets/m-a-p/GTZAN/blob/main/convert2jsonl_rhythm.py)
  explicitly uses train/valid/test_filtered.txt and rhythm JAMS labels. This
  resolves the split ambiguity: no random splitting and no separate
  GTZAN-train audio dataset are needed. The program prints actual manifest
  counts rather than assuming the list counts survived conversion.
- Input: native-length tracks, mono, resampled to 24 kHz.
- Features: one 128-D vector per EnCodec frame, **75 FPS** (320 samples/hop,
  around 2,250 frames for 30 seconds). No temporal pooling or segment averaging.
- Labels: nearest frame to each reference beat, plus one adjacent frame on
  each side. All other frames are negative. Original timestamps are retained
  for scoring; no smoothing is applied to the evaluation references.
- Probe: frame-wise linear classifier or one-hidden-layer MLP (512 hidden,
  ReLU, dropout, one logit per frame). Masked BCEWithLogitsLoss ignores padding.
- Decode: independent offline madmom DBN over each complete score sequence.
  Default BPM range 55–215, transition_lambda 100, observation_lambda 16.
- Score: mir_eval.beat.f_measure, explicit 0.020 s matching window.
  Average per-track scores (macro average over tracks), not accuracy or F1
  across frame labels. No unrequested first-five-seconds trimming. Only
  timestamps within the actual waveform duration are scored.
- Model selection: validation mean beat F1 (ties broken by lower BCE). The
  held-out test split is scored once with the selected checkpoint. Validation
  BCE selection is an optional faster mode.
- Same manifest, probe architecture, seed, decoder, loss and training settings
  across the two MusicConRec variants.

These choices follow the task definition in the MARBLE paper, but are not a
claim to reproduce every undocumented hyperparameter or published leaderboard
score. The exact timestamp origin, probe architecture, class weighting,
DBN settings and early-event policy must be documented in a thesis.

## 1. Install (Vast.ai / Linux)

Use Python 3.10 or 3.11. Install PyTorch and torchaudio versions compatible with
the CUDA version of your machine (the two packages must match); if your Vast
image already supplies suitable versions, reuse those.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
# If necessary install the matching CUDA torch/torchaudio pair first.
python -m pip install -r requirements.txt
python -m pip install "Cython<3" mido
python -m pip install --no-build-isolation "madmom==0.16.1"
```

madmom is a legacy package with compiled extensions. You may need a build
toolchain (gcc, Python development headers) on Linux. NumPy is constrained to
<2 and the decoder lazily supplies legacy Python/NumPy aliases. Avoid using
Python 3.12+ for this particular environment. If using Windows, WSL/Linux is
often simpler. If the installation fails, consult
[madmom installation documentation](https://github.com/CPJKU/madmom/blob/main/docs/installation.rst)
and do not substitute a peak picker when claiming DBN results. The exact
dependency build was not verified in the artifact authoring environment.

Preflight:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -c "import yaml; from src.evaluate import make_decoder; print(make_decoder(yaml.safe_load(open('config.yaml'))))"
```

## 2. Prepare the dataset

If you already downloaded GTZAN for genre recognition, reuse it. Edit
`dataset.root` in config.yaml to point to that uncompressed folder.

```bash
python prepare_dataset.py          # downloads 3 beat tracking JSONL manifests
python train.py --check-dataset
```

Or download both the manifests and audio:

```bash
python prepare_dataset.py --audio
python train.py --check-dataset
```

This downloads the official task files from the same resolved HF dataset
revision and saves the source SHA. See dataset/README.md for manual download
links. The run itself hashes all three JSONL files and saves the actual track
manifest for reproducibility.

## 3. Run experiments

Run both default checkpoints with the MLP probe:

```bash
python train.py --variant both
```

### Optional global-projection feature mode

By default, `--features audio` runs the original 128-D frame-level probe.
You can also concatenate the actual whole-track projected embedding returned by
the with-chord-beat model to every frame (128 + 128 = 256 features):

```bash
python train.py --variant with_chord_beat --features audio_projected
```

Run the original with-chord-beat probe and the global-context probe together:

```bash
python train.py --variant with_chord_beat --features both
```

Or run the three MusicConRec experiments in one invocation:

```bash
python train.py --variant both --features both
```

`--probe mlp` or `--probe linear` still selects the architecture. The feature
mode can also be set in `probe.feature_mode` in config.yaml. The global projection
is obtained from the same full-track forward pass as the frame features (using
`model.projected_embedding_key`, default `projected_embedding`). The 128-D
global vector is broadcast and concatenated at sample loading time, never used
as a substitute for the time-varying frames. Existing frame caches remain
compatible; only the compact per-track global vector is cached separately.
The first projected run may therefore need a complete encoder pass to populate
the new global cache. The frame-only experiment remains unchanged.

For an invocation containing both feature modes, probe results are stored in
separate `audio/` and `audio_projected/` subdirectories within the variant run,
with a combined summary at the variant run root. Single-mode runs retain the
original results layout. Summaries identify `feature_mode` and `input_dim`.

This is an offline global-context experiment, not a frame-wise projection
head or a streaming beat tracker. It uses the with-chord-beat checkpoint and
`pool_input`; original EnCodec and reconstruction-only use frame-only features.
The input dimension and the resulting parameter count differ between probes.

Or run each variant separately:

```bash
python train.py --variant without_chord_beat
python train.py --variant with_chord_beat
```

The defaults are the same MusicConRec HF subfolders used by your other eval
projects:

| Variant | HF subfolder |
|---|---|
| without_chord_beat | without_chord_beat/reconstruction_best |
| with_chord_beat | with_chord_beat/stage2_best |

You can edit the subfolders to evaluate reconstruction_final, stage1_best,
or final. Pin model.revision to an exact HF commit SHA for thesis experiments.
The loader uses AutoModel.from_pretrained, trust_remote_code=True; only run
remote model code from a repository you trust.

Other commands:

```bash
# Linear probe (tests linear separability)
python train.py --variant both --probe linear

# Cache embeddings in advance, without training the probe
python train.py --variant both --extract-only

# Select checkpoint by validation BCE rather than DBN F1 each epoch
python train.py --variant both --selection loss

# Override configuration options
python train.py --variant with_chord_beat --epochs 30 --device cuda:0
python train.py --variant with_chord_beat --no-cache
```

**Frame embedding extraction:** the current HF forward method returns a
clip-level vector, which cannot localize beats. Instead, src/models.py
attaches a temporary forward pre-hook to the input of the existing
`audio_pool` module. It captures a rank-three sequence before attention
pooling and converts it to (B,T,128). It validates the actual T against
ceil(samples / 320) and checks the feature dimension. It raises a clear error
if actual remote implementation does not match these assumptions; it never
repeats/copies one pooled embedding to fake frame embeddings.

This adapter is based on your MusicConRec architecture and checkpoint naming.
The private/current HF modeling file was not retrievable during authoring,
so the real checkpoint hook must be verified in your environment. If the
module path changed, inspect `model.named_modules()` and set
model.pool_module in config.yaml. Do not use projected clip embeddings alone. The optional audio_projected experiment
uses a global projection only as additional per-frame context.

There is a second feature source if you want to evaluate the continuously
valued EnCodec encoder output directly:

```bash
python train.py --variant both --frame-source encoder_latents
python train.py --variant encodec --frame-source encoder_latents
```

For the second line, the standard EnCodec 24kHz encoder provides an optional
baseline using the encodec package. Compare it with MusicConRec evaluated
using the **same encoder_latents representation**, not the default code
embedding source. That baseline does not persist features because a verified
weights checksum is not resolved by the script. This feature-source path
also checks the exact T and D dimensions. A reconstruction-only checkpoint
may have an untrained code_embedding layer; therefore encoder_latents is a
useful additional control when interpreting the contrastive objective.

### Timing alignment

The project uses frame time t = i / 75 + frame_offset_seconds, initially 0.
This is a nominal time grid, not a measurement of the model's true
receptive-field alignment. With a 20 ms tolerance, even a one-frame offset
matters. Verify the exact frame origin with the encoder implementation or
inspect the relationship between activations and reference beats on the
**validation split only**. If you set a nonzero offset, it is used in both
label construction and decoding, and is saved with the config. Never
calibrate timing on the test set. Retrain after changing the label grid.

## 4. Outputs

```text
training_results/
├── feature_cache/
│   ├── without_chord_beat/*.pt
│   └── with_chord_beat/*.pt
├── without_chord_beat/<run_id>/
│   ├── config.yaml
│   ├── model_source.json
│   ├── manifest_source.json
│   ├── split_manifest.csv
│   ├── excluded_tracks.json
│   ├── probe_best.pt
│   ├── history.csv
│   ├── history.json
│   ├── training_curves.png
│   ├── metrics.json
│   ├── valid_predictions.json
│   ├── valid_per_track.csv
│   ├── test_predictions.json
│   ├── test_per_track.csv
│   ├── per_genre.csv
│   ├── summary.csv
│   └── summary.json
├── with_chord_beat/<run_id>/     # independent outputs
└── comparisons/<run_id>/        # multi-variant invocation only
    ├── summary.csv
    └── summary.json
```

Beat F1 is stored as a decimal (e.g. 0.75 = 75%). Test predictions contain
both the original in-duration reference times and predicted event times.
Check split counts and exclusions before comparing methods.

The first invocation takes longer because it runs the complete waveform
through a frozen encoder once per track. The default extraction batch is one
track to avoid incorrect padding or temporal discontinuity. Subsequent
runs reuse frame-level caches, keyed by model commit, subfolder, feature
source, audio identity and extraction settings. They do not rerun the encoder
for each probe epoch. Each variant's embeddings are loaded in CPU RAM in
float16 by default (roughly 0.5 GB per 930 tracks of about 2,250 frames).
The probe converts its batches to float32. Set cache_dtype: float32 if
preferred. The BCE mask excludes padded frames, and the complete unpadded
activation sequence for each track is passed separately to the DBN.

## 5. Tests

```bash
python -m unittest discover -s tests -v
```

Tests cover manifest parsing and duplicate-detection, frame label alignment
and smoothed labels, padding mask and BCE, frame extraction via a mock
MusicConRec pooling hook, and a synthetic beat sequence through DBN/mir_eval
when these libraries are installed. Missing optional dependency-dependent
tests are skipped. Run the tests in your real evaluation environment before
launching a full experiment.

## Sources and citations

- MARBLE: Music Audio Representation Benchmark (2023):
  https://www.proceedings.com/content/075/075280-1722open.pdf
- Published GTZAN manifests and conversion source:
  https://huggingface.co/datasets/m-a-p/GTZAN
- Original GTZAN rhythm annotation description:
  https://ismir2015.ismir.net/LBD/LBD20.pdf
- Bob L. Sturm's GTZAN split lists and citations:
  https://github.com/boblsturm/GTZAN
- madmom DBN documentation:
  https://madmom.readthedocs.io/en/v0.16.1/modules/features/beats.html
- mir_eval beat metrics: https://mir-eval.readthedocs.io/latest/api/beat.html
