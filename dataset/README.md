# Dataset preparation

Use the regular GTZAN audio recordings (the same ones used for genre classification).
The task-specific annotations and split assignments live in the MARBLE-associated
[m-a-p/GTZAN](https://huggingface.co/datasets/m-a-p/GTZAN/tree/main) repository.

From the project directory, after installing requirements:

```bash
python prepare_dataset.py          # manifests only (about 1 MB)
# OR, if you do not already have audio:
python prepare_dataset.py --audio  # manifests plus genre-organized audio
python train.py --check-dataset
```

You can also manually download these three files from the repository into
`dataset/splits/` (note that the validation file is named **val**, not valid):

- [GTZANBeatTracking.train.jsonl](https://huggingface.co/datasets/m-a-p/GTZAN/resolve/main/GTZANBeatTracking.train.jsonl)
- [GTZANBeatTracking.val.jsonl](https://huggingface.co/datasets/m-a-p/GTZAN/resolve/main/GTZANBeatTracking.val.jsonl)
- [GTZANBeatTracking.test.jsonl](https://huggingface.co/datasets/m-a-p/GTZAN/resolve/main/GTZANBeatTracking.test.jsonl)

Each row has `audio_path`, `duration`, and `label.beat` (seconds). Downbeats,
tempo and meter are not used. The upstream conversion script reads the
fault-filtered split lists and rhythm JAMS files. You do **not** need to
download Bob Sturm's text files or JAMS files separately.

An example layout:

```text
dataset/
├── genres/                       # or genres_original/, audio/, etc.
│   ├── blues/blues.00000.wav
│   ├── classical/
│   └── ...
└── splits/
    ├── GTZANBeatTracking.train.jsonl
    ├── GTZANBeatTracking.val.jsonl
    ├── GTZANBeatTracking.test.jsonl
    └── source.json               # created by prepare_dataset.py
```

The loader matches local WAV/AU/FLAC/OGG by canonical GTZAN filename stem
(e.g. blues.00000), independent of folder layout. Do not keep two versions of
the same track under dataset.root. Existing GTZAN elsewhere? Set
`dataset.root` in config.yaml to that extracted folder (absolute or
config-relative). Audio must be the original recordings, not previews or
time-stretched clips. The loader checks source durations against the manifests.

By default all manifest tracks must be present and readable at header check.
Unexpected decoding errors fail extraction rather than silently change the
cohort. If you explicitly enable skip_unavailable, the run logs exclusions;
do not describe such a run as the full published split.

No audio, annotation data or model weights are bundled in this project.
