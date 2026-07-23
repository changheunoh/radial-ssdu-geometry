# Trajectory-aware radial SSDU

Minimal code accompanying the study of how measured golden-angle radial spokes
are divided into the SSDU input/data-consistency set \(\Theta\) and loss set
\(\Lambda\). The code compares four partition geometries while holding the
network, optimizer, subject split, and training budget fixed:

- random
- angular stratified
- golden-angle interleaved
- temporal/angular balanced

The repository is intentionally narrow. It contains the raw-HDF5 streaming
loader, deterministic partition rules, a small frame-wise unrolled network,
measured-k-space evaluation, and subject-level statistics. Raw data,
reconstructed images, checkpoints, logs, local paths, orchestration scripts,
and manuscript-figure code are not included.

## Data

Request the raw **fastMRI Breast** dataset from the
[fastMRI data portal](https://fastmri.med.nyu.edu/). Acceptance of the dataset
terms is separate from this code. Expected raw files are named
`fastMRI_breast_###_[12].h5`.

The paper used 297 subjects. IDs 70, 237, and 272 were excluded by the frozen
data-integrity rule. The exact subject split and its assignment hash are in
[`splits/subject_split.json`](splits/subject_split.json). No data are downloaded
or copied by these scripts. The initially unstratified split was later audited
against the official label workbook without changing its assignments; the
repeat-examination sensitivity rule is frozen in `paper_protocol.json`.

## Installation

Python 3.10 or later is required. Install a CUDA-compatible PyTorch build for
your system, then install this package:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

On Windows, activate with `.venv\Scripts\activate`.

The differentiable non-Cartesian operator is
[`torchkbnufft`](https://github.com/mmuckley/torchkbnufft). The trajectory and
kz processing follow the public fastMRI Breast reconstruction implementation
([demo](https://github.com/eddysolo/demo_dce_recon),
[SigPy fork](https://github.com/ZhengguoTan/sigpy)). The original
[`SSDU`](https://github.com/byaman14/SSDU) repository is an algorithmic
reference; this repository uses a PyTorch non-Cartesian implementation.

## Frozen experiment

All paper settings are recorded in
[`protocols/paper_protocol.json`](protocols/paper_protocol.json). Key values are:

| Component | Frozen value |
|---|---|
| Cache | 13 physical slices, 320 readout samples, 8 virtual coils |
| Frame sizes | 24, 36, and 72 spokes |
| SSDU loss fraction | 20% per frame |
| Network | 3 cascades, 5-layer 32-channel residual CNN |
| Training | 10,000 Adam updates, learning rate \(5\times10^{-4}\) |
| Replicates | 4 partition methods × 3 model seeds |
| Evaluation | seed 91001; cache positions 0,2,4,6,8,10,12 |
| Primary endpoints | center-excluded NMSE and four-annulus mean NMSE |

The released GRASP/temporal-TV reconstruction is a pseudo-reference, not
ground truth, and is not needed for the measured-k-space primary endpoints.

## Reproduction

The commands below use generic paths. Generated files remain outside version
control by default.

### 1. Build the compact cache

```bash
python scripts/prepare_cache.py \
  --data-root /path/to/fastmri_breast_raw \
  --cache-root cache \
  --manifest outputs/cache_manifest.json
```

The cache builder streams the raw HDF5 files, performs the centered kz FFT,
crops the radial readout to 320 samples, and applies one fixed eight-coil
compression basis per source file before any SSDU partitioning.

### 2. Train the 12 frozen models

Run this command for every method and seed in
`{random, angular_stratified, golden_interleaved,
temporal_angular_balanced} × {0,1,2}`:

```bash
python scripts/train.py \
  --cache-root cache \
  --split-manifest splits/subject_split.json \
  --split train \
  --method temporal_angular_balanced \
  --seed 0 \
  --updates 10000 \
  --output outputs/train_temporal_angular_balanced_seed0.json \
  --checkpoint checkpoints/temporal_angular_balanced_seed0.pt
```

Only `--method`, `--seed`, and the two output names change between runs.
Training one model at a time is the conservative setting for a workstation
with about 24 GB of GPU memory and limited system RAM.

### 3. Evaluate common blind masks

Evaluate each checkpoint separately so that the twelve output filenames match
the analysis glob:

```bash
python scripts/evaluate.py \
  --cache-root cache \
  --checkpoints checkpoints/temporal_angular_balanced_seed0.pt \
  --split-manifest splits/subject_split.json \
  --split test \
  --evaluation-methods random temporal_angular_balanced \
  --evaluation-seeds 91001 \
  --slice-positions 0 2 4 6 8 10 12 \
  --output results/test/eval_temporal_angular_balanced_seed0.json
```

Repeat with `--split validation` for the independent 24-subject replication.

### 4. Run subject-level inference

```bash
python scripts/analyze.py \
  --input-root results/test \
  --output results/test/subject_level_statistics.json \
  --interaction-role exploratory

python scripts/analyze.py \
  --input-root results/validation \
  --output results/validation/subject_level_statistics.json \
  --interaction-role confirmatory
```

Method-versus-random tests use a separate Holm family of three comparisons for
each metric and spoke condition. The confirmatory acceleration interaction is
\(d_{72} - (d_{24}+d_{36})/2\), with Holm correction over the two primary
metrics. `scipy.stats.wilcoxon(method="auto")` makes the exact/asymptotic
calculation rule explicit.

For the post-hoc 51-subject repeated-examination-clean sensitivity analysis,
reuse the frozen rows:

```bash
python scripts/analyze.py \
  --input-root results/test \
  --subject-protocol protocols/paper_protocol.json \
  --output results/test/repeat_clean_statistics.json
```

The frozen validation arithmetic mean was affected by an independently
verified exact-zero target-energy acquisition group. The post-hoc sensitivity
analysis excludes only that group, retains the other acquisition from the same
subject, and retains all 24 subject-level units:

```bash
python scripts/analyze.py \
  --input-root results/validation \
  --exclude-acquisition-groups 208:2 \
  --interaction-role confirmatory \
  --output results/validation/zero_target_sensitivity.json
```

### 5. Evaluate mask-geometry dependence

Evaluate the same twelve checkpoints at 72 spokes with all four blind-mask
families:

```bash
python scripts/evaluate.py \
  --cache-root cache \
  --checkpoints checkpoints/temporal_angular_balanced_seed0.pt \
  --split-manifest splits/subject_split.json \
  --split test \
  --spokes-per-frame 72 \
  --evaluation-methods random angular_stratified golden_interleaved temporal_angular_balanced \
  --evaluation-seeds 91001 \
  --slice-positions 0 2 4 6 8 10 12 \
  --output results/cross_mask/eval_temporal_angular_balanced_seed0.json
```

After all twelve files are present:

```bash
python scripts/analyze_cross_mask.py \
  --input-root results/cross_mask \
  --split-manifest splits/subject_split.json \
  --split test \
  --output results/cross_mask/cross_mask_statistics.json
```

This analysis is explicitly post hoc. Its purpose is to test whether evaluation
mask geometry changes method ranking or preferentially rewards a
partition-matched model.

## Tests

```bash
python -m unittest discover tests -v
```

The CPU tests cover partition exactness and determinism, streaming kz-FFT
equivalence, trajectory construction, multiplicity correction, bootstrap
reproducibility, and the acceleration-interaction definition. When PyTorch and
`torchkbnufft` are installed, the suite also checks forward/adjoint consistency
and gradient propagation through the unrolled model.

## Scope and release checklist

- This is research code, not a clinical device.
- The repository does not redistribute fastMRI data or NYU labels.
- Checkpoints should be archived separately with their SHA-256 hashes if they
  are released. Hashes of the twelve paper checkpoints are provided in
  [`protocols/checkpoint_sha256.json`](protocols/checkpoint_sha256.json).
- Select an explicit software license and add author/DOI metadata to a
  `CITATION.cff` before publishing. Those legal and administrative choices are
  intentionally not guessed here.
