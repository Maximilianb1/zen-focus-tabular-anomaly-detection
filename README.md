# ZEN and FOCUS: Tabular Anomaly Detection

Official code for **Adapting prior-data fitted networks for tabular anomaly
detection**, by **Maximilian Bershtman and Niv Cohen**, Faculty of Electrical and
Computer Engineering, Technion – Israel Institute of Technology, Haifa, Israel.

Maintained by Maximilian Bershtman ([max.bershtman@gmail.com](mailto:max.bershtman@gmail.com)).
Coauthor and research supervisor: Niv Cohen ([cohen.niv@gmail.com](mailto:cohen.niv@gmail.com)).
The paper is available as [arXiv:2610.06693](https://arxiv.org/abs/2610.06693)
and is under review at ICLR 2027.

[Read the paper](https://arxiv.org/abs/2610.06693) |
[Download the PDF](https://arxiv.org/pdf/2610.06693)

This repository implements ZEN, FOCUS, and the baselines documented below. It
includes per-dataset benchmark results and scripts that regenerate tables and
figure summaries from those results.

## What the code does

A prior-data fitted network is a transformer pretrained once on synthetic
tabular data that performs supervised learning in a single forward pass, given a
labelled table as context. This repository uses one such model, TabPFN, as a
feature extractor for unsupervised anomaly detection. One scoring rule runs
through everything: a test sample is scored by its mean Euclidean distance to
its `k` nearest reference samples, standardized by statistics computed on the
reference set alone.

**ZEN** reads the frozen model. It embeds the reference set and the test set
through six *members* and averages their scores. Each member is one context
construction: five members each read a random half of the input columns and the
sixth reads all of them, and every member's context is the reference set plus
`m` synthetic rows drawn uniformly over the scaled feature box, carrying the
same kind of arbitrary 0/1 labels the reference rows carry. The synthetic rows
are never scored and never enter the kNN reference set; they only change what
the model conditions on. Every real sample is embedded in the query role, the
last four of the model's 24 transformer blocks are read, and each block's kNN
score is standardized by the reference set's own leave-one-out distances.
Under contamination the reference set is *soft-cleaned* at scoring time: each
reference sample gets a trust weight `exp(-lambda * z)` from its standardized
leave-one-out distance, and every distance to it is divided by that weight, so
isolated reference samples count for less without being deleted. The isolation
estimate `z` of a reference sample is pooled over all 24 (member, block)
representations before the weight is formed, so the six members vote on which
reference samples to trust and share one weight vector. The five bagged
members' mean and the full-column member are combined with equal weight, and
one neighbour count, `k = 50`, serves both regimes. Nothing is trained.

**FOCUS** is ZEN on adapted weights. The frozen model's embedding of the
reference set gives every reference sample a *trust weight* from the same
leave-one-out distance; the top `K` transformer blocks are then fine-tuned for
exactly two epochs so that the reference set's embeddings contract toward a
center fixed at the trust-weighted mean of the frozen embeddings, with each
sample's loss term carrying its trust weight. The parameters saved after epoch
1 and epoch 2 are averaged into one adapted model, and the six members are
re-embedded on it and scored exactly as ZEN scores them. In the contaminated
regime the reference set contains anomalies and the fine-tune is never told
which samples they are; the trust weights are the only place the reference
samples are treated unequally, and with the trust strength at zero the
fine-tune is the plain fixed-center compactness objective.

Two settings are evaluated. In the **clean** regime the reference set is
anomaly-free but unlabelled; in the **contaminated** regime it contains
anomalies at an unknown rate and nothing filters them out. The code calls the
contaminated regime `noisy`. Each regime has one fixed setting, stored in
`configs/`; nothing is chosen per dataset.

## Repository map

```
adtabpfn/
  data/loader.py          the shared train/test split pipeline; every method reads from it
  data/datasets.py        the 47 benchmark datasets and the seed list
  methods/readout.py      the scoring rule: kNN distance, context-fit standardization,
                          soft cleaning, multi-block averaging, the member combination
  methods/augmented.py    the six members: column subsets, synthetic rows, augmented-context
                          embedding of the reference and test rows
  methods/tabpfn_ft.py    engines, embedding extraction, trust weights, the compactness
                          fine-tune, weight averaging
  methods/raw_knn.py      unstandardized kNN distances, a building block
  methods/pyod_baselines.py, dte_categorical.py, tccm.py,
  methods/tabpfn_pseudolabel.py, utabpfn.py        the baseline detectors
configs/                  one file per regime: the fine-tune constants, the trust strength,
                          the readout setting (synthetic-row cap, k, lambda, members, alpha)
scripts/                  one entry point per task, described below
results/official/         released per-dataset AUROC and AUPRC results
tests/                    the test suite
```

## Install

Clone the public repository:

```bash
git clone https://github.com/Maximilianb1/zen-focus-tabular-anomaly-detection.git
cd zen-focus-tabular-anomaly-detection
```

For the full experiment environment on Linux:

```
python -m venv .venv && . .venv/bin/activate     # or conda create -n adtabpfn python=3.11
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`.
If your checkout path contains non-ASCII characters, set `$env:PYTHONUTF8 = "1"`
in that shell before running the scripts.

Python 3.11 and a CUDA GPU are needed for ZEN and FOCUS. The baseline detectors
and every table-building script run on the CPU. `requirements.txt` pins the exact
versions of the environment that produced the reported numbers, including a
CUDA 12.8 build of torch; if your CUDA version differs, install torch from the
matching wheel index first, as the file explains.

To rebuild the published tables and run the core CPU tests, a smaller environment
is sufficient:

```bash
python -m pip install -r requirements-analysis.txt
python scripts/build_paper_assets.py
```

This analysis environment does not run the TabPFN models or the deep baselines.
Model weights are obtained through TabPFN and remain subject to their upstream
license and access requirements. No checkpoints or access tokens are distributed here.

## Data

```
python scripts/download_data.py
```

Downloads the 47 ADBench "Classical" datasets (roughly 65 MB) into
`data/Classical/`. The datasets are third-party and are not redistributed here.
Each file is verified and written atomically, and existing files are skipped, so
an interrupted download can simply be rerun. `--smoke` fetches only the two small
datasets the smoke test below uses.

## Reproducing the released benchmark results

### Regenerating tables and figure summaries

No GPU, no model, no data:

```
python scripts/build_paper_assets.py
```

Reads `results/official/per_dataset_auroc.json`, which holds the released
per-dataset AUROC means, and writes tables and figure summaries to
`results/paper_assets/`. The script checks headline values before writing any
outputs. Expected console output ends with:

```
contaminated ZEN: mean AUROC 79.68, mean rank 5.96 of 18; margins positive over 17/17 baselines, 17 significant
contaminated FOCUS: mean AUROC 80.02, mean rank 5.94 of 18; margins positive over 17/17 baselines, 17 significant
clean ZEN: mean AUROC 85.21, mean rank 5.55 of 18; margins positive over 17/17 baselines, 15 significant
clean FOCUS: mean AUROC 85.88, mean rank 4.95 of 18; margins positive over 17/17 baselines, 16 significant
```

Runtime: about 30 seconds.

### Running the methods

One cell is one (dataset, seed, regime):

```
python scripts/run_focus.py --dataset 44_Wilt --seed 0 --regime noisy
```

Writes `results/cells/44_Wilt__noisy__seed0.json` with the score vector and
AUROC of ZEN, FOCUS and the raw-feature kNN baseline for that cell, the six
per-member score vectors of each method, the fine-tune's loss curve, and two
diagnostics: the paper's single-embedding readout (`k = 20`, no soft cleaning)
on the frozen and on the adapted model. Omitting `--dataset` and `--seed` runs
all 47 datasets and all five seeds; `--array-index N` selects the cell
`N = dataset_index * 5 + seed`, for job arrays; `--weights-dir` also saves the
adapted parameters.

Nothing has to be chosen on the command line: the regime's config file fixes
every constant that differs between regimes, and everything else about the
methods is fixed in code. A config whose readout setting is `null` makes the
script refuse to run that regime rather than guess a setting.

The baselines:

```
python scripts/run_baselines.py --dataset 44_Wilt
```

Runs the baseline detectors on one dataset, both regimes, all five seeds,
writing one JSON per cell into the same directory: the twelve PyOD detectors,
TCCM, DTE, the unsupervised TabPFN extension and the pseudo-labelling control.
Raw-feature kNN, the paper's seventeenth baseline, comes out of `run_focus.py`,
where it runs through the same standardized kNN code as the proposed methods'
readout. Both scripts skip cells whose result file already records success, so
an interrupted job can be restarted.

Aggregating:

```
python scripts/aggregate.py --regime noisy
```

Averages each method over its five seeds per dataset and prints the leaderboard
with mean AUROC, mean rank and a Wilcoxon test against FOCUS, writing
`leaderboard_noisy.csv` and `per_dataset_noisy.csv`. Use `--allow-partial` when
only some datasets have been run.

### Seeds

Seeds 0 through 4, fixed in advance. Every reported number is a mean over those
five. Each seed draws a fresh split, and within one (dataset, regime, seed) cell
every method receives byte-identical arrays from the single loader. The six
members of a cell are seeded from the cell's seed too, so a cell is reproducible
from its (dataset, seed, regime) alone.

## Smoke test

```
python scripts/download_data.py --smoke
python -m pytest tests/ -q
python scripts/run_focus.py --dataset 45_wine --seed 0 --regime noisy
python scripts/run_focus.py --dataset 14_glass --seed 0 --regime noisy
python scripts/build_paper_assets.py
```

One test is marked slow and skipped by default: the unsupervised TabPFN
extension on a 196-feature dataset, which runs for hours. Add `--run-slow`
to include it.

On one NVIDIA A100 with the pinned environment, the two `run_focus.py` calls take
about 90 seconds each and print a line like

```
45_wine seed0 noisy: ZEN=90.74  FOCUS=91.67  raw_knn=97.22  (92.1s)
```

Exact values on these two datasets will differ slightly between machines; see
*Reproducibility* below.

## Runtime and hardware

Measured on one NVIDIA A100-SXM4-80GB over the 235 contaminated-regime cells of the
official run (medians per dataset; every stage of a cell is timed in its result file).

| stage | median per dataset |
|---|---|
| engines and frozen embedding of the reference set | 17 s |
| ZEN: six member embeddings and readout | 57 s |
| FOCUS fine-tune (two epochs) | 77 s |
| FOCUS: six member embeddings and readout | 57 s |
| whole cell (ZEN, FOCUS and raw-feature kNN) | 214 s |

The largest datasets (7,000 reference rows) take about eight minutes per cell; the
smallest about 90 seconds. The clean regime is similar with a shorter fine-tune (39 s
median).

Each of a cell's twelve member embeddings (six members, on the frozen and on
the adapted weights) is a set of TabPFN forward passes over a context up to
twice the reference set's size, so ZEN and FOCUS cost more per dataset than a
single frozen embedding; the fine-tune is two epochs over the reference set.
The full grid is 47 datasets by 5 seeds by 2 regimes. Running all of it is a
cluster-scale job; a single cell is cheap, and `--array-index` exists for that
reason.

## Reproducibility

Every stage that draws randomness is seeded from a single generator created
inside the call, never from global state, so a result depends only on its
(dataset, seed, regime) and never on what ran before it in the same process.

Aggregates over the 47 datasets and 5 seeds are stable. An individual cell that
involves a GPU forward pass can shift slightly between machines, so **differences
below about 0.2 AUROC between two separate runs are not meaningful**; every
difference quoted in the paper is paired within a single run. The classical
detectors and raw-feature kNN are deterministic and reproduce exactly.

## Notes on the protocol

The loader deliberately does not implement the benchmark generator's own
duplicate-oversampling of datasets below 1,000 rows. That step draws rows with
replacement before the train/test split, so identical copies of one physical row
land on both sides; the paper's appendix measures the resulting overlap. The
affected datasets are evaluated at their natural size here, which means numbers
on them are not comparable cell-for-cell with numbers produced under the
original pipeline.

Datasets above 10,000 rows are subsampled to exactly 10,000 before splitting,
drawing normal and anomalous rows separately and without replacement, which
preserves the natural anomaly rate exactly and can never duplicate a row.

In the clean regime, the loader draws only normal rows for the reference set.
It targets 70% of all rows after subsampling and reduces that target in
10-percentage-point steps if needed to leave normal rows for testing. The test
set contains the remaining normal rows and all anomalies.

ZEN and FOCUS read a fixed 200-column subset on the three datasets wider than
200 columns, because past that width the TabPFN library switches to an internal
ensemble of estimators that the single shared trainable module cannot
accommodate. The column subsets of the bagged members are drawn from those
columns. Every other method reads every column.

The number of synthetic rows in a member's context is `min(n, m_cap)` with `n`
the reference-set size, so a small reference set is never outnumbered by its
augmentation. The neighbour count `k` is capped at `n - 2`, so on reference sets
smaller than `k + 2` the readout uses every other reference sample.

## Citation

Use GitHub's **Cite this repository** button or the following entry to cite
the [arXiv preprint](https://arxiv.org/abs/2610.06693).

```bibtex
@misc{bershtman2026adapting,
  title = {Adapting prior-data fitted networks for tabular anomaly detection},
  author = {Bershtman, Maximilian and Cohen, Niv},
  year = {2026},
  eprint = {2610.06693},
  archivePrefix = {arXiv},
  primaryClass = {cs.LG},
  doi = {10.48550/arXiv.2610.06693},
  url = {https://arxiv.org/abs/2610.06693}
}
```

## Contributing

Bug reports, documentation improvements, and reproducible contributions are
welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.
The official result files and the reproduction configs describe the paper's
experiment snapshot; changes to the methods should be evaluated separately.

## License

The project code is released under the [MIT License](LICENSE).
Datasets, dependencies, and model weights have their own terms; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
