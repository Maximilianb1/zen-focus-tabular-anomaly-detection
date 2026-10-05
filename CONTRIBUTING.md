# Contributing

Open an issue with a minimal example for bugs or a short proposal for changes.
Include the Python and package versions, hardware where relevant, dataset name,
seed, regime, command, and traceback. Exclude private datasets and credentials.

For core development on Python 3.11:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/download_data.py --smoke
python -m pytest tests/test_readout.py tests/test_pooled_trust.py tests/test_augmented.py tests/test_raw_knn.py tests/test_data_loader.py -q
python scripts/build_paper_assets.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`.
The core checks need no model weights or GPU. Data-dependent tests skip datasets
that have not been downloaded. Full model and baseline testing needs the
dependencies in `requirements.txt`; see the README for GPU and slow-test details.

Submit a pull request explaining the problem, the resulting behavior, and the
checks you ran. Add a regression test when changing scientific behavior. Keep
new experiments separate from `results/official/` and the paper's fixed configs;
those files preserve the published experiment snapshot.

Contributions to the project code are provided under the repository's MIT license.
