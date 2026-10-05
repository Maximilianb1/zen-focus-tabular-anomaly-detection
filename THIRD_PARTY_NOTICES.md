# Third-party components

The MIT license covers the project code. It does not replace the licenses or
access terms of third-party datasets, packages, or pretrained model weights.

- Benchmark datasets are downloaded from [ADBench](https://github.com/Minqi824/ADBench)
  by `scripts/download_data.py` and are not redistributed here. The ADBench
  repository uses the BSD 2-Clause License; consult the individual dataset
  provenance and terms before reusing its data.
- DTE-Categorical and TCCM are re-derived implementations of published methods.
  Their module docstrings describe the originating implementations and the
  protocol choices: [DTE](https://github.com/vicliv/DTE) and
  [TCCM](https://github.com/ZhongLIFR/TCCM-NIPS).
- Classical detectors use [PyOD](https://github.com/yzhao062/pyod).
  The backbone uses [TabPFN](https://github.com/PriorLabs/TabPFN) and
  [TabPFN extensions](https://github.com/PriorLabs/tabpfn-extensions).
  These packages are dependencies, not vendored source. Check their licenses and
  the separate terms for the checkpoint version you use.

No benchmark datasets, pretrained checkpoints, or authentication credentials are
included in this repository.
