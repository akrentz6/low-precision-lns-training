# TorchDT: End-to-End Training in Low-Precision Logarithmic Number Systems

This repository contains the experimental scripts and raw results accompanying the paper *TorchDT: End-to-End Training in Low-Precision Logarithmic Number Systems*.

The `experiments/` directory contains the training, benchmarking and analysis scripts, with neural network architectures defined in `experiments/models/`. The `results/` directory contains the corresponding experimental outputs.

## Requirements and installation

The experiments are implemented in Python using PyTorch and [TorchDT](https://github.com/xlnsresearch/torchdt). An NVIDIA GPU is required for the LNS experiments. Install the dependencies via
```
python -m pip install torch torchdt triton
```
Configuration options for the experiment scripts can be viewed using the `--help` flag.
