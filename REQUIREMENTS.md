# Requirements & Prerequisites

This document outlines the hardware and software environment used to execute the project and reproduce the experimental results.

---

## 1. Hardware

To run this project, we used the following machine.

* **CPU:** 11th Gen Intel(R) Core(TM) i9-11900K @ 3.50GHz.
* **Memory (RAM):** 32 GB RAM.
* **Storage Space:** > 5 GB of free disk space for raw/processed data, logs, and generated result checkpoints.
* **GPU:** NVIDIA GeForce RTX 3090 / 24 GB VRAM.

---

## 2. Operating System & Drivers

* **Operating System:** Ubuntu 20.04.6 LTS.
* **NVIDIA Driver:** Version `470.256.02`
* **CUDA Driver Version:** `11.4`

---

## 3. System-Level Software Packages

1. **NVIDIA Drivers**
2. **Conda:** Environment and package management tool (`conda 22.9.0`).
3. **Terminal Multiplexer:** `tmux` (Recommended for executing long-running experiment scripts).
   * *Tested version:* `tmux 3.0a`
   * *Installation (Ubuntu/Debian):* `sudo apt install tmux`

---

## 4. Python Environment & Dependencies

All Python library dependencies are defined in the project configuration:

* **Dependency Specification:** See [`pyproject.toml`](./pyproject.toml)
* **Installation Instructions:** Refer to [`INSTALL.md`](./INSTALL.md) for step-by-step guidance on setting up the Conda environment and installing all required Python packages.

# Editor
We run all our experiments with VSCODE. We also use Jupyter notebooks to generate the figures so make sure you have jupyter notebooks setup on your machine in your conda environment.
