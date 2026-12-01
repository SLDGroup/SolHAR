# Learning with Batteryless Sensors: Rethinking AI for Energy-Driven Data
IEEE ACCESS Paper [Submitted PDF](./manuscript.pdf)

![intro_figure](./intro_fig.svg)

# Overview
This repository contains the source code and raw data for our paper *Learning with Batteryless Sensors: Rethinking AI for Energy-Driven Data*.

The following includes a detailed description of the requirements, set up instructions, and code to run in order to replicate the results of the paper.

# What is in this Repository
1. **SolHAR (Solar Human Activity Recognition) Dataset**  
The raw data streams along with the dataset details are in the [./dataset](./dataset) folder. This folder contains a [README](./dataset/README.md) with the dataset details.

2. **Source Code to Reporoduce Empirical Results in the Paper**  
This code repository reproduces the empirical results in Section 5 (Grounding Our Vision: Batteryless HAR) and Section 6 of the paper (Batteryless HAR Analysis). Specifically, the code and results used to create Fig. 10-15 and Tables 3-5.

# High Level Steps to Reproducing Paper Results
The following steps give a high level outline of how to reproduce the paper results before we go into detailed step by step instructions:

1. Before continuing, open the [`REQUIREMENTS.md`](./REQUIREMENTS.md) file to make sure you have the necessary machine and system tools to run the code (standard Linux setup for Python and training deep learning models).
2. Follow the [`INSTALL.md`](./INSTALL.md) instructions to set up the environment needed to run all the code.
3. Follow the detailed step by step instructions later in this README file to train and evaluate the models for batteryless human activity recognition. This will generate all the results and logs needed to reproduce the plots.
4. Finally, run the code to generate the figures from the test results which represents the final outputs shown in the paper.

# Directory Structure
We provide a high-level breakdown of the directories in this code repository.

**Root Directory**  
The current directory (SolHAR) is referred to as the *root* directory of the project. It is the top level directory where all the files fall under. At the top level we have the documentation markdown files ([`README.md`](./README.md), [`REQUIREMENTS.md`](./REQUIREMENTS.md), [`INSTALL.md`](./INSTALL.md)), license ([`LICENSE`](./LICENSE)), dependency specification ([`pyproject.toml`](./pyproject.toml)), and the paper [PDF](./manuscript.pdf). There is also a ```directory_config.yaml``` file which specifies the paths to the dataset. **Please modify this path based on where you cloned this repository**. 

**datasets**  
This folder has the raw data and several python files that contain all the code used for anything dataset related. It has a [`README.md`](./dataset/README.md) that explains the file contents and how to use the dataset. 

**energy_harvesting**  
This folder has a python utility file that is used to emulate a batteryless sensor based on the system parameters we obtained from hardware profiling.

**experiments**  
This is the main folder where the code runs from. We have all the python training scripts for the experiments as well as bash scripts to assist with running the training scripts with the needed arguments.

**models**  
This folder defines all the model architectures used for the HAR classifiers.

**saved_data**  
This folder gets generated when runnning experiments. It contains all the logs and saved results.

**utils**  
This folder contains some general utils (setting up the logger and random seeds) as well as a series of jupyter notebook files used to generate the figures and tables in the paper from the saved_data.

# Reproducing the Results Step by Step Instructions

## 1. [`REQUIREMENTS.md`](./REQUIREMENTS.md)
- Verify you have the requirements needed to run this code.

## 2. [`INSTALL.md`](./INSTALL.md)
- Run the installation instruction step by step to set up the conda environment.

## 3. Training
To run all the training and evaluation code, go to experiments directory and execute the run experiments script. We reccomend first creating a tmux session.
```
tmux new-session -s solhar -n run
cd ~/SolHAR/experiments/
./run_experiments.sh
```

It is also helpful to understand how the **saved_data** folder gets populated. It has folders for checkpoints (saved model parameters), logs, results (output metrics on test set), as well as a runs folder for tensorboard files. Each experiment is represented by a path: [dataset_name]/[architecture_name]/[experiment_name]/[subject]_seed[seed].[file extension]. This organizes the experiment outputs based on the dataset, architecture, method, subject, and seed.

## 4. reproducing the figures
To generate the figures, we use Jupyter notebooks under the **utils** directory. For these to run, you need to first run all the experiments to populate the saved_data folder with the results.

The relevant notebooks are:
- ```figure10.ipynb```
- ```figure11_12.ipynb```
- ```figure13_table3.ipynb```
- ```figure14.ipynb```
- ```figure15.ipynb```
- ```table4_table5.ipynb```

**At this point you should have been able to generate all the empirical result figures from the paper and reproduced the results within a small margin of error.**
