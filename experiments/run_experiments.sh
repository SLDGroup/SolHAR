#!/bin/bash

./BP_basline_window_ablation.sh
./BP_baseline_w125.sh
./BP_baseline_w250.sh

./sparseformer_baseline_w125.sh
./sparseformer_baseline_w250.sh

./warpformer_baseline_w125.sh
./warpformer_baseline_w250.sh

./mtm_baseline_w125.sh
./mtm_baseline_w250.sh