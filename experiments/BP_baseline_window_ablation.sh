#!/bin/bash

# Configuration settings
seeds=(0 1 2)
window_sizes=(8 25 50 125 250 375)
architecture="tinyhar"

# Base logging prefix specified for the ablation study
base_prefix="BP_basline_window_ablation"

for seed in "${seeds[@]}"; do
    for window in "${window_sizes[@]}"; do
        
        # Hyperparameters adjusted for TinyHAR architecture
        batch_size=128
        lr=0.005
        epochs=25
        ese=5
        
        # Dynamically append the window size to the logging prefix 
        # This creates unique folders: convlstm/BP_basline_window_ablation_w8, etc.
        current_prefix="${base_prefix}_w${window}"

        echo "------------------------------------------------------------"
        echo "Ablation Study: $architecture | Window Size: $window | Seed: $seed"
        echo "Logging Prefix: $current_prefix"
        echo "------------------------------------------------------------"

        # Execute the training pipeline
        python train_baseline_classifiers.py \
            --logging_prefix "$current_prefix" \
            --architecture "$architecture" \
            --seed "$seed" \
            --subjects 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 \
            --val_frac 0.2 \
            --window_size "$window" \
            --overlap_frac 0.5 \
            --batch_size "$batch_size" \
            --lr "$lr" \
            --epochs "$epochs" \
            --ese "$ese" \
            --log_freq 20
            
    done
done