#!/bin/bash

seeds=(0 1 2)
architectures=("sparseformer")

for seed in "${seeds[@]}"; do
    for architecture in "${architectures[@]}"; do
        
        # 1. Set Global Default Hyperparameters
        aggregation_window=10
        batch_size=128
        lr=0.001
        epochs=25
        ese=5
        
        # 2. Override values based on the specific architecture
        case "$architecture" in
            "sparseformer")
                batch_size=128
                lr=0.001
                ;;
        esac

        # 3. Print the execution parameters to the console for tracking
        echo "------------------------------------------------------------"
        echo "Running: $architecture | Seed: $seed"
        echo "Params: LR=$lr, Batch=$batch_size, Window=$window_size, Epochs=$epochs"
        echo "------------------------------------------------------------"

        # 4. Execute the experiment with dynamically assigned variables
        python train_sparse_classifiers.py \
            --logging_prefix sparseformer_baseline_w250 \
            --architecture "$architecture" \
            --seed "$seed" \
            --subjects 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 \
            --val_frac 0.1 \
            --batch_size "$batch_size" \
            --lr "$lr" \
            --epochs "$epochs" \
            --ese "$ese" \
            --log_freq 20 \
            --aggregation_window "$aggregation_window"
            
    done
done