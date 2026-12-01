#!/bin/bash

seeds=(0 1 2)
architectures=("convlstm" "attend" "tinyhar" "sparseformer" "warpformer" "mtm")

for seed in "${seeds[@]}"; do
    for architecture in "${architectures[@]}"; do
        
        # 1. Set Global Default Hyperparameters
        window_size=125
        overlap_frac=0.5
        batch_size=128
        lr=0.001
        epochs=25
        ese=5
        
        # 2. Override values based on the specific architecture
        case "$architecture" in
            "convlstm")
                batch_size=128
                lr=0.001
                ;;
            "attend")
                batch_size=128
                lr=0.0005
                ;;
            "tinyhar")
                batch_size=128
                lr=0.005
                ;;
            "sparseformer")
                batch_size=128
                lr=0.001
                ;;
            "warpformer")
                batch_size=128
                lr=0.005
                ;;
            "mtm")
                batch_size=128
                lr=0.005
                ;;
        esac


        # 3. Print the execution parameters to the console for tracking
        echo "------------------------------------------------------------"
        echo "Running: $architecture | Seed: $seed"
        echo "Params: LR=$lr, Batch=$batch_size, Window=$window_size, Epochs=$epochs"
        echo "------------------------------------------------------------"

        # 4. Execute the experiment with dynamically assigned variables
        python train_baseline_classifiers.py \
            --logging_prefix BP_baseline_w125 \
            --architecture "$architecture" \
            --seed "$seed" \
            --subjects 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 \
            --val_frac 0.2 \
            --window_size "$window_size" \
            --overlap_frac "$overlap_frac" \
            --batch_size "$batch_size" \
            --lr "$lr" \
            --epochs "$epochs" \
            --ese "$ese" \
            --log_freq 20
            
    done
done