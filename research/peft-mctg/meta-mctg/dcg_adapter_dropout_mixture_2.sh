for dropout in 0.25 0.5 0.75
do
  python dcg_adapter.py \
    --num_train_epochs 10 \
    --dataset "Mixture" \
    --device_num 3 \
    --mode "Original" \
    --idx 0 \
    --batch_size 2 \
    --gradient_accumulation_steps 4 \
    --map_paths \
    --seed 42 \
    --test_seed 1 \
    --ignore_index 50256 \
    --use_adapter \
    --reduction_factor 32 \
    --adapter_activation "relu" \
    --adapter_dropout $dropout \
    --learning_rate 7.5e-5 \
    --adapter_ln
done