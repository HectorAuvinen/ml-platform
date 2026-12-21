model_name_or_path=gpt2-medium
num_train_epochs=10
dataset=Mixture
device_num=4


# Few shot
for idx in 0 1 2 3 4 5 6 7
do
    python dcg_adapter.py --model_name_or_path $model_name_or_path \
                   --num_train_epochs $num_train_epochs \
                   --dataset $dataset \
                   --device_num $device_num \
                   --batch_size 2 \
                   --gradient_accumulation_steps 4 \
                   --mode Few-Shot \
                   --idx ${idx} \
                   --num_sample_combs 2 \
                   --lambda_s 0.001 \
                   --seed 42 \
                   --test_seed 1 \
                   --map_paths \
                   --ignore_index 50256 \
                   --use_lora \
                   --lora_rank 64 \
                   --lora_alpha 32 \
                   --lora_dropout 0.0 \
                   --lora_target_modules q v 

done
