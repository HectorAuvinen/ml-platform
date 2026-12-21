model_name_or_path=gpt2-medium
num_train_epochs=10
dataset=Yelp
device_num=3


# Few shot
for idx in 0 1 2 3 4 5 6 7
do
    python dcg_adapter.py --model_name_or_path $model_name_or_path \
                   --num_train_epochs $num_train_epochs \
                   --dataset $dataset \
                   --device_num $device_num \
                   --batch_size 8 \
                   --gradient_accumulation_steps 1 \
                   --mode Few-Shot \
                   --idx ${idx} \
                   --num_sample_combs 2 \
                   --lambda_s 0.001 \
                   --seed 42 \
                   --test_seed 1 \
                   --map_paths \
                   --ignore_index 50256 \
                   --use_adapter \
                   --reduction_factor 32 \
                   --adapter_activation relu \
                   --adapter_dropout 0.75 \
                   --learning_rate 7.5e-5
                   

done
