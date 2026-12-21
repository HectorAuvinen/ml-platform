# dataset Yelp
model_name_or_path=gpt2-medium
num_train_epochs=8
dataset=Yelp
device_num=6


# ACD
for idx in 0 1 2 3 4 5 6 7 8 9
do
    python dcg_meta.py --model_name_or_path $model_name_or_path \
                   --num_train_epochs $num_train_epochs \
                   --dataset $dataset \
                   --device_num $device_num \
                   --batch_size 8 \
                   --gradient_accumulation_steps 1 \
                   --mode ACD \
                   --idx ${idx} \
                   --num_sample_combs 2 \
                   --lambda_s 0.001 \
                   --seed 42 \
                   --test_seed 1 \
                   --map_paths \
                   --ignore_index 50256

done