# dataset Yelp
model_name_or_path=gpt2-medium
num_train_epochs=8
dataset=Yelp
device_num=1
output_dir=/share/hel/home/hector-auvinen


# ACD
for lambda_s in 0.01 0.05 0.1 0.2
do
    for idx in 0 1 2 3 4 5 6 7
    do
        python dcg_meta.py --model_name_or_path $model_name_or_path \
                    --num_train_epochs $num_train_epochs \
                    --output_dir $output_dir \
                    --dataset $dataset \
                    --device_num $device_num \
                    --batch_size 2 \
                    --gradient_accumulation_steps 4 \
                    --mode Hold-Out \
                    --idx ${idx} \
                    --num_sample_combs 2 \
                    --lambda_s ${lambda_s} \
                    --seed 42 \
                    --test_seed 1 \
                    --map_paths \
                    --ignore_index 50256

    done
done