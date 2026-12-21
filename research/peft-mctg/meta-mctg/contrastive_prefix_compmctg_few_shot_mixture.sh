# dataset Fyelp
# Original
model_name_or_path=gpt2-medium
num_train_epochs=10
dataset=Mixture
device_num=3


# Few shot
for idx in 0 1 2 3 4 5 6 7
do
    python contrastive_prefix_meta.py --model_name_or_path $model_name_or_path \
                   --num_train_epochs $num_train_epochs \
                   --dataset $dataset \
                   --device_num $device_num \
                   --output_dir "../ckpt" \
                   --output_data_dir "../test_data" \
                   --unseen_combs_path "../data/Mixture/unseen.jsonl" \
                   --dataset_path "../data/Mixture/gen.jsonl" \
                   --batch_size 2 \
                   --gradient_accumulation_steps 4 \
                   --mode Few-Shot \
                   --idx ${idx} \
                   --num_sample_combs 2 \
                   --lambda_s 0.001 \
                   --seed 42 \
                   --test_seed 1 \
                   --map_dict_path "../data/map_dict.json"

done
