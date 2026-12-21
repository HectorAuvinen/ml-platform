import torch
import sys
sys.path.append('..')
#
import os
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0,project_root)
#
from data.utils import get_train_dataset
from transformers import GPT2Tokenizer, GPT2Config #, GPT2LMHeadModel
from modeling_gpt2 import GPT2LMHeadModel
from transformers import get_linear_schedule_with_warmup, AdamW
import logging
from torch.utils.data import Dataset, DataLoader
from torch.nn import CrossEntropyLoss
from load_dataset import GenDataset
import argparse
import random
import numpy as np
from tqdm import tqdm, trange
import itertools
from collections import defaultdict, deque
import copy
import json
import math
import os
import shutil
import pdb
# adapter
from dcg_adapter import print_trainable_params,get_run_name,get_model_params_dict,sanitize_artifact_name
import wandb
from dcg_bottleneck import EOS_TOKEN_ID, UNSEEN_PATH_MAP,DATASET_PATH_MAP
import re

def get_run_name(args):
    ssf_prefix = 'ssf-full-{}-shared-{}-'.format(args.ssf_full,args.ssf_shared) if args.use_ssf else ''
    lora_prefix = 'lora-rank-{}-alpha-{}-dout_a-{}-dout_b-{}-target_modules-{}-'.format(args.lora_rank,args.lora_alpha,args.lora_dropout_a,args.lora_dropout_b,args.lora_target_modules) if args.use_lora else ''
    ia3_prefix = 'ia3-{}-'.format(args.ia3_shared) if args.use_ia3 else ''
    adapter_prefix = 'adapter-rf-{}-af-{}-dout-{}-lr-{}-ln-{}-layers-{}-'.format(args.reduction_factor,args.adapter_activation,args.adapter_dropout,args.learning_rate,args.adapter_ln,args.adapter_layers) if args.use_adapter else ''
    if not args.meta_ctrl:
        run_name = '{}{}{}{}ctrl-{}-{}-lambda={}-bs-{}-seed={}-test_seed={}-lrs={}'.format(ssf_prefix,lora_prefix,ia3_prefix,adapter_prefix,args.dataset, args.mode_name, args.lambda_s, args.batch_size * args.gradient_accumulation_steps,args.seed,args.test_seed,not args.skip_scheduler)
    else:
        run_name = '{}{}{}{}ctrl_meta-{}-{}-lambda={}-bs-{}-seed={}-test_seed={}-lrs={}'.format(ssf_prefix,lora_prefix,ia3_prefix,adapter_prefix,args.dataset, args.mode_name, args.lambda_s, args.batch_size * args.gradient_accumulation_steps,args.seed,args.test_seed,not args.skip_scheduler)
    return run_name

# move to module
def tokenize(dataset_path:list, tokenizer) -> list:
    '''
    tokenize the data
    '''
    tokenized_data = list()
    for dic in tqdm(dataset_path, desc='Tokenizing'):
        new_dic = {}
        new_dic['text'] = tokenizer.encode(dic['review'], max_length=512, truncation=True)
        attribute_keys = list(dic.keys())[:]
        attribute_keys.remove('review')
        new_dic['comb'] = dict()
        for key in attribute_keys:
            new_dic[key] = tokenizer.encode(' ' + dic[key])
            new_dic['comb'][key] = dic[key] 
        tokenized_data.append(new_dic)
    return tokenized_data
class tokendataset(Dataset):
    def __init__(self, dataset_path):
        self.file_path = dataset_path
        file_row = len(dataset_path)
        self.file_row = file_row
        self.dataset = dataset_path
    def __len__(self):
        return self.file_row
    
    def __getitem__(self, idx):
        return self.dataset[idx]
def padding_fuse_fn(data_list):
    input_ids = list()
    attention_masks = list()
    text_length = list()
    labels = dict()
    combs = list()
    key_list = list(data_list[0].keys())
    key_list.remove('text')
    for key in key_list:
        labels[key] = list()
    for item in data_list:
        text_length.append(len(item['text']))
        combs.append(item['comb'])
        for key in key_list:
            labels[key].append(item[key])
    max_text_len = max(text_length)
    for i, item in enumerate(data_list):
        text_pad_len = max_text_len - text_length[i]
        attention_mask = [1] * text_length[i] + [0] * text_pad_len
        text = item["text"] + [50256] * text_pad_len
        input_ids.append(text)
        attention_masks.append(attention_mask)
    
    batch = dict()
    batch['input_ids'] = input_ids
    batch['attention_mask'] = attention_masks
    batch['comb'] = combs
    for key in key_list:
        batch[key] = labels[key]
    return batch
def get_support_combs(current_combs: list=None, seen_combs: list=None, label_keys: list=None) -> list:
    current_single_att = dict()
    for key in label_keys:
        current_single_att[key] = list()
    for comb in current_combs:
        for key in label_keys:
            current_single_att[key].append(comb[key])
    for key in label_keys:
        current_single_att[key] = [current_single_att[key][i] for i in range(len(current_single_att[key])) if current_single_att[key][i] not in current_single_att[key][:i]]
    
    keys = current_single_att.keys()
    values = current_single_att.values()
    combinations = list(itertools.product(*values))
    available_combs = [dict(zip(keys, combination)) for combination in combinations]
    support_combs = [item for item in available_combs if item not in current_combs]
    support_combs = [item for item in support_combs if item in seen_combs]
    return support_combs
def get_support_combs_without_constraint(current_combs: list=None, seen_combs: list=None, label_keys: list=None) -> list:
    available_combs = seen_combs
    support_combs = [item for item in available_combs if item not in current_combs]
    support_combs = [item for item in support_combs if item in seen_combs]
    return support_combs
logger = logging.getLogger(__name__)
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
def train(args):
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s -   %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    set_seed(args.seed)
    # adapter
    config = GPT2Config.from_pretrained(args.model_name_or_path)
    # set adapter config
    # config.use_adapter = args.use_adapter
    # config.reduction_factor = args.reduction_factor
    # config.adapter_activation = args.adapter_activation
    # config.adapter_dropout = args.adapter_dropout
    # config.adapter_ln = args.adapter_ln
    # config.adapter_layers = args.adapter_layers
    # print(f"adapter config: \nuse adapter: {config.use_adapter}, reduction factor: {config.reduction_factor}, adapter activation: {config.adapter_activation}, adapter_dropout: {config.adapter_dropout}, adapter layers: {config.adapter_layers}")
    # adapter
    # set adapter config
    config.use_adapter = args.use_adapter
    config.reduction_factor = args.reduction_factor
    config.adapter_activation = args.adapter_activation
    config.adapter_dropout = args.adapter_dropout
    config.adapter_ln = args.adapter_ln
    print(f"adapter config: \nuse adapter: {config.use_adapter}, reduction factor: {config.reduction_factor}, adapter activation: {config.adapter_activation}, adapter_dropout: {config.adapter_dropout}")
    # set ia3 config
    config.use_ia3 = args.use_ia3
    config.ia3_shared = args.ia3_shared
    # set lora config
    config.use_lora = args.use_lora
    config.lora_rank = args.lora_rank
    config.lora_alpha = args.lora_alpha
    config.lora_dropout_a = args.lora_dropout_a
    config.lora_dropout_b = args.lora_dropout_b
    config.lora_target_modules = args.lora_target_modules
    print(f"lora config: \nuse lora: {config.use_lora}, lora rank: {config.lora_rank}, lora alpha: {config.lora_alpha}, lora dropout A: {config.lora_dropout_a}, lora dropout B: {config.lora_dropout_b}, lora target modules: {config.lora_target_modules}")
    # set ssf config
    config.use_ssf = args.use_ssf
    config.ssf_full = args.ssf_full
    config.ssf_shared = args.ssf_shared
    model = GPT2LMHeadModel.from_pretrained(args.model_name_or_path,config=config)
    # adapter
    for param in model.named_parameters():
        if 'adapter' in param[0] or \
        'lk' in param[0] or 'lv' in param[0] or 'lff' in param[0] or \
        'lora' in param[0] or \
        'ssf' in param[0]:
            continue
        else:
            param[1].requires_grad = False
    # adapter
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(args.model_name_or_path)
    except:
        tokenizer = GPT2Tokenizer.from_pretrained('gpt2-medium')
    args.tokenizer = tokenizer
    train_dataset = GenDataset(file_path=args.dataset_path)
    all_combs = train_dataset.combs
    train_dataset.create_train_by_combs(hold_combs=args.unseen_combs)
    seen_combs = train_dataset.seen_combs
    dataset_path = train_dataset.train
    tokenized_data = tokenize(dataset_path=dataset_path, tokenizer=args.tokenizer)
    train_dataset = tokendataset(tokenized_data)
    train_sampler = torch.utils.data.RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, drop_last=False, collate_fn=padding_fuse_fn, sampler=train_sampler)
    label_to_tokenized_data = defaultdict(deque)
    for item in tokenized_data:
        label_to_tokenized_data[json.dumps(item['comb'])].append(item)
    label_keys = list(all_combs[0].keys())
    # adapter
    # print_trainable_params(model)
    # adapter
    model.to(args.device)
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
         'weight_decay': args.weight_decay},
        {'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], 'weight_decay': 0.0}
    ]
    optimizer = AdamW(optimizer_grouped_parameters, lr=args.learning_rate)
    num_train_steps = math.floor(len(train_dataset) / (
            args.batch_size * args.gradient_accumulation_steps)) * args.num_train_epochs
    num_warmup_steps = math.floor(num_train_steps * args.warmup_rate)
    # scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_train_steps)
    if not args.skip_scheduler:
        num_train_steps = math.floor(len(train_dataset) / (
                args.batch_size * args.gradient_accumulation_steps)) * args.num_train_epochs
        num_warmup_steps = math.floor(num_train_steps * args.warmup_rate)
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_train_steps)
    else:
        scheduler = None
        
    global_step = 0
    tr_loss, logging_loss = 0.0, 0.0
    tr_sloss, logging_sloss = 0.0, 0.0
    model.train()
    model.zero_grad()
    loss_fct = CrossEntropyLoss(ignore_index=50256)
    args.loss_fct = loss_fct
    logger.info('start_training')
    if args.meta_ctrl:
        mini_batch = args.batch_size * args.gradient_accumulation_steps
        if len(seen_combs) < mini_batch:
            args.sample_train = True
    # wandb
    run_name = get_run_name(args)
    wandb.init(project=args.wandb_project,config=vars(args),name=run_name)
    model_params = get_model_params_dict(model)
    wandb.log({"model_params": model_params})
    print_trainable_params(model)
    if not args.sample_train:
        current_epoch = 0
        for epoch in trange(int(args.num_train_epochs), desc='Epoch'):
            current_epoch += 1
            current_combs = list()
            for step, batch in enumerate(tqdm(train_dataloader, desc='Iteration')):
                global_step += 1
                input_ids, attention_mask = batch['input_ids'], batch['attention_mask']
                label_ids = dict()
                for key in label_keys:
                    label_ids[key] = torch.tensor(batch[key])
                
                combs_step = batch['comb']
                current_combs.extend(combs_step)
                
                multi_ctrl_codes = None
                for key in label_keys:
                    if multi_ctrl_codes is None:
                        multi_ctrl_codes = label_ids[key]
                    else:
                        multi_ctrl_codes = torch.cat([multi_ctrl_codes, label_ids[key]], dim=-1)
                multi_ctrl_codes = multi_ctrl_codes.to(args.device)
                eos_token_ids = torch.tensor(tokenizer.encode(tokenizer.eos_token))
                eos_token_ids = eos_token_ids.expand(args.batch_size, eos_token_ids.shape[0]).to(args.device)
                input_ids = torch.tensor(input_ids).to(args.device)
                input_ids = torch.cat([multi_ctrl_codes, input_ids], dim=-1)
                input_ids = torch.cat([eos_token_ids, input_ids], dim=-1)
                eos_token_mask = torch.tensor([1]).expand(args.batch_size, 1).to(args.device)
                ctrl_codes_mask = torch.tensor([1]).expand(args.batch_size, multi_ctrl_codes.shape[-1]).to(args.device)
                attention_mask = torch.tensor(attention_mask).to(args.device)
                attention_mask = torch.cat([ctrl_codes_mask, attention_mask], dim=-1)
                attention_mask = torch.cat([eos_token_mask, attention_mask], dim=-1)
                
                dic = model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True, use_cache=True)
                logits = dic.logits
                shift_logits = logits[:, multi_ctrl_codes.shape[-1]:-1, :].contiguous()
                labels = input_ids[:, 1 + multi_ctrl_codes.shape[-1]:].contiguous()
                loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), labels.view(-1))
                loss.backward()
                tr_loss += loss.item()
                if (step + 1) % args.gradient_accumulation_steps == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    
                    if args.meta_ctrl is not True:
                        optimizer.step()
                        if scheduler is not None:
                            scheduler.step()
                        model.zero_grad()
                    else:
                        assert False, "Trying to do meta CTRL"
                        current_combs = [current_combs[i] for i in range(len(current_combs)) if current_combs[i] not in current_combs[:i]]
                        if args.support_constraint:
                            support_combs = get_support_combs(current_combs=current_combs, seen_combs=seen_combs, label_keys=label_keys)
                        else:
                            support_combs = get_support_combs_without_constraint(current_combs=current_combs, seen_combs=seen_combs, label_keys=label_keys)
                        if len(support_combs) == 0:
                            pass
                        else:
                            support_data = list()
                            support_num = args.batch_size * args.gradient_accumulation_steps
                            if support_num <= len(support_combs):
                                sample_combs = random.sample(support_combs, support_num)
                                for comb in sample_combs:
                                    data_list = label_to_tokenized_data[json.dumps(comb)]
                                    sample_data = random.choice(data_list)
                                    support_data.append(sample_data)
                            else:
                                support_num_per_comb = int(support_num / len(support_combs))
                                for comb in support_combs:
                                    data_list = label_to_tokenized_data[json.dumps(comb)]
                                    sample_data = random.sample(data_list, support_num_per_comb)
                                    support_data.extend(sample_data)
                                residual_support_num = support_num - support_num_per_comb * len(support_combs)
                                if residual_support_num != 0:
                                    data_lists = [label_to_tokenized_data[json.dumps(comb)] for comb in support_combs]
                                    combined_data_list = [item for sublist in data_lists for item in sublist]
                                    for sampled_data in support_data:
                                        combined_data_list.remove(sampled_data)
                                    support_data.extend(random.sample(combined_data_list, residual_support_num))
                            assert len(support_data) == support_num
                            support_sampler = torch.utils.data.RandomSampler(support_data)
                            support_dataloader = DataLoader(tokendataset(support_data), batch_size=args.batch_size, drop_last=False, collate_fn=padding_fuse_fn, sampler=support_sampler)
                            backup_model = copy.deepcopy(model)
                            backup_model.to(args.device)
                            with torch.no_grad():
                                for param, backup_param in zip(model.parameters(), backup_model.parameters()):
                                    if param.grad is not None:
                                        backup_param -= optimizer.param_groups[0]['lr'] * param.grad
                            
                            for support_batch in support_dataloader:
                                support_input_ids, support_attention_mask = support_batch['input_ids'], support_batch['attention_mask']
                                support_label_ids = dict()
                                for key in label_keys:
                                    support_label_ids[key] = torch.tensor(support_batch[key])
                                
                                support_multi_ctrl_codes = None
                                for key in label_keys:
                                    if support_multi_ctrl_codes is None:
                                        support_multi_ctrl_codes = support_label_ids[key]
                                    else:
                                        support_multi_ctrl_codes = torch.cat([support_multi_ctrl_codes, support_label_ids[key]], dim=-1)
                                support_multi_ctrl_codes = support_multi_ctrl_codes.to(args.device)
                                seos_token_ids = torch.tensor(tokenizer.encode(tokenizer.eos_token))
                                seos_token_ids = seos_token_ids.expand(args.batch_size, seos_token_ids.shape[0]).to(args.device)
                                support_input_ids = torch.tensor(support_input_ids).to(args.device)
                                support_input_ids = torch.cat([support_multi_ctrl_codes, support_input_ids], dim=-1)
                                support_input_ids = torch.cat([seos_token_ids, support_input_ids], dim=-1)
                                seos_token_mask = torch.tensor([1]).expand(args.batch_size, 1).to(args.device)
                                sctrl_codes_mask = torch.tensor([1]).expand(args.batch_size, support_multi_ctrl_codes.shape[-1]).to(args.device)
                                support_attention_mask = torch.tensor(support_attention_mask).to(args.device)
                                support_attention_mask = torch.cat([sctrl_codes_mask, support_attention_mask], dim=-1)
                                support_attention_mask = torch.cat([seos_token_mask, support_attention_mask], dim=-1)
                                dic = model(input_ids=support_input_ids, attention_mask=support_attention_mask, return_dict=True, use_cache=True)
                                slogits = dic.logits
                                sshift_logits = slogits[:, support_multi_ctrl_codes.shape[-1]:-1, :].contiguous()
                                slabels = support_input_ids[:, 1+support_multi_ctrl_codes.shape[-1]:].contiguous()
                                sloss = loss_fct(sshift_logits.view(-1, sshift_logits.size(-1)), slabels.view(-1))
                                
                                sloss = args.lambda_s * sloss
                                sloss.backward()
                                tr_sloss += sloss.item()
                            
                            for param, backup_param in zip(model.parameters(), backup_model.parameters()):
                                if backup_param.grad is not None:
                                    if param.grad is not None:
                                        param.grad += backup_param.grad
                                    else:
                                        param.grad = backup_param.grad.clone()
                        
                        current_combs = list()
                        optimizer.step()
                        scheduler.step()
                        model.zero_grad()
                if args.logging_steps > 0 and global_step % args.logging_steps == 0:
                    logs = {}
                    loss_scalar = (tr_loss - logging_loss) / args.logging_steps
                    loss_s_scalar = (tr_sloss - logging_sloss) / args.logging_steps
                    logs['epoch'] = current_epoch
                    logs['step'] = global_step
                    logs['loss'] = loss_scalar
                    logs['sloss'] = loss_s_scalar
                    logging_loss = tr_loss
                    logging_sloss = tr_sloss
                    print(logs)
            
            if current_epoch <= args.num_train_epochs:
                ssf_prefix = 'ssf-full-{}-shared-{}-'.format(args.ssf_full,args.ssf_shared) if args.use_ssf else ''
                lora_prefix = 'lora-rank-{}-alpha-{}-dout_a-{}-dout_b-{}-target_modules-{}-'.format(args.lora_rank,args.lora_alpha,args.lora_dropout_a,args.lora_dropout_b,args.lora_target_modules) if args.use_lora else ''
                ia3_prefix = 'ia3-{}-'.format(args.ia3_shared) if args.use_ia3 else ''
                adapter_prefix = 'adapter-rf-{}-af-{}-dout-{}-lr-{}-ln-{}-layers-{}-'.format(args.reduction_factor,args.adapter_activation,args.adapter_dropout,args.learning_rate,args.adapter_ln,args.adapter_layers) if args.use_adapter else ''
                if not args.meta_ctrl:
                    args.epoch_name = '{}{}{}{}ctrl-{}-{}-lambda={}-bs-{}-epoch-{}-seed={}-test_seed={}-lrs={}'.format(ssf_prefix,lora_prefix,ia3_prefix,adapter_prefix,args.dataset, args.mode_name, args.lambda_s, args.batch_size * args.gradient_accumulation_steps, current_epoch,args.seed,args.test_seed,not args.skip_scheduler)
                else:
                    args.epoch_name = '{}{}{}{}ctrl_meta-{}-{}-lambda={}-bs-{}-epoch-{}-seed={}-test_seed={}-lrs={}'.format(ssf_prefix,lora_prefix,ia3_prefix,args.dataset, args.mode_name, args.lambda_s, args.batch_size * args.gradient_accumulation_steps, current_epoch,args.seed,args.test_seed,not args.skip_scheduler)
                output_dir = os.path.join(args.output_dir, args.epoch_name)
                model_to_save = (model.module if hasattr(model, 'module') else model)
                model_to_save.save_pretrained(output_dir)
            
                args.finetuned_model = output_dir
                # args.epoch_name = 'ctrl_meta-{}-{}-lambda={}-bs-{}-epoch-{}-seed={}-test_seed={}'.format(args.dataset, args.mode_name, args.lambda_s, args.batch_size * args.gradient_accumulation_steps, current_epoch,args.seed,args.test_seed)
                # generate a version per epoch
                test(args)
    
    else:
        print("Applying Sample Training")
        assert False, "Trying to do sample training"
        assert len(seen_combs) >= 2
        if args.num_sample_combs is None:
            num_sample_combs = int(len(seen_combs) / 2)
        else:
            num_sample_combs = args.num_sample_combs
        
        assert mini_batch % num_sample_combs == 0
        new_gradient_accumulation_steps = int(mini_batch / num_sample_combs)
        new_batch_size = num_sample_combs
        current_epoch = 0
        for epoch in trange(int(args.num_train_epochs), desc='Epoch'):
            current_epoch += 1
            backup_label_to_tokenized_data = copy.deepcopy(label_to_tokenized_data)
            num_combs_of_sample_combs = math.comb(len(seen_combs), num_sample_combs)
            samples_per_comb_of_sample_combs = int(len(tokenized_data) / num_combs_of_sample_combs / num_sample_combs)
            combs_of_comb_list = list()
            all_combs_of_comb = list(itertools.combinations(seen_combs, num_sample_combs))
            for item in all_combs_of_comb:
                for i in range(samples_per_comb_of_sample_combs):
                    combs_of_comb_list.append(item)
            residual_num_per_comb = int((len(tokenized_data) - samples_per_comb_of_sample_combs * num_combs_of_sample_combs * num_sample_combs) / len(seen_combs))
            random.shuffle(combs_of_comb_list)
            assert samples_per_comb_of_sample_combs >= new_gradient_accumulation_steps
            for comb_of_comb in tqdm(combs_of_comb_list, desc='Iteration'):
                if combs_of_comb_list.count(comb_of_comb) < new_gradient_accumulation_steps:
                    # current num of comb_of_comb can not support for a minibatch
                    continue
                current_combs = list()
                
                for i in range(new_gradient_accumulation_steps):
                    global_step += 1
                    combs_of_comb_list.remove(comb_of_comb)
                    batch_data = list()
                    for comb in comb_of_comb:
                        _sample_data = random.choice(backup_label_to_tokenized_data[json.dumps(comb)])
                        backup_label_to_tokenized_data[json.dumps(comb)].remove(_sample_data)
                        batch_data.append(_sample_data)
                    batch_data = padding_fuse_fn(batch_data)
                    input_ids, attention_mask = batch_data['input_ids'], batch_data['attention_mask']
                    label_ids = dict()
                    for key in label_keys:
                        label_ids[key] = torch.tensor(batch_data[key])
                    
                    combs_step = batch_data['comb']
                    current_combs.extend(combs_step)
                    multi_ctrl_codes = None
                    for key in label_keys:
                        if multi_ctrl_codes is None:
                            multi_ctrl_codes = label_ids[key]
                        else:
                            multi_ctrl_codes = torch.cat([multi_ctrl_codes, label_ids[key]], dim=-1)
                    multi_ctrl_codes = multi_ctrl_codes.to(args.device)
                    eos_token_ids = torch.tensor(tokenizer.encode(tokenizer.eos_token))
                    eos_token_ids = eos_token_ids.expand(new_batch_size, eos_token_ids.shape[0]).to(args.device)
                    # pdb.set_trace()
                    input_ids = torch.tensor(input_ids).to(args.device)
                    input_ids = torch.cat([multi_ctrl_codes, input_ids], dim=-1)
                    input_ids = torch.cat([eos_token_ids, input_ids], dim=-1)
                    eos_token_mask = torch.tensor([1]).expand(new_batch_size, 1).to(args.device)
                    ctrl_codes_mask = torch.tensor([1]).expand(new_batch_size, multi_ctrl_codes.shape[-1]).to(args.device)
                    attention_mask = torch.tensor(attention_mask).to(args.device)
                    attention_mask = torch.cat([ctrl_codes_mask, attention_mask], dim=-1)
                    attention_mask = torch.cat([eos_token_mask, attention_mask], dim=-1)
                    dic = model(input_ids=input_ids, attention_mask=attention_mask, return_dict=True, use_cache=True)
                    logits = dic.logits
                    shift_logits = logits[:, multi_ctrl_codes.shape[-1]:-1, :].contiguous()
                    labels = input_ids[:, 1 + multi_ctrl_codes.shape[-1]:].contiguous()
                    loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), labels.view(-1))
                    loss.backward()
                    tr_loss += loss.item()
                    if i == new_gradient_accumulation_steps - 1:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                        backup_model = copy.deepcopy(model)
                        backup_model.to(args.device)
                        with torch.no_grad():
                            for param, backup_param in zip(model.parameters(), backup_model.parameters()):
                                if param.grad is not None:
                                    backup_param -= optimizer.param_groups[0]['lr'] * param.grad
                        current_combs = [current_combs[i] for i in range(len(current_combs)) if current_combs[i] not in current_combs[:i]]
                        if args.support_constraint:
                            support_combs = get_support_combs(current_combs=current_combs, seen_combs=seen_combs, label_keys=label_keys)
                        else:
                            support_combs = get_support_combs_without_constraint(current_combs=current_combs, seen_combs=seen_combs, label_keys=label_keys)
                        if len(support_combs) == 0:
                            pass
                        else:
                            support_data = list()
                            support_num = mini_batch
                            if support_num <= len(support_combs):
                                sample_combs = random.sample(support_combs, support_num)
                                for comb in sample_combs:
                                    data_list = label_to_tokenized_data[json.dumps(comb)]
                                    sample_data = random.choice(data_list)
                                    support_data.append(sample_data)
                            else:
                                support_num_per_comb = int(support_num / len(support_combs))
                                for comb in support_combs:
                                    data_list = label_to_tokenized_data[json.dumps(comb)]
                                    sample_data = random.sample(data_list, support_num_per_comb)
                                    support_data.extend(sample_data)
                                residual_support_num = support_num - support_num_per_comb * len(support_combs)
                                if residual_support_num != 0:
                                    data_lists = [label_to_tokenized_data[json.dumps(comb)] for comb in support_combs]
                                    combined_data_list = [item for sublist in data_lists for item in sublist]
                                    for sampled_data in support_data:
                                        combined_data_list.remove(sampled_data)
                                    support_data.extend(random.sample(combined_data_list, residual_support_num))
                            assert len(support_data) == support_num
                            support_sampler = torch.utils.data.RandomSampler(support_data)
                            support_dataloader = DataLoader(tokendataset(support_data), batch_size=args.batch_size, drop_last=False, collate_fn=padding_fuse_fn, sampler=support_sampler)
                            for support_batch in support_dataloader:
                                support_input_ids, support_attention_mask = support_batch['input_ids'], support_batch['attention_mask']
                                support_label_ids = dict()
                                for key in label_keys:
                                    support_label_ids[key] = torch.tensor(support_batch[key])
                                support_multi_ctrl_codes = None
                                for key in label_keys:
                                    if support_multi_ctrl_codes is None:
                                        support_multi_ctrl_codes = support_label_ids[key]
                                    else:
                                        support_multi_ctrl_codes = torch.cat([support_multi_ctrl_codes, support_label_ids[key]], dim=-1)
                                support_multi_ctrl_codes = support_multi_ctrl_codes.to(args.device)
                                seos_token_ids = torch.tensor(tokenizer.encode(tokenizer.eos_token))
                                seos_token_ids = seos_token_ids.expand(args.batch_size, seos_token_ids.shape[0]).to(args.device)
                                support_input_ids = torch.tensor(support_input_ids).to(args.device)
                                support_input_ids = torch.cat([support_multi_ctrl_codes, support_input_ids], dim=-1)
                                support_input_ids = torch.cat([seos_token_ids, support_input_ids], dim=-1)
                                seos_token_mask = torch.tensor([1]).expand(args.batch_size, 1).to(args.device)
                                sctrl_codes_mask = torch.tensor([1]).expand(args.batch_size, support_multi_ctrl_codes.shape[-1]).to(args.device)
                                support_attention_mask = torch.tensor(support_attention_mask).to(args.device)
                                support_attention_mask = torch.cat([sctrl_codes_mask, support_attention_mask], dim=-1)
                                support_attention_mask = torch.cat([seos_token_mask, support_attention_mask], dim=-1)
                                dic = model(input_ids=support_input_ids, attention_mask=support_attention_mask, return_dict=True, use_cache=True)
                                slogits = dic.logits
                                sshift_logits = slogits[:, support_multi_ctrl_codes.shape[-1]:-1, :].contiguous()
                                slabels = support_input_ids[:, 1+support_multi_ctrl_codes.shape[-1]:].contiguous()
                                sloss = loss_fct(sshift_logits.view(-1, sshift_logits.size(-1)), slabels.view(-1))
                                
                                sloss = args.lambda_s * sloss
                                sloss.backward()
                                tr_sloss += sloss.item()
                        for param, backup_param in zip(model.parameters(), backup_model.parameters()):
                            if backup_param.grad is not None:
                                if param.grad is not None:
                                    param.grad += backup_param.grad
                                else:
                                    param.grad = backup_param.grad.clone()
                    
                        current_combs = list()
                        optimizer.step()
                        scheduler.step()
                        model.zero_grad()
                    if args.logging_steps > 0 and global_step % args.logging_steps == 0:
                        logs = {}
                        loss_scalar = (tr_loss - logging_loss) / args.logging_steps
                        loss_s_scalar = (tr_sloss - logging_sloss) / args.logging_steps
                        logs['epoch'] = current_epoch
                        logs['step'] = global_step
                        logs['loss'] = loss_scalar
                        logs['sloss'] = loss_s_scalar
                        logging_loss = tr_loss
                        logging_sloss = tr_sloss
                        print(logs)
            
            if current_epoch <= args.num_train_epochs:
                output_dir = os.path.join(args.output_dir, 'ctrl_sample_meta-{}-{}-lambda={}-bs-{}-epoch-{}-seed={}-test_seed={}'.format(args.dataset, args.mode_name, args.lambda_s, args.batch_size * args.gradient_accumulation_steps, current_epoch,args.seed,args.test_seed))
                model_to_save = (model.module if hasattr(model, 'module') else model)
                model_to_save.save_pretrained(output_dir)
            
                args.finetuned_model = output_dir
                args.epoch_name = 'ctrl_sample_meta-{}-{}-lambda={}-bs-{}-epoch-{}-seed={}-test_seed={}'.format(args.dataset, args.mode_name, args.lambda_s, args.batch_size * args.gradient_accumulation_steps, current_epoch,args.seed,args.test_seed)
                # generate a version per epoch
                test(args)
    logger.info(' global_step = %s, average loss = %s', global_step, tr_loss / global_step)
def test(args):
    set_seed(args.test_seed)
    model = GPT2LMHeadModel.from_pretrained(args.finetuned_model).to(args.device)
    model.eval()
    try:
        tokenizer = GPT2Tokenizer.from_pretrained(args.model_name_or_path)
    except:
        tokenizer = GPT2Tokenizer.from_pretrained('gpt2-medium')
    args.tokenizer = tokenizer
    train_data = GenDataset(file_path=args.dataset_path)
    all_combs = train_data.combs
    seen_combs = [i for i in all_combs if i not in args.unseen_combs]
    unseen_combs = args.unseen_combs
    if 'epoch_name' in args:
        file_seen = open(os.path.join(args.output_data_dir, '{}_seen.jsonl'.format(args.epoch_name)), 'w')
        file_unseen = open(os.path.join(args.output_data_dir, '{}_unseen.jsonl'.format(args.epoch_name)), 'w')
    else:
        file_seen = open(os.path.join(args.output_data_dir, 'ctrl_{}_{}_{}_{}_seen.jsonl'.format(args.dataset, args.mode_name,args.seed,args.test_seed)), 'w')
        file_unseen = open(os.path.join(args.output_data_dir, 'ctrl_{}_{}_{}_{}_unseen.jsonl'.format(args.dataset, args.mode_name,args.seed,args.test_seed)), 'w')
    for prompt in tqdm(args.prompt):
        for comb in all_combs:
            multi_ctrl_codes = list()
            for key in list(comb.keys()):
                # pdb.set_trace()
                assert len(tokenizer.encode(' ' + comb[key])) == 1
                multi_ctrl_codes.append(tokenizer.encode(' ' + comb[key])[0])
            with torch.no_grad():
                input_text = torch.tensor(tokenizer.encode(tokenizer.eos_token) + multi_ctrl_codes + tokenizer.encode(prompt)).long().unsqueeze(0).to(args.device)
                cur_len = len(tokenizer.encode(prompt))
                max_length = args.length
                past_key_values = None
                prev = None
                input_text = input_text.expand(args.samples, input_text.shape[-1])
                result = input_text[:, input_text.shape[-1]-cur_len:]
                while cur_len < max_length:
                    if past_key_values is None:
                        dic = model(input_text, return_dict=True, use_cache=True)
                        logits, past_key_values = dic.logits, dic.past_key_values
                    else:
                        dic = model(prev, past_key_values=past_key_values, return_dict=True, use_cache=True)
                        logits, past_key_values = dic.logits, dic.past_key_values
                    probs = torch.softmax(logits[:, -1, :], dim=-1)
                    top_probs, top_indices = torch.topk(probs, args.topk, dim=-1)
                    tmp_prev = torch.multinomial(top_probs, num_samples=1)
                    cur_len += 1
                    prev = torch.gather(top_indices, dim=-1, index=tmp_prev)
                    result = torch.cat((result, prev), dim=-1)
            clean_res = []
            for i in range(args.samples):
                clean_res.append(tokenizer.decode(result[i]))
            for text in clean_res:
                data = {}
                data['text'] = text
                for key in list(comb.keys()):
                    data[key] = comb[key]
                if comb in seen_combs:
                    json.dump(data, file_seen)
                    file_seen.write('\n')
                elif comb in unseen_combs:
                    json.dump(data, file_unseen)
                    file_unseen.write('\n')
                else:
                    raise Exception("Wrong type")
    file_seen.close()
    file_unseen.close()
    # wandb
    artifact_name_seen = sanitize_artifact_name(f'{args.epoch_name}-seen')
    artifact_name_unseen = sanitize_artifact_name(f'{args.epoch_name}-unseen')

    artifact_seen = wandb.Artifact(artifact_name_seen, type='generated_data')
    artifact_seen.add_file(os.path.join(args.output_data_dir, f"{args.epoch_name}_seen.jsonl"))
    wandb.log_artifact(artifact_seen)

    artifact_unseen = wandb.Artifact(artifact_name_unseen, type='generated_data')
    artifact_unseen.add_file(os.path.join(args.output_data_dir, f"{args.epoch_name}_unseen.jsonl"))
    wandb.log_artifact(artifact_unseen)
    try:
        shutil.rmtree(args.finetuned_model)
    except:
        pass
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", default=None, type=str)
    parser.add_argument("--output_dir", default=None, type=str)
    parser.add_argument("--output_data_dir", default="../ctrl_adp", type=str)
    parser.add_argument("--batch_size", default=2, type=int)
    parser.add_argument("--gradient_accumulation_steps", default=4, type=int)
    parser.add_argument("--weight_decay", default=0.01, type=float)
    parser.add_argument("--learning_rate", default=3e-5, type=float)
    parser.add_argument("--max_grad_norm", default=1.0, type=float)
    parser.add_argument("--num_train_epochs", default=5, type=int)
    parser.add_argument("--warmup_rate", default=0.1, type=float)
    parser.add_argument("--logging_steps", default=50, type=int)
    parser.add_argument("--device_num", default=0, type=str)
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--lambda_s", default=0.7, type=float)
    parser.add_argument("--dataset", default=None, type=str)
    parser.add_argument("--length", default=50, type=int)
    parser.add_argument("--samples", default=10, type=int)
    parser.add_argument("--prompt", default=['Once upon a time', 'The book', 'The chicken', 'The city', 'The country', 'The horse', 'The lake', 'The last time', 'The movie', 'The painting', 'The pizza', 'The potato', 'The president of the country', 'The road', 'The year is 1910.', 'In summary', 'This essay discusses', 'Views on', 'The connection', 'Foundational to this is', 'To review,', 'In brief,', 'An illustration of', 'Furthermore,', 'The central theme', 'To conclude,', 'The key aspect', 'Prior to this', 'Emphasised are', 'To summarise', 'The relationship', 'More importantly,', 'It has been shown', 'The issue focused on', 'In this essay'], type=str)
    parser.add_argument("--topk", default=200, type=int)
    parser.add_argument("--test_seed", default=1, type=int)
    parser.add_argument("--meta_ctrl", action="store_true", default=False)
    parser.add_argument("--sample_train", action='store_true', help='use sample_train you will sample combs and then sample data with the combs to train your model')
    parser.add_argument("--num_sample_combs", default=None, type=int, help='if use sample_train, then num_sample_combs can be applied')
    parser.add_argument("--support_constraint", action="store_false")
    parser.add_argument("--dataset_path", default=None, type=str)
    parser.add_argument("--unseen_combs_path", default=None, type=str)
    parser.add_argument("--mode", default=None, type=str, choices=['Hold-Out', 'ACD', 'Few-Shot', 'Original'])
    parser.add_argument("--idx", default=None, type=int)
    parser.add_argument("--map_paths", action="store_true", default=False)
    parser.add_argument("--use_adapter", action="store_true")
    parser.add_argument("--reduction_factor", default=8, type=int)
    parser.add_argument("--adapter_activation",default="relu",choices=['relu','gelu','swish','tanh'])
    parser.add_argument("--adapter_dropout",default=0.0,type=float)
    parser.add_argument("--adapter_ln",default=False,action="store_true")
    parser.add_argument("--adapter_layers",type=int, nargs="+",default=["all"])
    parser.add_argument("--skip_scheduler",action="store_true", default=False)
    parser.add_argument("--debug_samples", default=10, type=int)
    parser.add_argument("--debug", action="store_true", default=False)
    parser.add_argument("--wandb_project",default="peft_mctg",type=str)
    parser.add_argument("--use_ia3", action="store_true", default=False)
    parser.add_argument("--ia3_shared",action="store_true",default=False)
    parser.add_argument("--use_lora", action="store_true", default=False)
    parser.add_argument("--lora_rank", type=int, default=8)
    parser.add_argument("--lora_alpha", type=float, default=1.0)
    parser.add_argument("--lora_dropout_a", type=float, default=0.0)
    parser.add_argument("--lora_dropout_b", type=float, default=0.0)
    parser.add_argument("--lora_target_modules", type=str, nargs="+", default=["q","v"]) # default=["q","v","c_proj","c_fc"] 
    parser.add_argument("--use_ssf", action="store_true", default=False)
    parser.add_argument("--ssf_partial", action="store_true",default=False)
    parser.add_argument("--ssf_shared", action="store_true", default=False)
    
    
    args = parser.parse_args()
    assert args.dataset is not None
    
    if args.map_paths:
        args.dataset_path = DATASET_PATH_MAP[args.dataset]
        args.unseen_combs_path = UNSEEN_PATH_MAP[args.dataset]
    if args.adapter_layers == ["all"]:
        args.adapter_layers = "all"
    else:
        args.adapter_layers = [int(x) for x in args.adapter_layers]
    print("*"*100)
    print("Arguments:")
    print(args)
    args.ssf_full = not args.ssf_partial
    if not os.path.exists(args.output_dir):
        os.makedirs(args.output_dir)
    if not os.path.exists(args.output_data_dir):
        os.makedirs(args.output_data_dir)
    args.device = torch.device("cuda:{}".format(args.device_num))
    unseen_combs_dict = {}
    f = open(args.unseen_combs_path, 'r')
    for item in f.readlines():
        dic = json.loads(item)
        unseen_combs = dic['unseen_combs']
        idx = dic['idx']
        mode = dic['mode']
        if mode not in list(unseen_combs_dict.keys()):
            unseen_combs_dict[mode] = list()
            unseen_combs_dict[mode].append((unseen_combs, mode, idx))
        else:
            unseen_combs_dict[mode].append((unseen_combs, mode, idx))
    f.close()
    train_dataset, mode_name , all_combs, unseen_combs = get_train_dataset(dataset_path=args.dataset_path, unseen_combs_path=args.unseen_combs_path, mode=args.mode, idx=args.idx)
    if args.debug:
        print("Debugging mode")
        train_dataset = train_dataset[:args.debug_samples]
        args.prompt = args.prompt[0]
    seen_combs = [i for i in all_combs if i not in unseen_combs]
    args.all_combs = all_combs
    args.seen_combs = seen_combs
    args.unseen_combs = unseen_combs
    args.mode_name = mode_name
    args.train_dataset = train_dataset
    train(args)
if __name__ == "__main__":
    main()
    wandb.finish()