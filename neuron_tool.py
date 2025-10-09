import os
from SDLens import HookedStableDiffusionPipeline
from sae.k_sparse_autoencoder import SparseAutoencoder
from utils.hooks import add_feature_on_text_prompt, do_nothing, minus_feature_on_text_prompt
import torch
from tqdm.auto import tqdm
import argparse
import pandas as pd 
import json
from PIL import Image
import io
import random

import numpy as np
from typing import List, Tuple
# from scipy.interpolate import interp1d
# from quantile_utils import approximate_quantile,QUANTILE_KEYS

import torch
import numpy as np
# from scipy.interpolate import interp1d

def quantile_normalize_positive(
    activated: torch.Tensor,
    eps=1e-8,
    clip_min: float = 0.0,
    clip_max: float = 1.0,
    power: float = 2.5,  
    method: str = "power"  #
) -> torch.Tensor:
    """
    对 activated 中 >0.02 的值进行分位数归一化到 [0,1]，大值区分度更大
    
    Args:
        activated: (77, 3072), 输入张量
        eps: 数值稳定性
        clip_min/max: 可选裁剪范围
        power: 幂次，>1时大值区分度更大，<1时小值区分度更大
        method: 映射方法 ["power", "exp", "sigmoid", "sqrt"]
    
    Returns:
        torch.Tensor: (77, 3072), 分位数归一化后结果
    """
    result = activated.clone()
    device = result.device
    
    positive_mask = result > 0.02
    if not positive_mask.any():
        return torch.zeros_like(result)
    
    positive_vals = result[positive_mask]  # 一维张量
    n_vals = len(positive_vals)
    
    sorted_vals, sort_indices = torch.sort(positive_vals)
    ranks = torch.arange(n_vals, device=device, dtype=torch.float32) + 1  # 1-based rank
 
    linear_quantiles = ranks / n_vals

    if method == "power":
        quantiles = linear_quantiles ** power
        
    elif method == "exp":
        quantiles = (torch.exp(power * linear_quantiles) - 1) / (torch.exp(torch.tensor(power)) - 1)
        
    elif method == "sigmoid":
        x = (linear_quantiles - 0.5) * 2 * power  # 映射到[-power, power]
        sigmoid_vals = torch.sigmoid(x)
        quantiles = (sigmoid_vals - torch.sigmoid(-torch.tensor(power))) / \
                   (torch.sigmoid(torch.tensor(power)) - torch.sigmoid(-torch.tensor(power)))
                   
    elif method == "sqrt":
        quantiles = linear_quantiles ** (1.0 / power)
        
    else:
        quantiles = linear_quantiles
    normalized_vals = torch.empty_like(positive_vals)
    normalized_vals[sort_indices] = quantiles  
    
    result[positive_mask] = normalized_vals
    result[~positive_mask] = 0.0  # 非正值设为 0
 
    result = result.clamp(clip_min, clip_max)
    return result
    
def cal_neuro_single_token(activated):
  
    activated_prompt_normalized = quantile_normalize_positive(activated)
    topk_values, topk_indices = activated_prompt_normalized.topk(k=10, dim=1)
 
    token_activation_data = {}
    for token_idx in range(77):
        top_features = []
        for i in range(10):
            feat_idx = topk_indices[token_idx, i].item()
            value = topk_values[token_idx, i].item()
            top_features.append(
                {str(feat_idx): round(value, 4)})
        # token_activation_data.append({
        #     "token_id": token_idx,
        #     "top_features": top_features
        # })
        token_activation_data[str(token_idx)] = top_features
    
    return token_activation_data

def token_to_word_indices_with_offset(tokens, offset_mapping):
    """
    使用 offset_mapping 将 tokens 映射为 words（合并 subwords）
    
    Args:
        tokens (List[str]): token list（如 tokenizer.convert_ids_to_tokens 的结果）
        offset_mapping (List[Tuple[int, int]]): 每个 token 的字符起始和结束位置，如 tokenizer(..., return_offsets_mapping=True)
    
    Returns:
        word_indices (List[int or None]): 每个 token 对应的 word index
        word_list (List[str]): 合并后的 word 列表
    """
    from collections import defaultdict

    word_list = []
    word_indices = []
    current_word_start = 0

    prev_end = -1

    for idx, (start, end) in enumerate(offset_mapping):
        if start == 0 and end == 0:
            word_indices.append(None)
            continue
        if start != prev_end:
            word_list.append("")
            current_word_start = start
        word_list[-1] += tokens[idx]
        word_indices.append(len(word_list) - 1)
        prev_end = end

    return word_indices, word_list

def get_top_k_features_per_word(word_activations, word_list, top_k=10):
    topk_dict = {}
    for i, word in enumerate(word_list):
        activations = word_activations[i]  # shape: (3072,)
        top_values, top_indices = activations.topk(top_k)
        topk_dict[word] = list(zip(top_indices.tolist(), top_values.tolist()))
    return topk_dict
        
def cal_neuro_single_word(token_activations,token,offset_mapping):    
    import numpy as np
    from collections import defaultdict
    word_indices, word_list = token_to_word_indices_with_offset(token, offset_mapping)

    dim = token_activations.shape[1]
    num_words = len(word_list)
    device = token_activations.device

    word_activations = torch.zeros((num_words, dim), device=device)
    word_count = torch.zeros(num_words, device=device)
    
    for token_idx, word_idx in enumerate(word_indices):
        if word_idx is None:
            continue
        word_activations[word_idx] += token_activations[token_idx]
        word_count[word_idx] += 1
    word_activations = word_activations / word_count.unsqueeze(1)

    word_to_topk = get_top_k_features_per_word(word_activations, word_list,top_k=10)

    word_activation_data=[]
    for word, topk in word_to_topk.items():
        # print(f"\nWord: '{word}'")
        top_features=[]
        for feature_idx, activation in topk:
            # print(f"  Feature {feature_idx} | Activation: {activation:.4f}")
            top_features.append({
                "neuron_idx": feature_idx,
                "activation": round(activation, 4)
            })
        word_activation_data.append({
            "word": word,
            "top_features": top_features
        })
    return word_activation_data
    
def modulate_hook_prompt(sae, steering_feature, block):
    call_counter = {"count": 0}
    
    def hook_function(*args, **kwargs):
        call_counter["count"] += 1
        if call_counter["count"] == 1:
            return add_feature_on_text_prompt(sae,steering_feature, *args, **kwargs)
        else:
            return minus_feature_on_text_prompt(sae,steering_feature,*args, **kwargs)

    return hook_function
 