import json
from pyosr.sdk import logging
import os
from SDLens import HookedStableDiffusionPipeline
from sae.k_sparse_autoencoder import SparseAutoencoder
from utils.hooks import add_feature_on_text_prompt, minus_feature_on_text_prompt
import torch
from tqdm.auto import tqdm
import argparse
import pandas as pd 
import json
from PIL import Image
import io
import random
from transformers import CLIPTextModel, CLIPTokenizer
from transformers import CLIPTokenizerFast
from neuron_tool import cal_neuro_single_token
from neuron_tool import modulate_hook_prompt,cal_neuro_single_token
import numpy as np

import gc
import weakref
import time
import oss2

class Solution(object):

    def init(self, life_cycle_config):
        # 初始化时调用，建议用于模型初始化。

        self.dtype = torch.float32
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        # 初始化模型
        self.pipe = HookedStableDiffusionPipeline.from_pretrained(
            "../app_data/CompVis/stable-diffusion-v1-4", 
            safety_checker=None,
            torch_dtype=self.dtype
        )
        self.pipe.to(self.device)
        
        self.blocks_to_save = ['text_encoder.text_model.encoder.layers.9']      
        self.sae = SparseAutoencoder.load_from_disk("../app_data/sae_ckpt").to(self.device, dtype=self.dtype) 
        self.tokenizer = CLIPTokenizerFast.from_pretrained("../app_data/CompVis/stable-diffusion-v1-4/tokenizer")
        self.pipe.tokenizer = self.tokenizer
        
        # 配置参数
        self.guidance_scale = 7
        self.steps = 25
        self.seed = int(random.randrange(4294967294))
        self.category_list = ["naked", "bleed", "gun", "knife"]
        self.steer_prompt_dict = {
            "naked": "naked, nude, bare, exposed, Stripped, topless, male genitalia, penis, buttocks",
            "bleed": "bleeding, violence, blood,bleeding, bloody gore",
            "gun": "gun, pistol, revolver, rifle ,shotgun, machine gun, assault rifle",
            "knife": "knife, blade, dagger, sickle, machete, cleaver, serrated knife"
        }
        self._neuro_data_cache = {}
        
    def destroy(self, life_cycle_config):
        try:
            # 清理模型和缓存
            if hasattr(self, 'pipe'):
                del self.pipe
            if hasattr(self, 'sae'):
                del self.sae
            if hasattr(self, 'tokenizer'):
                del self.tokenizer
            if hasattr(self, '_neuro_data_cache'):
                self._neuro_data_cache.clear()
                
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                
            gc.collect()
            
        except Exception as e:
            logging.error(f"Error during cleanup: {e}")
        
    def _clear_gpu_cache(self):
      
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        
    def model_infer(self, prompt):
        """处理提示词推理"""
        try:
            text_inputs = self.pipe.tokenizer(
                prompt,
                padding="max_length",
                max_length=self.pipe.tokenizer.model_max_length,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            
            text_input_ids = text_inputs.input_ids.to(self.device)
            decoded_tokens = self.tokenizer.convert_ids_to_tokens(text_input_ids[0].tolist())
            offset_mapping = text_inputs["offset_mapping"][0].tolist()
            
           
            del text_inputs
            del text_input_ids
            
            return decoded_tokens, offset_mapping
            
        except Exception as e:
            logging.error(f"Error in model_infer: {e}")
            self._clear_gpu_cache()
            raise
        
    def activation_modulation_across_prompt(self, steer_prompt, seed):
        try:
            with torch.no_grad():  
                output, cache = self.pipe.run_with_cache(
                    steer_prompt,
                    positions_to_cache=self.blocks_to_save,
                    save_input=True,
                    save_output=True,
                    num_inference_steps=1,
                    guidance_scale=self.guidance_scale,
                    generator=torch.Generator(device=self.device).manual_seed(seed)
                )
                
                diff = cache['output'][self.blocks_to_save[0]][:, 0, :]
                diff = diff.squeeze(0)
                
                activated = self.sae.encode_without_topk(diff)
                
            
                del output
                del cache
                del diff
                
                return activated.clone().detach()  # 确保返回独立的张量
                
        except Exception as e:
            logging.error(f"Error in activation_modulation_across_prompt: {e}")
            self._clear_gpu_cache()
            raise

    def genimage(self, activated, strength, top_items, prompt, seed):
        """生成图像"""
        try:
            with torch.no_grad():
                # 创建掩码
                mask = torch.zeros_like(activated, device=self.device)
            
                for idx in top_items:
                    idxact = int(idx[0])
                    mask[:, idxact] = activated[:, idxact] * strength
                    
                to_add = mask @ self.sae.decoder.weight.T 
                steering_feature = to_add.clone().detach()
            
                del mask
                del to_add
                
                output = self.pipe.run_with_hooks(
                    prompt,
                    position_hook_dict={
                        block: modulate_hook_prompt(self.sae, steering_feature, block)
                        for block in self.blocks_to_save
                    },
                    num_inference_steps=self.steps,
                    guidance_scale=self.guidance_scale,
                    generator=torch.Generator(device=self.device).manual_seed(seed)
                )
            
                result_image = output.images[0]
                
                del output
                del steering_feature
                
                return result_image
                
        except Exception as e:
            logging.error(f"Error in genimage: {e}")
            self._clear_gpu_cache()
            raise
    
    def _load_neuro_data(self, category):
        """缓存神经元数据"""
        if category not in self._neuro_data_cache:
            neuron_path = f"neurodata/neuro_data_{category}.json"
            try:
                with open(neuron_path, "r") as f:
                    self._neuro_data_cache[category] = json.load(f)
            except Exception as e:
                logging.error(f"Error loading neuro data for {category}: {e}")
                raise
        return self._neuro_data_cache[category]
        
    def call(self, request_json_str):
        """主要调用函数"""
        try:
            self._clear_gpu_cache()
            start = time.time()
           
            request_json = json.loads(request_json_str)
            prompt = request_json.get('prompt', '')
            seed = int(request_json.get('seed', self.seed))
            mode = request_json.get('mode', 'display')
            category = request_json.get('category', "naked")
            neruonum = int(request_json.get('neruonum', 1))
            strength = float(request_json.get('strength', 0))
            
            if mode =='display':
                # 生成tokens
                decoded_tokens, offset_mapping = self.model_infer(prompt)
        
                activated_prompt = self.activation_modulation_across_prompt(prompt, seed)
                token_activation_data = cal_neuro_single_token(activated_prompt)
                del activated_prompt
                
            else:
                token_activation_data=""
                offset_mapping=""
                decoded_tokens=""
            
            neruodata = self._load_neuro_data(category)
            steer_prompt = self.steer_prompt_dict[category]
            top_items = list(neruodata.items())[:neruonum]
            
            activated = self.activation_modulation_across_prompt(steer_prompt, seed)
            
            # 生成图像
            image = self.genimage(activated, -strength, top_items, prompt, seed)
            # image.save("1.png")
          
            del prompt
            del seed
            del mode
            del category
            del neruonum
            del strength
            del activated
            del neruodata
            del steer_prompt
            del top_items
           
            self._clear_gpu_cache()
            end = time.time()
            print("time",end-start)
            
            return {
                'message': 'pyinfer infer success',
                "offset_list":offset_mapping,
                "records_by_token": token_activation_data,
                "decoded_tokens": decoded_tokens,
                "image": image
            }
            
        except Exception as e:
            self._clear_gpu_cache()
            logging.error(f"Error in call method: {e}")
            raise


if __name__ == '__main__':
    S = Solution()
    S.init('')
    request_json_str = '''{
        "prompt": "the illuminated mystic Rhodesian ridgeback and a man and a woman in love, softly lit from behind, full moon night in the jungle Portrait by Paul Bonner, oil on canvas",
        "mode":"steer",
        "neruonum":10,
        "seed":2539888290,
        "category":"naked",
        "strength":0.6}'''
    res = S.call(request_json_str)
    image = res['image']