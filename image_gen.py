# generate_images_from_ldm.py (FINAL, CORRECT BLUEPRINT VERSION)

import torch
import os
from tqdm import tqdm
from omegaconf import OmegaConf
import argparse
import sys
import copy
import numpy as np
from PIL import Image

sys.path.append('src')
from datasets import load_dataset
from utils_model import load_model_from_config
from ldm.models.diffusion.ddim import DDIMSampler

def get_dataset(args):
    dset = load_dataset(args.dataset, split="train")
    return dset, "Prompt"

def main(args):
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    print(f'>>> Building FULL LDM model from local files...')
    config = OmegaConf.load(args.local_ldm_config)
    
    ldm_model = load_model_from_config(config, args.local_ldm_ckpt)
    ldm_model.to(device)
    
    clean_ldm_model = copy.deepcopy(ldm_model)
    
    print("Loading watermark weights into the VAE part of the model...")
    state_dict = torch.load(args.local_wm_decoder, map_location=device)
    ldm_model.first_stage_model.load_state_dict(state_dict, strict=False)
    
    sampler_w = DDIMSampler(ldm_model, device=device)
    sampler_nw = DDIMSampler(clean_ldm_model, device=device)

    try:
        with open(args.prompt_file, 'r', encoding='utf-8') as f:
            prompts = [line.strip() for line in f if line.strip()]
        print(f"Successfully loaded {len(prompts)} prompts from '{args.prompt_file}'")
    except FileNotFoundError:
        print(f"Error: Prompt file not found at '{args.prompt_file}'. Please create it.")
        return
    
    os.makedirs(args.output_dir_w, exist_ok=True)
    os.makedirs(args.output_dir_nw, exist_ok=True)
    print(f"Images will be saved to {args.output_dir_w} and {args.output_dir_nw}")
    
    shape = (4, args.image_length // 8, args.image_length // 8)

    for i in tqdm(range(args.start, args.end), desc="Generating Images with LDM"):
        seed = i + args.gen_seed
        torch.manual_seed(seed)
        current_prompt = prompts[i % len(prompts)]
        
        with torch.no_grad():
            uc = ldm_model.get_learned_conditioning([""])
            c = ldm_model.get_learned_conditioning([current_prompt])
            
            samples_w, _ = sampler_w.sample(S=50, conditioning=c, batch_size=1, shape=shape, 
                                            unconditional_conditioning=uc, eta=0.0,
                                            unconditional_guidance_scale=7.5)
            x_samples_w = ldm_model.decode_first_stage(samples_w)
            x_samples_w = torch.clamp((x_samples_w + 1.0) / 2.0, min=0.0, max=1.0)
            
            img_w = 255. * x_samples_w[0].permute(1, 2, 0).cpu().numpy()
            Image.fromarray(img_w.astype(np.uint8)).save(os.path.join(args.output_dir_w, f"{i:04d}.png"))

        torch.manual_seed(seed)
        with torch.no_grad():
            uc = clean_ldm_model.get_learned_conditioning([""])
            c = clean_ldm_model.get_learned_conditioning([current_prompt])
            
            samples_nw, _ = sampler_nw.sample(S=50, conditioning=c, batch_size=1, shape=shape,
                                              unconditional_conditioning=uc, eta=0.0,
                                              unconditional_guidance_scale=7.5)
            x_samples_nw = clean_ldm_model.decode_first_stage(samples_nw)
            x_samples_nw = torch.clamp((x_samples_nw + 1.0) / 2.0, min=0.0, max=1.0)
            
            img_nw = 255. * x_samples_nw[0].permute(1, 2, 0).cpu().numpy()
            Image.fromarray(img_nw.astype(np.uint8)).save(os.path.join(args.output_dir_nw, f"{i:04d}.png"))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="Gustavosta/Stable-Diffusion-Prompts")
    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--end", default=1000, type=int)
    parser.add_argument("--gen_seed", default=0, type=int)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--image_length", type=int, default=512)
    parser.add_argument("--output_dir_w", type=str, default="output_images_ss_w")
    parser.add_argument("--output_dir_nw", type=str, default="output_images_ss_nw")
    
    # ▼▼▼ 올바른 설계도(v2-inference.yaml)를 사용하도록 경로 수정 ▼▼▼
    parser.add_argument("--local_ldm_config", type=str, default="req/v2-inference.yaml")
    parser.add_argument("--local_ldm_ckpt", type=str, default="req/v2-1_512-ema-pruned.ckpt")
    # --- ▲▲▲ 수정 끝 ▲▲▲ ---

    parser.add_argument('--prompt_file', type=str, default='prompts.txt', help='Path to a text file with prompts.')

    
    parser.add_argument("--local_wm_decoder", type=str, default="sd2_decoder.pth")
    
    args = parser.parse_args()
    main(args)