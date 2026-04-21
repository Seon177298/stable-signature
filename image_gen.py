# generate_images_from_ldm.py (FINAL, CORRECT BLUEPRINT VERSION)

import torch
import os
from tqdm import tqdm
from omegaconf import OmegaConf
import argparse
import sys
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

    print("Loading watermark weights into the VAE part of the model...")
    # PyTorch 2.6 defaults `weights_only=True`, which can break older Lightning-style checkpoints.
    # We first try the safe path, then fall back to full unpickling ONLY if the file is trusted.
    try:
        state_dict = torch.load(args.local_wm_decoder, map_location=device, weights_only=True)
    except Exception as e:
        print("[Warning] torch.load(weights_only=True) failed for local_wm_decoder.")
        print(f"          Error: {e}")
        print("          Retrying with weights_only=False. Use ONLY if this .pth is from a trusted source.")
        state_dict = torch.load(args.local_wm_decoder, map_location=device, weights_only=False)

    # Handle common checkpoint wrappers (e.g., pytorch-lightning)
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    # Strip common prefixes so keys match first_stage_model
    if isinstance(state_dict, dict):
        if any(k.startswith("model.") for k in state_dict.keys()):
            state_dict = {k.replace("model.", "", 1): v for k, v in state_dict.items()}
        if any(k.startswith("first_stage_model.") for k in state_dict.keys()):
            state_dict = {k.replace("first_stage_model.", "", 1): v for k, v in state_dict.items()}

    ldm_model.first_stage_model.load_state_dict(state_dict, strict=False)

    sampler_w = DDIMSampler(ldm_model, device=device)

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

    # Batched generation. We preserve per-image seeds by constructing x_T manually.
    step = max(1, int(args.batch_size))

    for batch_start in tqdm(range(args.start, args.end, step), desc="Generating Images with LDM"):
        batch_end = min(batch_start + step, args.end)
        idxs = list(range(batch_start, batch_end))
        batch_prompts = [prompts[i % len(prompts)] for i in idxs]

        # Build per-sample noise so results stay deterministic per index.
        noises = []
        for i in idxs:
            seed = i + args.gen_seed
            g = torch.Generator(device=device)
            g.manual_seed(seed)
            noises.append(torch.randn((1, *shape), generator=g, device=device))
        x_T = torch.cat(noises, dim=0)

        # Generate this outer batch fully, splitting into smaller chunks on OOM.
        chunk_start = 0
        max_bs = len(idxs)
        while chunk_start < len(idxs):
            remaining = len(idxs) - chunk_start
            cur_bs = min(max_bs, remaining)

            while True:
                try:
                    cur_prompts = batch_prompts[chunk_start:chunk_start + cur_bs]
                    cur_x_T = x_T[chunk_start:chunk_start + cur_bs]
                    cur_idxs = idxs[chunk_start:chunk_start + cur_bs]

                    with torch.no_grad():
                        uc = ldm_model.get_learned_conditioning([""] * cur_bs)
                        c = ldm_model.get_learned_conditioning(cur_prompts)

                        samples_w, _ = sampler_w.sample(
                            S=50,
                            conditioning=c,
                            batch_size=cur_bs,
                            shape=shape,
                            unconditional_conditioning=uc,
                            eta=0.0,
                            unconditional_guidance_scale=7.5,
                            x_T=cur_x_T,
                        )
                        x_samples_w = ldm_model.decode_first_stage(samples_w)
                        x_samples_w = torch.clamp((x_samples_w + 1.0) / 2.0, min=0.0, max=1.0)

                        for j, i in enumerate(cur_idxs):
                            img_w = 255. * x_samples_w[j].permute(1, 2, 0).cpu().numpy()
                            Image.fromarray(img_w.astype(np.uint8)).save(os.path.join(args.output_dir_w, f"{i:04d}.png"))

                    chunk_start += cur_bs
                    max_bs = max(max_bs, cur_bs)
                    break

                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and cur_bs > 1:
                        new_bs = max(1, cur_bs // 2)
                        print(f"[OOM] batch_size={cur_bs} too large on GPU {args.gpu}. Retrying with batch_size={new_bs}.")
                        torch.cuda.empty_cache()
                        cur_bs = new_bs
                        max_bs = min(max_bs, cur_bs)
                        continue
                    raise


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
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size for batched sampling.")

    parser.add_argument("--local_ldm_config", type=str, default="req/v2-inference.yaml")
    parser.add_argument("--local_ldm_ckpt", type=str, default="req/v2-1_512-ema-pruned.ckpt")

    parser.add_argument('--prompt_file', type=str, default='prompts.txt', help='Path to a text file with prompts.')
    parser.add_argument("--local_wm_decoder", type=str, default="sd2_decoder.pth")

    args = parser.parse_args()
    main(args)
