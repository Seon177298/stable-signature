# generate_fid_coco.py (FINAL VERSION FOR SWEEP)

import torch
import os
from tqdm import tqdm
from omegaconf import OmegaConf
import argparse
import sys
import numpy as np
from PIL import Image
import json

# 'src' 폴더가 경로에 포함되어야 합니다.
sys.path.append('src')
from utils_model import load_model_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from pytorch_fid.fid_score import calculate_fid_given_paths

def main(args):
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    # ==========================================
    # MODE 1: 이미지 생성 (Generation)
    # ==========================================
    if args.mode == 'gen':
        print(f'>>> [Generation Mode] Building LDM model...')
        config = OmegaConf.load(args.local_ldm_config)
        ldm_model = load_model_from_config(config, args.local_ldm_ckpt)
        ldm_model.to(device)

        # 워터마크 디코더 로드
        try:
            state_dict = torch.load(args.local_wm_decoder, map_location=device, weights_only=True)
        except Exception:
            state_dict = torch.load(args.local_wm_decoder, map_location=device, weights_only=False)

        if isinstance(state_dict, dict) and "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        if isinstance(state_dict, dict):
            if any(k.startswith("model.") for k in state_dict.keys()):
                state_dict = {k.replace("model.", "", 1): v for k, v in state_dict.items()}
            if any(k.startswith("first_stage_model.") for k in state_dict.keys()):
                state_dict = {k.replace("first_stage_model.", "", 1): v for k, v in state_dict.items()}

        ldm_model.first_stage_model.load_state_dict(state_dict, strict=False)
        sampler_w = DDIMSampler(ldm_model, device=device)

        # 데이터셋 로드
        try:
            with open(args.coco_json, 'r', encoding='utf-8') as f:
                dataset_json = json.load(f)
                annotations = dataset_json['annotations']
        except FileNotFoundError:
            print(f"Error: JSON file not found at '{args.coco_json}'")
            return

        os.makedirs(args.output_dir_w, exist_ok=True)

        shape = (4, args.image_length // 8, args.image_length // 8)
        step = max(1, int(args.batch_size))
        total_items = len(annotations)
        end_idx = min(args.end, total_items)

        for batch_start in tqdm(range(args.start, end_idx, step), desc=f"GPU {args.gpu} Generating"):
            batch_end = min(batch_start + step, end_idx)
            idxs = list(range(batch_start, batch_end))
            bs = len(idxs)

            batch_prompts = [annotations[i]['caption'] for i in idxs]

            # Seed 설정
            noises = []
            for i in idxs:
                seed = i + args.gen_seed
                g = torch.Generator(device=device)
                g.manual_seed(seed)
                noises.append(torch.randn((1, *shape), generator=g, device=device))
            x_T = torch.cat(noises, dim=0)

            cur_bs = bs
            while True:
                try:
                    with torch.no_grad():
                        uc = ldm_model.get_learned_conditioning([""] * cur_bs)
                        c = ldm_model.get_learned_conditioning(batch_prompts[:cur_bs])

                        samples_w, _ = sampler_w.sample(
                            S=50, conditioning=c, batch_size=cur_bs, shape=shape,
                            unconditional_conditioning=uc, eta=0.0,
                            unconditional_guidance_scale=7.5, x_T=x_T[:cur_bs]
                        )
                        x_samples_w = ldm_model.decode_first_stage(samples_w)
                        x_samples_w = torch.clamp((x_samples_w + 1.0) / 2.0, min=0.0, max=1.0)

                        for j, idx_real in enumerate(idxs[:cur_bs]):
                            img_w = 255. * x_samples_w[j].permute(1, 2, 0).cpu().numpy()
                            save_path = os.path.join(args.output_dir_w, f"{idx_real:04d}.png")
                            Image.fromarray(img_w.astype(np.uint8)).save(save_path)
                    break
                except RuntimeError as e:
                    if "out of memory" in str(e).lower() and cur_bs > 1:
                        torch.cuda.empty_cache()
                        cur_bs = max(1, cur_bs // 2)
                        continue
                    else:
                        raise e

    # ==========================================
    # MODE 2: FID 계산 (Evaluation)
    # ==========================================
    elif args.mode == 'eval':
        print(f">>> [Evaluation Mode] Calculating FID for Seed {args.gen_seed}...")

        try:
            num_cpus = len(os.sched_getaffinity(0))
        except AttributeError:
            num_cpus = os.cpu_count()
        num_workers = min(num_cpus, 8) if num_cpus is not None else 0

        if not os.path.exists(args.gt_path):
            print(f"Error: GT path '{args.gt_path}' not found.")
            # Bash 스크립트가 파싱 실패하도록 처리
            print("FINAL_FID: nan")
            return

        # FID 계산
        try:
            fid_value_w = calculate_fid_given_paths(
                [args.gt_path, args.output_dir_w],
                50, # batch size
                device,
                2048, # dims
                num_workers,
            )
        except Exception as e:
            print(f"FID Calculation Error: {e}")
            print("FINAL_FID: nan")
            return

        # 1. 파일에 누적 기록 (History Log)
        log_file = args.log_file
        os.makedirs(os.path.dirname(log_file), exist_ok=True)

        with open(log_file, 'a', encoding='utf-8') as f:
            # 포맷: seed : fid
            f.write(f"{args.gen_seed} : {fid_value_w:.6f}\n")

        print(f"Saved result to {log_file}")

        # 2. Bash 스크립트를 위한 표준 출력 (Standard Output)
        print(f"FINAL_FID: {fid_value_w:.6f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()

    # 모드 선택: gen(생성) 또는 eval(FID계산)
    parser.add_argument("--mode", type=str, choices=['gen', 'eval'], required=True)

    parser.add_argument("--start", default=0, type=int)
    parser.add_argument("--end", default=5000, type=int)
    parser.add_argument("--gen_seed", default=0, type=int)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--image_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)

    parser.add_argument("--coco_json", type=str, default="./fid_outputs/coco/meta_data.json")
    parser.add_argument("--output_dir_w", type=str, default="fid_outputs/coco/ss")
    parser.add_argument("--gt_path", type=str, default="fid_outputs/coco/ground_truth")

    # 로그 파일 경로 (eval 모드에서 사용)
    parser.add_argument("--log_file", type=str, default="fid_outputs/history.txt")

    parser.add_argument("--local_ldm_config", type=str, default="req/v2-inference.yaml")
    parser.add_argument("--local_ldm_ckpt", type=str, default="req/v2-1_512-ema-pruned.ckpt")
    parser.add_argument("--local_wm_decoder", type=str, default="sd2_decoder.pth")

    args = parser.parse_args()
    main(args)
