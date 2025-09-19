# run_eval_stable_signature_extended.py (Final Completed Version)

import argparse
import json
import os
import tqdm
from PIL import Image, ImageFilter
import numpy as np
import pandas as pd
import torch
from torchvision import transforms
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from pytorch_fid.fid_score import InceptionV3, calculate_frechet_distance, compute_statistics_of_path
import open_clip
from sklearn.metrics import roc_curve
import random

from pathlib import Path


# --- Stable Signature 유틸리티 함수 임포트 ---
import sys
sys.path.append('src')
from datasets import load_dataset

# --- Helper function to set seeds for reproducibility ---
def set_random_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

def cached_fid(path1, path2, batch_size=32, device='cuda:0', dims=2048, num_workers=10):
    for p in [path1, path2]:
        if not os.path.exists(p):
            raise RuntimeError('Invalid path: %s' % p)
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block_idx]).to(device)
    # cache path2
    storage_path = Path.home() / f'.cache/torch/fid/{path2.replace("/", "_")}'
    if (storage_path / 'm.pt').exists():
        m2 = torch.load(storage_path / 'm.pt')
        s2 = torch.load(storage_path / 's.pt')
    else:
        storage_path.mkdir(parents=True)
        m2, s2 = compute_statistics_of_path(str(path2), model, batch_size, dims, device, num_workers)
        torch.save(m2, storage_path / 'm.pt')
        torch.save(s2, storage_path / 's.pt')
    m1, s1 = compute_statistics_of_path(str(path1), model, batch_size, dims, device, num_workers)    
    fid_value = calculate_frechet_distance(m1, s1, m2, s2)
    return fid_value

# --- ▼▼▼ 제공해주신 image_distortion 함수 ▼▼▼ ---
def image_distortion(img1, seed, num_bits, args):
    if args.r_degree is not None:
        img1 = transforms.RandomRotation((args.r_degree, args.r_degree))(img1)

    if args.jpeg_ratio is not None:
        pid = os.getpid()
        tmp_filename = f"tmp_{pid}_{args.jpeg_ratio}_pq_{num_bits}.jpg"
        img1.save(tmp_filename, quality=int(args.jpeg_ratio))
        img1 = Image.open(tmp_filename)
        os.remove(tmp_filename)

    if args.crop_scale is not None and args.crop_ratio is not None:
        set_random_seed(seed)
        img1 = transforms.RandomResizedCrop(
            img1.size, scale=(args.crop_scale, args.crop_scale), ratio=(args.crop_ratio, args.crop_ratio)
        )(img1)
        
    if args.gaussian_blur_r is not None:
        img1 = img1.filter(ImageFilter.GaussianBlur(radius=args.gaussian_blur_r))

    if args.gaussian_std is not None:
        img_np = np.array(img1).astype(np.float32)
        g_noise = np.random.normal(0, args.gaussian_std * 255, img_np.shape)
        img_np = np.clip(img_np + g_noise, 0, 255).astype(np.uint8)
        img1 = Image.fromarray(img_np)

    if args.brightness_factor is not None:
        # brightness factor must be non-negative
        jitter_factor = max(0, args.brightness_factor)
        img1 = transforms.ColorJitter(brightness=jitter_factor)(img1)

    if args.resize_ratio is not None:
        set_random_seed(seed)
        original_size = img1.size
        new_size = (int(original_size[0] * args.resize_ratio), int(original_size[1] * args.resize_ratio))
        img1 = transforms.Resize(new_size)(img1)
        # For evaluation, resize it back to original size for the decoder
        img1 = transforms.Resize(original_size)(img1)

    if args.sp_prob is not None:
        img_np = np.array(img1)
        prob_salt_pepper = args.sp_prob / 2.0
        mask = np.random.rand(*img_np.shape[:2])
        img_np[mask < prob_salt_pepper] = 0      # Pepper noise
        img_np[mask > (1 - prob_salt_pepper)] = 255  # Salt noise
        img1 = Image.fromarray(img_np)

    return img1
# --- ▲▲▲ image_distortion 함수 끝 ▲▲▲ ---


# --- 단일 이미지에 대한 Bit Accuracy 계산 함수 ---
@torch.no_grad()
def get_bit_acc_for_single_image(pil_image, msg_decoder, key, device):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img_tensor = transform(pil_image).unsqueeze(0).to(device)
    
    decoded = msg_decoder(img_tensor)
    diff = (~torch.logical_xor(decoded > 0, key.unsqueeze(0) > 0))
    bit_acc = torch.sum(diff, dim=-1) / diff.shape[-1]
    return bit_acc.item()


# --- CLIP Score 계산 모듈 ---
@torch.no_grad()
def get_clip_score(image, text, clip_model, clip_preprocess, clip_tokenizer, device):
    image_processed = clip_preprocess(image).unsqueeze(0).to(device)
    text_tokenized = clip_tokenizer([text]).to(device)
    image_features = clip_model.encode_image(image_processed)
    text_features = clip_model.encode_text(text_tokenized)
    image_features /= image_features.norm(dim=-1, keepdim=True)
    text_features /= text_features.norm(dim=-1, keepdim=True)
    return (text_features @ image_features.T * 100.0).cpu().item()

# --- Hugging Face 데이터셋 로더 ---
def get_dataset(args):
    dset = load_dataset(args.dataset, split="train")
    return dset, "Prompt"

def main(params):
    device = torch.device(f"cuda:{params.gpu}" if torch.cuda.is_available() else "cpu")
    
    os.makedirs(params.output_dir, exist_ok=True)
    txt_log_path = os.path.join(params.output_dir, 'evaluation_summary.txt')
    if os.path.exists(txt_log_path):
        os.remove(txt_log_path)

    # --- 모델 및 데이터 로드 ---
    clip_model, _, clip_preprocess = open_clip.create_model_and_transforms('ViT-g-14', pretrained='laion2b_s12b_b42k')
    clip_model.to(device).eval()
    clip_tokenizer = open_clip.get_tokenizer('ViT-g-14')
    dataset, prompt_key = get_dataset(params)

    print('>>> Building hidden decoder from local file...')
    msg_decoder = torch.jit.load(params.msg_decoder_path).to(device).eval()
    key = torch.tensor([k == '1' for k in params.key_str]).to(device)

    attacks_to_run = {
        'no_distortion': {},
        'rotation': {'r_degree': 75.0},
        'jpeg': {'jpeg_ratio': 25.0},
        'crop': {'crop_scale': 0.5, 'crop_ratio': 0.5},
        'gaussian_blur': {'gaussian_blur_r': 5.0},
        'gaussian_noise': {'gaussian_std': 0.2},
        'brightness': {'brightness_factor': 2.0},
        'resize': {'resize_ratio': 0.5},
        'salt_pepper': {'sp_prob': 0.2},
    }

    print('>>> Starting main evaluation loop...')
    filenames = sorted([f for f in os.listdir(params.img_dir_w) if f.endswith('.png')])
    if params.num_imgs is not None:
        filenames = filenames[:params.num_imgs]
    
    all_metrics_list = []
    for i, filename in enumerate(tqdm.tqdm(filenames, desc="Evaluating Images")):
        pil_img_nw = Image.open(os.path.join(params.img_dir_nw, filename))
        pil_img_w_clean = Image.open(os.path.join(params.img_dir_w, filename))
        prompt = dataset[i][prompt_key]
        
        metrics = {
            'filename': filename,
            'clip_score_nw': get_clip_score(pil_img_nw, prompt, clip_model, clip_preprocess, clip_tokenizer, device),
            'clip_score_w': get_clip_score(pil_img_w_clean, prompt, clip_model, clip_preprocess, clip_tokenizer, device),
        }

        for attack_name, attack_params in attacks_to_run.items():
            attack_args = argparse.Namespace(
                r_degree=None, jpeg_ratio=None, crop_scale=None, crop_ratio=None, 
                gaussian_blur_r=None, gaussian_std=None, brightness_factor=None, 
                resize_ratio=None, sp_prob=None
            )
            for param, value in attack_params.items():
                setattr(attack_args, param, value)

            distorted_img = image_distortion(pil_img_w_clean.copy(), seed=i, num_bits=48, args=attack_args)
            bit_acc = get_bit_acc_for_single_image(distorted_img, msg_decoder, key, device)
            metrics[f'bit_acc_{attack_name}'] = bit_acc
        
        all_metrics_list.append(metrics)

    df_results = pd.DataFrame(all_metrics_list)

    # --- ▼▼▼ 각 왜곡(Distortion)별 TPR@1%FPR 계산 로직 ▼▼▼ ---
    print('\n>>> Computing TPR @ 1% FPR for each distortion...')
    tpr_results = {}
    for attack_name, attack_params in tqdm.tqdm(attacks_to_run.items(), desc="Calculating TPRs"):
        attack_args = argparse.Namespace(
            r_degree=None, jpeg_ratio=None, crop_scale=None, crop_ratio=None, 
            gaussian_blur_r=None, gaussian_std=None, brightness_factor=None, 
            resize_ratio=None, sp_prob=None
        )
        for param, value in attack_params.items():
            setattr(attack_args, param, value)
            
        y_score_neg_distorted = []
        for i, filename in enumerate(filenames):
            pil_img_nw = Image.open(os.path.join(params.img_dir_nw, filename))
            distorted_img_nw = image_distortion(pil_img_nw.copy(), seed=i, num_bits=48, args=attack_args)
            bit_acc_neg = get_bit_acc_for_single_image(distorted_img_nw, msg_decoder, key, device)
            y_score_neg_distorted.append(bit_acc_neg)
            
        y_score_pos = df_results[f'bit_acc_{attack_name}'].tolist()
        
        y_true = [0] * len(y_score_neg_distorted) + [1] * len(y_score_pos)
        y_score = y_score_neg_distorted + y_score_pos
        
        fpr, tpr, _ = roc_curve(y_true, y_score)
        tpr_at_1fpr = np.interp(0.01, fpr, tpr)
        tpr_results[f'tpr_at_1fpr_{attack_name}'] = tpr_at_1fpr

    # --- ▼▼▼ 최종 요약 생성 및 .txt 파일 저장 ▼▼▼ ---
    print('\n>>> Generating and saving final summary...')
    
    # 1. 요약에 포함할 열 선택
    summary_cols = ['clip_score_nw', 'clip_score_w'] + [f'bit_acc_{name}' for name in attacks_to_run.keys()]
    summary_df = df_results[summary_cols]
    
    # 2. 평균 및 표준편차 계산
    mean_std_summary = summary_df.mean(numeric_only=True).to_frame('mean')
    mean_std_summary['std'] = summary_df.std(numeric_only=True)

    # 3. .txt 파일에 저장
    with open(txt_log_path, 'w', encoding='utf-8') as f:
        f.write("==================================================\n")
        f.write("--- FINAL SUMMARY ---\n")
        f.write("==================================================\n\n")
        
        f.write("--- Mean and STD of Metrics ---\n")
        f.write(mean_std_summary.to_string(float_format="%.10f"))
        f.write("\n\n")
        
        f.write("--- TPR @ 1% FPR for each distortion ---\n")
        for attack_name, tpr_value in tpr_results.items():
            f.write(f"{attack_name}: {tpr_value:.10f}\n")

    # 4. 콘솔에도 동일한 내용 출력
    print("\n" + "="*50)
    print("--- FINAL SUMMARY ---")
    print("="*50)
    print("\n--- Mean and STD of Metrics ---")
    print(mean_std_summary.to_string(float_format="%.10f"))
    print("\n--- TPR @ 1% FPR for each distortion ---")
    for attack_name, tpr_value in tpr_results.items():
        print(f"{attack_name}: {tpr_value:.10f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_dir_w", type=str, default="output_images_ss_w")
    parser.add_argument("--img_dir_nw", type=str, default="output_images_ss_nw")
    parser.add_argument("--dataset", default="Gustavosta/Stable-Diffusion-Prompts")
    parser.add_argument("--num_imgs", type=int, default=1000)
    parser.add_argument("--output_dir", type=str, default="evaluation_results_ss")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--key_str", type=str, default="111010110101000001010111010011010100010000100111")
    parser.add_argument("--msg_decoder_path", type=str, default="models/dec_48b_whit.torchscript.pt")
    
    args = parser.parse_args()
    main(args)