# run_final_attacks.py (Final Polished Version)

import argparse
import os
from tqdm import tqdm
from PIL import Image
import numpy as np
import pandas as pd
import torch
from torchvision import transforms
import sys
import random

# --- 라이브러리 임포트 ---
sys.path.append('src')
from datasets import load_dataset
import open_clip
import compressai.zoo as zoo
from torchvision.transforms.functional import to_tensor, to_pil_image
from diffusers import DDPMPipeline, DDPMScheduler
from sklearn.metrics import roc_curve

# --- Helper function to set seeds for reproducibility ---
def set_random_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

# --- 단일 이미지에 대한 Bit Accuracy 계산 함수 ---
@torch.no_grad()
def get_bit_acc_for_single_image(pil_image, msg_decoder, key, device):
    transform = transforms.Compose([
        transforms.Resize((512, 512)), # Ensure consistent size
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    img_tensor = transform(pil_image).unsqueeze(0).to(device)
    decoded = msg_decoder(img_tensor)
    diff = (~torch.logical_xor(decoded > 0, key.unsqueeze(0) > 0))
    bit_acc = torch.sum(diff, dim=-1) / diff.shape[-1]
    return bit_acc.item()

# --- VAE 압축 공격 함수 ---
@torch.no_grad()
def apply_vae_compression(img_pil, vae_model, device):
    x = to_tensor(img_pil).unsqueeze(0).to(device)
    out_net = vae_model.forward(x)
    out_net['x_hat'].clamp_(0, 1)
    return to_pil_image(out_net['x_hat'].squeeze())

@torch.no_grad()
def apply_regeneration_attack(img_pil: Image.Image, regen_pipe: DDPMPipeline, 
                              timesteps_to_noise: int, device: str, 
                              use_resize: bool = True) -> Image.Image:
    """
    재생성 공격을 수행합니다. 제어된 실험을 위해 리사이즈 사용을 권장합니다.
    
    Args:
        img_pil: 공격을 적용할 원본 PIL 이미지.
        regen_pipe: DDPMPipeline 인스턴스.
        timesteps_to_noise: 노이즈를 추가할 스텝.
        device: 'cuda' 또는 'cpu'.
        use_resize: 모델의 네이티브 해상도(256x256)로 리사이즈할지 여부.
    """
    original_size = img_pil.size
    
    # --- 수정 사항 1: (선택적) 리사이즈 로직 추가 ---
    # 'google/ddpm-cat-256' 모델은 256x256 이미지로 훈련되었습니다.
    # 올바른 '재생성' 공격을 위해서는 이 크기에 맞춰주는 것이 과학적으로 타당합니다.
    if use_resize:
        img_to_process = img_pil.resize((256, 256), Image.Resampling.LANCZOS)
    else:
        # 리사이즈 없이 진행하면 '제어되지 않는 왜곡'으로 작동할 수 있습니다.
        img_to_process = img_pil

    img_tensor = (to_tensor(img_to_process) * 2.0 - 1.0).unsqueeze(0).to(device)
    
    noise = torch.randn_like(img_tensor)
    noisy_image = regen_pipe.scheduler.add_noise(img_tensor, noise, torch.tensor([timesteps_to_noise], device=device))

    # --- 수정 사항 2: 불필요한 regen_pipe() 호출 제거 ---
    # 이전에 있던 regen_pipe() 호출은 noisy_image를 무시하고 새로운 이미지를 생성하므로 버그였습니다.
    # 올바른 수동 Denoising 루프만 남깁니다.
    with torch.inference_mode():
        regen_pipe.scheduler.set_timesteps(50) 
        latents = noisy_image

        # Denoising 루프: timesteps_to_noise 시점부터 시작하도록 t를 비교
        timesteps_to_run = [t for t in regen_pipe.scheduler.timesteps if t <= timesteps_to_noise]
        
        for t in tqdm(timesteps_to_run, desc="Regenerating", leave=False):
            model_output = regen_pipe.unet(latents, t).sample
            latents = regen_pipe.scheduler.step(model_output, t, latents).prev_sample
            
    image = (latents / 2 + 0.5).clamp(0, 1)
    final_image = to_pil_image(image.squeeze())

    # 리사이즈를 사용했다면 원래 크기로 복원
    if use_resize:
        return final_image.resize(original_size, Image.Resampling.LANCZOS)
    else:
        return final_image

# --- Pattern Subtraction 공격 함수 ---
@torch.no_grad()
def calculate_average_noise_pattern(dir_w, dir_nw, num_imgs, device):
    print("Calculating average noise pattern for PatternSubtraction attack...")
    filenames = sorted([f for f in os.listdir(dir_w) if f.endswith('.png')])[:num_imgs]
    
    avg_noise = torch.zeros(1, 3, 512, 512).to(device)
    
    for filename in tqdm(filenames, desc="Averaging Noise"):
        img_w = Image.open(os.path.join(dir_w, filename))
        img_nw = Image.open(os.path.join(dir_nw, filename))
        tensor_w = to_tensor(img_w).unsqueeze(0).to(device)
        tensor_nw = to_tensor(img_nw).unsqueeze(0).to(device)
        noise = tensor_w - tensor_nw
        avg_noise += noise
        
    avg_noise /= num_imgs
    return avg_noise

def apply_pattern_subtraction(img_pil, avg_noise_pattern, device):
    img_tensor = to_tensor(img_pil).unsqueeze(0).to(device)
    attacked_tensor = torch.clamp(img_tensor - avg_noise_pattern, 0, 1)
    return to_pil_image(attacked_tensor.squeeze())

def main(params):
    device = torch.device(f"cuda:{params.gpu}" if torch.cuda.is_available() else "cpu")
    set_random_seed(0)

    os.makedirs(params.output_dir, exist_ok=True)
    
    attack_params_dict = {
        'VAE-1': [1, 3, 5], 
        'VAE-2': [1, 3, 5],
        'Regeneration': [100, 250, 400],
        'PatternSubtraction': ['default'],
    }

    print(">>> Loading all necessary models...")
    msg_decoder = torch.jit.load(params.msg_decoder_path).to(device).eval()
    key = torch.tensor([k == '1' for k in params.key_str]).to(device)
    
    attack_models = {
        'VAE-1': {q: zoo.cheng2020_anchor(quality=q, pretrained=True).eval().to(device) for q in attack_params_dict['VAE-1']},
        'VAE-2': {q: zoo.bmshj2018_hyperprior(quality=q, pretrained=True).eval().to(device) for q in attack_params_dict['VAE-2']},
    }
    # Regeneration 모델은 메모리를 많이 차지하므로, 필요할 때 로드하도록 수정
    
    avg_noise_pattern = calculate_average_noise_pattern(params.img_dir_w, params.img_dir_nw, params.num_imgs_for_avg, device)
    
    print('\n>>> Starting main evaluation loop...')
    filenames = sorted([f for f in os.listdir(params.img_dir_w) if f.endswith('.png')])
    if params.num_imgs is not None:
        filenames = filenames[:params.num_imgs]
    
    all_metrics_list = []
    # Regeneration 모델 로드
    attack_models['Regeneration'] = DDPMPipeline.from_pretrained("google/ddpm-cat-256").to(device)

    for i, filename in enumerate(tqdm(filenames, desc="Evaluating Images")):
        pil_img_w = Image.open(os.path.join(params.img_dir_w, filename))
        metrics = {'filename': filename}
        
        metrics['bit_acc_no_distortion'] = get_bit_acc_for_single_image(pil_img_w, msg_decoder, key, device)
        
        for q in attack_params_dict['VAE-1']:
            attacked_img = apply_vae_compression(pil_img_w.copy(), attack_models['VAE-1'][q], device)
            metrics[f'bit_acc_VAE-1_q{q}'] = get_bit_acc_for_single_image(attacked_img, msg_decoder, key, device)

        for q in attack_params_dict['VAE-2']:
            attacked_img = apply_vae_compression(pil_img_w.copy(), attack_models['VAE-2'][q], device)
            metrics[f'bit_acc_VAE-2_q{q}'] = get_bit_acc_for_single_image(attacked_img, msg_decoder, key, device)
            
        for t in attack_params_dict['Regeneration']:
            attacked_img = apply_regeneration_attack(pil_img_w.copy(), attack_models['Regeneration'], t, device)
            metrics[f'bit_acc_Regeneration_t{t}'] = get_bit_acc_for_single_image(attacked_img, msg_decoder, key, device)

        attacked_img = apply_pattern_subtraction(pil_img_w.copy(), avg_noise_pattern, device)
        metrics['bit_acc_PatternSubtraction'] = get_bit_acc_for_single_image(attacked_img, msg_decoder, key, device)
        
        all_metrics_list.append(metrics)
    
    df_results = pd.DataFrame(all_metrics_list)

    # --- ▼▼▼ 각 왜곡(Distortion)별 TPR@1%FPR 계산 로직 (다시 추가) ▼▼▼ ---
    print('\n>>> Computing TPR @ 1% FPR for each attack...')
    tpr_results = {}
    attack_columns = [col for col in df_results.columns if 'bit_acc' in col]

    for attack_col_name in tqdm(attack_columns, desc="Calculating TPRs"):
        attack_name_parts = attack_col_name.replace('bit_acc_', '')
        
        y_score_pos = df_results[attack_col_name].tolist()
        y_score_neg_distorted = []
        
        for i, filename in enumerate(filenames):
            pil_img_nw = Image.open(os.path.join(params.img_dir_nw, filename))
            distorted_img_nw = pil_img_nw # Default for no_distortion case
            
            if 'VAE-1' in attack_name_parts:
                quality = int(attack_name_parts.split('q')[-1])
                distorted_img_nw = apply_vae_compression(pil_img_nw.copy(), attack_models['VAE-1'][quality], device)
            elif 'VAE-2' in attack_name_parts:
                quality = int(attack_name_parts.split('q')[-1])
                distorted_img_nw = apply_vae_compression(pil_img_nw.copy(), attack_models['VAE-2'][quality], device)
            elif 'Regeneration' in attack_name_parts:
                timestep = int(attack_name_parts.split('t')[-1])
                distorted_img_nw = apply_regeneration_attack(pil_img_nw.copy(), attack_models['Regeneration'], timestep, device)
            elif 'PatternSubtraction' in attack_name_parts:
                distorted_img_nw = apply_pattern_subtraction(pil_img_nw.copy(), avg_noise_pattern, device)
            
            bit_acc_neg = get_bit_acc_for_single_image(distorted_img_nw, msg_decoder, key, device)
            y_score_neg_distorted.append(bit_acc_neg)
            
        y_true = [0] * len(y_score_neg_distorted) + [1] * len(y_score_pos)
        y_score = y_score_neg_distorted + y_score_pos
        
        fpr, tpr, _ = roc_curve(y_true, y_score)
        tpr_at_1fpr = np.interp(0.01, fpr, tpr)
        tpr_results[f'tpr_at_1fpr_{attack_name_parts}'] = tpr_at_1fpr
    # --- ▲▲▲ TPR 계산 로직 끝 ▲▲▲ ---

    # --- 최종 요약 생성 및 .txt 파일 저장 ---
    txt_summary_path = os.path.join(params.output_dir, 'final_summary.txt')
    summary_mean = df_results.mean(numeric_only=True)

    with open(txt_summary_path, 'w', encoding='utf-8') as f:
        f.write("==================================================\n")
        f.write("--- FINAL ATTACK SUMMARY ---\n")
        f.write("==================================================\n\n")
        f.write("--- Mean Bit Accuracy ---\n")
        f.write(summary_mean.to_string(float_format="%.10f"))
        f.write("\n\n--- TPR @ 1% FPR for each attack ---\n")
        for attack_name, tpr_value in tpr_results.items():
            f.write(f"{attack_name}: {tpr_value:.10f}\n")
            
    print(f"\nFinal summary saved to {txt_summary_path}")
    print("\n--- FINAL SUMMARY ---")
    print("--- Mean Bit Accuracy ---")
    print(summary_mean.to_string(float_format="%.10f"))
    print("\n--- TPR @ 1% FPR for each attack ---")
    for attack_name, tpr_value in tpr_results.items():
        print(f"{attack_name}: {tpr_value:.10f}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--img_dir_w", type=str, default="output_images_ss_w")
    parser.add_argument("--img_dir_nw", type=str, default="output_images_ss_nw")
    parser.add_argument("--num_imgs", type=int, default=1000)
    parser.add_argument("--num_imgs_for_avg", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default="final_attack_results")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--key_str", type=str, default="111010110101000001010111010011010100010000100111")
    parser.add_argument("--msg_decoder_path", type=str, default="models/dec_48b_whit.torchscript.pt")
    
    args = parser.parse_args()
    main(args)