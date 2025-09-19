import argparse
import os
import glob
from tqdm import tqdm
from PIL import Image

import torch
import open_clip

# Helper function to set up the CLIP model
def load_clip_model(model_name, pretrain, device):
    """Loads the specified OpenCLIP model and its preprocessor."""
    print(f"Loading CLIP model: {model_name} ({pretrain})...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrain,
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    print("CLIP model loaded successfully.")
    return model, preprocess, tokenizer

def measure_similarity(model, preprocess, tokenizer, pil_image, text_prompt, device):
    """
    Calculates the CLIP score for a single image and text prompt.
    """
    with torch.no_grad(), torch.cuda.amp.autocast():
        # Preprocess the image and tokenize the text
        image_tensor = preprocess(pil_image).unsqueeze(0).to(device)
        text_tokens = tokenizer([text_prompt]).to(device)

        # Encode the image and text to get feature embeddings
        image_features = model.encode_image(image_tensor)
        text_features = model.encode_text(text_tokens)

        # Normalize the features
        image_features /= image_features.norm(dim=-1, keepdim=True)
        text_features /= text_features.norm(dim=-1, keepdim=True)

        # Calculate the cosine similarity (dot product of normalized features)
        # We multiply by 100 as is standard practice for CLIP scores
        similarity = (100.0 * image_features @ text_features.T)

    return similarity.item()

def main(args):
    """
    Main function to process images and calculate CLIP scores.
    """
    device = f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu"

    # 1. Load the appropriate CLIP model for evaluation
    # For SD 1.x models, 'ViT-L-14' from 'openai' is standard.
    # For SD 2.x models, 'ViT-H-14' from 'laion2b_s32b_b79k' is standard.
    ref_model, ref_clip_preprocess, ref_tokenizer = load_clip_model(
        args.reference_model,
        args.reference_model_pretrain,
        device
    )

    # 2. Load prompts from the text file
    try:
        with open(args.prompt_file, 'r', encoding='utf-8') as f:
            prompts = [line.strip() for line in f.readlines()]
        print(f"Loaded {len(prompts)} prompts from {args.prompt_file}")
    except FileNotFoundError:
        print(f"Error: Prompt file not found at {args.prompt_file}")
        return

    # 3. Get the list of image files to process
    # We sort the files to ensure a consistent order, assuming filenames correspond to prompt order
    base_dir = "/home/ada6k4_01/project/watermark/tree-ring-watermark"
    image_files = sorted(glob.glob(os.path.join(base_dir, args.image_dir, '*.png')))
    if not image_files:
        print(f"Error: No PNG images found in directory {args.image_dir}")
        return
    print(f"Found {len(image_files)} images to process.")


    # 4. Open the output file and calculate scores
    with open(args.output_file, 'w') as out_f:
        out_f.write("image_path\tclip_score\n") # Write header
        
        total_score = 0
        
        for image_path in tqdm(image_files, desc="Calculating CLIP Scores"):
            try:
                # Assuming filename is like '..._0.png', '..._1.png', etc.
                # This extracts the number to use as an index for the prompt list.
                basename = os.path.basename(image_path)
                # Extracts the last number in the filename before the extension
                file_index = int(os.path.splitext(basename)[0].split('_')[-1])

                if file_index >= len(prompts):
                    print(f"Warning: Skipping {basename} as its index {file_index} is out of bounds for prompts list (size {len(prompts)}).")
                    continue
                
                current_prompt = prompts[file_index]
                
                # Load the image
                image = Image.open(image_path).convert("RGB")
                
                # Calculate CLIP score
                clip_score = measure_similarity(
                    ref_model, ref_clip_preprocess, ref_tokenizer, image, current_prompt, device
                )
                
                # Write the result to the file
                out_f.write(f"{image_path}\t{clip_score:.4f}\n")
                total_score += clip_score

            except (ValueError, IndexError) as e:
                print(f"Warning: Could not process file {image_path}. Malformed filename or index issue? Error: {e}")
            except Exception as e:
                print(f"An unexpected error occurred while processing {image_path}: {e}")

    avg_score = total_score / len(image_files) if image_files else 0
    print(f"\nProcessing complete.")
    print(f"Results saved to: {args.output_file}")
    print(f"Average CLIP Score: {avg_score:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Calculate CLIP scores for a directory of generated images.")
    
    # --- Essential Arguments ---
    parser.add_argument("--image_dir", type=str, required=True, help="Directory containing the generated PNG images.")
    parser.add_argument(
        "--prompt_file", 
        type=str, 
        default="/home/ada6k4_01/project/watermark/stable_signature/prompts.txt", 
        help="Path to the prompt file. Defaults to the specified path."
    )
    parser.add_argument("--output_file", type=str, required=True, help="Path to the output .txt file to save scores.")

    # --- Model and Device Arguments ---
    parser.add_argument("--gpu", type=int, default=0, help="GPU ID to use.")
    parser.add_argument("--reference_model", default="ViT-g-14", help="CLIP model for evaluation. E.g., 'ViT-L-14' for SD 1.x, 'ViT-H-14' for SD 2.x.")
    parser.add_argument("--reference_model_pretrain", default="laion2b_s12b_b42k", help="Pretraining dataset for the CLIP model. E.g., 'openai' for SD 1.x, 'laion2b_s32b_b79k' for SD 2.x.")
    
    args = parser.parse_args()
    main(args)