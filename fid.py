import os
from PIL import Image

# ground truth 폴더 경로 (수정하세요)
gt_dir = "fid_outputs/coco/ground_truth"

# 원하는 리사이즈 크기 (FID 표준은 299x299)
target_size = (299, 299)

for fname in os.listdir(gt_dir):
    if fname.lower().endswith(('.jpg', '.jpeg', '.png')):
        fpath = os.path.join(gt_dir, fname)

        try:
            with Image.open(fpath) as img:
                img = img.convert("RGB")
                img_resized = img.resize(target_size, Image.BICUBIC)
                img_resized.save(fpath)  # 같은 경로에 덮어쓰기
        except Exception as e:
            print(f"❌ Failed on {fname}: {e}")

print("✅ ground truth 폴더 이미지 리사이즈 및 덮어쓰기 완료!")
