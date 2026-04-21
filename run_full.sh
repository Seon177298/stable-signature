#!/bin/bash

# 설정
TOTAL_IMAGES=1000
NUM_GPUS=4
IMAGES_PER_GPU=$((TOTAL_IMAGES / NUM_GPUS))
SEED=418


# 시드 바꿔가면서 나온 clip score clip_result.txt에 추가하기
TRIAL=100
for (( t=0; t<TRIAL; t++ ))
    # i는 실제 물리 GPU ID (0, 1, 2, 3)
    for (( i=0; i<NUM_GPUS; i++ ))
    do
        START=$((i * IMAGES_PER_GPU))
        END=$((START + IMAGES_PER_GPU))

        echo "Launching on Physical GPU $i (Logical cuda:0) :: Images $START to $END"

        # CUDA_VISIBLE_DEVICES를 설정하고 백그라운드(&) 실행
        # 주의: 스크립트 내부에서는 무조건 --gpu 0 으로 받아야 함
        CUDA_VISIBLE_DEVICES=$i python image_gen.py \
            --gpu 0 \
            --start $START \
            --end $END \
            --gen_seed $SEED \
            --output_dir_w "output_images_ss_w" \
            --output_dir_nw "output_images_ss_nw" \
            > "log_gpu_${i}.txt" 2>&1 &

        SEED=$((SEED + 10))
    done
done
wait

echo "Calculating CLIP scores on generated images..."
python run_clip_saved.py \
    --image_dir /home/ada6k4_01/project/watermark/stable_signature/output_images_ss_w \
    --output_file /home/ada6k4_01/project/watermark/stable_signature/clip/clip_result.txt


echo "CLIP score done."
