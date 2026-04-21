#!/bin/bash
# ---------------------------------------------------------
# [환경 설정] 충돌 방지를 위한 초기화
# ---------------------------------------------------------
unset PYTHONPATH
export PYTHONNOUSERSITE=1

set -e

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$SCRIPT_DIR"


# ---------------------------------------------------------
# [설정 변수]
# ---------------------------------------------------------
TOTAL_IMAGES=${TOTAL_IMAGES:-1000}
NUM_GPUS=${NUM_GPUS:-4}
START_SEED=${START_SEED:-415}
MAX_TRIES=${MAX_TRIES:-100000}
BATCH_SIZE=${BATCH_SIZE:-128}

# ▼ 변경됨: FID 대신 CLIP Score 목표 설정 (예: 30.0점 이상이면 성공)
TARGET_CLIP=${TARGET_CLIP:-36.4645}

IMAGE_SCRIPT=${IMAGE_SCRIPT:-image_gen.py}
# ▼ 변경됨: FID 스크립트 대신 CLIP 측정 스크립트 지정
CLIP_SCRIPT=${CLIP_SCRIPT:-run_clip_saved.py}
PROMPT_FILE=${PROMPT_FILE:-prompts.txt}

BASE_OUT_W=${BASE_OUT_W:-output_images_ss_w}
BASE_OUT_NW=${BASE_OUT_NW:-output_images_ss_nw}

mkdir -p logs

# ---------------------------------------------------------
# [함수 정의]
# ---------------------------------------------------------
cleanup_bg() {
  jobs -p | xargs -r kill 2>/dev/null || true
}

on_interrupt() {
  echo "[INTERRUPTED] Stopping sweep and killing background jobs."
  cleanup_bg
  exit 130
}

trap cleanup_bg EXIT
trap on_interrupt INT TERM

# ▼ 함수 변경: CLIP Score 계산 함수
compute_clip() {
  local img_dir="$1"  # 이미지가 저장된 폴더 (OUT_W)
  local log_file="$2" # 로그 저장 파일 경로

  if [[ ! -f "$CLIP_SCRIPT" ]]; then
    echo "[ERROR] $CLIP_SCRIPT not found. Cannot compute CLIP Score." >&2
    echo "nan"
    return
  fi

  # CLIP 점수 계산 스크립트 실행
  # 결과 로그에서 "Average CLIP Score: 30.1234" 같은 줄을 찾아 숫자만 추출
  python "$CLIP_SCRIPT" \
    --image_dir "$img_dir" \
    --prompt_file "$PROMPT_FILE" \
    --output_file "${img_dir}/clip_scores_detail.txt" \
    --gpu 0 \
    2>&1 | tee "$log_file" | grep "Average CLIP Score:" | awk '{print $4}' || echo "nan"
}

echo "TOTAL_IMAGES=$TOTAL_IMAGES, NUM_GPUS=$NUM_GPUS, START_SEED=$START_SEED, TARGET_CLIP=$TARGET_CLIP"

# ---------------------------------------------------------
# [메인 루프] 시드(Seed)를 바꿔가며 반복
# ---------------------------------------------------------
for (( seed=START_SEED, attempt=0; attempt<MAX_TRIES; seed++, attempt++ )); do
  echo "======================================================="
  echo "[Attempt $attempt] Sweeping seed = $seed"

  LOG_DIR="logs/seed_${seed}"
  OUT_W="$BASE_OUT_W/seed_${seed}"
  OUT_NW="$BASE_OUT_NW/seed_${seed}"

  rm -rf "$OUT_W" "$OUT_NW"
  mkdir -p "$OUT_W" "$OUT_NW" "$LOG_DIR"

  IMAGES_PER_GPU=$(( (TOTAL_IMAGES + NUM_GPUS - 1) / NUM_GPUS ))

  # 1. 이미지 생성 (병렬 처리)
  for (( i=0; i<NUM_GPUS; i++ )); do
    START=$(( i * IMAGES_PER_GPU ))
    END=$(( START + IMAGES_PER_GPU ))

    if (( START >= TOTAL_IMAGES )); then continue; fi
    if (( END > TOTAL_IMAGES )); then END=$TOTAL_IMAGES; fi

    echo "Launching on physical GPU $i (logical cuda:0) :: images $START to $END :: gen_seed=$seed"

    CUDA_VISIBLE_DEVICES=$i python "$IMAGE_SCRIPT" \
      --gpu 0 \
      --start "$START" \
      --end "$END" \
      --gen_seed "$seed" \
      --prompt_file "$PROMPT_FILE" \
      --batch_size "$BATCH_SIZE" \
      --output_dir_w "$OUT_W" \
      --output_dir_nw "$OUT_NW" \
      > "$LOG_DIR/gpu${i}.txt" 2>&1 &
  done

  wait
  echo "Generation finished for seed $seed."

  # 2. 생성 확인
  num_imgs=$(find "$OUT_W" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l)
  if (( num_imgs == 0 )); then
    echo "[ERROR] No images were generated for seed $seed. Showing last 80 lines of logs." >&2
    for (( i=0; i<NUM_GPUS; i++ )); do
      logf="$LOG_DIR/gpu${i}.txt"
      echo "---------------- ${logf} ----------------" >&2
      tail -n 80 "$logf" >&2 || true
    done
    exit 1
  fi

  # 3. CLIP Score 계산
  clip_log="$LOG_DIR/clip_log.txt"
  echo "Computing CLIP Score for seed $seed..."
  clip_val=$(compute_clip "$OUT_W" "$clip_log")
  echo "Seed $seed -> Average CLIP Score=$clip_val"

  # 4. 결과 비교 (CLIP Score가 목표보다 높으면 성공)
  ok=$(python - <<PY
import math
try:
    clip = float("$clip_val")
    target = float("$TARGET_CLIP")
    # CLIP Score는 높을수록 좋으므로 부등호가 '>' 입니다.
    print(clip > target)
except Exception:
    print("False")
PY
)

  if [[ "$ok" == "True" ]]; then
    echo "✅ Target achieved at seed=$seed (CLIP=$clip_val > $TARGET_CLIP). Stopping sweep."
    exit 0
  else
    echo "❌ Target not achieved (CLIP=$clip_val). Continue with seed=$((seed+1))..."
  fi

done

echo "Reached MAX_TRIES=$MAX_TRIES without meeting TARGET_CLIP=$TARGET_CLIP."
exit 1
