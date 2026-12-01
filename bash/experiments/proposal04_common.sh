# Sourced by the proposal04 experiment scripts.
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_PROGRESS_BARS=1
OUT_ROOT="${FONGBE_OUTPUT_ROOT:-/kaggle/working/outputs}"
p04_smoke() {
  python -m src.smoke_w2v --config data/configs/training/proposal04_smoke.yaml \
    --target data/configs/training/proposal04_a2.yaml --report "${OUT_ROOT}/p04_smoke/smoke_report.json"
}
p04_train() {
  python -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 \
    -m src.train --config "data/configs/training/$1.yaml"
}
