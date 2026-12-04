#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Usage: bash bash/setup.sh [training config]  (default proposal01)
CONFIG="${1:-data/configs/training/proposal01.yaml}"
# Keep Kaggle's matched CUDA torch/torchaudio rather than install CPU wheels.
python - <<'PY'
import torch, torchaudio
version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
assert version >= (2, 5), f"Requires torch >=2.5, found {torch.__version__}"
if version != (2, 8):
    print("NOTE: local validation used torch 2.8 CPU; checking this Kaggle version with smoke tests.")
assert torch.__version__.split("+")[0] == torchaudio.__version__.split("+")[0], "Mismatched torch/torchaudio"
assert torch.cuda.is_available() and torch.cuda.device_count() >= 2, "Select GPU T4 x2 in Kaggle settings"
print("torch", torch.__version__, "torchaudio", torchaudio.__version__)
for i in range(2):
    print("GPU", i, torch.cuda.get_device_name(i))
PY
python -m pip install --quiet -r requirements.txt
MODEL_TYPE=$(python -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['model']['type'])" "$CONFIG")
if [ "$MODEL_TYPE" = "w2v_bert_ctc" ]; then
  python -m pip install --quiet -r requirements-w2v.txt
  python -c "import transformers, wandb; print('transformers', transformers.__version__, 'wandb', wandb.__version__)"
  python -m pytest -q -p no:warnings tests
else
  python -m pip install --quiet wandb
  python -m pytest -q -p no:warnings tests --ignore=tests/test_w2vbert.py -k "not w2vbert"
fi
if [ "$MODEL_TYPE" = "zipformer_ctc" ]; then
  python -m torch.distributed.run --standalone --nproc_per_node=2 --max_restarts=0 \
    -m src.smoke --config "$CONFIG"
fi
