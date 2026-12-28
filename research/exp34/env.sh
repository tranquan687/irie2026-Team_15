# source research/exp34/env.sh   (used instead of task2/env.sh, whose conda path differs on this machine)
# Override any of these before sourcing: IRIE_BASE (folder with envs/, hf_cache/, logs/), IRIE_PY, MSCLAP_PY,
# VLLM_PY, HF_HOME, GPU_LOCK.
B=${IRIE_BASE:-/data/IRIE_finalproject}
[ -n "$IRIE_BASE" ] || [ -d "$B" ] || B=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../../.." && pwd)   # folder above the repository
export HF_HOME=${HF_HOME:-$B/hf_cache} PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export IRIE_PY=${IRIE_PY:-$B/envs/irie/bin/python} MSCLAP_PY=${MSCLAP_PY:-$B/envs/msclap/bin/python} VLLM_PY=${VLLM_PY:-$B/envs/vllm/bin/python}
if [ -z "$GPU_LOCK" ]; then GPU_LOCK=/data/gpu.lock; [ -w "$GPU_LOCK" ] || GPU_LOCK=/tmp/irie_gpu.lock; fi
export GPU_LOCK
if [ ! -x "$IRIE_PY" ]; then
  echo "ERROR: Python of the irie environment not found: $IRIE_PY. Set IRIE_BASE or IRIE_PY (see research/README.md, Exp. 3 and 4)." >&2
  return 1
fi
SP=$($IRIE_PY -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH=$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$(dirname "$IRIE_PY"):$PATH
export OMP_NUM_THREADS=4   # the loaders already use 12 workers on 16 threads
