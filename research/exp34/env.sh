# source research/exp34/env.sh   (used instead of task2/env.sh, whose conda path differs on this machine)
B=/data/IRIE_finalproject
export HF_HOME=$B/hf_cache PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_TELEMETRY=1
export IRIE_PY=$B/envs/irie/bin/python MSCLAP_PY=$B/envs/msclap/bin/python VLLM_PY=$B/envs/vllm/bin/python
SP=$($IRIE_PY -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH=$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PATH=$B/envs/irie/bin:$PATH
export OMP_NUM_THREADS=4   # the loaders already use 12 workers on 16 threads
