# source this before running scripts: exposes pip-installed CUDA libs to ctranslate2
PY=~/miniconda3/envs/irie/bin/python
SP=$($PY -c "import site;print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH=$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib:$LD_LIBRARY_PATH
export PATH=~/miniconda3/envs/irie/bin:$PATH
