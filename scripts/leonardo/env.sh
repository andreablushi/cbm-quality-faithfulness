# The environment every job shares: the venv, caches and data in $WORK, Hugging Face offline.
PROJECT_WORK=$WORK/cbm-quality-faithfulness
export PATH=$HOME/.local/bin:$PATH
export UV_PROJECT_ENVIRONMENT=$PROJECT_WORK/venv
export UV_CACHE_DIR=$PROJECT_WORK/uv_cache
export UV_PYTHON_INSTALL_DIR=$PROJECT_WORK/python
export HF_HOME=$PROJECT_WORK/huggingface
export HF_HUB_OFFLINE=1
export CBM_DATA_ROOT=$PROJECT_WORK/data
