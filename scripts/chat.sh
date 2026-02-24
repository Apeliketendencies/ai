#!/bin/bash

# Ensure we are in the script's directory
cd "$(dirname "$0")"

# Configuration
VENV_DIR=".venv"
export HIP_VISIBLE_DEVICES=0

# Activate virtual environment
if [ ! -d "$VENV_DIR" ]; then
    echo "Setting up environment..."
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    pip install --upgrade pip
    
    # Install build dependencies
    pip install cmake scikit-build-core
    
    # Install PyTorch / Llama-cpp-python with ROCm support
    # Note: Adjust CMAKE_ARGS if not using AMD ROCm
    CMAKE_ARGS="-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1200" pip install llama-cpp-python --force-reinstall --no-cache-dir --no-binary llama-cpp-python
else
    source "$VENV_DIR/bin/activate"
fi

# Run the simplified chatbot
# Check if chat.py is importable just in case, or just run it.
python3 chat.py
