#!/bin/bash

# Ensure we are in the project root directory
cd "$(dirname "$0")/.."

# Configuration
VENV_DIR=".venv"
HIP_VISIBLE_DEVICES=0
# Use user provided tmpfs for faster compilation
export TMPDIR="/mnt/secure"
export HIP_VISIBLE_DEVICES

# Check for venv
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    echo "Installing base dependencies..."
    pip install --upgrade pip
    pip install cmake scikit-build-core
    
    if [ -f "requirements.txt" ]; then
        pip install -r requirements.txt
    fi
    
    echo "Installing llama-cpp-python with ROCm support for RX 9060 XT..."
    # Force reinstall with ROCm enabled, explicit source build, include [server] extra
    CMAKE_ARGS="-DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1200" pip install "llama-cpp-python[server]" --force-reinstall --no-cache-dir --no-binary llama-cpp-python
else
    source "$VENV_DIR/bin/activate"
fi

# Run the hoster
if [ -d "app" ]; then
    python3 -m app.main
else
    echo "Error: app directory not found from $(pwd)"
    exit 1
fi
