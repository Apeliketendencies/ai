#!/bin/bash

# Configuration
VENV_DIR=".venv"
MODELS_DIR="models"
NEMO_MODEL="$MODELS_DIR/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf"
KOKORO_MODEL="$MODELS_DIR/kokoro-v1_0.pth"
OPEN_NOTEBOOK_DIR="open-notebook"

# Set environment variables for ROCm if needed
export HIP_VISIBLE_DEVICES=0
export TMPDIR="/mnt/secure"

# Check for espeak-ng (required for Kokoro TTS)
if ! command -v espeak-ng &> /dev/null; then
    echo "WARNING: espeak-ng not found! Kokoro TTS requires espeak-ng."
    echo "Please install it: sudo pacman -S espeak-ng (Arch) or sudo apt install espeak-ng (Debian/Ubuntu)"
    # We continue anyway, but it will likely fail during generation.
fi

# Activate virtual environment
if [ -d "$VENV_DIR" ]; then
    source "$VENV_DIR/bin/activate"
else
    echo "Error: Virtual environment not found at $VENV_DIR. Please run installation script first."
    exit 1
fi

# Function to stop background processes on exit
cleanup() {
    echo "Stopping services..."
    kill $(jobs -p) 2>/dev/null
    
    # Stop OpenNotebook docker containers
    if [ -d "$OPEN_NOTEBOOK_DIR" ]; then
        echo "Stopping OpenNotebook containers..."
        (cd "$OPEN_NOTEBOOK_DIR" && docker-compose down)
    fi
    exit
}

trap cleanup SIGINT SIGTERM

echo "Starting OpenNotebook and AI Models..."

# 1. Start OpenNotebook (Docker Compose)
if [ -d "$OPEN_NOTEBOOK_DIR" ]; then
    echo "Booting up OpenNotebook..."
    (cd "$OPEN_NOTEBOOK_DIR" && docker-compose up -d)
else
    echo "Warning: OpenNotebook directory not found at $OPEN_NOTEBOOK_DIR"
fi

# 2. Start Nemo Model (LLM) - OpenAI Compatible Server
echo "Starting Nemo LLM Server (Port 8000)..."
if [ -f "$NEMO_MODEL" ]; then
    # python -m llama_cpp.server --model "$NEMO_MODEL" --host 0.0.0.0 --port 8000 > nemo_server.log 2>&1 &
    # We use --n_gpu_layers -1 to fully offload to GPU if possible
    python -m llama_cpp.server --model "$NEMO_MODEL" --host 0.0.0.0 --port 8000 --n_gpu_layers -1 > nemo_server.log 2>&1 &
    NEMO_PID=$!
    echo "Nemo Server running with PID $NEMO_PID"
else
    echo "Error: Nemo model not found at $NEMO_MODEL"
fi

# 3. Start Kokoro Model (TTS) - Custom OpenAI Compatible Server
echo "Starting Kokoro TTS Server (Port 8880)..."
# Check if kokoro_api.py exists
if [ -f "kokoro_api.py" ]; then
    uvicorn kokoro_api:app --host 0.0.0.0 --port 8880 > kokoro_server.log 2>&1 &
    KOKORO_PID=$!
    echo "Kokoro Server running with PID $KOKORO_PID"
else
    echo "Error: kokoro_api.py not found. Cannot start TTS server."
fi

# Wait for services to stabilize (basic sleep)
sleep 5

echo "---------------------------------------------------"
echo "Services are running!"
echo ""
echo ">> Model Endpoints:"
echo "   - Nemo LLM (OpenAI Compatible): http://localhost:8000/v1"
echo "   - Kokoro TTS (OpenAI Compatible): http://localhost:8880/v1"
echo ""
echo ">> OpenNotebook:"
echo "   - Web UI: http://localhost:8502"
echo "   - REST API: http://localhost:5055"
echo ""
echo "Logs available in nemo_server.log and kokoro_server.log"
echo "Press Ctrl+C to stop all services."
echo "---------------------------------------------------"

# Keep script running to maintain background processes
wait
