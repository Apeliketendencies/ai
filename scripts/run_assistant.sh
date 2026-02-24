#!/bin/bash

# Configuration
VENV_DIR=".venv"
export TMPDIR="/mnt/secure"
export HIP_VISIBLE_DEVICES=0

# Ensure we are in project root
cd "$(dirname "$0")/.."

# Activate virtual environment
if [ -d "$VENV_DIR" ]; then
    source "$VENV_DIR/bin/activate"
else
    echo "Error: Virtual environment not found at $VENV_DIR."
    exit 1
fi

# Cleanup on exit
cleanup() {
    echo "Stopping background processes..."
    kill $(jobs -p) 2>/dev/null
    
    # Stop OpenNotebook if running (Docker)
    if [ -d "open-notebook" ]; then
        cd open-notebook && docker-compose down && cd ..
    fi
    exit
}

trap cleanup SIGINT SIGTERM

echo "Starting OpenNotebook and AI Models..."

# 1. Start OpenNotebook
if [ -d "open-notebook" ]; then
    (cd open-notebook && docker-compose up -d)
fi

# 2. Start Nemo LLM (Port 8001)
echo "Starting Nemo LLM Server (8001)..."
NEMO_MODEL="models/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf"
if [ -f "$NEMO_MODEL" ]; then
    python -m llama_cpp.server --model "$NEMO_MODEL" --host 0.0.0.0 --port 8004 --n_gpu_layers -1 > data/nemo_server.log 2>&1 &
    # Start Proxy on 8001 -> 8004
    TARGET_PORT=8004 PORT=8001 python app/llm_proxy.py > data/llm_proxy.log 2>&1 &
else
    echo "Error: Nemo model not found."
fi

# 3. Start Kokoro TTS (Port 8880)
echo "Starting Kokoro TTS Server (8880)..."
if [ -f "app/tts/server.py" ]; then
    python app/tts/server.py > data/kokoro_server.log 2>&1 &
else
    echo "Error: Kokoro server script not found."
fi

# 4. Embeddings (Offloaded to Fedora Machine 10.0.1.98)
echo "Embeddings are running on dedicated Fedora machine (10.0.1.98:11434)"

sleep 5

echo "---------------------------------------------------"
echo "Services are running!"
echo ""
echo ">> Model Endpoints (Use these in OpenNotebook):"
echo "   - Nemo LLM: http://host.docker.internal:8001/v1"
echo "   - Kokoro TTS: http://host.docker.internal:8880/v1"
echo "   - Nomic Embed (Remote): http://10.0.1.98:11434"
echo ""
echo ">> OpenNotebook: http://localhost:8502"
echo ""
echo "Press Ctrl+C to stop all services."
echo "---------------------------------------------------"

wait
