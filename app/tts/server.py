
import os
import sys
import torch
import numpy as np
import io
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Add the cloned repo to path
REPO_PATH = os.path.join(os.path.dirname(__file__), "kokoro_repo")
sys.path.append(REPO_PATH)

try:
    from kokoro import KPipeline, KModel
except ImportError:
    print(f"Error: Could not import from {REPO_PATH}. Ensure the repo is cloned correctly.")
    exit(1)

app = FastAPI(title="Kokoro TTS (v1.0) API")

# --- Configuration ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_WEIGHTS = os.path.join(os.getcwd(), "models/kokoro-v1_0.pth")
# Note: KModel needs config.json. It will download it if not provided.

print(f"Initializing Kokoro Pipeline using weights from {MODEL_WEIGHTS} on {DEVICE}...")

# Initialize Model & Pipeline
try:
    # Explicitly load the local model weights
    model = KModel(model=MODEL_WEIGHTS).to(DEVICE).eval()
    pipeline = KPipeline(lang_code='a', model=model)
except Exception as e:
    print(f"Critical error loading model: {e}")
    exit(1)

# --- API ---
class SpeechRequest(BaseModel):
    input: str
    voice: str = "af_bella"
    response_format: str = "mp3"
    speed: float = 1.0

# --- Voice Mapping for OpenAI Compatibility ---
VOICE_MAP = {
    "alloy": "af_bella",
    "echo": "am_adam",
    "fable": "af_bella",
    "onyx": "am_adam",
    "nova": "af_bella",
    "shimmer": "af_bella",
    "af_bella": "af_bella",
    "am_adam": "am_adam"
}

@app.post("/v1/audio/speech")
async def generate_speech(request: SpeechRequest):
    try:
        # Use mapped voice if it exists, otherwise use request.voice
        target_voice = VOICE_MAP.get(request.voice.lower(), request.voice)
        
        generator = pipeline(
            request.input, 
            voice=target_voice, 
            speed=request.speed
        )
        
        full_audio = []
        for i, result in enumerate(generator):
            if result.audio is not None:
                full_audio.append(result.audio)
        
        if not full_audio:
            raise HTTPException(status_code=500, detail="Audio generation failed.")

        # Concatenate segments
        audio_concat = np.concatenate(full_audio)

        # Convert to bytes
        buffer = io.BytesIO()
        sf.write(buffer, audio_concat, 24000, format=request.response_format.upper())
        buffer.seek(0)
        
        return StreamingResponse(buffer, media_type=f"audio/{request.response_format}")

    except Exception as e:
        print(f"Generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": "kokoro",
                "object": "model",
                "created": 1700000000,
                "owned_by": "kokoro"
            },
            {
                "id": "tts-1",
                "object": "model",
                "created": 1700000000,
                "owned_by": "openai"
            }
        ]
    }

@app.get("/")
async def root():
    return {"message": "Kokoro TTS API is running", "endpoints": ["/v1/audio/speech", "/v1/models", "/health"]}

@app.get("/health")
def health():
    return {"status": "ok", "device": DEVICE}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8880)
