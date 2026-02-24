
from fastapi import FastAPI, Request
import uvicorn
from llama_cpp import Llama
from typing import List, Union
import os

app = FastAPI()

# Configuration from environment or defaults
MODEL_PATH = os.environ.get("MODEL_PATH", "/home/connor/ai/models/nomic-embed-text-v1.5.f16.gguf")
N_GPU_LAYERS = int(os.environ.get("N_GPU_LAYERS", "-1"))
N_CTX = int(os.environ.get("N_CTX", "2048"))

print(f"Loading embedding model from {MODEL_PATH}...")
llm = Llama(
    model_path=MODEL_PATH,
    embedding=True,
    verbose=False,
    n_gpu_layers=N_GPU_LAYERS,
    n_ctx=N_CTX
)
print("Model loaded successfully.")

@app.post("/v1/embeddings")
async def create_embedding(request: Request):
    body = await request.json()
    input_data = body.get("input")
    
    if not input_data:
        return {"error": "No input provided"}

    if isinstance(input_data, list):
        print(f"Processing batch of {len(input_data)} texts...")
        data = []
        total_tokens = 0
        for i, text in enumerate(input_data):
            try:
                # Debug logging
                print(f"DEBUG: Processing item {i}, type: {type(text)}")
                
                # Check for empty input
                if not text:
                    print(f"Warning: Empty text at index {i}, skipping.")
                    data.append({
                        "object": "embedding",
                        "embedding": [0.0] * 1024, # Dummy embedding, length? 
                        "index": i
                    })
                    continue

                # OpenNotebook might send tokens (List[int]) or text (str).
                # llama-cpp-python supports both, but let's be explicit.
                
                res = llm.create_embedding(text)
                
                # Extract embedding
                if "data" in res and len(res["data"]) > 0:
                    embedding = res["data"][0]["embedding"]
                    tokens = res["usage"]["prompt_tokens"]
                    data.append({
                        "object": "embedding",
                        "embedding": embedding,
                        "index": i
                    })
                    total_tokens += tokens
                else:
                     raise ValueError(f"Unexpected response format from llama.cpp: {res}")

            except Exception as e:
                print(f"Error embedding text at index {i}: {e}")
                print(f"Faulty text content (truncated): {str(text)[:100]}")
                # Return 500 so client knows it failed, or return partial?
                # OpenNotebook might retry if we fail hard.
                raise e
        
        return {
            "object": "list",
            "data": data,
            "model": body.get("model", "nomic-embed"),
            "usage": {
                "prompt_tokens": total_tokens,
                "total_tokens": total_tokens
            }
        }
    else:
        return llm.create_embedding(input_data)

@app.get("/v1/models")
async def list_models():
    model_name = os.path.basename(MODEL_PATH)
    return {
        "object": "list",
        "data": [
            {
                "id": "gte-Qwen2-1.5B-instruct",  # Hardcoded standard name for ease
                "object": "model",
                "created": 1700000000,
                "owned_by": "organization-owner"
            },
            {
                "id": model_name,  # Also return actual filename just in case
                "object": "model",
                "created": 1700000000,
                "owned_by": "organization-owner"
            }
        ]
    }

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8002"))
    uvicorn.run(app, host="0.0.0.0", port=port)
