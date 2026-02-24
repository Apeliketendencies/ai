
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
import uvicorn
import httpx
import os
import json
import logging

app = FastAPI()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TARGET_PORT = os.environ.get('TARGET_PORT', '8004')
TARGET_URL = f"http://localhost:{TARGET_PORT}/v1/chat/completions"

@app.post("/v1/chat/completions")
async def chat_proxy(request: Request):
    try:
        body = await request.json()
        messages = body.get("messages", [])
        
        if not messages:
            return JSONResponse(status_code=400, content={"error": "No messages provided"})

        # Merge consecutive messages with the same role
        merged_messages = []
        if messages:
            current_msg = messages[0].copy() # Copy to avoid modifying original
            for msg in messages[1:]:
                if msg["role"] == current_msg["role"]:
                    # Merge content: content can be str or list (for multimodal), assume str for now or handle list?
                    # simple merging
                    c1 = current_msg.get("content", "")
                    c2 = msg.get("content", "")
                    if isinstance(c1, str) and isinstance(c2, str):
                        current_msg["content"] = c1 + "\n\n" + c2
                    else:
                        # Fallback for complex content types (images etc), just append?
                        # This might break multimodal payloads if not handled carefully.
                        # For text-only (most RAG), str concatenation is fine.
                        # If list (multimodal), extend list
                        current_msg["content"] = str(c1) + "\n\n" + str(c2)
                else:
                    merged_messages.append(current_msg)
                    current_msg = msg.copy()
            merged_messages.append(current_msg)
        
        body["messages"] = merged_messages
        

        logger.info(f"Proxying request to {TARGET_URL} with {len(merged_messages)} merged messages.")

        # Check for stream
        stream = body.get("stream", False)
        
        if stream:
            async def stream_generator():
                async with httpx.AsyncClient(timeout=None) as client:
                    async with client.stream("POST", TARGET_URL, json=body) as response:
                        if response.status_code != 200:
                            logger.error(f"Target server error: {response.status_code}")
                            yield json.dumps({"error": f"Target server error: {response.status_code}"}).encode()
                            return

                        async for chunk in response.aiter_bytes():
                            yield chunk
            
            return StreamingResponse(stream_generator(), media_type="text/event-stream")
        else:
            async with httpx.AsyncClient(timeout=None) as client:
                response = await client.post(
                    TARGET_URL,
                    json=body
                )
                
                if response.status_code != 200:
                    logger.error(f"Target server error: {response.status_code} - {response.text}")
                    return JSONResponse(status_code=response.status_code, content=json.loads(response.text) if response.text else {"error": "Unknown error"})
                
                return JSONResponse(content=response.json())
            
    except Exception as e:
        logger.exception("Proxy error")
        return JSONResponse(status_code=500, content={"error": str(e)})

# Pass-through for other endpoints (models, etc) if needed?
# For now, OpenNotebook likely only hits chat/completions for chat.
# It might hit /v1/models. Let's add that.

@app.get("/v1/models")
async def models_proxy(request: Request):
    target = f"http://localhost:{TARGET_PORT}/v1/models"
    async with httpx.AsyncClient() as client:
        resp = await client.get(target)
        return JSONResponse(content=resp.json(), status_code=resp.status_code)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8001"))
    uvicorn.run(app, host="0.0.0.0", port=port)
