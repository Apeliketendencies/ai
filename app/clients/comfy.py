import json
import urllib.request
import urllib.parse
import uuid
import websocket
import time
import os
import random

SERVER_ADDRESS = "127.0.0.1:8188"
CLIENT_ID = str(uuid.uuid4())

def queue_prompt(prompt):
    p = {"prompt": prompt, "client_id": CLIENT_ID}
    data = json.dumps(p).encode('utf-8')
    req = urllib.request.Request(f"http://{SERVER_ADDRESS}/prompt", data=data)
    return json.loads(urllib.request.urlopen(req).read())

def get_image(filename, subfolder, folder_type):
    data = {"filename": filename, "subfolder": subfolder, "type": folder_type}
    url_values = urllib.parse.urlencode(data)
    with urllib.request.urlopen(f"http://{SERVER_ADDRESS}/view?{url_values}") as response:
        return response.read()

def get_history(prompt_id):
    with urllib.request.urlopen(f"http://{SERVER_ADDRESS}/history/{prompt_id}") as response:
        return json.loads(response.read())

def generate_image(positive_prompt, output_dir="generated_images"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # Basic Text-to-Image Workflow (Standard ComfyUI format)
    # Replaces the default KSampler/CLIPTextEncode nodes with our prompt
    
    # We need a template. For now, let's construct a simple one programmatically 
    # based on the default graph, or we can load a saved .json if provided.
    # To keep it simple and robust, we'll define a minimal valid workflow here.
    
    prompt_workflow = {
        "3": {
            "inputs": {
                "seed": random.randint(1, 1000000000),
                "steps": 20,
                "cfg": 8,
                "sampler_name": "euler",
                "scheduler": "normal",
                "denoise": 1,
                "model": ["4", 0],
                "positive": ["6", 0],
                "negative": ["7", 0],
                "latent_image": ["5", 0]
            },
            "class_type": "KSampler"
        },
        "4": {
            "inputs": {
                "ckpt_name": "v1-5-pruned-emaonly.ckpt" # DEFAULT CHECKPOINT - CHANGE IF NEEDED
            },
            "class_type": "CheckpointLoaderSimple"
        },
        "5": {
            "inputs": {
                "width": 512,
                "height": 512,
                "batch_size": 1
            },
            "class_type": "EmptyLatentImage"
        },
        "6": {
            "inputs": {
                "text": positive_prompt,
                "clip": ["4", 1]
            },
            "class_type": "CLIPTextEncode"
        },
        "7": {
            "inputs": {
                "text": "text, watermark, blur, deformed, bad anatomy",
                "clip": ["4", 1]
            },
            "class_type": "CLIPTextEncode"
        },
        "8": {
            "inputs": {
                "samples": ["3", 0],
                "vae": ["4", 2]
            },
            "class_type": "VAEDecode"
        },
        "9": {
            "inputs": {
                "filename_prefix": "ComfyUI",
                "images": ["8", 0]
            },
            "class_type": "SaveImage"
        }
    }

    # Connect to WebSocket for progress
    ws = websocket.WebSocket()
    ws.connect(f"ws://{SERVER_ADDRESS}/ws?clientId={CLIENT_ID}")
    
    # Send Prompt
    prompt_response = queue_prompt(prompt_workflow)
    prompt_id = prompt_response['prompt_id']
    
    # Wait for completion
    while True:
        out = ws.recv()
        if isinstance(out, str):
            message = json.loads(out)
            if message['type'] == 'executing':
                data = message['data']
                if data['node'] is None and data['prompt_id'] == prompt_id:
                    break # Execution done
        else:
            continue

    # Retrieve History to get filename
    history = get_history(prompt_id)[prompt_id]
    outputs = history['outputs']
    
    generated_files = []
    
    for node_id in outputs:
        node_output = outputs[node_id]
        if 'images' in node_output:
            for image in node_output['images']:
                img_data = get_image(image['filename'], image['subfolder'], image['type'])
                file_path = os.path.join(output_dir, f"{prompt_id}_{image['filename']}")
                with open(file_path, "wb") as f:
                    f.write(img_data)
                generated_files.append(os.path.abspath(file_path))
    
    ws.close()
    return generated_files

if __name__ == "__main__":
    # Test
    try:
        print("Testing ComfyUI generation...")
        result = generate_image("A beautiful scenery nature glass bottle landscape, purple galaxy bottle")
        print(f"Generated: {result}")
    except Exception as e:
        print(f"Error: {e}")
