import subprocess
import os
import uuid

# Paths
SD_PATH = os.path.join(os.getcwd(), "stable-diffusion.cpp/build/bin/sd-cli")
MODEL_PATH = os.path.join(os.getcwd(), "models/stable-diffusion-v1-5-pruned-emaonly-Q4_0.gguf")
OUTPUT_DIR = os.path.join(os.getcwd(), "data/generated_images")

def generate_image(prompt, steps=20, width=512, height=512):
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    filename = f"{uuid.uuid4()}.png"
    output_path = os.path.join(OUTPUT_DIR, filename)
    
    cmd = [
        SD_PATH,
        "-m", MODEL_PATH,
        "-p", prompt,
        "--steps", str(steps),
        "-W", str(width),
        "-H", str(height),
        "-o", output_path,
        "--color" # Optional: just following convention
    ]
    
    try:
        # Run the command and capture output
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            check=True
        )
        if os.path.exists(output_path):
            return [os.path.abspath(output_path)]
        else:
            print(f"Error: Output file not created at {output_path}")
            return []
    except subprocess.CalledProcessError as e:
        print(f"Error calling sd-cli: {e.stderr}")
        raise e

if __name__ == "__main__":
    # Test
    print("Testing stable-diffusion.cpp generation...")
    try:
        files = generate_image("a futuristic city with neon lights")
        print(f"Generated: {files}")
    except Exception as e:
        print(f"Failed: {e}")
