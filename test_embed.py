
from llama_cpp import Llama
import os

model_path = "/home/connor/ai/models/nomic-embed-text-v1.5.f16.gguf"
if not os.path.exists(model_path):
    print(f"Model not found at {model_path}")
    exit(1)

llm = Llama(model_path=model_path, embedding=True, verbose=True, n_gpu_layers=-1)
text = "Hello world"
embedding = llm.create_embedding(text)
print(f"Embedding size: {len(embedding['data'][0]['embedding'])}")
print(f"First 5 values: {embedding['data'][0]['embedding'][:5]}")
