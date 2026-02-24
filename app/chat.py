import sys
import os
import contextlib
from llama_cpp import Llama

# Start on a clean slate
def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

@contextlib.contextmanager
def suppress_stdout_stderr():
    """Redirects stdout/stderr to devnull to hide C-level logs from llama.cpp."""
    old_stdout_fd = os.dup(sys.stdout.fileno())
    old_stderr_fd = os.dup(sys.stderr.fileno())
    with open(os.devnull, "w") as devnull:
        os.dup2(devnull.fileno(), sys.stdout.fileno())
        os.dup2(devnull.fileno(), sys.stderr.fileno())
    try:
        yield
    finally:
        os.dup2(old_stdout_fd, sys.stdout.fileno())
        os.dup2(old_stderr_fd, sys.stderr.fileno())
        os.close(old_stdout_fd)
        os.close(old_stderr_fd)

def main():
    # Model Paths - Prioritize Mistral Nemo for text-only chat
    nemo_path = "/home/connor/ai/models/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf"
    pixtral_path = "/home/connor/ai/models/pixtral/mistral-community_pixtral-12b-Q4_K_M.gguf"
    
    model_path = None
    if os.path.exists(nemo_path):
        model_path = nemo_path
        print(f" [System] Loading Mistral Nemo (Text-Optimized)...", end="", flush=True)
    elif os.path.exists(pixtral_path):
        model_path = pixtral_path
        print(f" [System] Loading Pixtral (Fallback)...", end="", flush=True)
    else:
        print("Error: No suitable model found.")
        sys.exit(1)

    # Initialize Model
    with suppress_stdout_stderr():
        llm = Llama(
            model_path=model_path,
            n_gpu_layers=-1, # Use all layers on GPU
            n_ctx=4096,      # Reasonable context window for chat
            verbose=False
        )
    print(" Ready.\n")

    # Chat Loop
    history = [
        {"role": "system", "content": "You are a helpful AI assistant. Answer concisely and accurately."}
    ]

    print("Type 'exit' or 'quit' to stop.")
    print("Type 'clear' to reset conversation.\n")

    while True:
        try:
            user_input = input("\033[1;32mUser:\033[0m ") # Green "User:" prompt
            if user_input.lower() in ["exit", "quit"]:
                break
            
            if user_input.lower() == "clear":
                history = [history[0]] # Reset to just system prompt
                clear_screen()
                print("Conversation cleared.\n")
                continue

            if not user_input.strip():
                continue

            history.append({"role": "user", "content": user_input})

            print("\033[1;34mAssistant:\033[0m ", end="", flush=True) # Blue "Assistant:" prompt

            response_text = ""
            stream = llm.create_chat_completion(
                messages=history,
                stream=True,
                temperature=0.7,
                max_tokens=1024
            )

            for chunk in stream:
                if "choices" in chunk and len(chunk["choices"]) > 0:
                    delta = chunk["choices"][0].get("delta", {})
                    if "content" in delta:
                        content = delta["content"]
                        print(content, end="", flush=True)
                        response_text += content
            
            print("\n")
            history.append({"role": "assistant", "content": response_text})

        except KeyboardInterrupt:
            print("\nInterrupted.")
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()
