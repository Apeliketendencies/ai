import base64
import sys
import os
import subprocess
import re
import contextlib
from llama_cpp import Llama
from llama_cpp.llama_chat_format import Llava15ChatHandler
from app.db_manager import DBManager
from app.clients import sd as sd_client

def encode_image_to_base64(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

def execute_shell_command(command):
    try:
        result = subprocess.run(
            command,
            shell=True,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        return result.stdout if result.stdout else "(No output)"
    except subprocess.CalledProcessError as e:
        return f"Error: {e.stderr}"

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
    # Pixtral Model Paths
    pixtral_dir = os.path.join(os.getcwd(), "models/pixtral")
    model_path = os.path.join(pixtral_dir, "mistral-community_pixtral-12b-Q4_K_M.gguf")
    mmproj_path = os.path.join(pixtral_dir, "mmproj-mistral-community_pixtral-12b-f16.gguf")
    
    # Fallback to Mistral Nemo if Pixtral not fully here
    nemo_path = os.path.join(os.getcwd(), "models/Mistral-Nemo-Instruct-2407-Q4_K_M.gguf")
    
    use_vision = False
    if os.path.exists(model_path) and os.path.exists(mmproj_path):
        with suppress_stdout_stderr():
            chat_handler = Llava15ChatHandler(clip_model_path=mmproj_path)
        use_vision = True
    elif os.path.exists(nemo_path):
        model_path = nemo_path
        chat_handler = None
    else:
        print(f"Error: No model found.")
        sys.exit(1)

    print(f" [System] Initializing model on RX 9060 XT...", end="", flush=True)
    with suppress_stdout_stderr():
        llm = Llama(
            model_path=model_path,
            chat_handler=chat_handler,
            n_gpu_layers=-1,
            n_ctx=16384,
            flash_attn=False,
            verbose=False
        )
    print(" Ready.")
    
    db = DBManager()
    
    print("\nMistral Nemo/Pixtral with LanceDB Management")
    print("Type 'exit' or 'quit' to stop.")
    print("Type 'CLEAR_HISTORY' to reset conversation memory.\n")
    
    while True:
        try:
            user_input = input("User: ")
            if user_input.lower() in ["exit", "quit"]:
                break
            
            if user_input.strip() == "CLEAR_HISTORY":
                os.system(f"rm -rf data/lancedb_data")
                print("History cleared. Reloading DB...")
                db = DBManager()
                continue
            
            # Log user prompt
            db.log_interaction("user", user_input, "Mistral-Nemo")
            
            # Retrieve recent conversation history (last 20 interactions)
            # LanceDB stores everything. We want the last X messages.
            history_df = db.get_history(limit=20) 
            
            # Construct raw messages from history
            raw_messages = []
            for index, row in history_df.iterrows():
                if row['role'] in ['user', 'assistant'] and row['content']:
                    # Note: History currently only stores text. 
                    # If we wanted to persist image context properly, we'd store base64 or paths.
                    # For now, we replicate text history.
                    raw_messages.append({"role": row['role'], "content": row['content']})
            
            # Sanitize to ensure proper User/Assistant alternation
            messages = []
            system_content = """[INST] You are a helpful AI assistant running on Arch Linux.
Your goal is to assist the user by executing commands or generating images when requested.

## Capabilities:
- Shell: Use `[[RUN: command]]` (safe) or `[[ASK: command]]` (risky).
- Vision: You can see images. Analyze them directly.

## Constraints:
- Use brackets `[[ ]]` for EVERY action.
- Be direct and professional. No unnecessary chatter. [/INST]"""
            messages.append({"role": "system", "content": system_content})
            
            for msg in raw_messages:
                if len(messages) == 1: # Only System so far
                    if msg['role'] == 'user':
                        messages.append(msg)
                else:
                    last_role = messages[-1]['role']
                    if msg['role'] == last_role:
                        messages.pop()
                        messages.append(msg)
                    else:
                        messages.append(msg)
            
            # Process current user input (check for images)
            content_list = [{"type": "text", "text": user_input}]
            images_to_load = []
            
            if use_vision:
                # Matches paths starting with / or ~ and ending in an image extension
                potential_paths = re.findall(r'(?:^|\s)([/~][^\s\'"<>]*\.(?:png|jpg|jpeg|webp))', user_input)
                for img_path in potential_paths:
                    # Strip trailing punctuation sometimes caught by greedy matching
                    clean_path = img_path.rstrip('?!.,')
                    abs_path = os.path.abspath(os.path.expanduser(clean_path))
                    if os.path.exists(abs_path):
                        images_to_load.append(abs_path)
                    
            if images_to_load:
                print(f" [Vision] Attaching {len(images_to_load)} image(s)...", end="", flush=True)
                for abs_path in images_to_load:
                    try:
                        base64_img = encode_image_to_base64(abs_path)
                        ext = abs_path.split('.')[-1].lower()
                        mime = f"image/{ext}" if ext != 'jpg' else "image/jpeg"
                        content_list.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{base64_img}"}
                        })
                    except Exception as e:
                        print(f" [Error loading {os.path.basename(abs_path)}: {e}]")
                print(" Done.")

            # ENSURE MULTIMODAL CONTENT REPLACES TEXT-ONLY CONTENT
            if messages and messages[-1]['role'] == 'user':
                messages.pop()
            
            messages.append({"role": "user", "content": content_list if use_vision else user_input})
            
            print("Assistant: ", end="", flush=True)
            
            # Agent Loop: Allow multiple turns of thought/action
            while True:
                response_text = ""
                has_command = False
                
                # Create stream with suppressed C logs
                with suppress_stdout_stderr():
                    stream = llm.create_chat_completion(
                        messages=messages,
                        stream=True,
                        temperature=0.1,  # Lowered for stability
                        top_p=0.9,
                        repeat_penalty=1.1,
                        max_tokens=2048
                    )
                
                for chunk in stream:
                    if "choices" in chunk and len(chunk["choices"]) > 0:
                        delta = chunk["choices"][0].get("delta", {})
                        if "content" in delta:
                            content = delta["content"]
                            print(content, end="", flush=True)
                            response_text += content

                # Check for commands in the response
                # Pattern: [[RUN: command]], [[ASK: command]]
                commands = re.findall(r"\[\[(RUN|ASK): (.*?)\]\]", response_text)
                
                if commands:
                    has_command = True
                    print("\n\n--- Executing Commands ---")
                    
                    # Store response so far in history (before the command output)
                    db.log_interaction("assistant", response_text, "Mistral-Nemo")
                    messages.append({"role": "assistant", "content": response_text})

                    for action, cmd in commands:
                        should_run = False
                        if action == "RUN":
                            should_run = True
                        elif action == "ASK":
                            # Ask user for permission
                            print(f"\n[CONFIRMATION REQUIRED] The assistant wants to run: {cmd}")
                            confirm = input("Allow this command? (y/n): ").strip().lower()
                            if confirm == 'y':
                                should_run = True
                            else:
                                print("Command denied.")
                                messages.append({"role": "user", "content": f"User denied command: {cmd}"})
                                db.log_interaction("user", f"User denied command: {cmd}", "Mistral-Nemo")
                        
                        if action == "GEN":
                            print(f"\n[Generation] Creating image for: '{cmd}'...")
                            try:
                                # Run stable-diffusion.cpp generation
                                generated_files = sd_client.generate_image(cmd)
                                if generated_files:
                                    output = f"Image generated successfully at: {generated_files[0]}"
                                    print(f" [Generation] Success: {os.path.basename(generated_files[0])}")
                                    
                                    # Auto-attach to conversation so agent sees it
                                    # We simulate a User message with the image attached
                                    base64_img = encode_image_to_base64(generated_files[0])
                                    ext = generated_files[0].split('.')[-1].lower()
                                    mime = f"image/{ext}" if ext != 'jpg' else "image/jpeg"
                                    
                                    # Append a "User" message representing the system response with image
                                    img_content = [
                                        {"type": "text", "text": f"System: Image generated for '{cmd}'"},
                                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64_img}"}}
                                    ]
                                    messages.append({"role": "user", "content": img_content})
                                    # We don't need to log full base64 to DB for now, just the path
                                    db.log_interaction("system", f"Generated image: {generated_files[0]}", "Mistral-Nemo")
                                    
                                    # Signal that we successfully handled it, but usually we want the model to comment on it.
                                    # The loop continues, model sees new user message with image, and responds.
                                    should_run = False # We handled it manually above
                                else:
                                    output = "Error: No image returned from ComfyUI."
                                    print(output)
                                    should_run = False
                                    messages.append({"role": "user", "content": output})
                            except Exception as e:
                                output = f"Generation failed: {e}"
                                print(output)
                                should_run = False
                                messages.append({"role": "user", "content": output})
                        
                        if should_run:
                            print(f"Running: {cmd}")
                            output = execute_shell_command(cmd)
                            print(f"Output:\n{output}\n")
                            
                            # Feed output back to model
                            result_msg = f"Command `{cmd}` output:\n{output}"
                            messages.append({"role": "user", "content": result_msg})
                            db.log_interaction("user", result_msg, "Mistral-Nemo")
                            
                    print("\nContinued Generation: ", end="", flush=True)
                    # Loop continues -> Model sees output in messages and generates next part
                    
                else:
                    # No commands, we are done with this turn
                    print("\n")
                    db.log_interaction("assistant", response_text, "Mistral-Nemo")
                    break
            
        except KeyboardInterrupt:
            break

    print("Goodbye!")

if __name__ == "__main__":
    main()


