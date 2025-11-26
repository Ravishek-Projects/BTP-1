import os
import sys
import argparse
from tqdm import tqdm
import pandas as pd
import gdown

# Defensive import for torch: simplified error message.
try:
    import torch
except ImportError as e:
    print(f"ERROR: Failed to import torch. Please ensure PyTorch is installed correctly.")
    print(f"See installation instructions at https://pytorch.org/")
    print(f"Details: {e}")
    sys.exit(1) # Exit if torch isn't installed

from transformers import AutoTokenizer, AutoModelForCausalLM

# -------- CONFIG --------
MODEL_NAME = "Qwen/Qwen3-14B"   # official HF id
DRIVE_LINKS = {
    "hi": "https://drive.google.com/uc?id=1msWybBATCSD13eAAfmU97yFy7JL-AruW",
    "ta": "https://drive.google.com/uc?id=1Mf_hBf0Gas0Cis3YF9njffG8D1j3ka9u",
    "te": "https://drive.google.com/uc?id=1GWd_FLwwFRLmOMCul7AtDP9nN0CtdY4I"
}
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

label_map = {"entailment": 0, "neutral": 1, "contradiction": 2}

# -------- PROMPT / DECODER (MODIFIED) --------

def make_chat_prompt(language: str, premise: str, hypothesis: str) -> list:
    """
    Creates a chat-structured prompt for Qwen, which improves instruction-following.
    """
    return [
        {"role": "system", "content": (
            "You are an expert in Natural Language Inference. "
            "Classify the relationship between the premise and hypothesis as exactly one of these single words: "
            "'entailment', 'contradiction', or 'neutral'. "
            "Respond with only the single word and nothing else."
        )},
        {"role": "user", "content": (
            f"Language: {language}\n"
            f"Premise: {premise}\n"
            f"Hypothesis: {hypothesis}"
        )}
    ]

def decode_label_from_generation(gen_text: str) -> str:
    """
    More robustly decodes the model's output.
    """
    if not gen_text or not gen_text.strip():
        return "error"
    
    # Clean the text: lowercase, strip whitespace, and common punctuation
    clean_text = gen_text.lower().strip().strip('.,;:"\'')

    if not clean_text:
        return "error"

    # 1. Check the first word (ideal case)
    try:
        first_word = clean_text.split()[0].strip('.,;:"\'')
        if first_word in label_map:
            return first_word
    except IndexError:
        return "error" # Handle empty clean_text after split

    # 2. If first word fails, search the *entire* string for the first label
    if "entailment" in clean_text:
        return "entailment"
    if "contradiction" in clean_text:
        return "contradiction"
    if "neutral" in clean_text:
        return "neutral"
    
    # 3. If no label is found anywhere, return "error"
    return "error"

# -------- MODEL LOADING (defensive) --------
def load_model_and_tokenizer(model_name: str):
    print("Loading tokenizer and model:", model_name)
    # trust_remote_code=True recommended for Qwen family
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, 
        trust_remote_code=True,
        padding_side='left'  # Correctly set for left-padding
    )
    
    # Set pad token for batching if it's not set
    if tokenizer.pad_token is None:
        print("Warning: tokenizer.pad_token is None. Setting to tokenizer.eos_token.")
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        torch_dtype="auto", # "auto" will use bfloat16 on Ampere+ GPUs
        trust_remote_code=True,
        low_cpu_mem_usage=True
    )
    # Ensure model's config matches tokenizer's pad token
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    
    # --- NEW FIX: Empty cache after loading ---
    if torch.cuda.is_available():
        print("Emptying CUDA cache after model load...")
        torch.cuda.empty_cache()
        
    return tokenizer, model

# -------- MAIN PROCESSING (Modified for Batching & Chat Template) --------
def process_all(lang_files: dict, tokenizer, model, batch_size: int, max_examples: int = 0, max_new_tokens: int = 32):
    
    results = []
    for lang, file_path in lang_files.items():
        print(f"\n=== Processing language: {lang}  file: {file_path} ===")
        if not os.path.exists(file_path):
            print(f"File not found: {file_path} — skipping {lang}")
            continue
        
        try:
            df = pd.read_csv(file_path)
        except Exception as e:
            print(f"Error reading CSV {file_path}: {e} - skipping {lang}")
            continue
            
        if max_examples and max_examples > 0:
            df = df.head(max_examples)

        # Store raw model outputs here
        raw_model_outputs = []
        
        # Iterate through the dataframe in batches
        num_batches = (len(df) // batch_size) + (1 if len(df) % batch_size else 0)
        
        for i in tqdm(range(0, len(df), batch_size), total=num_batches, desc=f"Gen {lang}"):
            batch_df = df.iloc[i:i + batch_size]
            
            # 1. Create chat prompts for the batch
            chats = []
            for _, row in batch_df.iterrows():
                premise = str(row.get("premise", "") or "")
                hypothesis = str(row.get("hypothesis", "") or "")
                chats.append(make_chat_prompt(lang, premise, hypothesis))
            
            # 2. Apply chat template and tokenize
            # add_generation_prompt=True adds the assistant's prompt (e.g., "<|im_start|>assistant\n")
            try:
                prompts = [
                    tokenizer.apply_chat_template(
                        chat, 
                        tokenize=False, 
                        add_generation_prompt=True
                    ) for chat in chats
                ]
            except Exception as e:
                print(f"Error applying chat template: {e}. Check tokenizer version.")
                # Fallback or error handling
                raw_model_outputs.extend(["error_template"] * len(batch_df))
                continue

            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,  # Pad to longest sequence in batch (using left-padding)
                truncation=True, # Truncate to model's max length
            ).to(model.device)
            
            input_ids_len = inputs["input_ids"].shape[-1]

            # 3. Generate for the entire batch
            try:
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs, # Pass input_ids and attention_mask
                        max_new_tokens=max_new_tokens,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id, # Explicitly pass pad_token_id
                        do_sample=False,
                        temperature=0.0,
                        top_p=1.0,
                        repetition_penalty=1.0,
                    )
                
                # 4. Decode the batch
                # Slice off the prompt tokens from the output
                gen_tokens = outputs[:, input_ids_len:]
                gen_texts = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
                
                raw_model_outputs.extend(gen_texts)
            
            except Exception as e:
                # --- NEW FIX: Better error logging ---
                print(f"\nGeneration error on batch starting at index {i}: {e}")
                print("This is often a CUDA out-of-memory (OOM) error. Try reducing --batch_size (e.g., --batch_size 2).\n")
                # If batch fails, fill with "error_generation"
                raw_model_outputs.extend(["error_generation"] * len(batch_df))

        # 5. Add new columns *after* the loop is complete
        df["Raw_Model_Output"] = raw_model_outputs
        df["Predicted_Label_Text"] = df["Raw_Model_Output"].apply(decode_label_from_generation)
        df["Predicted_Label"] = df["Predicted_Label_Text"].map(label_map).fillna(-1).astype(int)

        out_csv = os.path.join(OUTPUT_DIR, f"{lang}_predictions.csv")
        df.to_csv(out_csv, index=False, encoding='utf-8-sig') # Added encoding for safety
        print(f"Saved predictions to: {out_csv}")
        results.append((lang, out_csv))
    return results

def download_test_files(drive_links):
    saved = {}
    for lang, url in drive_links.items():
        out = f"{lang}_test.csv"
        print(f"Downloading {lang} -> {out}")
        try:
            gdown.download(url, out, quiet=False)
            saved[lang] = out
        except Exception as e:
            print(f"Failed to download {lang} file: {e}")
            # We'll let process_all handle the missing file
    return saved

def main(args):
    lang_files = download_test_files(DRIVE_LINKS)
    tokenizer, model = load_model_and_tokenizer(MODEL_NAME)
    process_all(
        lang_files, 
        tokenizer, 
        model, 
        batch_size=args.batch_size, # Pass batch_size
        max_examples=args.max_examples, 
        max_new_tokens=args.max_new_tokens
    )
    print("\nAll done. Outputs saved in:", OUTPUT_DIR)

# -------- Logger and Main Execution --------
if __name__ == "__main__":
    
    # --- Setup Logger to write to file and console ---
    class Logger:
        def __init__(self, filename="output.log"):
            self.terminal = sys.stdout
            self.log = open(filename, "w", encoding='utf-8')
        
        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.flush()

        def flush(self):
            # This flush is important for real-time logging
            self.terminal.flush()
            self.log.flush()
            
    # Redirect stdout and stderr
    sys.stdout = Logger("output.log")
    sys.stderr = sys.stdout # Redirect errors to the same log
    
    print(f"--- Starting script: {sys.argv[0]} ---")
    print(f"--- All output will be logged to output.log ---")
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_examples", type=int, default=0,
                        help="If >0, only process that many examples per language (useful for testing). Default 0 => all rows")
    parser.add_argument("--max_new_tokens", type=int, default=32, 
                        help="max new tokens for generation")
    
    # --- NEW FIX: Reduced default batch size ---
    parser.add_argument("--batch_size", type=int, default=4, 
                        help="Batch size for inference. Default 4. Try 2 or 1 if you get OOM errors.")
    
    args = parser.parse_args()
    
    print("Arguments received:")
    print(f"  max_examples: {args.max_examples}")
    print(f"  max_new_tokens: {args.max_new_tokens}")
    print(f"  batch_size: {args.batch_size}")
    
    main(args)
    
    print("--- Script finished successfully ---")