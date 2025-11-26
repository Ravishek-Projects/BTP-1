import os
import sys
import argparse
from tqdm import tqdm
import pandas as pd

try:
    import torch
except ImportError as e:
    print("ERROR: Failed to import torch. Please ensure PyTorch is installed correctly.")
    print("See installation instructions at https://pytorch.org/")
    print(f"Details: {e}")
    sys.exit(1)

from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig
)

MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct"

LANG_FILES = {
    "hi": "hi_test.csv",
}

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

label_map = {"entailment": 0, "neutral": 1, "contradiction": 2}

def make_chat_prompt(language: str, premise: str, hypothesis: str) -> list:
    return [
        {"role": "system", "content": (
           "You are an expert in Natural Language Inference. "
            "The premise and hypothesis are in Hindi, written in Roman native script. "
            "Classify the relationship between the premise and hypothesis as exactly one of these single words: "
            "'entailment', 'contradiction', or 'neutral'. "
            "Respond with only the final output."
        )},
        {"role": "user", "content": (
            f"Language: {language}\n"
            f"Premise: {premise}\n"
            f"Hypothesis: {hypothesis}"
        )}
    ]

def decode_label_from_generation(gen_text: str) -> str:
    if not gen_text or not gen_text.strip():
        return "error"
    
    clean_text = gen_text.lower().strip()
    if not clean_text:
        return "error"
    
    words = clean_text.split()
    punctuation_to_strip = '.,;:"\''
    
    # Iterate from the last word to the first
    for word in reversed(words):
        clean_word = word.strip(punctuation_to_strip)
        if clean_word in label_map:
            return clean_word
            
    # Fallback to substrings
    last_indices = {
        "entailment": clean_text.rfind("entailment"),
        "contradiction": clean_text.rfind("contradiction"),
        "neutral": clean_text.rfind("neutral")
    }
    
    found_labels = {label: index for label, index in last_indices.items() if index != -1}
    
    if not found_labels:
        return "error"
        
    last_label = max(found_labels, key=found_labels.get)
    return last_label

# -------- MODEL LOADING (Hugging Face) --------
def load_model_and_tokenizer(model_name: str):
    print(f"Loading model and tokenizer from: {model_name} (Standard Hugging Face)")
    
    # Configure 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True
    )

    # Ensure left-padding
    tokenizer.padding_side = "left"
    
    # Ensure pad_token exists
    if tokenizer.pad_token is None:
        print("Warning: tokenizer.pad_token is None. Setting it to tokenizer.eos_token.")
        tokenizer.pad_token = tokenizer.eos_token
    
    # Sync pad_token_id
    model.config.pad_token_id = tokenizer.pad_token_id

    model.eval()
    if torch.cuda.is_available():
        print("Emptying CUDA cache after model load...")
        torch.cuda.empty_cache()
    
    return tokenizer, model

# -------- MAIN PROCESSING --------
def process_all(lang_files: dict, tokenizer, model, batch_size: int, max_examples: int = 0, max_new_tokens: int = 2048):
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

        raw_model_outputs = []
        num_batches = (len(df) // batch_size) + (1 if len(df) % batch_size else 0)
        out_csv = os.path.join(OUTPUT_DIR, f"{lang}_predictions.csv")

        for i in tqdm(range(0, len(df), batch_size), total=num_batches, desc=f"Gen {lang}"):
            batch_df = df.iloc[i:i + batch_size]
            chats = []
            for _, row in batch_df.iterrows():
                premise = str(row.get("premise", "") or "")
                hypothesis = str(row.get("hypothesis", "") or "")
                chats.append(make_chat_prompt(lang, premise, hypothesis))
            
            try:
                prompts = [
                    tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
                    for chat in chats
                ]
            except Exception as e:
                print(f"Error applying chat template: {e}.")
                raw_model_outputs.extend(["error_template"] * len(batch_df))
                continue

            inputs = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(model.device)

            input_ids_len = inputs["input_ids"].shape[-1]
            try:
                with torch.no_grad():
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        eos_token_id=tokenizer.eos_token_id,
                        pad_token_id=tokenizer.pad_token_id,
                        do_sample=False,
                        temperature=0.0,
                        top_p=1.0,
                        repetition_penalty=1.0,
                    )
                gen_tokens = outputs[:, input_ids_len:]
                gen_texts = tokenizer.batch_decode(gen_tokens, skip_special_tokens=True)
                raw_model_outputs.extend(gen_texts)
            except Exception as e:
                print(f"\nGeneration error on batch starting at index {i}: {e}")
                raw_model_outputs.extend(["error_generation"] * len(batch_df))

            # Save intermediate
            df_partial = df.iloc[:len(raw_model_outputs)].copy()
            df_partial["Raw_Model_Output"] = raw_model_outputs
            df_partial["Predicted_Label_Text"] = df_partial["Raw_Model_Output"].apply(decode_label_from_generation)
            df_partial["Predicted_Label"] = df_partial["Predicted_Label_Text"].map(label_map).fillna(-1).astype(int)
            df_partial.to_csv(out_csv, index=False, encoding='utf-8-sig')

        # Final save
        df["Raw_Model_Output"] = raw_model_outputs
        df["Predicted_Label_Text"] = df["Raw_Model_Output"].apply(decode_label_from_generation)
        df["Predicted_Label"] = df["Predicted_Label_Text"].map(label_map).fillna(-1).astype(int)
        df.to_csv(out_csv, index=False, encoding='utf-8-sig')
        print(f"✅ Final predictions saved to: {out_csv}")
        results.append((lang, out_csv))
    return results

def main(args):
    # Using local file paths directly
    tokenizer, model = load_model_and_tokenizer(MODEL_NAME)
    process_all(
        LANG_FILES,
        tokenizer,
        model,
        batch_size=args.batch_size,
        max_examples=args.max_examples,
        max_new_tokens=args.max_new_tokens
    )
    print("\nAll done. Outputs saved in:", OUTPUT_DIR)

# -------- Logger & CLI --------
if __name__ == "__main__":
    class Logger:
        def __init__(self, filename="output.log"):
            self.terminal = sys.stdout
            self.log = open(filename, "w", encoding='utf-8')
        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
            self.flush()
        def flush(self):
            self.terminal.flush()
            self.log.flush()

    sys.stdout = Logger("output.log")
    sys.stderr = sys.stdout

    print(f"--- Starting script: {sys.argv[0]} ---")
    print(f"--- All output will be logged to output.log ---")

    parser = argparse.ArgumentParser()
    parser.add_argument("--max_examples", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=4096,
                        help="Max new tokens for generation (default: 4096)")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="Batch size for inference. Try smaller if OOM.")

    args = parser.parse_args()
    print("Arguments received:")
    print(f"   max_examples: {args.max_examples}")
    print(f"   max_new_tokens: {args.max_new_tokens}")
    print(f"   batch_size: {args.batch_size}")

    main(args)
    print("--- Script finished successfully ---")