import os
import sys
import argparse
from tqdm import tqdm
import pandas as pd

# Defensive import for torch: simplified error message.
try:
    import torch
except ImportError as e:
    print(f"ERROR: Failed to import torch. Please ensure PyTorch is installed correctly.")
    print(f"See installation instructions at https://pytorch.org/")
    print(f"Details: {e}")
    sys.exit(1) # Exit if torch isn't installed

# Defensive import for openpyxl (for reading .xlsx)
try:
    import openpyxl
except ImportError as e:
    print(f"ERROR: Failed to import openpyxl. Please install it to read Excel files.")
    print(f"Run: pip install openpyxl")
    print(f"Details: {e}")
    sys.exit(1) # Exit if openpyxl isn't installed

# Defensive import for bitsandbytes (for 4-bit loading)
try:
    import bitsandbytes
except ImportError:
    print(f"ERROR: bitsandbytes not found. Please install it for 4-bit loading:")
    print(f"Run: pip install bitsandbytes")
    sys.exit(1)

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# -------- CONFIG --------
MODEL_NAME = "Qwen/Qwen3-14B"   # official HF id
EXCEL_FILE_PATH = "/home/pretam-pg/kk/kk-btp/Romanised_sentiment_analysis/Languages_romanised.xlsx"
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

label_map = {"entailment": 0, "neutral": 1, "contradiction": 2}

# -------- PROMPT / DECODER (MODIFIED) --------

def make_chat_prompt(language: str, premise: str, hypothesis: str) -> list:
    """
    --- MODIFIED: Using your new, stricter system prompt ---
    """
    return [
        {"role": "system", "content": (
            "You are an expert in Natural Language Inference of hindi, tamil and telugu languages. "
            "Classify the relationship between the premise and hypothesis as exactly one of these single words: "
            "'entailment', 'contradiction', or 'neutral'. "
            "Note that the generated text should consists of 1 word only which would be taken as the predicted output. "
            "Respond with only the single word and nothing else."
        )},
        
        # The REAL query from your data
        {"role": "user", "content": (
            f"Language: {language}\n"
            f"Premise: {premise}\n"
            f"Hypothesis: {hypothesis}"
        )}
    ]

def decode_label_from_generation(gen_text: str) -> str:
    """
    --- MODIFIED: Finds the FINAL predicted label ---
    Finds the *last* occurring label anywhere in the generated text.
    This handles cases where the model might "think" first.
    """
    if not gen_text or not gen_text.strip():
        return "error"
    
    # Clean the text: lowercase, strip whitespace
    clean_text = gen_text.lower().strip()

    if not clean_text:
        return "error"

    # Find the *last* index of each label
    labels = ["entailment", "contradiction", "neutral"]
    found_labels = []

    for label in labels:
        index = clean_text.rfind(label) # Use rfind to get the last occurrence
        if index != -1:
            found_labels.append((index, label)) # Store (last_position, label_name)

    # If no labels were found at all
    if not found_labels:
        return "error"

    # Sort by index (position) in descending order to find the one that appeared *latest*
    found_labels.sort(key=lambda x: x[0], reverse=True)
    
    # The final label is the one with the highest (latest) index
    final_label = found_labels[0][1]
    return final_label

# -------- MODEL LOADING (4-BIT) --------
def load_model_and_tokenizer(model_name: str):
    print("Loading tokenizer and model:", model_name)
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, 
        trust_remote_code=True,
        padding_side='left'
    )
    
    if tokenizer.pad_token is None:
        print("Warning: tokenizer.pad_token is None. Setting to tokenizer.eos_token.")
        tokenizer.pad_token = tokenizer.eos_token
        
    print("Loading model in 4-bit... (This will use bitsandbytes)")

    # Define 4-bit config
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        quantization_config=bnb_config
    )
    
    model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    
    if torch.cuda.is_available():
        print("Emptying CUDA cache after model load...")
        torch.cuda.empty_cache()
            
    return tokenizer, model

# -------- Excel Loading Function --------
def load_lang_files_from_excel(file_path: str) -> dict:
    """
    Loads all sheets from the specified Excel file into a dictionary of DataFrames.
    """
    print(f"Loading data from Excel file: {file_path}")
    if not os.path.exists(file_path):
        print(f"ERROR: Excel file not found at: {file_path}")
        sys.exit(1)
    
    try:
        lang_dfs = pd.read_excel(file_path, sheet_name=None)
        print(f"Successfully loaded sheets: {list(lang_dfs.keys())}")
        return lang_dfs
    except Exception as e:
        print(f"Error reading Excel file {file_path}: {e}")
        sys.exit(1)

# -------- Refactored Inference Function --------
def run_inference_on_df(df: pd.DataFrame, lang: str, tokenizer, model, 
                        premise_col: str, hypothesis_col: str, 
                        batch_size: int, max_new_tokens: int):
    """
    Runs NLI inference on a dataframe using specified premise/hypothesis columns.
    """
    raw_model_outputs = []
    
    if premise_col not in df.columns or hypothesis_col not in df.columns:
        print(f"ERROR: Columns '{premise_col}' or '{hypothesis_col}' not found in sheet '{lang}'.")
        raw_model_outputs = ["error_missing_column"] * len(df)
    else:
        num_batches = (len(df) // batch_size) + (1 if len(df) % batch_size else 0)
        
        for i in tqdm(range(0, len(df), batch_size), total=num_batches, desc=f"Gen {lang} ({premise_col})"):
            batch_df = df.iloc[i:i + batch_size]
            
            chats = []
            for _, row in batch_df.iterrows():
                # Lowercase text for consistency
                premise = str(row.get(premise_col, "") or "").lower()
                hypothesis = str(row.get(hypothesis_col, "") or "").lower()
                chats.append(make_chat_prompt(lang, premise, hypothesis))
            
            try:
                prompts = [
                    tokenizer.apply_chat_template(
                        chat, 
                        tokenize=False, 
                        add_generation_prompt=True
                    ) for chat in chats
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
                        max_new_tokens=max_new_tokens, # Will use the 200 default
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
                print("This is often a CUDA out-of-memory (OOM) error. Try reducing --batch_size.\n")
                raw_model_outputs.extend(["error_generation"] * len(batch_df))

    # Add new columns *after* the loop is complete
    df["Raw_Model_Output"] = raw_model_outputs
    # The new decoder logic will be applied here
    df["Predicted_Label_Text"] = df["Raw_Model_Output"].apply(decode_label_from_generation)
    df["Predicted_Label"] = df["Predicted_Label_Text"].map(label_map).fillna(-1).astype(int)
    
    return df

# -------- Main Processing Function --------
def process_all(lang_dfs: dict, tokenizer, model, batch_size: int, max_examples: int = 0, max_new_tokens: int = 32):
    """
    Processes a dictionary of DataFrames (one per language/sheet).
    """
    results = []
    for lang, base_df in lang_dfs.items():
        print(f"\n=== Processing sheet: {lang} ===")
        
        current_df = base_df
        if max_examples and max_examples > 0:
            current_df = base_df.head(max_examples).copy()
        else:
            current_df = base_df.copy()

        # --- Process IAST ---
        print(f"--- Running IAST for {lang} ---")
        df_iast_results = run_inference_on_df(
            current_df.copy(), lang, tokenizer, model, 
            "romanised_premise_iast", "romanised_hypothesis_iast",
            batch_size, max_new_tokens
        )
        
        # --- Process ITRANS ---
        print(f"--- Running ITRANS for {lang} ---")
        df_itrans_results = run_inference_on_df(
            current_df.copy(), lang, tokenizer, model, 
            "romanised_premise_itrans", "romanised_hypothesis_itrans",
            batch_size, max_new_tokens
        )

        # --- Merge results back into the final dataframe ---
        final_df = current_df
        
        final_df["Raw_Model_Output_IAST"] = df_iast_results["Raw_Model_Output"]
        final_df["Predicted_Label_Text_IAST"] = df_iast_results["Predicted_Label_Text"]
        final_df["Predicted_Label_IAST"] = df_iast_results["Predicted_Label"]

        final_df["Raw_Model_Output_ITRANS"] = df_itrans_results["Raw_Model_Output"]
        final_df["Predicted_Label_Text_ITRANS"] = df_itrans_results["Predicted_Label_Text"]
        final_df["Predicted_Label_ITRANS"] = df_itrans_results["Predicted_Label"]

        out_csv = os.path.join(OUTPUT_DIR, f"{lang}_romanised_predictions.csv")
        final_df.to_csv(out_csv, index=False, encoding='utf-8-sig')
        print(f"Saved combined predictions to: {out_csv}")
        results.append((lang, out_csv))
        
    return results

# -------- main function --------
def main(args):
    lang_dfs = load_lang_files_from_excel(EXCEL_FILE_PATH)
    tokenizer, model = load_model_and_tokenizer(MODEL_NAME)
    
    process_all(
        lang_dfs, 
        tokenizer, 
        model, 
        batch_size=args.batch_size,
        max_examples=args.max_examples, 
        max_new_tokens=args.max_new_tokens # This will pass the 200 value
    )
    print("\nAll done. Outputs saved in:", OUTPUT_DIR)

# -------- Logger and Main Execution --------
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
    parser.add_argument("--max_examples", type=int, default=0,
                        help="If >0, only process that many examples per language. Default 0 => all rows")
    
    # Default max_new_tokens is 200
    parser.add_argument("--max_new_tokens", type=int, default=200, 
                        help="max new tokens for generation. Default 200.")
    
    parser.add_argument("--batch_size", type=int, default=4, 
                        help="Batch size for inference. Default 4. Try 2 or 1 if you get OOM errors.")
    
    args = parser.parse_args()
    
    print("Arguments received:")
    print(f"  max_examples: {args.max_examples}")
    print(f"  max_new_tokens: {args.max_new_tokens}")
    print(f"  batch_size: {args.batch_size}")
    
    main(args)
    
    print("--- Script finished successfully ---")