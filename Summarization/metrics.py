# --- Step 1: Install Required Libraries ---
# Installs all dependencies, including the 'tabulate' fix
# --- Step 2: Import Libraries ---
import pandas as pd
import numpy as np
import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from bert_score import score as bert_score_calc
from tqdm.auto import tqdm
import warnings
import sys
import os
import logging
import traceback

# --- Step 3: Setup Logging ---
# This will save all print outputs and logs to 'analysis_log.txt'
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] - %(message)s',
    handlers=[
        logging.FileHandler('analysis_log.txt', mode='w'), # Write to file
        logging.StreamHandler(sys.stdout)                  # Also print to console
    ]
)
logger = logging.getLogger()
logger.info("--- Starting Metrics Analysis Script ---")


# --- Step 4: Setup NLTK and Warnings ---
warnings.filterwarnings('ignore')
tqdm.pandas()
try:
    logger.info("Downloading NLTK 'punkt' tokenizer...")
    nltk.download('punkt', quiet=True)
    
    # --- ADDED THIS LINE ---
    logger.info("Downloading NLTK 'punkt_tab' dependency...")
    nltk.download('punkt_tab', quiet=True) 
    # -----------------------
    
    logger.info("NLTK tokenizers download complete.")
except Exception as e:
    logger.error(f"Failed to download NLTK tokenizer: {e}")

# --- Step 5: File Loading (Corrected) ---
# This block now explicitly loads your NEW files
file_ift_new = "model_summaries_IFT.csv"
file_zero_new = "model_summaries_0shot.csv"
reference_col = "Sanskrit-English-Summary" # This is the reference column

# Check if the NEW files exist
if not os.path.exists(file_ift_new) or not os.path.exists(file_zero_new):
    logger.critical(f"CRITICAL ERROR: Make sure '{file_ift_new}' and '{file_zero_new}' are in the same directory.")
    logger.critical("These are the files that should contain the 'Sanskrit-English-Summary' column.")
    sys.exit("Stopping execution: Correct files not found.")

try:
    # Load the NEW files
    df_ift = pd.read_csv(file_ift_new)
    df_zero = pd.read_csv(file_zero_new)
    logger.info(f"Successfully loaded '{file_ift_new}' ({df_ift.shape[0]} rows)")
    logger.info(f"Successfully loaded '{file_zero_new}' ({df_zero.shape[0]} rows)")

    # CRITICAL CHECK: Verify the reference column exists
    if reference_col not in df_ift.columns or reference_col not in df_zero.columns:
        logger.critical(f"CRITICAL ERROR: The reference column '{reference_col}' was not found in one or both files.")
        logger.critical(f"IFT file columns: {list(df_ift.columns)}")
        logger.critical(f"Zero-Shot file columns: {list(df_zero.columns)}")
        sys.exit("Stopping execution: Missing reference column.")

    # Identify models (all columns except Input and the reference)
    model_cols = [col for col in df_ift.columns if col not in ['Input', reference_col]]
    logger.info(f"Identified Model Columns: {model_cols}")

except Exception as e:
    logger.critical(f"An error occurred during file loading: {e}")
    sys.exit("Stopping execution.")


# --- Step 6: Metric Calculation Functions ---

# 1. BLEU Score
smooth_fn = SmoothingFunction().method1
def calculate_bleu(reference, candidate):
    ref_str = str(reference) if pd.notna(reference) else ""
    can_str = str(candidate) if pd.notna(candidate) else ""
    if ref_str.strip() == "" or can_str.strip() == "":
        return 0.0
    try:
        ref_tokens = [nltk.word_tokenize(ref_str.lower())]
        can_tokens = nltk.word_tokenize(can_str.lower())
        if not can_tokens: return 0.0
        return sentence_bleu(ref_tokens, can_tokens, smoothing_function=smooth_fn)
    except Exception:
        return 0.0

# 2. ROUGE-k Score
scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
def calculate_rouge(reference, candidate):
    ref_str = str(reference) if pd.notna(reference) else ""
    can_str = str(candidate) if pd.notna(candidate) else ""
    if ref_str.strip() == "" or can_str.strip() == "":
        return {'rouge1_f': 0.0, 'rouge2_f': 0.0, 'rougeL_f': 0.0}
    try:
        scores = scorer.score(ref_str, can_str)
        return {
            'rouge1_f': scores['rouge1'].fmeasure,
            'rouge2_f': scores['rouge2'].fmeasure,
            'rougeL_f': scores['rougeL'].fmeasure
        }
    except Exception:
        return {'rouge1_f': 0.0, 'rouge2_f': 0.0, 'rougeL_f': 0.0}

# 3. BERTScore
def calculate_bert_scores(references, candidates):
    ref_list = [str(r) if pd.notna(r) else "" for r in references]
    can_list = [str(c) if pd.notna(c) else "" for c in candidates]
    
    # Filter out pairs where either is empty
    valid_pairs = [(r, c) for r, c in zip(ref_list, can_list) if r.strip() != "" and c.strip() != ""]
    if not valid_pairs:
        logger.warning("No valid (non-empty) reference/candidate pairs found for BERTScore.")
        return 0.0, 0.0, 0.0
        
    valid_refs, valid_cands = zip(*valid_pairs)
    
    try:
        (P, R, F1) = bert_score_calc(
            list(valid_cands), list(valid_refs), 
            lang='en', verbose=False, 
            model_type='distilbert-base-uncased', batch_size=16
        )
        return P.mean().item(), R.mean().item(), F1.mean().item()
    except Exception as e:
        logger.error(f"BERTScore Error: {e}")
        return np.nan, np.nan, np.nan

# --- Step 7: Main Processing Function ---
def process_dataset(df, model_cols, dataset_name):
    logger.info(f"--- Processing {dataset_name} Dataset ---")
    results_summary = []
    df_results = df.copy()

    # Calculate BLEU and ROUGE (row-by-row)
    for model in tqdm(model_cols, desc=f"Calculating BLEU/ROUGE for {dataset_name}"):
        # BLEU
        df_results[f"{model}_BLEU"] = df_results.apply(
            lambda row: calculate_bleu(row[reference_col], row[model]), axis=1
        )
        # ROUGE
        rouge_scores = df_results.apply(
            lambda row: calculate_rouge(row[reference_col], row[model]), axis=1
        )
        df_results[f"{model}_ROUGE1_F"] = rouge_scores.apply(lambda x: x['rouge1_f'])
        df_results[f"{model}_ROUGE2_F"] = rouge_scores.apply(lambda x: x['rouge2_f'])
        df_results[f"{model}_ROUGE_L_F"] = rouge_scores.apply(lambda x: x['rougeL_f'])

    # Calculate BERTScore (column-wise for efficiency)
    logger.info(f"Calculating BERTScore for {dataset_name} (this may take a while)...")
    bert_scores_data = {}
    for model in tqdm(model_cols, desc=f"Calculating BERTScore for {dataset_name}"):
        P, R, F1 = calculate_bert_scores(df_results[reference_col], df_results[model])
        bert_scores_data[model] = {'BERT_P': P, 'BERT_R': R, 'BERT_F1': F1}

    # Aggregate results
    for model in model_cols:
        model_summary = {
            'Model': model,
            'Dataset': dataset_name,
            'Avg_BLEU': df_results[f"{model}_BLEU"].mean(),
            'Avg_ROUGE1_F': df_results[f"{model}_ROUGE1_F"].mean(),
            'Avg_ROUGE2_F': df_results[f"{model}_ROUGE2_F"].mean(),
            'Avg_ROUGE_L_F': df_results[f"{model}_ROUGE_L_F"].mean(),
            'Avg_BERT_P': bert_scores_data[model]['BERT_P'],
            'Avg_BERT_R': bert_scores_data[model]['BERT_R'],
            'Avg_BERT_F1': bert_scores_data[model]['BERT_F1'],
        }
        results_summary.append(model_summary)
    
    # Save detailed row-by-row file
    detailed_filename = f"{dataset_name.lower()}_detailed_metrics.csv"
    df_results.to_csv(detailed_filename, index=False)
    logger.info(f"Saved detailed metrics to '{detailed_filename}'")
    
    return pd.DataFrame(results_summary)

# --- Step 8: Run Analysis ---
try:
    ift_summary = process_dataset(df_ift, model_cols, "IFT")
    zero_shot_summary = process_dataset(df_zero, model_cols, "Zero-Shot")

    # Combine summaries for a final report
    final_summary = pd.concat([ift_summary, zero_shot_summary]).reset_index(drop=True)

    # --- Step 9: Display Results and Save Files ---
    logger.info("\n\n" + "="*50)
    logger.info("      METRICS ANALYSIS SUMMARY (Higher is Better)")
    logger.info("="*50 + "\n")

    # This is the step that requires 'tabulate'
    logger.info("--- IFT Dataset Metrics Summary ---")
    logger.info("\n" + ift_summary.to_markdown(index=False, floatfmt=".4f"))

    logger.info("\n--- Zero-Shot Dataset Metrics Summary ---")
    logger.info("\n" + zero_shot_summary.to_markdown(index=False, floatfmt=".4f"))

    # Save summary reports
    ift_summary.to_csv("ift_metrics_summary.csv", index=False)
    zero_shot_summary.to_csv("zero_shot_metrics_summary.csv", index=False)
    final_summary.to_csv("combined_metrics_summary.csv", index=False)

    logger.info("\nAll summary reports saved to CSV files.")
    logger.info("Analysis complete. Log saved to 'analysis_log.txt'.")

except Exception as e:
    logger.critical(f"\nAn unexpected error occurred during the main analysis: {e}")
    # This will print the full error traceback to the log file for debugging
    logger.error(traceback.format_exc())