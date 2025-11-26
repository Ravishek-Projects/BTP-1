import nltk
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
import sys
import os
print("--- NLTK BLEU Score Diagnostic Script ---")

# 1. Test NLTK 'punkt' download
try:
    print("Attempting to download 'punkt' tokenizer...")
    # Using quiet=False to see the output
    nltk.download('punkt', quiet=False) 
    print("SUCCESS: 'punkt' download/verification complete.")
except Exception as e:
    print(f"FAILURE: Could not download 'punkt'. Error: {e}")
    print("This is the likely cause of the 0.0 BLEU score.")
    print("-------------------------------------------------")
    sys.exit()

# 2. Test NLTK tokenization
try:
    test_sentence = "This is a test sentence."
    print(f"\nAttempting to tokenize: '{test_sentence}'")
    tokens = nltk.word_tokenize(test_sentence)
    print(f"SUCCESS: Tokenization result: {tokens}")
    if tokens != ['This', 'is', 'a', 'test', '.']:
        print("WARNING: Tokenization result is unusual.")
except Exception as e:
    print(f"FAILURE: nltk.word_tokenize() failed. Error: {e}")
    print("This is the likely cause of the 0.0 BLEU score.")
    print("-------------------------------------------------")
    sys.exit()

# 3. Test BLEU score calculation
try:
    reference_text = "The quick brown fox jumps over the lazy dog."
    candidate_text_good = "A quick brown fox jumped over a lazy dog."
    candidate_text_bad = "This is a completely different sentence."

    print(f"\nAttempting to calculate BLEU score...")
    
    ref_tokens = [nltk.word_tokenize(reference_text.lower())]
    can_tokens_good = nltk.word_tokenize(candidate_text_good.lower())
    can_tokens_bad = nltk.word_tokenize(candidate_text_bad.lower())

    smooth_fn = SmoothingFunction().method1
    
    score_good = sentence_bleu(ref_tokens, can_tokens_good, smoothing_function=smooth_fn)
    score_bad = sentence_bleu(ref_tokens, can_tokens_bad, smoothing_function=smooth_fn)

    print(f"SUCCESS: BLEU score (good match) = {score_good}")
    print(f"SUCCESS: BLEU score (bad match) = {score_bad}")

    if score_good > 0.1 and score_bad < 0.1 and score_bad > 0:
        print("\n--- DIAGNOSTIC PASS ---")
        print("NLTK and BLEU score are working correctly on your server.")
        print("The 0.0 score is almost certainly due to your data.")
    else:
        print("\n--- DIAGNOSTIC FAILED ---")
        print("The BLEU score calculation is giving unexpected results.")

except Exception as e:
    print(f"FAILURE: BLEU score calculation failed. Error: {e}")
    print("-------------------------------------------------")