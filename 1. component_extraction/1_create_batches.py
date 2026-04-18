"""
Create Chunked Batch Files for Element Extraction
==================================================

Creates batch files from discourse-filtered results for element extraction.
Each comment gets one API request (unlike discourse filtering which had 11 per comment).

Input: Discourse-filtered CSV files
Output: JSONL batch files chunked for Groq API limits

Groq Limits:
- Maximum file size: 200 MB
- Maximum lines: 50,000

Usage:
    python 1_create_batches.py --ar-id 5 --model llama-3.3-70b-versatile
    python 1_create_batches.py --ar-id 6 --model llama-3.3-70b-versatile
    python 1_create_batches.py --create-all

    # Test mode (random sample) - produces batches for extracted_TEST_ar{ar_id}_{model}.csv
    python 1_create_batches.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode --test-size 30 --seed 42

    # Retry failed requests (run after 3b_identify_failed_requests.py)
    python 1_create_batches.py --ar-id 5 --model llama-3.3-70b-versatile --retry-failed
"""

import pandas as pd
import json
import os
import re
import argparse
import time
from ipcc_prompts_element_extraction import create_element_extraction_prompt


# =============================================================================
# CONFIGURATION - paths relative to script (works from Iteration 2 / Dropbox)
# =============================================================================
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
_discourse_1 = os.path.join(_project_root, "0b. discourse_filtered_results")
_discourse_2 = os.path.join(_project_root, "discourse_filtered_results")
INPUT_DIR = _discourse_1 if os.path.isdir(_discourse_1) else _discourse_2
OUTPUT_DIR = os.path.join(_script_dir, "batch_files")
METADATA_DIR = os.path.join(_script_dir, "metadata")
# =============================================================================


# Model configurations
MODELS = {
    "llama": "llama-3.3-70b-versatile",
    "openai": "openai/gpt-oss-120b"
}

# AR configurations - which ID column to use
AR_CONFIG = {
    5: {"id_col": "index", "model_suffix": "llama-3.3-70b-versatile"},
    6: {"id_col": "comment_id_researcher", "model_suffix": "llama-3.3-70b-versatile"}
}

# Chunk size (lines per file) - adjust based on prompt length
# Element extraction prompt is moderately long, so use conservative size
DEFAULT_CHUNK_SIZE = 10000  # ~100 MB estimated


def clean_text(text):
    """
    Clean text by decoding unicode escapes and removing problematic characters.
    
    Converts:
    - Unicode escapes (\\u2013 → –, \\u201c → ", etc.)
    - Newlines to spaces
    - Removes excessive whitespace
    - Removes corrupted escape sequences
    """
    if not text or pd.isna(text):
        return ""
    
    text = str(text)
    
    # Decode unicode escapes
    try:
        text = text.encode('utf-8').decode('unicode-escape')
    except Exception:
        pass
    
    # Replace newlines with spaces
    text = text.replace('\\n', ' ').replace('\n', ' ')
    text = text.replace('\\r', ' ').replace('\r', ' ')
    text = text.replace('\\t', ' ').replace('\t', ' ')
    
    # Remove corrupted escape sequences
    text = re.sub(r'\\[nu][0-9A-Za-z]{4,5}', ' ', text)
    
    # Clean excessive whitespace
    text = ' '.join(text.split())
    
    return text


def get_input_file(ar_id, model_name):
    """Get the input file path for a given AR and model."""
    # Map model name to file suffix
    if "llama" in model_name.lower():
        model_suffix = "llama-3.3-70b-versatile"
    elif "openai" in model_name.lower() or "gpt" in model_name.lower():
        model_suffix = "openai_gpt-oss-120b"
    else:
        model_suffix = model_name.replace("/", "_")
    
    return f"{INPUT_DIR}/discourse_filtered_ar{ar_id}_{model_suffix}.csv"


def create_retry_batch(ar_id, model_name):
    """
    Create a single batch file containing only the requests that failed in the main run.
    Reads failed custom_ids from metadata (written by 3b_identify_failed_requests.py).
    """
    import json as _json
    failed_file = f"{METADATA_DIR}/failed_custom_ids_ar{ar_id}_{model_name.replace('/', '_')}.json"
    if not os.path.exists(failed_file):
        print("❌ Error: Failed IDs file not found: {}".format(failed_file))
        print("   Run first: python 3b_identify_failed_requests.py --ar-id {} --model {}".format(ar_id, model_name))
        return False
    with open(failed_file, "r") as f:
        failed_ids = _json.load(f)
    if not failed_ids:
        print("✅ No failed IDs to retry.")
        return True
    failed_set = set(str(x) for x in failed_ids)
    input_file = get_input_file(ar_id, model_name)
    if not os.path.exists(input_file):
        print("❌ Error: Input file not found: {}".format(input_file))
        return False
    df = pd.read_csv(input_file)
    id_col = "index" if ar_id == 5 else "comment_id_researcher"
    df[id_col] = df[id_col].astype(str)
    subset = df[df[id_col].isin(failed_set)]
    if len(subset) == 0:
        print("❌ Error: No rows in input CSV match the failed IDs.")
        return False
    model_safe = model_name.replace("/", "_")
    output_subdir = f"{OUTPUT_DIR}/ar{ar_id}_RETRY_{model_safe}"
    os.makedirs(output_subdir, exist_ok=True)
    retry_file = f"{output_subdir}/retry_batch.jsonl"
    n = 0
    with open(retry_file, "w") as f:
        for _, row in subset.iterrows():
            comment = row["comment_text"]
            comment_id = str(row[id_col])
            comment_clean = clean_text(comment)
            if not comment_clean:
                continue
            prompt = create_element_extraction_prompt(comment_clean)
            batch_request = {
                "custom_id": comment_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "top_p": 0.1,
                    "response_format": {"type": "json_object"}
                }
            }
            f.write(json.dumps(batch_request) + "\n")
            n += 1
    print("\n✅ Retry batch created: {} ({} requests)".format(retry_file, n))
    print("   Next: python 2_submit_batches.py --ar-id {} --model {} --retry".format(ar_id, model_name))
    return True


def create_batch_files(ar_id, model_name, chunk_size=DEFAULT_CHUNK_SIZE, test_mode=False, test_size=100, seed=42):
    """
    Create chunked batch files for element extraction.
    
    Parameters
    ----------
    ar_id : int
        AR version (5 or 6)
    model_name : str
        Model to use for extraction
    chunk_size : int
        Number of lines per batch file
    test_mode : bool
        If True, use a random sample of comments (for test pipeline).
    test_size : int
        Number of comments to sample when test_mode is True.
    seed : int
        Random seed for sampling when test_mode is True.
    """
    
    # Get input file
    input_file = get_input_file(ar_id, model_name)
    
    # Setup output directory (TEST subdir when test_mode so submit/download/parse can distinguish)
    model_safe = model_name.replace('/', '_')
    if test_mode:
        output_subdir = f"{OUTPUT_DIR}/ar{ar_id}_TEST_{model_safe}"
    else:
        output_subdir = f"{OUTPUT_DIR}/ar{ar_id}_{model_safe}"
    os.makedirs(output_subdir, exist_ok=True)
    
    # Get ID column based on AR version
    id_col = "index" if ar_id == 5 else "comment_id_researcher"
    
    print(f"\n{'='*80}")
    print(f"📦 Creating batch files for AR{ar_id} + {model_name}")
    print(f"{'='*80}")
    print(f"  Input file: {input_file}")
    print(f"  Output dir: {output_subdir}")
    print(f"  ID column: {id_col}")
    print(f"  Chunk size: {chunk_size:,} lines")
    if test_mode:
        print(f"  Test mode: random sample n={test_size}, seed={seed}")
    
    # Load data
    print(f"\n📂 Loading data...")
    if not os.path.exists(input_file):
        print(f"❌ Error: Input file not found: {input_file}")
        return False
    
    df = pd.read_csv(input_file)
    print(f"✅ Loaded {len(df):,} comments")
    
    # Optional: random sample for test mode
    if test_mode:
        n = min(test_size, len(df))
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)
        print(f"   Sampled {n:,} comments for test mode (seed={seed})")
    
    # Verify required columns
    required_cols = [id_col, 'comment_text']
    for col in required_cols:
        if col not in df.columns:
            print(f"❌ Error: Required column '{col}' not found")
            print(f"   Available columns: {', '.join(df.columns)}")
            return False
    
    # Calculate chunks
    num_chunks = (len(df) + chunk_size - 1) // chunk_size
    print(f"\n📝 Creating {num_chunks} batch files...")
    
    total_requests = 0
    chunk_files = []
    
    for chunk_num in range(1, num_chunks + 1):
        # Get chunk data
        start_idx = (chunk_num - 1) * chunk_size
        end_idx = min(start_idx + chunk_size, len(df))
        chunk_df = df.iloc[start_idx:end_idx]
        
        # Create chunk file
        chunk_file = f"{output_subdir}/extraction_batch_chunk{chunk_num}.jsonl"
        
        with open(chunk_file, 'w') as f:
            for _, row in chunk_df.iterrows():
                # Get comment and ID
                comment = row['comment_text']
                comment_id = row[id_col]
                
                # Clean text
                comment_clean = clean_text(comment)
                
                # Skip empty comments
                if not comment_clean:
                    continue
                
                # Create prompt
                prompt = create_element_extraction_prompt(comment_clean)
                
                # Create batch request
                batch_request = {
                    "custom_id": str(comment_id),
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                        "top_p": 0.1,
                        "response_format": {"type": "json_object"}
                    }
                }
                
                f.write(json.dumps(batch_request) + '\n')
                total_requests += 1
        
        # Check file size
        file_size_mb = os.path.getsize(chunk_file) / (1024 * 1024)
        chunk_files.append((chunk_file, file_size_mb, len(chunk_df)))
        
        # Warn if too large
        if file_size_mb > 200:
            print(f"   ⚠️  WARNING: Chunk {chunk_num} is {file_size_mb:.1f} MB (over 200 MB limit!)")
        
        print(f"   ✅ Chunk {chunk_num}/{num_chunks}: {len(chunk_df):,} comments, {file_size_mb:.1f} MB")
    
    # Summary
    total_size_mb = sum(size for _, size, _ in chunk_files)
    print(f"\n{'='*80}")
    print(f"✅ AR{ar_id} + {model_name} complete!")
    print(f"   Total chunks: {len(chunk_files)}")
    print(f"   Total requests: {total_requests:,}")
    print(f"   Total size: {total_size_mb:.1f} MB")
    print(f"   Output: {output_subdir}")
    print(f"{'='*80}")
    
    return True


def main():
    """Main entry point."""
    
    parser = argparse.ArgumentParser(description="Create batch files for element extraction")
    parser.add_argument("--ar-id", type=int, choices=[5, 6],
                       help="AR version (5 or 6)")
    parser.add_argument("--model", type=str,
                       help="Model name (e.g., llama-3.3-70b-versatile)")
    parser.add_argument("--create-all", action="store_true",
                       help="Create batches for all AR/model combinations")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE,
                       help=f"Lines per chunk (default: {DEFAULT_CHUNK_SIZE})")
    parser.add_argument("--test-mode", action="store_true",
                       help="Use a random sample of comments (output: ar{X}_TEST_{model}/, parse produces extracted_TEST_ar...)")
    parser.add_argument("--test-size", type=int, default=100,
                       help="Number of comments to sample in test mode (default: 100)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for test-mode sampling (default: 42)")
    parser.add_argument("--retry-failed", action="store_true",
                       help="Create a single retry batch from failed_custom_ids (run 3b first)")
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.create_all and (not args.ar_id or not args.model):
        print("❌ Error: Must specify --ar-id and --model, or use --create-all")
        parser.print_help()
        exit(1)
    
    if args.retry_failed:
        print("🚀 CREATING RETRY BATCH (FAILED REQUESTS)")
        print("=" * 80)
        success = create_retry_batch(args.ar_id, args.model)
        exit(0 if success else 1)
    
    print("🚀 CREATING BATCH FILES FOR ELEMENT EXTRACTION")
    print("="*80)
    print(f"Chunk size: {args.chunk_size:,} lines per file")
    print(f"Groq limits: 200 MB, 50,000 lines")
    print("="*80)
    
    start_time = time.time()
    successful = 0
    failed = 0
    
    if args.create_all:
        # All combinations: AR5/AR6 × Llama/OpenAI
        # But remember: Llama-filtered → Llama, OpenAI-filtered → OpenAI
        combinations = [
            (5, "llama-3.3-70b-versatile"),
            (5, "openai/gpt-oss-120b"),
            (6, "llama-3.3-70b-versatile"),
            (6, "openai/gpt-oss-120b"),
        ]
        
        for ar_id, model in combinations:
            success = create_batch_files(ar_id, model, args.chunk_size,
                                         test_mode=args.test_mode, test_size=args.test_size, seed=args.seed)
            if success:
                successful += 1
            else:
                failed += 1
    else:
        success = create_batch_files(args.ar_id, args.model, args.chunk_size,
                                     test_mode=args.test_mode, test_size=args.test_size, seed=args.seed)
        if success:
            successful += 1
        else:
            failed += 1
    
    elapsed = time.time() - start_time
    
    print("\n" + "="*80)
    print("🎉 BATCH FILE CREATION COMPLETE!")
    print("="*80)
    print(f"   Successful: {successful}")
    print(f"   Failed: {failed}")
    print(f"   Time: {elapsed:.1f} seconds")
    print(f"\n✅ Next step: python 2_submit_batches.py --ar-id X --model Y")


if __name__ == "__main__":
    main()
