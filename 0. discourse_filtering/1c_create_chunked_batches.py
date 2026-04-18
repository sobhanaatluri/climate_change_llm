"""
Create Chunked Batch Files Directly from Master CSV
===================================================

Creates batch files in properly-sized chunks from the start (no splitting needed).
Reads directly from ar5_master.csv or ar6_master.csv and creates multiple chunk
files per category, each under Groq's 200 MB limit.

**TEXT CLEANING:**
- Cleans text BEFORE creating prompts (master CSV unchanged)
- Decodes unicode escapes (\u2013 → –, \u201c → ", etc.)
- Removes newlines and excessive whitespace
- Removes corrupted escape sequences
- LLM receives clean, readable text

**Category-Specific Chunk Sizes:**
- Editorial: 10,000 lines (~90 MB) - longer prompts
- Substantive: 10,000 lines (~90 MB) - longer prompts  
- All others: 20,000 lines (~180 MB) - default

**Groq's Limits:**
- Maximum file size: 200 MB
- Maximum lines: 50,000

Usage:
    # Create chunks for specific AR/model
    python 1c_create_chunked_batches.py --ar-id 6 --model llama-3.3-70b-versatile
    
    # Create chunks for all combinations
    python 1c_create_chunked_batches.py --create-all
    
    # Custom default chunk size (special categories always use smaller sizes)
    python 1c_create_chunked_batches.py --ar-id 6 --model llama-3.3-70b-versatile --chunk-size 15000

Default: 15,000 lines per chunk for most categories, with smaller sizes for categories with longer prompts

Output Example (AR6 = 181K comments):
    batch_files/ar6_llama-3.3-70b-versatile/
    ├── reference_related_batch_chunk1.jsonl (15K lines, 150 MB, CLEANED TEXT)
    ├── reference_related_batch_chunk2.jsonl (15K lines, 150 MB, CLEANED TEXT)
    ├── ... (11 more chunks for reference_related)
    ├── editorial_batch_chunk1.jsonl (8K lines, 90 MB, CLEANED TEXT)
    ├── editorial_batch_chunk2.jsonl (8K lines, 90 MB, CLEANED TEXT)
    ├── ... (22 more chunks for editorial)
    ├── concept_definition_batch_chunk1.jsonl (9K lines, 100 MB, CLEANED TEXT)
    ├── ... (19 more chunks for concept_definition)
    ├── substantive_batch_chunk1.jsonl (10K lines, 100 MB, CLEANED TEXT)
    ├── ... (17 more chunks for substantive)
    └── ... (other categories)
    
    Total: ~165 chunks (13 chunks × 8 categories + 23 for editorial + 20 for concept_definition + 18 for substantive)
"""

import pandas as pd
import json
import os
import time
import argparse
import re
from ipcc_prompts_discourse_identification import (
    create_reference_related_prompt,
    create_stylistic_prompt,
    create_editorial_prompt,
    create_metacomment_prompt,
    create_noncomment_prompt,
    create_review_process_prompt,
    create_appreciative_prompt,
    create_data_factual_prompt,
    create_concept_definition_prompt,
    create_observation_prompt,
    create_substantive_prompt
)

def clean_text(text):
    """
    Clean text by decoding unicode escapes and removing problematic characters.
    
    Converts:
    - Unicode escapes (\u2013 → –, \u201c → ", etc.)
    - Newlines to spaces
    - Removes excessive whitespace
    - Removes corrupted escape sequences
    - Removes multi-byte UTF-8 corruption patterns
    
    Args:
        text: Input text string (may contain escape sequences)
    
    Returns:
        Cleaned text string with proper characters
    """
    if not text or pd.isna(text):
        return text
    
    # Convert to string
    text = str(text)
    
    # Decode unicode escapes (\u2013 → –, \u201c → ", etc.)
    try:
        # First encode to bytes, then decode treating backslash sequences as escapes
        text = text.encode('utf-8').decode('unicode-escape')
    except Exception as e:
        # If decoding fails, keep original
        # This catches cases where the text has actual backslashes that aren't escapes
        pass
    
    # Replace various forms of newlines with spaces
    text = text.replace('\\n', ' ').replace('\n', ' ')
    text = text.replace('\\r', ' ').replace('\r', ' ')
    text = text.replace('\\t', ' ').replace('\t', ' ')
    
    # Remove corrupted escape sequences (like \nu2Scf)
    # These are invalid unicode escapes that sometimes appear
    text = re.sub(r'\\[nu][0-9A-Za-z]{4,5}', ' ', text)
    
    # Remove multi-byte UTF-8 corruption patterns (from double-encoding issues)
    # These appear as sequences like: √C=√√É¢=Ā=√É
    corruption_patterns = [
        r'√C=√√É¢=Ā=√É',     # Specific common corruption
        r'√É=Ā=√É',          # Another common pattern
        r'√[C=É¢Ā√]{2,}',    # Variations with √ and garbled chars
        r'[√][^a-zA-Z0-9\s]{2,}',  # Square root followed by multiple special chars
    ]
    
    for pattern in corruption_patterns:
        text = re.sub(pattern, ' ', text)
    
    # Remove isolated special characters that are likely corruption
    # (not part of normal text - cent signs, macrons, etc.)
    text = re.sub(r'[¢Ā]', ' ', text)
    
    # Remove standalone √ symbols (square roots out of context)
    # Keep them if they're part of math like "√2" but remove random ones
    text = re.sub(r'(?<![0-9])√(?![0-9])', ' ', text)
    
    # Clean excessive whitespace (multiple spaces → single space)
    text = ' '.join(text.split())
    
    return text

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument("--ar-id", type=int, choices=[5, 6],
                   help="AR version (5 or 6)")
parser.add_argument("--model", type=str,
                   help="Model name")
parser.add_argument("--create-all", action="store_true",
                   help="Create chunks for all AR/model combinations")
parser.add_argument("--chunk-size", type=int, default=15000,
                   help="Lines per chunk (default: 15000 = ~150MB)")
args = parser.parse_args()

# Validate
if not args.create_all and (not args.ar_id or not args.model):
    print("❌ Error: Must specify --ar-id and --model, or use --create-all")
    exit(1)

# All combinations
ALL_COMBINATIONS = [
    {"ar_id": 5, "model": "llama-3.3-70b-versatile"},
    {"ar_id": 5, "model": "openai/gpt-oss-120b"},
    {"ar_id": 6, "model": "llama-3.3-70b-versatile"},
    {"ar_id": 6, "model": "openai/gpt-oss-120b"},
]

# Category definitions (order matters for sequential logic)
CATEGORIES = [
    ("reference_related", create_reference_related_prompt),
    ("stylistic", create_stylistic_prompt),
    ("editorial", create_editorial_prompt),
    ("metacomment", create_metacomment_prompt),
    ("non_comment", create_noncomment_prompt),
    ("review_process", create_review_process_prompt),
    ("appreciative", create_appreciative_prompt),
    ("data_factual", create_data_factual_prompt),
    ("concept_definition", create_concept_definition_prompt),
    ("observation", create_observation_prompt),
    ("substantive", create_substantive_prompt)
]

# Category-specific chunk sizes (lines per file)
# Editorial and substantive have longer prompts, so use smaller chunks
CATEGORY_CHUNK_SIZES = {
    "editorial": 8000,           # Longest prompts with distinction section (~90 MB)
    "concept_definition": 9000,  # Long prompts with distinction section (~100 MB)
    "substantive": 10000,        # Longer prompts (~100 MB)
    # All others use default chunk size (15K lines)
}

def get_column_names(ar_id):
    """Get appropriate column names based on AR version."""
    if ar_id == 5:
        return "comment_text", "comment_id"
    elif ar_id == 6:
        return "comment", "comment_id_researcher"

def create_chunked_batch_files(ar_id, model, default_chunk_size):
    """Create batch files in chunks directly from CSV."""
    
    # Setup paths
    data_file = f"rawdata/ar{ar_id}_master.csv"
    model_safe = model.replace('/', '_')
    output_dir = f"batch_files/ar{ar_id}_{model_safe}/"
    os.makedirs(output_dir, exist_ok=True)
    
    # Get column names
    comment_col, id_col = get_column_names(ar_id)
    
    print(f"\n{'='*80}")
    print(f"📦 Creating chunked batch files for AR{ar_id} + {model}")
    print(f"{'='*80}")
    print(f"  Data file: {data_file}")
    print(f"  Output dir: {output_dir}")
    print(f"  Comment column: {comment_col}")
    print(f"  ID column: {id_col}")
    print(f"  Default chunk size: {default_chunk_size:,} lines (~{default_chunk_size * 10 / 1024:.0f} MB)")
    print(f"  Editorial: {CATEGORY_CHUNK_SIZES.get('editorial', default_chunk_size):,} lines (~90 MB)")
    print(f"  Concept Definition: {CATEGORY_CHUNK_SIZES.get('concept_definition', default_chunk_size):,} lines (~100 MB)")
    print(f"  Substantive: {CATEGORY_CHUNK_SIZES.get('substantive', default_chunk_size):,} lines (~100 MB)")
    print(f"  Groq limit: 200 MB, 50,000 lines")
    print(f"  🧹 Text cleaning: ENABLED (unicode escapes, newlines, whitespace)")
    print(f"     → Master CSV unchanged, only batch files get cleaned text")
    
    # Load data
    print(f"\n📂 Loading data from {data_file}...")
    df = pd.read_csv(data_file)
    print(f"✅ Loaded {len(df):,} comments")
    
    # Verify required columns exist
    if comment_col not in df.columns:
        print(f"❌ Error: Column '{comment_col}' not found in data file")
        print(f"   Available columns: {', '.join(df.columns)}")
        return False
    if id_col not in df.columns:
        print(f"❌ Error: Column '{id_col}' not found in data file")
        print(f"   Available columns: {', '.join(df.columns)}")
        return False
    
    # Show example
    print(f"\n📋 Example comment:")
    print(f"   {id_col}: {df.iloc[0][id_col]}")
    print(f"   {comment_col}: {df.iloc[0][comment_col][:100]}...")
    
    print(f"\n📝 Creating chunked batch files...")
    
    total_files_created = 0
    
    # Create batch files for each category
    for category_name, prompt_function in CATEGORIES:
        # Get chunk size for this category (use default if not specified)
        chunk_size = CATEGORY_CHUNK_SIZES.get(category_name, default_chunk_size)
        
        print(f"\n   🔄 {category_name} (chunk size: {chunk_size:,})...", end=" ", flush=True)
        
        # Calculate chunks for this category
        num_chunks = (len(df) + chunk_size - 1) // chunk_size
        chunk_files = []
        
        for chunk_num in range(1, num_chunks + 1):
            # Calculate row range for this chunk
            start_idx = (chunk_num - 1) * chunk_size
            end_idx = min(start_idx + chunk_size, len(df))
            chunk_df = df.iloc[start_idx:end_idx]
            
            # Create chunk file
            chunk_file = f"{output_dir}{category_name}_batch_chunk{chunk_num}.jsonl"
            
            with open(chunk_file, 'w') as f:
                for idx, row in chunk_df.iterrows():
                    comment = row[comment_col]
                    response_text = row.get('response', '')
                    comment_id = row[id_col]
                    
                    # 🧹 CLEAN TEXT before creating prompt
                    # This removes unicode escapes (\u2013 → –), newlines, etc.
                    # Master CSV stays unchanged; only batch files get cleaned text
                    comment_clean = clean_text(comment)
                    response_text_clean = clean_text(response_text)
                    
                    # Build custom_id based on AR version
                    if ar_id == 5:
                        unique_id = row['index']
                    elif ar_id == 6:
                        unique_id = row['comment_id_researcher']
                    
                    key_value = row['key']
                    
                    # Create prompt with CLEANED text
                    prompt = prompt_function(comment_clean, response_text_clean)
                    
                    # Create batch request
                    batch_request = {
                        "custom_id": f"{category_name}__{unique_id}__{key_value}",
                        "method": "POST",
                        "url": "/v1/chat/completions",
                        "body": {
                            "model": model,
                            "messages": [{"role": "user", "content": prompt}],
                            "temperature": 0.1,
                            "top_p": 0.1,
                            "response_format": {"type": "json_object"}
                        }
                    }
                    
                    # Write as single line JSON
                    f.write(json.dumps(batch_request) + '\n')
            
            # Check file size
            file_size_mb = os.path.getsize(chunk_file) / (1024 * 1024)
            chunk_files.append((chunk_file, file_size_mb, len(chunk_df)))
            
            # Warn if too large
            if file_size_mb > 200:
                print(f"\n   ⚠️  WARNING: Chunk {chunk_num} is {file_size_mb:.1f} MB (over 200 MB limit!)")
                print(f"   💡 Need smaller chunk size for {category_name}")
        
        # Summary for this category
        total_size_mb = sum(size for _, size, _ in chunk_files)
        total_lines = sum(lines for _, _, lines in chunk_files)
        avg_size_mb = total_size_mb / len(chunk_files) if chunk_files else 0
        print(f"✅ {len(chunk_files)} chunks, avg {avg_size_mb:.1f} MB/chunk")
        
        total_files_created += len(chunk_files)
    
    print(f"\n{'='*80}")
    print(f"✅ AR{ar_id} + {model} complete!")
    print(f"   Total files created: {total_files_created}")
    print(f"{'='*80}")
    
    # Create consolidated file for random sampling
    print(f"\n📦 Creating consolidated file for random sampling...")
    consolidated_file = f"{output_dir}ALL_PROMPTS_consolidated.jsonl"
    
    consolidated_count = 0
    with open(consolidated_file, 'w') as consolidated:
        # Combine all chunk files from all categories
        for category_name, _ in CATEGORIES:
            chunk_num = 1
            while True:
                chunk_file = f"{output_dir}{category_name}_batch_chunk{chunk_num}.jsonl"
                if not os.path.exists(chunk_file):
                    break
                
                with open(chunk_file, 'r') as chunk:
                    for line in chunk:
                        consolidated.write(line)
                        consolidated_count += 1
                
                chunk_num += 1
    
    consolidated_size_mb = os.path.getsize(consolidated_file) / (1024 * 1024)
    print(f"✅ Consolidated file created: {consolidated_count:,} prompts, {consolidated_size_mb:.1f} MB")
    print(f"   📄 {consolidated_file}")
    print(f"   💡 Use this for random test sampling (not for batch submission)")
    
    return True

def main():
    """Main creation logic."""
    
    print("🚀 CREATING CHUNKED BATCH FILES")
    print("="*80)
    print(f"Default chunk size: {args.chunk_size:,} lines per file (~{args.chunk_size * 10 / 1024:.0f} MB)")
    print(f"Editorial: 8,000 lines (~90 MB) - Longest prompts with distinction section")
    print(f"Concept Definition: 9,000 lines (~100 MB) - Long prompts with distinction section")
    print(f"Substantive: 10,000 lines (~100 MB) - Longer prompts")
    print(f"Groq limits: 200 MB, 50,000 lines")
    print("="*80)
    
    start_time = time.time()
    successful = 0
    failed = 0
    
    if args.create_all:
        print("\n📦 Creating chunks for ALL combinations...")
        
        for combo in ALL_COMBINATIONS:
            success = create_chunked_batch_files(
                combo['ar_id'],
                combo['model'],
                args.chunk_size
            )
            
            if success:
                successful += 1
            else:
                failed += 1
                print(f"⚠️  Failed for AR{combo['ar_id']} + {combo['model']}")
    
    else:
        success = create_chunked_batch_files(
            args.ar_id,
            args.model,
            args.chunk_size
        )
        
        if success:
            successful += 1
        else:
            failed += 1
    
    elapsed = time.time() - start_time
    
    print("\n" + "="*80)
    print("🎉 CHUNKED BATCH FILE CREATION COMPLETE!")
    print("="*80)
    print(f"\n📊 Summary:")
    print(f"   • Successful combinations: {successful}")
    print(f"   • Failed combinations: {failed}")
    print(f"   • Time elapsed: {elapsed/60:.1f} minutes")
    
    if successful > 0:
        print(f"\n✅ Next steps:")
        print(f"   1. Submit batches: python 2_submit_batches.py --ar-id X --model Y")
        print(f"   2. Or submit all: (loop through each combination)")
        print(f"   3. Check status: python 2b_check_status.py --check-all")
        print(f"\n💡 Note: Editorial and substantive have more chunks (10K lines vs 20K)")

if __name__ == "__main__":
    main()
