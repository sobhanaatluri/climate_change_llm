"""
Parse Batch Results - One Row Per Result (With Text Cleaning)
==============================================================

Extracts all batch results and creates one row per result (no sequential logic).
Joins with master CSV to include comment text and metadata.
Cleans all text fields in the output for readability.

APPROACH:
- Loads all batch result files
- Extracts each result as-is (no filtering, no sequential logic)
- Parses custom_id to get category, unique_id, key
- Joins with master CSV to get comment text and other fields
- Cleans ALL text fields (comment_text, reasoning, keywords, etc.)
- Outputs one row per batch result

TEXT CLEANING:
- Decodes unicode escapes (\u2019 → ', \u201c → ", etc.)
- Removes newlines and excessive whitespace
- Removes corrupted escape sequences
- Applied to: comment_text, reasoning, keywords, all text fields

Usage:
    # Test mode - parse TEST results
    python 4_parse_and_classify.py --ar-id 5 --model llama-3.3-70b-versatile --test-mode
    
    # Full mode - parse ALL results
    python 4_parse_and_classify.py --ar-id 5 --model llama-3.3-70b-versatile

Arguments:
    --ar-id: AR version (5 or 6) [REQUIRED]
    --model: Model name [REQUIRED]
    --test-mode: Parse only TEST results

Output:
    Test mode: classified_TEST_ar{ar_id}_{model}.csv
    Full mode: classified_ar{ar_id}_{model}.csv
    
Output Structure:
    - One CSV file combining ALL chunk results
    - One row per batch result
    - Includes source_chunk_file to track which chunk each row came from
    - All text fields cleaned
    - Test: ~55 rows (if 55 test prompts)
    - Full: ~2 million rows (181K comments × 11 categories)
"""

import pandas as pd
import json
import os
import argparse
import glob
import re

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
parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True)
parser.add_argument("--model", type=str, required=True)
parser.add_argument("--test-mode", action="store_true",
                   help="Parse only TEST results")
args = parser.parse_args()

def get_column_names(ar_id):
    """Get appropriate column names based on AR version."""
    if ar_id == 5:
        return "comment_text", "comment_id", "index"
    elif ar_id == 6:
        return "comment", "comment_id_researcher", "comment_id_researcher"

def parse_batch_results(ar_id, model, test_mode=False):
    """Parse all batch results into one row per result."""
    
    model_safe = model.replace('/', '_')
    
    # Load master data
    data_file = f"rawdata/ar{ar_id}_master.csv"
    
    if not os.path.exists(data_file):
        print(f"❌ Master data file not found: {data_file}")
        return False
    
    print(f"\n{'='*80}")
    print(f"📄 PARSING BATCH RESULTS (NO SEQUENTIAL LOGIC)")
    print(f"{'='*80}")
    print(f"  AR Version: {ar_id}")
    print(f"  Model: {model}")
    print(f"  Test mode: {test_mode}")
    print(f"  Approach: One row per batch result")
    print(f"  🧹 Text cleaning: ENABLED (all text fields)")
    print(f"     → Decodes unicode escapes, removes newlines, cleans whitespace")
    print(f"{'='*80}")
    
    # Load master data for joining
    print(f"\n📂 Loading master data: {data_file}")
    master_df = pd.read_csv(data_file)
    comment_col, id_col, match_col = get_column_names(ar_id)
    print(f"✅ Loaded {len(master_df):,} comments")
    
    # Create lookup dictionary for fast joins
    print(f"   Building lookup index...")
    master_lookup = {}
    for idx, row in master_df.iterrows():
        unique_id = str(row[match_col])
        key_value = str(row['key'])
        composite_key = f"{unique_id}|{key_value}"
        master_lookup[composite_key] = row.to_dict()
    print(f"   ✅ Indexed {len(master_lookup):,} comment entries")
    
    # Find result files
    results_dir = "batch_results/"
    
    if test_mode:
        print(f"\n🧪 TEST MODE: Loading TEST results only")
        test_file = f"{results_dir}TEST_results_ar{ar_id}_{model_safe}.jsonl"
        
        if not os.path.exists(test_file):
            print(f"❌ TEST results not found: {test_file}")
            print(f"\n💡 Download first:")
            print(f"   python 3_download_results.py --ar-id {ar_id} --model {model}")
            return False
        
        result_files = [test_file]
        print(f"   📄 File: {os.path.basename(test_file)}")
    else:
        print(f"\n📥 Loading ALL result files from {results_dir}")
        
        # Find all result files (not TEST files)
        pattern = f"{results_dir}*_results_ar{ar_id}_{model_safe}*.jsonl"
        result_files = glob.glob(pattern)
        
        # Filter out TEST files
        result_files = [f for f in result_files if 'TEST_results' not in f]
        
        if not result_files:
            print(f"❌ No result files found!")
            print(f"   Pattern: {pattern}")
            return False
        
        result_files.sort()
        print(f"   📋 Found {len(result_files)} result files")
    
    # Parse all results
    print(f"\n🔄 Parsing results...")
    
    all_rows = []
    parse_errors = 0
    missing_in_master = 0
    
    for result_file in result_files:
        file_name = os.path.basename(result_file)
        
        with open(result_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                
                try:
                    result = json.loads(line)
                    
                    # Extract custom_id
                    custom_id = result.get('custom_id')
                    if not custom_id:
                        parse_errors += 1
                        continue
                    
                    # Parse custom_id: category__uniqueid__key
                    try:
                        parts = custom_id.split('__')
                        if len(parts) != 3:
                            print(f"   ⚠️  Invalid custom_id format: {custom_id}")
                            parse_errors += 1
                            continue
                        
                        category = parts[0]
                        unique_id = parts[1]
                        key_value = parts[2]
                        composite_key = f"{unique_id}|{key_value}"
                        
                    except Exception as e:
                        print(f"   ⚠️  Error parsing custom_id {custom_id}: {str(e)}")
                        parse_errors += 1
                        continue
                    
                    # Check for API errors
                    if 'error' in result and result['error'] is not None:
                        parse_errors += 1
                        continue
                    
                    # Extract response content
                    response = result.get('response', {})
                    body = response.get('body', {})
                    choices = body.get('choices', [])
                    
                    if not choices:
                        parse_errors += 1
                        continue
                    
                    message = choices[0].get('message', {})
                    content = message.get('content', '')
                    
                    # Parse JSON content
                    try:
                        classification = json.loads(content)
                    except json.JSONDecodeError as e:
                        parse_errors += 1
                        continue
                    
                    # Create output row
                    row = {
                        'batch_custom_id': custom_id,
                        'batch_category': category,
                        'source_chunk_file': file_name,  # Track which chunk file this came from
                    }
                    
                    # Add all classification fields (with text cleaning)
                    row['reasoning'] = clean_text(classification.get('reasoning'))
                    row['confidence_score'] = classification.get('confidence_score')
                    row['comment_type'] = clean_text(classification.get('comment_type'))
                    row['issue'] = clean_text(classification.get('issue'))
                    row['component'] = clean_text(classification.get('component'))
                    row['change_explicit'] = classification.get('change_explicit')
                    row['issue_explicit'] = classification.get('issue_explicit')
                    row['argument_explicit'] = classification.get('argument_explicit')
                    row['topic_explicit'] = classification.get('topic_explicit')
                    
                    # Handle list fields (convert to comma-separated strings, with cleaning)
                    issue_keywords = classification.get('issue_keywords', [])
                    if issue_keywords:
                        cleaned_keywords = [clean_text(str(k)) for k in issue_keywords]
                        row['issue_keywords'] = ', '.join(cleaned_keywords)
                    else:
                        row['issue_keywords'] = None
                    
                    change_keywords = classification.get('change_keywords', [])
                    if change_keywords:
                        cleaned_keywords = [clean_text(str(k)) for k in change_keywords]
                        row['change_keywords'] = ', '.join(cleaned_keywords)
                    else:
                        row['change_keywords'] = None
                    
                    row['audience_perception'] = clean_text(classification.get('audience_perception'))
                    
                    appreciative_keywords = classification.get('appreciative_keywords', [])
                    if appreciative_keywords:
                        cleaned_keywords = [clean_text(str(k)) for k in appreciative_keywords]
                        row['appreciative_keywords'] = ', '.join(cleaned_keywords)
                    else:
                        row['appreciative_keywords'] = None
                    
                    modal_keywords = classification.get('modal_keywords', [])
                    if modal_keywords:
                        cleaned_keywords = [clean_text(str(k)) for k in modal_keywords]
                        row['modal_keywords'] = ', '.join(cleaned_keywords)
                    else:
                        row['modal_keywords'] = None
                    
                    # Join with master data to get comment text and metadata
                    if composite_key in master_lookup:
                        master_row = master_lookup[composite_key]
                        
                        # Add comment text and ID fields (with text cleaning)
                        row['comment_text'] = clean_text(master_row.get(comment_col))
                        row['comment_id'] = master_row.get(id_col)
                        row['unique_id'] = unique_id
                        row['key'] = key_value
                        
                        # Add other useful fields from master (with text cleaning for text fields)
                        row['source_file'] = master_row.get('source_file')
                        row['chapter'] = clean_text(master_row.get('chapter'))
                        row['page'] = master_row.get('page')
                        row['response'] = clean_text(master_row.get('response'))
                        
                        # AR-specific fields
                        if ar_id == 5:
                            row['index'] = master_row.get('index')
                        elif ar_id == 6:
                            row['comment_id_researcher'] = master_row.get('comment_id_researcher')
                    else:
                        # Comment not found in master - still keep the result
                        row['comment_text'] = None
                        row['comment_id'] = None
                        row['unique_id'] = unique_id
                        row['key'] = key_value
                        missing_in_master += 1
                    
                    all_rows.append(row)
                    
                except Exception as e:
                    print(f"   ⚠️  Error processing line {line_num} in {file_name}: {str(e)}")
                    parse_errors += 1
                    continue
        
        # Count results from this file using source_chunk_file field
        file_result_count = len([r for r in all_rows if r.get('source_chunk_file') == file_name])
        print(f"   ✅ {file_name}: {file_result_count} results")
    
    print(f"\n✅ Parsing complete")
    print(f"   Total results: {len(all_rows):,}")
    print(f"   Parse errors: {parse_errors:,}")
    print(f"   Missing in master: {missing_in_master:,}")
    
    if not all_rows:
        print(f"\n❌ No results to save!")
        return False
    
    # Create DataFrame
    print(f"\n📊 Creating DataFrame...")
    df = pd.DataFrame(all_rows)
    
    # Save results
    if test_mode:
        output_file = f"classified_TEST_ar{ar_id}_{model_safe}.csv"
    else:
        output_file = f"classified_ar{ar_id}_{model_safe}.csv"
    
    print(f"\n💾 Saving to {output_file}...")
    df.to_csv(output_file, index=False)
    
    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"✅ Saved: {file_size_mb:.1f} MB")
    
    # Summary statistics
    print(f"\n{'='*80}")
    print(f"📊 RESULTS SUMMARY")
    print(f"{'='*80}")
    
    print(f"\nTotal rows: {len(df):,} (one per batch result)")
    print(f"Unique comments: {df['unique_id'].nunique():,}")
    print(f"Categories: {df['batch_category'].nunique()}")
    
    print(f"\nBreakdown by category:")
    category_counts = df['batch_category'].value_counts()
    for category, count in category_counts.items():
        pct = (count / len(df)) * 100
        print(f"   {category}: {count:,} ({pct:.1f}%)")
    
    print(f"\nBreakdown by comment_type:")
    type_counts = df['comment_type'].value_counts()
    for comment_type, count in type_counts.items():
        pct = (count / len(df)) * 100
        print(f"   {comment_type}: {count:,} ({pct:.1f}%)")
    
    print(f"\n{'='*80}")
    print(f"🎉 COMPLETE!")
    print(f"{'='*80}")
    print(f"\n✅ Output file: {output_file}")
    print(f"   Structure: One row per batch result")
    print(f"   Total rows: {len(df):,}")
    
    if test_mode:
        print(f"\n💡 Test completed successfully!")
        print(f"   Review the results, then run full parsing:")
        print(f"   python 4_parse_and_classify.py --ar-id {ar_id} --model {model}")
    else:
        print(f"\n💡 Full results parsed!")
        print(f"   Each comment has {len(df) / df['unique_id'].nunique():.1f} rows on average")
        print(f"   (one per category that processed it)")
    
    return True

if __name__ == "__main__":
    success = parse_batch_results(args.ar_id, args.model, args.test_mode)
    
    if not success:
        exit(1)
