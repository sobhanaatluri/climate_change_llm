"""
Parse Element Extraction Results
================================

Parses downloaded JSONL results and creates structured CSV output.
Joins with discourse-filtered data to include comment text and metadata.

Usage:
    # Test mode - parse TEST results
    python 4_parse_results.py --ar-id 5 --model llama-3.3-70b-versatile --test-mode
    
    # Full mode - parse ALL results
    python 4_parse_results.py --ar-id 5 --model llama-3.3-70b-versatile

Arguments:
    --ar-id: AR version (5 or 6) [REQUIRED]
    --model: Model name [REQUIRED]
    --test-mode: Parse only TEST results

Output:
    Test mode: results_parsed/extracted_TEST_ar{ar_id}_{model}.csv
    Full mode: results_parsed/extracted_ar{ar_id}_{model}.csv
    
Output Columns:
    - All columns from discourse-filtered input (preserved)
    - context_objects_items, context_objects_source_spans, context_objects_confidence, etc.
    - extraction_status: "success" if a result line was parsed for this comment (from main or retry), else "failure"
    All comments from the discourse-filtered CSV appear in the output. If retry results exist
    (results_raw/ar{ar_id}_RETRY_{model}/), they are merged: retry successes fill in for IDs missing from main.
"""

import pandas as pd
import json
import os
import argparse
import glob
import re


# =============================================================================
# CONFIGURATION - paths relative to script (works from Iteration 2 / Dropbox)
# =============================================================================
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
_discourse_1 = os.path.join(_project_root, "0b. discourse_filtered_results")
_discourse_2 = os.path.join(_project_root, "discourse_filtered_results")
INPUT_DIR = _discourse_1 if os.path.isdir(_discourse_1) else _discourse_2
RESULTS_RAW_DIR = os.path.join(_script_dir, "results_raw")
RESULTS_PARSED_DIR = os.path.join(_script_dir, "results_parsed")
# =============================================================================


def clean_text(text):
    """
    Clean text by decoding unicode escapes and removing problematic characters.
    """
    if not text or pd.isna(text):
        return text
    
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


def list_to_string(lst):
    """Convert a list to a pipe-separated string for CSV storage."""
    if not lst or not isinstance(lst, list):
        return ""
    return " | ".join(str(item) for item in lst)


def confidence_to_string(lst):
    """Convert confidence list to comma-separated string."""
    if not lst or not isinstance(lst, list):
        return ""
    return ", ".join(f"{val:.2f}" if isinstance(val, (int, float)) else str(val) for val in lst)


# Parse arguments
parser = argparse.ArgumentParser(description="Parse element extraction results")
parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True,
                   help="AR version (5 or 6)")
parser.add_argument("--model", type=str, required=True,
                   help="Model name")
parser.add_argument("--test-mode", action="store_true",
                   help="Parse only TEST results")
args = parser.parse_args()


def get_id_column(ar_id):
    """Get the appropriate ID column name based on AR version."""
    return "index" if ar_id == 5 else "comment_id_researcher"


def parse_element_results(ar_id, model, test_mode=False):
    """Parse element extraction results into structured CSV."""
    
    model_safe = model.replace('/', '_')
    id_col = get_id_column(ar_id)
    
    # Paths
    if test_mode:
        raw_results_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_TEST_{model_safe}"
    else:
        raw_results_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_{model_safe}"
    
    # Map model name to input file suffix
    if "llama" in model.lower():
        input_suffix = "llama-3.3-70b-versatile"
    elif "openai" in model.lower() or "gpt" in model.lower():
        input_suffix = "openai_gpt-oss-120b"
    else:
        input_suffix = model_safe
    
    input_file = f"{INPUT_DIR}/discourse_filtered_ar{ar_id}_{input_suffix}.csv"
    
    print(f"\n{'='*80}")
    print(f"📄 PARSING ELEMENT EXTRACTION RESULTS")
    print(f"{'='*80}")
    print(f"  AR Version: {ar_id}")
    print(f"  Model: {model}")
    print(f"  Test mode: {test_mode}")
    print(f"  ID column: {id_col}")
    print(f"{'='*80}")
    
    # Load discourse-filtered data for joining
    print(f"\n📂 Loading discourse-filtered data...")
    print(f"   File: {input_file}")
    
    if not os.path.exists(input_file):
        print(f"❌ Input file not found: {input_file}")
        return False
    
    base_df = pd.read_csv(input_file)
    base_df[id_col] = base_df[id_col].astype(str)
    print(f"✅ Loaded {len(base_df):,} comments (base = all discourse-filtered rows)")
    
    # Find result files
    if test_mode:
        print(f"\n🧪 TEST MODE: Loading TEST results from {raw_results_dir}")
        test_file = f"{raw_results_dir}/TEST_results.jsonl"
        chunk_files = sorted(glob.glob(f"{raw_results_dir}/chunk*_results.jsonl"))
        if os.path.exists(test_file):
            result_files = [test_file]
        elif chunk_files:
            result_files = chunk_files
        else:
            print(f"⚠️  No TEST result files in {raw_results_dir}; outputting all discourse rows with extraction_status=failure.")
            result_files = []
    else:
        print(f"\n📥 Loading result files from {raw_results_dir}")
        result_files = sorted(glob.glob(f"{raw_results_dir}/chunk*_results.jsonl"))
        if not result_files:
            print(f"⚠️  No result files found; outputting all discourse rows with extraction_status=failure.")
        else:
            print(f"   📋 Found {len(result_files)} result file(s)")
    
    # Retry results (merge in only for IDs not already present)
    retry_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_RETRY_{model_safe}"
    retry_files = []
    if not test_mode and os.path.isdir(retry_dir):
        retry_path = f"{retry_dir}/RETRY_results.jsonl"
        if os.path.exists(retry_path):
            retry_files = [retry_path]
            print(f"   📋 Retry results found: {retry_path}")
    
    # Parse all results into extraction_by_id (comment_id -> extraction row dict)
    print(f"\n🔄 Parsing results...")
    extraction_by_id = {}
    parse_errors = 0

    for result_file in result_files:
        file_name = os.path.basename(result_file)
        file_rows = 0

        with open(result_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    result = json.loads(line)
                    custom_id = result.get('custom_id')
                    if not custom_id:
                        parse_errors += 1
                        continue
                    comment_id = str(custom_id)
                    if 'error' in result and result['error'] is not None:
                        parse_errors += 1
                        continue
                    response = result.get('response', {})
                    body = response.get('body', {})
                    choices = body.get('choices', [])
                    if not choices:
                        parse_errors += 1
                        continue
                    message = choices[0].get('message', {})
                    content = message.get('content', '')
                    try:
                        extraction = json.loads(content)
                    except json.JSONDecodeError:
                        parse_errors += 1
                        continue
                    row = {'source_file': file_name}
                    for element in ['context_objects', 'problem', 'solution', 'justification']:
                        element_data = extraction.get(element, {})
                        if isinstance(element_data, dict):
                            items = element_data.get('items', [])
                            spans = element_data.get('source_spans', [])
                            conf = element_data.get('confidence', [])
                        else:
                            items, spans, conf = [], [], []
                        items = [clean_text(str(i)) for i in items] if items else []
                        spans = [clean_text(str(s)) for s in spans] if spans else []
                        row[f'{element}_items'] = list_to_string(items)
                        row[f'{element}_source_spans'] = list_to_string(spans)
                        row[f'{element}_confidence'] = confidence_to_string(conf)
                        row[f'{element}_count'] = len(items)
                    extraction_by_id[comment_id] = row
                    file_rows += 1
                except Exception as e:
                    print(f"   ⚠️  Error on line {line_num} in {file_name}: {str(e)}")
                    parse_errors += 1
                    continue
        print(f"   ✅ {file_name}: {file_rows:,} results")

    # Merge retry results (only for IDs not already in extraction_by_id)
    for result_file in retry_files:
        file_name = os.path.basename(result_file)
        file_rows = 0
        with open(result_file, 'r') as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    result = json.loads(line)
                    custom_id = result.get('custom_id')
                    if not custom_id:
                        parse_errors += 1
                        continue
                    comment_id = str(custom_id)
                    if comment_id in extraction_by_id:
                        continue  # already have from main
                    if 'error' in result and result['error'] is not None:
                        parse_errors += 1
                        continue
                    response = result.get('response', {})
                    body = response.get('body', {})
                    choices = body.get('choices', [])
                    if not choices:
                        parse_errors += 1
                        continue
                    message = choices[0].get('message', {})
                    content = message.get('content', '')
                    try:
                        extraction = json.loads(content)
                    except json.JSONDecodeError:
                        parse_errors += 1
                        continue
                    row = {'source_file': file_name}
                    for element in ['context_objects', 'problem', 'solution', 'justification']:
                        element_data = extraction.get(element, {})
                        if isinstance(element_data, dict):
                            items = element_data.get('items', [])
                            spans = element_data.get('source_spans', [])
                            conf = element_data.get('confidence', [])
                        else:
                            items, spans, conf = [], [], []
                        items = [clean_text(str(i)) for i in items] if items else []
                        spans = [clean_text(str(s)) for s in spans] if spans else []
                        row[f'{element}_items'] = list_to_string(items)
                        row[f'{element}_source_spans'] = list_to_string(spans)
                        row[f'{element}_confidence'] = confidence_to_string(conf)
                        row[f'{element}_count'] = len(items)
                    extraction_by_id[comment_id] = row
                    file_rows += 1
                except Exception as e:
                    print(f"   ⚠️  Error on line {line_num} in {file_name}: {str(e)}")
                    parse_errors += 1
        print(f"   ✅ {file_name}: {file_rows:,} results (merged for missing IDs only)")

    print(f"\n✅ Parsing complete")
    print(f"   Successful extractions: {len(extraction_by_id):,}")
    print(f"   Parse errors: {parse_errors:,}")

    # Build output: all base (discourse) rows + extraction columns + extraction_status
    print(f"\n📊 Building output (all {len(base_df):,} discourse rows)...")
    element_cols = []
    for element in ['context_objects', 'problem', 'solution', 'justification']:
        element_cols.extend([
            f'{element}_items', f'{element}_source_spans',
            f'{element}_confidence', f'{element}_count'
        ])
    empty_extraction = {c: "" for c in element_cols}
    for element in ['context_objects', 'problem', 'solution', 'justification']:
        empty_extraction[f'{element}_count'] = 0
    empty_extraction["source_file"] = ""
    out_rows = []
    for _, row in base_df.iterrows():
        cid = str(row[id_col])
        out_row = row.to_dict()
        ext = extraction_by_id.get(cid, empty_extraction)
        for k, v in ext.items():
            out_row[k] = v
        out_row["extraction_status"] = "success" if cid in extraction_by_id else "failure"
        out_rows.append(out_row)
    df = pd.DataFrame(out_rows)
    col_order = [c for c in base_df.columns.tolist() + element_cols + ["source_file", "extraction_status"] if c in df.columns]
    df = df[col_order]
    
    # Create output directory
    os.makedirs(RESULTS_PARSED_DIR, exist_ok=True)
    
    # Save results
    if test_mode:
        output_file = f"{RESULTS_PARSED_DIR}/extracted_TEST_ar{ar_id}_{model_safe}.csv"
    else:
        output_file = f"{RESULTS_PARSED_DIR}/extracted_ar{ar_id}_{model_safe}.csv"
    
    print(f"\n💾 Saving to {output_file}...")
    df.to_csv(output_file, index=False)
    
    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"✅ Saved: {file_size_mb:.1f} MB")
    
    # ========================================================================
    # SUMMARY STATISTICS
    # ========================================================================
    print(f"\n{'='*80}")
    print(f"📊 EXTRACTION SUMMARY")
    print(f"{'='*80}")
    n_success = (df["extraction_status"] == "success").sum()
    n_failure = (df["extraction_status"] == "failure").sum()
    print(f"\n📋 Overall:")
    print(f"   Total comments: {len(df):,} (all discourse rows preserved)")
    print(f"   extraction_status success: {n_success:,}")
    print(f"   extraction_status failure: {n_failure:,}")
    
    # Element counts
    print(f"\n📦 Elements Extracted:")
    for element in ['context_objects', 'problem', 'solution', 'justification']:
        count_col = f'{element}_count'
        total = df[count_col].sum()
        non_zero = (df[count_col] > 0).sum()
        avg = df[count_col].mean()
        print(f"   {element}:")
        print(f"      Total extracted: {total:,}")
        print(f"      Comments with ≥1: {non_zero:,} ({100*non_zero/len(df):.1f}%)")
        print(f"      Average per comment: {avg:.2f}")
    
    # Distribution of element counts
    print(f"\n📈 Distribution of total elements per comment:")
    df['total_elements'] = (df['context_objects_count'] + df['problem_count'] + 
                            df['solution_count'] + df['justification_count'])
    
    print(f"   0 elements: {(df['total_elements'] == 0).sum():,} comments")
    print(f"   1-5 elements: {((df['total_elements'] >= 1) & (df['total_elements'] <= 5)).sum():,} comments")
    print(f"   6-10 elements: {((df['total_elements'] >= 6) & (df['total_elements'] <= 10)).sum():,} comments")
    print(f"   11+ elements: {(df['total_elements'] > 10).sum():,} comments")
    print(f"   Average: {df['total_elements'].mean():.2f}")
    print(f"   Max: {df['total_elements'].max()}")
    
    # Sample extractions (for test mode, show more detail)
    if test_mode:
        print(f"\n{'='*80}")
        print(f"📝 SAMPLE EXTRACTIONS (first 10 comments)")
        print(f"{'='*80}")
        
        for i, (_, row) in enumerate(df.head(10).iterrows()):
            print(f"\n--- Comment {i+1} ({row[id_col]}) ---")
            print(f"Text: {row['comment_text']}")
            print(f"\nExtractions:")
            for element in ['context_objects', 'problem', 'solution', 'justification']:
                items = row[f'{element}_items']
                if items:
                    print(f"  {element}: {items}")
                else:
                    print(f"  {element}: (none)")
    
    print(f"\n{'='*80}")
    print(f"🎉 COMPLETE!")
    print(f"{'='*80}")
    print(f"\n✅ Output file: {output_file}")
    print(f"   Total comments: {len(df):,}")
    
    if test_mode:
        print(f"\n💡 Test completed successfully!")
        print(f"   Review the results above, then run full parsing:")
        print(f"   python 4_parse_results.py --ar-id {ar_id} --model {model}")
    
    return True


if __name__ == "__main__":
    success = parse_element_results(args.ar_id, args.model, args.test_mode)
    
    if not success:
        exit(1)
