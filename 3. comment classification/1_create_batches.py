"""
Create Batch Files for Comment Classification
================================================

Creates batch files for comment-level classification. Three API requests per comment (one per lens: Technical, Behavioral, Moral).

Input:
  FULL:     discourse_filtered_ar{ar_id}_{model}.csv (0b. discourse_filtered_results)
  TEST-CSV: extracted_TEST_ar{ar_id}_{model}.csv (1b. component_extraction_results)
            Same sample as component extraction/classification TEST-CSV.

Output: JSONL batch files (one line per comment per lens = 3 lines per comment), chunked by line count.

Usage:
    python 1_create_batches.py --ar-id 6 --model llama-3.3-70b-versatile
    python 1_create_batches.py --ar-id 6 --model llama-3.3-70b-versatile --use-test-extraction
    python 1_create_batches.py --create-all
"""

import pandas as pd
import json
import os
import re
import sys
import argparse

_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)
from ipcc_prompts_comment_classification import create_comment_classification_prompt, LENSES


# =============================================================================
# CONFIGURATION - paths relative to script directory
# =============================================================================
_project_root = os.path.dirname(_script_dir)
_discourse_1 = os.path.join(_project_root, "0b. discourse_filtered_results")
_discourse_2 = os.path.join(_project_root, "discourse_filtered_results")
DISCOURSE_FILTERED_DIR = _discourse_1 if os.path.isdir(_discourse_1) else _discourse_2
_extraction_1 = os.path.join(_project_root, "1. component_extraction", "results_parsed")
_extraction_2 = os.path.join(_project_root, "component_extraction", "results_parsed")
EXTRACTION_RESULTS_DIR = _extraction_1 if os.path.isdir(_extraction_1) else _extraction_2
_comp_class_1 = os.path.join(_project_root, "2. component_classification", "results_parsed")
_comp_class_2 = os.path.join(_project_root, "component_classification", "results_parsed")
COMPONENT_CLASSIFICATION_PARSED = _comp_class_1 if os.path.isdir(_comp_class_1) else _comp_class_2
OUTPUT_DIR = os.path.join(_script_dir, "batch_files")
METADATA_DIR = os.path.join(_script_dir, "metadata")

DEFAULT_CHUNK_SIZE = 10_000


def clean_text(text):
    """Clean comment text for prompts."""
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return ""
    text = str(text)
    try:
        text = text.encode("utf-8").decode("unicode-escape")
    except Exception:
        pass
    text = text.replace("\\n", " ").replace("\n", " ")
    text = text.replace("\\r", " ").replace("\r", " ")
    text = text.replace("\\t", " ").replace("\t", " ")
    text = re.sub(r"\\[nu][0-9A-Za-z]{4,5}", " ", text)
    text = " ".join(text.split())
    return text


def get_model_suffix(model_name):
    """Return CSV suffix for model name."""
    if "llama" in model_name.lower():
        return "llama-3.3-70b-versatile"
    if "openai" in model_name.lower() or "gpt" in model_name.lower():
        return "openai_gpt-oss-120b"
    return model_name.replace("/", "_")


def get_input_file(ar_id, model_name, use_test_csv: bool = False):
    """
    Path to input CSV for comment classification.
    Base is always component classification output (run component classification first).
    Final CSV will have comp_* (component-level) and comment_* (comment-level) columns.
    """
    suffix = get_model_suffix(model_name)
    if use_test_csv:
        return os.path.join(COMPONENT_CLASSIFICATION_PARSED, f"classified_TESTCSV_ar{ar_id}_{suffix}.csv")
    return os.path.join(COMPONENT_CLASSIFICATION_PARSED, f"classified_ar{ar_id}_{suffix}.csv")


def create_retry_batch(ar_id, model_name):
    """Create retry batch from failed_custom_ids (run 3b_identify_failed_requests first)."""
    import json as _json
    model_safe = model_name.replace("/", "_")
    failed_file = os.path.join(METADATA_DIR, "failed_custom_ids_ar{}_{}.json".format(ar_id, model_safe))
    if not os.path.exists(failed_file):
        print("❌ Failed IDs file not found:", failed_file)
        print("   Run first: python 3b_identify_failed_requests.py --ar-id {} --model {}".format(ar_id, model_name))
        return False
    with open(failed_file, "r") as f:
        failed_ids = _json.load(f)
    if not failed_ids:
        print("✅ No failed IDs to retry.")
        return True
    input_file = get_input_file(ar_id, model_name, use_test_csv=False)
    if not os.path.exists(input_file):
        print("❌ Input file not found:", input_file)
        return False
    df = pd.read_csv(input_file)
    id_col = "index" if ar_id == 5 else "comment_id_researcher"
    df[id_col] = df[id_col].astype(str)
    row_by_id = df.set_index(id_col).to_dict("index")
    output_subdir = os.path.join(OUTPUT_DIR, "ar{}_RETRY_{}".format(ar_id, model_safe))
    os.makedirs(output_subdir, exist_ok=True)
    retry_file = os.path.join(output_subdir, "retry_batch.jsonl")
    n = 0
    with open(retry_file, "w") as f:
        for cid in failed_ids:
            parts = str(cid).split("|")
            if len(parts) != 2:
                continue
            comment_id, lens = str(parts[0]).strip(), parts[1].strip().lower()
            if comment_id not in row_by_id:
                continue
            row = row_by_id[comment_id]
            comment = clean_text(row.get("comment_text", ""))
            if not comment:
                continue
            if lens not in ("technical", "behavioral", "moral"):
                continue
            prompt = create_comment_classification_prompt(lens=lens, comment=comment)
            batch_request = {
                "custom_id": cid,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {
                    "model": model_name,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.1,
                    "top_p": 0.1,
                    "response_format": {"type": "json_object"},
                },
            }
            f.write(json.dumps(batch_request) + "\n")
            n += 1
    print("\n✅ Retry batch created: {} ({} requests)".format(retry_file, n))
    print("   Next: python 2_submit_batches.py --ar-id {} --model {} --retry".format(ar_id, model_name))
    return True


def create_batch_files(ar_id, model_name, chunk_size=DEFAULT_CHUNK_SIZE, use_test_csv: bool = False):
    """
    Create comment classification batch files.

    One request per comment. FULL uses discourse-filtered CSV; TEST-CSV uses
    extracted_TEST from 1b (same sample as component extraction/classification).
    """
    input_file = get_input_file(ar_id, model_name, use_test_csv=use_test_csv)
    model_safe = model_name.replace("/", "_")
    mode_tag = "TEST_" if use_test_csv else ""
    output_subdir = os.path.join(OUTPUT_DIR, f"ar{ar_id}_{mode_tag}{model_safe}")
    os.makedirs(output_subdir, exist_ok=True)

    id_col = "index" if ar_id == 5 else "comment_id_researcher"

    print(f"\n{'='*80}")
    label_suffix = " [TEST-CSV - same sample as component extraction]" if use_test_csv else ""
    print(f"📦 Creating comment classification batches for AR{ar_id} + {model_name}{label_suffix}")
    print(f"{'='*80}")
    print(f"  Input:  {input_file}")
    print(f"  Output: {output_subdir}")
    print(f"  ID col: {id_col}")
    print(f"  Chunk:  {chunk_size:,} requests per file")
    print(f"{'='*80}")

    if not os.path.exists(input_file):
        print(f"❌ Input file not found: {input_file}")
        print("   Run component classification first (2. component_classification): create batches, submit, download, then 4_parse_results.py")
        return False

    df = pd.read_csv(input_file)
    print(f"✅ Loaded {len(df):,} rows")

    if id_col not in df.columns:
        print(f"❌ Missing column: {id_col}")
        print(f"   Available: {', '.join(df.columns)}")
        return False
    if "comment_text" not in df.columns:
        print(f"❌ Missing column: comment_text")
        return False

    total_requests = 0
    chunk_num = 1
    lines_in_chunk = 0
    chunk_file = os.path.join(output_subdir, f"comment_classification_batch_chunk{chunk_num}.jsonl")
    f = open(chunk_file, "w")
    chunk_files = []

    try:
        for _, row in df.iterrows():
            comment_id = row[id_col]
            comment_raw = row["comment_text"]
            comment = clean_text(comment_raw)
            if not comment:
                continue

            for lens in LENSES:
                prompt = create_comment_classification_prompt(lens=lens, comment=comment)
                custom_id = f"{comment_id}|{lens}"
                batch_request = {
                    "custom_id": custom_id,
                    "method": "POST",
                    "url": "/v1/chat/completions",
                    "body": {
                        "model": model_name,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.1,
                        "top_p": 0.1,
                        "response_format": {"type": "json_object"},
                    },
                }
                f.write(json.dumps(batch_request) + "\n")
                total_requests += 1
                lines_in_chunk += 1

            if lines_in_chunk >= chunk_size:
                f.close()
                size_mb = os.path.getsize(chunk_file) / (1024 * 1024)
                chunk_files.append((chunk_file, size_mb, lines_in_chunk))
                if size_mb > 200:
                    print(f"   ⚠️  Chunk {chunk_num} is {size_mb:.1f} MB (over 200 MB)")
                print(f"   ✅ Chunk {chunk_num}: {lines_in_chunk:,} requests, {size_mb:.1f} MB")
                chunk_num += 1
                lines_in_chunk = 0
                chunk_file = os.path.join(
                    output_subdir, f"comment_classification_batch_chunk{chunk_num}.jsonl"
                )
                f = open(chunk_file, "w")
        if lines_in_chunk > 0:
            f.close()
            size_mb = os.path.getsize(chunk_file) / (1024 * 1024)
            chunk_files.append((chunk_file, size_mb, lines_in_chunk))
            print(f"   ✅ Chunk {chunk_num}: {lines_in_chunk:,} requests, {size_mb:.1f} MB")
        else:
            f.close()
            if os.path.exists(chunk_file) and os.path.getsize(chunk_file) == 0:
                try:
                    os.remove(chunk_file)
                except OSError:
                    pass
    except Exception:
        try:
            f.close()
        except Exception:
            pass
        raise

    total_mb = sum(mb for _, mb, _ in chunk_files)
    print(f"\n{'='*80}")
    print(f"✅ Done: {total_requests:,} requests in {len(chunk_files)} file(s), {total_mb:.1f} MB total")
    print(f"   Output: {output_subdir}")
    print(f"{'='*80}\n")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Create comment classification batch files (one request per comment)"
    )
    parser.add_argument("--ar-id", type=int, choices=[5, 6], help="AR version (5 or 6)")
    parser.add_argument("--model", type=str, help="Model name (e.g. llama-3.3-70b-versatile)")
    parser.add_argument(
        "--create-all",
        action="store_true",
        help="Create batches for all AR/model combinations that have input files",
    )
    parser.add_argument(
        "--use-test-extraction",
        action="store_true",
        dest="use_test_csv",
        help="TEST-CSV: Use same sample as component extraction (extracted_TEST from 1b)",
    )
    parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="Create retry batch from failed_custom_ids (run 3b_identify_failed_requests first)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Requests per chunk file (default: {DEFAULT_CHUNK_SIZE})",
    )
    args = parser.parse_args()

    if args.retry_failed:
        print("🚀 CREATING RETRY BATCH (COMMENT CLASSIFICATION)")
        print("=" * 80)
        ok = create_retry_batch(args.ar_id, args.model)
        exit(0 if ok else 1)

    if args.create_all:
        created = 0
        for ar_id in [5, 6]:
            for model_key, model_name in [("llama", "llama-3.3-70b-versatile"), ("openai", "openai/gpt-oss-120b")]:
                for use_test in [False, True]:
                    path = get_input_file(ar_id, model_name, use_test_csv=use_test)
                    if os.path.exists(path):
                        if create_batch_files(ar_id, model_name, args.chunk_size, use_test_csv=use_test):
                            created += 1
        print(f"Created batches for {created} configuration(s).")
        return

    if args.ar_id is None or args.model is None:
        parser.error("--ar-id and --model required unless --create-all")
    create_batch_files(args.ar_id, args.model, args.chunk_size, use_test_csv=args.use_test_csv)


if __name__ == "__main__":
    main()
