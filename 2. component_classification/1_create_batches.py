"""
Create Batch Files for Component Classification
================================================

Creates batch files from component-extraction results. For each comment, creates
up to 12 classification prompts (4 component types × 3 lenses), but only when
that component's extracted list is non-empty.

Input: extracted_ar{ar_id}_{model}.csv from extraction results
Output: JSONL batch files (one line per classification request), chunked by line count.

Usage:
    cd "2. component_classification"
    python 1_create_batches.py --ar-id 5 --model llama-3.3-70b-versatile
    python 1_create_batches.py --ar-id 6 --model llama-3.3-70b-versatile
    python 1_create_batches.py --create-all
"""

import pandas as pd
import json
import os
import re
import sys
import argparse
import time

_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)
from ipcc_prompts_component_classification import create_component_classification_prompt


# =============================================================================
# CONFIGURATION
# =============================================================================
# Input: read directly from component extraction's results_parsed (works local + server)
_project_root = os.path.dirname(_script_dir)
_extraction_parsed_1 = os.path.join(_project_root, "1. component_extraction", "results_parsed")
_extraction_parsed_2 = os.path.join(_project_root, "component_extraction", "results_parsed")
INPUT_DIR = _extraction_parsed_1 if os.path.isdir(_extraction_parsed_1) else _extraction_parsed_2

OUTPUT_DIR = os.path.join(_script_dir, "batch_files")
METADATA_DIR = os.path.join(_script_dir, "metadata")

# Extraction output uses " | " (space-pipe-space) between items
ITEMS_DELIMITER = " | "

LENSES = ["technical", "behavioral", "moral"]
COMPONENT_COLUMNS = {
    "objects": "context_objects_items",
    "problems": "problem_items",
    "solutions": "solution_items",
    "justifications": "justification_items",
}

# Requests per chunk file (one request = one line)
DEFAULT_CHUNK_SIZE = 10_000


def clean_text(text):
    """
    Clean text by decoding unicode escapes and removing problematic characters.
    """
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


def pipe_sep_to_json_list(pipe_sep_str):
    """
    Convert extraction's pipe-separated items string to a JSON array string.

    Extraction uses " | " (space-pipe-space). Returns e.g. '["a", "b", "c"]'.
    Empty or invalid input returns '[]'.
    """
    if pipe_sep_str is None or (isinstance(pipe_sep_str, float) and pd.isna(pipe_sep_str)):
        return "[]"
    s = str(pipe_sep_str).strip()
    if not s:
        return "[]"
    parts = [p.strip() for p in s.split(ITEMS_DELIMITER) if p.strip()]
    return json.dumps(parts)


def is_non_empty_items(pipe_sep_str):
    """True if the pipe-separated items string has at least one item."""
    if pipe_sep_str is None or (isinstance(pipe_sep_str, float) and pd.isna(pipe_sep_str)):
        return False
    s = str(pipe_sep_str).strip()
    if not s:
        return False
    parts = [p.strip() for p in s.split(ITEMS_DELIMITER) if p.strip()]
    return len(parts) > 0


def get_input_file(ar_id, model_name, use_test_extraction: bool = False):
    """
    Path to extraction results CSV.

    Full mode: extracted_ar{ar_id}_{model}.csv
    Test-extraction mode: extracted_TEST_ar{ar_id}_{model}.csv
    """
    if "llama" in model_name.lower():
        suffix = "llama-3.3-70b-versatile"
    elif "openai" in model_name.lower() or "gpt" in model_name.lower():
        suffix = "openai_gpt-oss-120b"
    else:
        suffix = model_name.replace("/", "_")
    prefix = "extracted_TEST_ar" if use_test_extraction else "extracted_ar"
    return os.path.join(INPUT_DIR, f"{prefix}{ar_id}_{suffix}.csv")


def create_retry_batch(ar_id, model_name):
    """Create retry batch from failed_custom_ids (run 3b_identify_failed_requests first)."""
    import json as _json
    model_safe = model_name.replace("/", "_")
    failed_file = os.path.join(METADATA_DIR, f"failed_custom_ids_ar{ar_id}_{model_safe}.json")
    if not os.path.exists(failed_file):
        print("❌ Failed IDs file not found:", failed_file)
        print("   Run first: python 3b_identify_failed_requests.py --ar-id {} --model {}".format(ar_id, model_name))
        return False
    with open(failed_file, "r") as f:
        failed_ids = _json.load(f)
    if not failed_ids:
        print("✅ No failed IDs to retry.")
        return True
    input_file = get_input_file(ar_id, model_name, use_test_extraction=False)
    if not os.path.exists(input_file):
        print("❌ Input file not found:", input_file)
        return False
    df = pd.read_csv(input_file)
    id_col = "index" if ar_id == 5 else "comment_id_researcher"
    df[id_col] = df[id_col].astype(str)
    row_by_id = df.set_index(id_col).to_dict("index")
    output_subdir = os.path.join(OUTPUT_DIR, f"ar{ar_id}_RETRY_{model_safe}")
    os.makedirs(output_subdir, exist_ok=True)
    retry_file = os.path.join(output_subdir, "retry_batch.jsonl")
    n = 0
    with open(retry_file, "w") as f:
        for cid in failed_ids:
            parts = str(cid).split("|")
            if len(parts) != 3:
                continue
            comment_id, lens, component_type = parts[0].strip(), parts[1].strip().lower(), parts[2].strip().lower()
            if comment_id not in row_by_id:
                continue
            row = row_by_id[comment_id]
            comment = clean_text(row.get("comment_text", ""))
            if not comment:
                continue
            items_col = COMPONENT_COLUMNS.get(component_type)
            if not items_col or not is_non_empty_items(row.get(items_col, "")):
                continue
            items_json = pipe_sep_to_json_list(row.get(items_col, ""))
            prompt = create_component_classification_prompt(
                lens=lens,
                component_type=component_type,
                comment=comment,
                items=items_json,
            )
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


def create_batch_files(ar_id, model_name, chunk_size=DEFAULT_CHUNK_SIZE, use_test_extraction: bool = False):
    """
    Create classification batch files from extraction results.

    For each comment, for each component type (objects, problems, solutions, justifications)
    with non-empty extracted items, creates 3 prompts (one per lens). Each prompt
    becomes one line in the JSONL. Files are chunked by chunk_size lines.
    """
    input_file = get_input_file(ar_id, model_name, use_test_extraction=use_test_extraction)
    model_safe = model_name.replace("/", "_")
    mode_tag = "TEST_" if use_test_extraction else ""
    output_subdir = os.path.join(OUTPUT_DIR, f"ar{ar_id}_{mode_tag}{model_safe}")
    os.makedirs(output_subdir, exist_ok=True)

    id_col = "index" if ar_id == 5 else "comment_id_researcher"
    required = [id_col, "comment_text"] + list(COMPONENT_COLUMNS.values())

    print(f"\n{'='*80}")
    label_suffix = " [TEST extraction]" if use_test_extraction else ""
    print(f"📦 Creating classification batches for AR{ar_id} + {model_name}{label_suffix}")
    print(f"{'='*80}")
    print(f"  Input:  {input_file}")
    print(f"  Output: {output_subdir}")
    print(f"  ID col:  {id_col}")
    print(f"  Chunk:   {chunk_size:,} requests per file")
    print(f"{'='*80}")

    if not os.path.exists(input_file):
        print(f"❌ Input file not found: {input_file}")
        return False

    df = pd.read_csv(input_file)
    print(f"✅ Loaded {len(df):,} rows")

    for col in required:
        if col not in df.columns:
            print(f"❌ Missing column: {col}")
            print(f"   Available: {', '.join(df.columns)}")
            return False

    total_requests = 0
    chunk_num = 1
    lines_in_chunk = 0
    chunk_file = os.path.join(output_subdir, f"classification_batch_chunk{chunk_num}.jsonl")
    f = open(chunk_file, "w")
    chunk_files = []

    try:
        for _, row in df.iterrows():
            comment_id = row[id_col]
            comment_raw = row["comment_text"]
            comment = clean_text(comment_raw)
            if not comment:
                continue

            for component_type, items_col in COMPONENT_COLUMNS.items():
                if not is_non_empty_items(row.get(items_col, "")):
                    continue
                items_json = pipe_sep_to_json_list(row[items_col])

                for lens in LENSES:
                    prompt = create_component_classification_prompt(
                        lens=lens,
                        component_type=component_type,
                        comment=comment,
                        items=items_json,
                    )
                    custom_id = f"{comment_id}|{lens}|{component_type}"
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
                            output_subdir, f"classification_batch_chunk{chunk_num}.jsonl"
                        )
                        f = open(chunk_file, "w")
        # Flush last chunk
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
        description="Create classification batch files from extraction results"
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
        help="Use TEST extraction CSV (extracted_TEST_ar{ar_id}_{model}.csv)",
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
        help=f"Requests per chunk file (default {DEFAULT_CHUNK_SIZE})",
    )
    args = parser.parse_args()

    if not args.create_all and (args.ar_id is None or not args.model):
        print("❌ Use --ar-id and --model, or --create-all")
        parser.print_help()
        exit(1)

    if args.retry_failed:
        print("🚀 CREATING RETRY BATCH (COMPONENT CLASSIFICATION)")
        print("=" * 80)
        ok = create_retry_batch(args.ar_id, args.model)
        exit(0 if ok else 1)

    print("🚀 CREATING BATCH FILES FOR COMPONENT CLASSIFICATION")
    print("=" * 80)
    print(f"Chunk size: {args.chunk_size:,} requests per file")
    print("=" * 80)

    start = time.time()
    ok = 0
    fail = 0

    if args.create_all:
        for ar_id in [5, 6]:
            for model in ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"]:
                path = get_input_file(ar_id, model, use_test_extraction=False)
                if not os.path.exists(path):
                    print(f"⏭️  Skipping AR{ar_id} + {model} (no input: {path})")
                    continue
                if create_batch_files(ar_id, model, args.chunk_size, use_test_extraction=False):
                    ok += 1
                else:
                    fail += 1
    else:
        if create_batch_files(args.ar_id, args.model, args.chunk_size, use_test_extraction=args.use_test_extraction):
            ok += 1
        else:
            fail += 1

    elapsed = time.time() - start
    print("\n" + "=" * 80)
    print("🎉 BATCH CREATION COMPLETE")
    print("=" * 80)
    print(f"   OK: {ok}   Failed: {fail}   Time: {elapsed:.1f}s")
    print("=" * 80)


if __name__ == "__main__":
    main()
