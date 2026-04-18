"""
Identify Failed Requests from Component Classification Results
==============================================================

Uses the same logic as 4_parse_results: load extraction base, build expected
custom_ids (comment_id|lens|component_type), parse result files, failed = expected - received.
Run after 3_download_results. Saves failed_custom_ids for --retry-failed.

Usage:
    python 3b_identify_failed_requests.py --ar-id 5 --model llama-3.3-70b-versatile
"""

import json
import os
import glob
import argparse
import sys

_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

# Reuse parse logic constants
EXTRACTION_RESULTS_DIR = os.path.join(_project_root, "1. component_extraction", "results_parsed")
if not os.path.isdir(EXTRACTION_RESULTS_DIR):
    EXTRACTION_RESULTS_DIR = os.path.join(_project_root, "component_extraction", "results_parsed")
RESULTS_RAW_DIR = os.path.join(_script_dir, "results_raw")
METADATA_DIR = os.path.join(_script_dir, "metadata")

ITEMS_DELIMITER = " | "
LENSES = ["technical", "behavioral", "moral"]
COMPONENT_COLUMNS = {
    "objects": "context_objects_items",
    "problems": "problem_items",
    "solutions": "solution_items",
    "justifications": "justification_items",
}


def get_id_column(ar_id):
    return "index" if ar_id == 5 else "comment_id_researcher"


def is_non_empty_items(pipe_sep_str):
    if pipe_sep_str is None or (isinstance(pipe_sep_str, float) and str(pipe_sep_str) == "nan"):
        return False
    s = str(pipe_sep_str).strip()
    if not s:
        return False
    parts = [p.strip() for p in s.split(ITEMS_DELIMITER) if p.strip()]
    return len(parts) > 0


def get_extraction_input_file(ar_id, model):
    model_safe = model.replace("/", "_")
    if "llama" in model.lower():
        suffix = "llama-3.3-70b-versatile"
    elif "openai" in model.lower() or "gpt" in model.lower():
        suffix = "openai_gpt-oss-120b"
    else:
        suffix = model_safe
    return os.path.join(EXTRACTION_RESULTS_DIR, f"extracted_ar{ar_id}_{suffix}.csv")


def build_expected_custom_ids(ar_id, model):
    """Expected custom_ids = comment_id|lens|component_type for each request that would be sent."""
    input_file = get_extraction_input_file(ar_id, model)
    if not os.path.exists(input_file):
        return None
    import pandas as pd
    df = pd.read_csv(input_file)
    id_col = get_id_column(ar_id)
    df[id_col] = df[id_col].astype(str)
    expected = []
    for _, row in df.iterrows():
        comment_id = row[id_col]
        for component_type, items_col in COMPONENT_COLUMNS.items():
            if not is_non_empty_items(row.get(items_col, "")):
                continue
            for lens in LENSES:
                expected.append(f"{comment_id}|{lens}|{component_type}")
    return set(expected)


def parse_one_line_success(result):
    """Return custom_id if this line would be counted as success by 4_parse_results, else None."""
    custom_id = result.get("custom_id")
    if not custom_id:
        return None
    parts = str(custom_id).split("|")
    if len(parts) != 3:
        return None
    if result.get("error") is not None and result.get("error") != "":
        return None
    response = result.get("response") or {}
    body = response.get("body") or {}
    choices = body.get("choices") or []
    if not choices:
        return None
    message = (choices[0] or {}).get("message") or {}
    content = message.get("content")
    if content is None or (isinstance(content, str) and not content.strip()):
        return None
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return None
    component_type = parts[2].strip().lower()
    key = component_type if component_type in ("objects", "problems", "solutions", "justifications") else None
    if not key or not isinstance(obj.get(key), dict):
        return None
    return str(custom_id)


def identify_failed_requests(ar_id, model):
    """Return (failed_ids list, total_expected, total_received)."""
    model_safe = model.replace("/", "_")
    raw_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_{model_safe}"
    expected_set = build_expected_custom_ids(ar_id, model)
    if expected_set is None:
        print(f"❌ Extraction input not found: {get_extraction_input_file(ar_id, model)}")
        return None, None, None

    result_files = sorted(glob.glob(f"{raw_dir}/chunk*_results.jsonl"))
    result_files = [f for f in result_files if "TEST" not in os.path.basename(f).upper()]
    if not result_files:
        print(f"❌ No chunk result files in {raw_dir}. Run step 3 first.")
        return None, None, None

    received = set()
    for path in result_files:
        with open(path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    obj = json.loads(line)
                    cid = parse_one_line_success(obj)
                    if cid:
                        received.add(cid)
                except json.JSONDecodeError:
                    pass

    failed_ids = sorted(expected_set - received)
    return failed_ids, len(expected_set), len(received)


def main():
    parser = argparse.ArgumentParser(description="Identify failed component classification requests")
    parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True)
    parser.add_argument("--model", type=str, required=True)
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("🔍 IDENTIFYING FAILED REQUESTS (COMPONENT CLASSIFICATION)")
    print("=" * 80)
    print(f"  AR: {args.ar_id}   Model: {args.model}")
    print("=" * 80)

    failed_ids, total_expected, total_received = identify_failed_requests(args.ar_id, args.model)
    if failed_ids is None:
        return 1

    n_failed = len(failed_ids)
    pct = (100.0 * n_failed / total_expected) if total_expected else 0
    print("\n📊 Results:")
    print(f"   Total expected:  {total_expected:,}")
    print(f"   Total received:  {total_received:,}")
    print(f"   Failed requests: {n_failed:,} ({pct:.2f}%)")

    os.makedirs(METADATA_DIR, exist_ok=True)
    model_safe = args.model.replace("/", "_")
    out_file = f"{METADATA_DIR}/failed_custom_ids_ar{args.ar_id}_{model_safe}.json"
    with open(out_file, "w") as f:
        json.dump(failed_ids, f, indent=2)
    print(f"\n💾 Saved: {out_file}")

    if n_failed == 0:
        print("\n✅ No failed requests; no retry needed.")
        return 0
    print("\n✅ Next step: python 1_create_batches.py --ar-id {} --model {} --retry-failed".format(args.ar_id, args.model))
    print("=" * 80)
    return 0


if __name__ == "__main__":
    exit(main())
