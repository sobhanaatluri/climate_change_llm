"""
Identify Failed Requests from Comment Classification Results
=============================================================

Uses the same logic as 4_parse_results: load base (component classification output),
build expected custom_ids (comment_id|lens for each of 3 lenses per comment), parse
result files, failed = expected - received. Run after 3_download_results.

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
_comp_class_1 = os.path.join(_project_root, "2. component_classification", "results_parsed")
_comp_class_2 = os.path.join(_project_root, "component_classification", "results_parsed")
COMPONENT_CLASSIFICATION_PARSED = _comp_class_1 if os.path.isdir(_comp_class_1) else _comp_class_2
RESULTS_RAW_DIR = os.path.join(_script_dir, "results_raw")
METADATA_DIR = os.path.join(_script_dir, "metadata")

LENSES = ("technical", "behavioral", "moral")


def get_id_column(ar_id):
    return "index" if ar_id == 5 else "comment_id_researcher"


def get_model_suffix(model):
    if "llama" in model.lower():
        return "llama-3.3-70b-versatile"
    if "openai" in model.lower() or "gpt" in model.lower():
        return "openai_gpt-oss-120b"
    return model.replace("/", "_")


def get_base_input_file(ar_id, model):
    suffix = get_model_suffix(model)
    return os.path.join(COMPONENT_CLASSIFICATION_PARSED, f"classified_ar{ar_id}_{suffix}.csv")


def build_expected_custom_ids(ar_id, model):
    """Expected custom_ids = comment_id|lens for each of 3 lenses per comment."""
    input_file = get_base_input_file(ar_id, model)
    if not os.path.exists(input_file):
        return None
    import pandas as pd
    df = pd.read_csv(input_file)
    id_col = get_id_column(ar_id)
    df[id_col] = df[id_col].astype(str)
    expected = []
    for _, row in df.iterrows():
        comment_id = row[id_col]
        for lens in LENSES:
            expected.append("{}|{}".format(comment_id, lens))
    return set(expected)


def parse_one_line_success(result):
    """Return custom_id if this line would be counted as success by 4_parse_results, else None."""
    custom_id = result.get("custom_id")
    if not custom_id:
        return None
    parts = str(custom_id).split("|")
    if len(parts) != 2:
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
    if not isinstance(obj.get("comment"), dict):
        return None
    return str(custom_id)


def identify_failed_requests(ar_id, model):
    """Return (failed_ids list, total_expected, total_received)."""
    model_safe = model.replace("/", "_")
    raw_dir = os.path.join(RESULTS_RAW_DIR, "ar{}_{}".format(ar_id, model_safe))
    expected_set = build_expected_custom_ids(ar_id, model)
    if expected_set is None:
        print("❌ Base input not found:", get_base_input_file(ar_id, model))
        return None, None, None

    result_files = sorted(glob.glob(os.path.join(raw_dir, "chunk*_results.jsonl")))
    result_files = [f for f in result_files if "TEST" not in os.path.basename(f).upper()]
    if not result_files:
        print("❌ No chunk result files in", raw_dir, "- Run step 3 first.")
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
    parser = argparse.ArgumentParser(description="Identify failed comment classification requests")
    parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True)
    parser.add_argument("--model", type=str, required=True)
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("🔍 IDENTIFYING FAILED REQUESTS (COMMENT CLASSIFICATION)")
    print("=" * 80)
    print("  AR: {}   Model: {}".format(args.ar_id, args.model))
    print("=" * 80)

    failed_ids, total_expected, total_received = identify_failed_requests(args.ar_id, args.model)
    if failed_ids is None:
        return 1

    n_failed = len(failed_ids)
    pct = (100.0 * n_failed / total_expected) if total_expected else 0
    print("\n📊 Results:")
    print("   Total expected:  {:,}".format(total_expected))
    print("   Total received:  {:,}".format(total_received))
    print("   Failed requests: {:,} ({:.2f}%)".format(n_failed, pct))

    os.makedirs(METADATA_DIR, exist_ok=True)
    model_safe = args.model.replace("/", "_")
    out_file = os.path.join(METADATA_DIR, "failed_custom_ids_ar{}_{}.json".format(args.ar_id, model_safe))
    with open(out_file, "w") as f:
        json.dump(failed_ids, f, indent=2)
    print("\n💾 Saved:", out_file)

    if n_failed == 0:
        print("\n✅ No failed requests; no retry needed.")
        return 0
    print("\n✅ Next step: python 1_create_batches.py --ar-id {} --model {} --retry-failed".format(args.ar_id, args.model))
    print("=" * 80)
    return 0


if __name__ == "__main__":
    exit(main())
