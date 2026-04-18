"""
Parse Component Classification Results
======================================

Parses downloaded JSONL results and creates structured CSV output for component
classification. Joins classifications back onto the extraction results so that
all original columns (discourse + extraction) are preserved, and adds new
per-lens, per-component classification columns.

Three modes are supported (mirroring submission and download scripts):

- FULL:      classifications from full extraction (`extracted_ar{ar_id}_{model}.csv`)
- TEST-CSV:  classifications from TEST extraction (`extracted_TEST_ar{ar_id}_{model}.csv`)
- TEST:      sampling-based test batches (subset of comments)

Usage:
    # Test mode B - parse sampling TEST results
    python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode

    # Test mode A - parse TEST-CSV results (from TEST extraction)
    python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-csv

    # Full mode - parse ALL classification results
    python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile

Output:
    FULL:     2. component_classification/results_parsed/classified_ar{ar_id}_{model}.csv
    TEST:     2. component_classification/results_parsed/classified_TEST_ar{ar_id}_{model}.csv
    TEST-CSV: 2. component_classification/results_parsed/classified_TESTCSV_ar{ar_id}_{model}.csv

Output columns: all extraction columns preserved, plus comp_* columns and comp_class_status.
    comp_class_status: "success" only if every expected classification request for that comment was parsed; "failure" if any failed or is missing.
    All rows from the extraction input are preserved.
"""

import pandas as pd
import json
import os
import argparse
import glob
import re


# =============================================================================
# CONFIGURATION - PATHS
# =============================================================================
# Extraction input: read directly from component extraction's results_parsed (works local + server)
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
_extraction_parsed_1 = os.path.join(_project_root, "1. component_extraction", "results_parsed")
_extraction_parsed_2 = os.path.join(_project_root, "component_extraction", "results_parsed")
EXTRACTION_RESULTS_DIR = _extraction_parsed_1 if os.path.isdir(_extraction_parsed_1) else _extraction_parsed_2

RESULTS_RAW_DIR = os.path.join(_script_dir, "results_raw")
RESULTS_PARSED_DIR = os.path.join(_script_dir, "results_parsed")
# =============================================================================


def clean_text(text):
    """
    Clean text by decoding unicode escapes and removing problematic characters.
    """
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return text

    text = str(text)

    # Decode unicode escapes
    try:
        text = text.encode("utf-8").decode("unicode-escape")
    except Exception:
        pass

    # Replace newlines with spaces
    text = text.replace("\\n", " ").replace("\n", " ")
    text = text.replace("\\r", " ").replace("\r", " ")
    text = text.replace("\\t", " ").replace("\t", " ")

    # Remove corrupted escape sequences
    text = re.sub(r"\\[nu][0-9A-Za-z]{4,5}", " ", text)

    # Clean excessive whitespace
    text = " ".join(text.split())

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
    return ", ".join(
        f"{val:.2f}" if isinstance(val, (int, float)) else str(val) for val in lst
    )


def get_id_column(ar_id: int) -> str:
    """Get the appropriate ID column name based on AR version."""
    return "index" if ar_id == 5 else "comment_id_researcher"


# Must match 1_create_batches: one request per (lens, component_type) for each component with non-empty items
ITEMS_DELIMITER = " | "
LENSES = ["technical", "behavioral", "moral"]
COMPONENT_COLUMNS = {
    "objects": "context_objects_items",
    "problems": "problem_items",
    "solutions": "solution_items",
    "justifications": "justification_items",
}


def is_non_empty_items(pipe_sep_str) -> bool:
    """True if the pipe-separated items string has at least one item (matches create_batches)."""
    if pipe_sep_str is None or (isinstance(pipe_sep_str, float) and pd.isna(pipe_sep_str)):
        return False
    s = str(pipe_sep_str).strip()
    if not s:
        return False
    parts = [p.strip() for p in s.split(ITEMS_DELIMITER) if p.strip()]
    return len(parts) > 0


def expected_component_classification_count(row) -> int:
    """Number of classification requests that should have been submitted for this comment (3 per non-empty component)."""
    n = 0
    for _component_type, items_col in COMPONENT_COLUMNS.items():
        if is_non_empty_items(row.get(items_col, "")):
            n += 3
    return n


def get_extraction_input_file(ar_id: int, model: str, test_csv: bool = False) -> str:
    """
    Path to extraction results CSV used as base for classification join.

    FULL:     extracted_ar{ar_id}_{model_suffix}.csv
    TEST-CSV: extracted_TEST_ar{ar_id}_{model_suffix}.csv
    """
    model_safe = model.replace("/", "_")
    if "llama" in model.lower():
        suffix = "llama-3.3-70b-versatile"
    elif "openai" in model.lower() or "gpt" in model.lower():
        suffix = "openai_gpt-oss-120b"
    else:
        suffix = model_safe

    prefix = "extracted_TEST_ar" if test_csv else "extracted_ar"
    return os.path.join(EXTRACTION_RESULTS_DIR, f"{prefix}{ar_id}_{suffix}.csv")


def parse_classification_results(ar_id: int, model: str, test_mode: bool = False, test_csv: bool = False):
    """Parse component classification results into structured CSV."""

    if test_mode and test_csv:
        print("❌ Error: Use only one of --test-mode or --test-csv, not both.")
        return False

    model_safe = model.replace("/", "_")
    id_col = get_id_column(ar_id)

    # Paths
    raw_results_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_{model_safe}"
    extraction_input_file = get_extraction_input_file(ar_id, model, test_csv=test_csv)

    print(f"\n{'='*80}")
    print(f"📄 PARSING COMPONENT CLASSIFICATION RESULTS")
    print(f"{'='*80}")
    print(f"  AR Version: {ar_id}")
    print(f"  Model: {model}")
    print(f"  Mode: FULL={not (test_mode or test_csv)}, TEST={test_mode}, TEST-CSV={test_csv}")
    print(f"  ID column: {id_col}")
    print(f"{'='*80}")

    # Load extraction results as base table (includes discourse + extraction columns)
    print("\n📂 Loading extraction results (base table)...")
    print(f"   File: {extraction_input_file}")

    if not os.path.exists(extraction_input_file):
        print(f"❌ Input file not found: {extraction_input_file}")
        return False

    base_df = pd.read_csv(extraction_input_file)
    print(f"✅ Loaded {len(base_df):,} rows from extraction results")

    # Normalize ID column to string for reliable joins
    if id_col not in base_df.columns:
        print(f"❌ ID column '{id_col}' not found in extraction results")
        print(f"   Available columns: {', '.join(base_df.columns)}")
        return False
    base_df[id_col] = base_df[id_col].astype(str)

    # Find classification result files
    if test_mode:
        print(f"\n🧪 TEST MODE (sampling): Loading TEST results only")
        test_file = f"{raw_results_dir}/TEST_results.jsonl"

        if not os.path.exists(test_file):
            print(f"❌ TEST results not found: {test_file}")
            print("\n💡 Download first:")
            print(
                f"   python 3_download_results.py --ar-id {ar_id} "
                f"--model {model} --test-mode"
            )
            return False

        result_files = [test_file]
    elif test_csv:
        print(f"\n🧪 TEST-CSV MODE: Loading TESTCSV results")
        pattern = f"{raw_results_dir}/TESTCSV_*_results.jsonl"
        result_files = sorted(glob.glob(pattern))
        if not result_files:
            print(f"❌ No TEST-CSV result files found matching {pattern}")
            print("\n💡 Download first:")
            print(
                f"   python 3_download_results.py --ar-id {ar_id} "
                f"--model {model} --test-csv"
            )
            return False
        print(f"   📋 Found {len(result_files)} TEST-CSV result file(s)")
    else:
        print(f"\n📥 FULL MODE: Loading result files from {raw_results_dir}")
        pattern = f"{raw_results_dir}/*_results.jsonl"
        result_files = sorted(glob.glob(pattern))
        # Exclude TEST-related files if any
        result_files = [
            f for f in result_files if "TEST" not in os.path.basename(f).upper()
        ]
        if not result_files:
            print(f"❌ No result files found in {raw_results_dir}")
            print("\n💡 Download first:")
            print(f"   python 3_download_results.py --ar-id {ar_id} --model {model}")
            return False
        print(f"   📋 Found {len(result_files)} FULL result file(s)")

    # Retry results (merge only for custom_ids not already received)
    retry_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_RETRY_{model_safe}"
    retry_files = []
    if not test_mode and not test_csv and os.path.isdir(retry_dir):
        retry_path = os.path.join(retry_dir, "RETRY_results.jsonl")
        if os.path.isfile(retry_path):
            retry_files = [retry_path]
            print(f"   📋 Retry results found: {retry_path}")

    # Parse all classification results into per-comment dict; count received results per comment
    print(f"\n🔄 Parsing classification results...")

    classifications = {}  # comment_id -> { col_name: value_str }
    result_count = {}  # comment_id -> number of result lines parsed for this comment
    received_custom_ids = set()  # for merging retry: only add if not already received
    all_class_cols = set()
    parse_errors = 0

    for result_file in result_files:
        file_name = os.path.basename(result_file)
        file_rows = 0

        with open(result_file, "r") as f:
            for line_num, line in enumerate(f, 1):
                if not line.strip():
                    continue

                try:
                    result = json.loads(line)

                    custom_id = result.get("custom_id")
                    if not custom_id:
                        parse_errors += 1
                        continue

                    parts = str(custom_id).split("|")
                    if len(parts) != 3:
                        parse_errors += 1
                        continue
                    comment_id, lens, component_type = parts
                    comment_id = str(comment_id)
                    lens = lens.strip().lower()
                    component_type = component_type.strip().lower()

                    # Check for API errors
                    if "error" in result and result["error"] is not None:
                        parse_errors += 1
                        continue

                    # Extract response content
                    response = result.get("response", {})
                    body = response.get("body", {})
                    choices = body.get("choices", [])

                    if not choices:
                        parse_errors += 1
                        continue

                    message = choices[0].get("message", {})
                    content = message.get("content", "")

                    # Parse JSON classification content
                    try:
                        classification_obj = json.loads(content)
                    except json.JSONDecodeError:
                        parse_errors += 1
                        continue

                    # Determine container key and fields
                    if component_type == "objects":
                        key = "objects"
                    elif component_type == "problems":
                        key = "problems"
                    elif component_type == "solutions":
                        key = "solutions"
                    elif component_type == "justifications":
                        key = "justifications"
                    else:
                        parse_errors += 1
                        continue

                    container = classification_obj.get(key, {})
                    if not isinstance(container, dict):
                        parse_errors += 1
                        continue

                    items = container.get("items", [])
                    reasoning = container.get("reasoning", [])
                    confidence = container.get("confidence_score", [])

                    if lens == "technical":
                        class_field = "technical_classification"
                    elif lens == "behavioral":
                        class_field = "behavioral_classification"
                    elif lens == "moral":
                        class_field = "moral_classification"
                    else:
                        parse_errors += 1
                        continue

                    classification_list = container.get(class_field, [])
                    moral_implicit = container.get("moral_implicit", [])

                    # Normalize text fields
                    items = [clean_text(str(i)) for i in items] if items else []
                    reasoning = (
                        [clean_text(str(r)) for r in reasoning] if reasoning else []
                    )

                    # Prefix with comp_ so component-level lens (technical/behavioral/moral) is distinct from comment-level (comment_technical, etc.)
                    col_prefix = f"comp_{lens}_{component_type}"
                    col_class = f"{col_prefix}_classification"
                    col_reason = f"{col_prefix}_reasoning"
                    col_conf = f"{col_prefix}_confidence"

                    row_dict = classifications.setdefault(comment_id, {})
                    row_dict[col_class] = list_to_string(classification_list)
                    row_dict[col_reason] = list_to_string(reasoning)
                    row_dict[col_conf] = confidence_to_string(confidence)

                    all_class_cols.update([col_class, col_reason, col_conf])

                    # Moral implicit only for moral lens (col_prefix already has comp_)
                    if lens == "moral":
                        col_implicit = f"{col_prefix}_moral_implicit"
                        row_dict[col_implicit] = list_to_string(moral_implicit)
                        all_class_cols.add(col_implicit)

                    result_count[comment_id] = result_count.get(comment_id, 0) + 1
                    received_custom_ids.add(str(custom_id))
                    file_rows += 1

                except Exception:
                    parse_errors += 1
                    continue

        print(f"   ✅ {file_name}: {file_rows:,} classification results")

    # Merge retry results (only for custom_ids not already in received_custom_ids)
    for result_file in retry_files:
        file_name = os.path.basename(result_file)
        file_rows = 0
        with open(result_file, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    result = json.loads(line)
                    custom_id = result.get("custom_id")
                    if not custom_id or str(custom_id) in received_custom_ids:
                        continue
                    parts = str(custom_id).split("|")
                    if len(parts) != 3:
                        continue
                    comment_id = str(parts[0])
                    lens = parts[1].strip().lower()
                    component_type = parts[2].strip().lower()
                    if "error" in result and result["error"] is not None:
                        continue
                    response = result.get("response", {}) or {}
                    body = response.get("body", {}) or {}
                    choices = body.get("choices", []) or []
                    if not choices:
                        continue
                    message = (choices[0] or {}).get("message", {}) or {}
                    content = message.get("content", "")
                    try:
                        classification_obj = json.loads(content)
                    except json.JSONDecodeError:
                        continue
                    if component_type == "objects":
                        key = "objects"
                    elif component_type == "problems":
                        key = "problems"
                    elif component_type == "solutions":
                        key = "solutions"
                    elif component_type == "justifications":
                        key = "justifications"
                    else:
                        continue
                    container = classification_obj.get(key, {})
                    if not isinstance(container, dict):
                        continue
                    items = container.get("items", [])
                    reasoning = container.get("reasoning", [])
                    confidence = container.get("confidence_score", [])
                    if lens == "technical":
                        class_field = "technical_classification"
                    elif lens == "behavioral":
                        class_field = "behavioral_classification"
                    elif lens == "moral":
                        class_field = "moral_classification"
                    else:
                        continue
                    classification_list = container.get(class_field, [])
                    moral_implicit = container.get("moral_implicit", [])
                    items = [clean_text(str(i)) for i in items] if items else []
                    reasoning = [clean_text(str(r)) for r in reasoning] if reasoning else []
                    col_prefix = f"comp_{lens}_{component_type}"
                    row_dict = classifications.setdefault(comment_id, {})
                    row_dict[f"{col_prefix}_classification"] = list_to_string(classification_list)
                    row_dict[f"{col_prefix}_reasoning"] = list_to_string(reasoning)
                    row_dict[f"{col_prefix}_confidence"] = confidence_to_string(confidence)
                    all_class_cols.update([f"{col_prefix}_classification", f"{col_prefix}_reasoning", f"{col_prefix}_confidence"])
                    if lens == "moral":
                        row_dict[f"{col_prefix}_moral_implicit"] = list_to_string(moral_implicit)
                        all_class_cols.add(f"{col_prefix}_moral_implicit")
                    result_count[comment_id] = result_count.get(comment_id, 0) + 1
                    received_custom_ids.add(str(custom_id))
                    file_rows += 1
                except Exception:
                    continue
        print(f"   ✅ {file_name}: {file_rows:,} results (merged for missing IDs only)")

    print(f"\n✅ Parsing complete")
    print(f"   Total comments with at least one classification: {len(classifications):,}")
    print(f"   Parse errors: {parse_errors:,}")

    # Attach classification columns to base_df; keep all rows; comp_class_status = success only if all expected results received
    print("\n📊 Attaching classification columns to extraction results (keeping all rows)...")
    base_df[id_col] = base_df[id_col].astype(str)
    df = base_df.copy()
    expected_per_row = base_df.apply(expected_component_classification_count, axis=1)
    expected_by_id = dict(zip(base_df[id_col], expected_per_row))

    def comp_status(cid):
        expected = expected_by_id.get(cid, 0)
        received = result_count.get(cid, 0)
        return "success" if received == expected and expected >= 0 else "failure"

    df["comp_class_status"] = df[id_col].map(comp_status)

    for col in sorted(all_class_cols):
        df[col] = df[id_col].map(lambda cid: classifications.get(cid, {}).get(col, ""))

    n_success = (df["comp_class_status"] == "success").sum()
    n_failure = (df["comp_class_status"] == "failure").sum()
    print(f"   Output rows: {len(df):,} (all extraction rows preserved)")
    print(f"   comp_class_status success: {n_success:,}, failure: {n_failure:,}")

    # Create output directory
    os.makedirs(RESULTS_PARSED_DIR, exist_ok=True)

    # Save results
    if test_mode:
        output_file = f"{RESULTS_PARSED_DIR}/classified_TEST_ar{ar_id}_{model_safe}.csv"
    elif test_csv:
        output_file = f"{RESULTS_PARSED_DIR}/classified_TESTCSV_ar{ar_id}_{model_safe}.csv"
    else:
        output_file = f"{RESULTS_PARSED_DIR}/classified_ar{ar_id}_{model_safe}.csv"

    print(f"\n💾 Saving to {output_file}...")
    df.to_csv(output_file, index=False)

    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"✅ Saved: {file_size_mb:.1f} MB")

    print(f"\n{'='*80}")
    print("🎉 COMPONENT CLASSIFICATION PARSING COMPLETE")
    print(f"{'='*80}")
    print(f"\n✅ Output file: {output_file}")
    print(f"   Total comments with classifications: {len(df):,}")

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse component classification results")
    parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True, help="AR version (5 or 6)")
    parser.add_argument("--model", type=str, required=True, help="Model name")
    parser.add_argument(
        "--test-mode",
        action="store_true",
        help="Parse only sampling TEST results (from 2_submit_batches --test-mode)",
    )
    parser.add_argument(
        "--test-csv",
        action="store_true",
        help="Parse TEST-CSV results (from 2_submit_batches --use-test-extraction)",
    )
    args = parser.parse_args()

    success = parse_classification_results(args.ar_id, args.model, args.test_mode, args.test_csv)

    if not success:
        exit(1)

