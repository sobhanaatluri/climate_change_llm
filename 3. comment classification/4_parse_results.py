"""
Parse Comment Classification Results
=====================================

Parses downloaded comment classification JSONL results and merges with base table.
Preserves all base columns and adds comment_classification_* columns.

Input (base table = component classification output; run component classification first):
  FULL:     classified_ar{ar_id}_{model}.csv (2. component_classification/results_parsed)
  TEST-CSV: classified_TESTCSV_ar{ar_id}_{model}.csv
  TEST:     same as FULL; only rows with results are kept.
  Final CSV: discourse + extraction + comp_* + comment_* + comm_class_status. All base rows preserved.
  comm_class_status: "success" only if all 3 lens results (technical, behavioral, moral) were parsed; "failure" if any failed or is missing.

Usage:
    python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile
    python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
    python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-csv
"""

import pandas as pd
import json
import os
import re
import argparse
import glob


# Paths relative to script directory (no local dirs)
_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
# Upstream inputs (try both local-style and server-style folder names)
_discourse_1 = os.path.join(_project_root, "0b. discourse_filtered_results")
_discourse_2 = os.path.join(_project_root, "discourse_filtered_results")
DISCOURSE_FILTERED_DIR = _discourse_1 if os.path.isdir(_discourse_1) else _discourse_2
_extraction_1 = os.path.join(_project_root, "1. component_extraction", "results_parsed")
_extraction_2 = os.path.join(_project_root, "component_extraction", "results_parsed")
EXTRACTION_RESULTS_DIR = _extraction_1 if os.path.isdir(_extraction_1) else _extraction_2
_comp_class_1 = os.path.join(_project_root, "2. component_classification", "results_parsed")
_comp_class_2 = os.path.join(_project_root, "component_classification", "results_parsed")
COMPONENT_CLASSIFICATION_PARSED = _comp_class_1 if os.path.isdir(_comp_class_1) else _comp_class_2
RESULTS_RAW_DIR = os.path.join(_script_dir, "results_raw")
RESULTS_PARSED_DIR = os.path.join(_script_dir, "results_parsed")


def clean_text(text):
    if text is None or (isinstance(text, float) and pd.isna(text)):
        return text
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


def get_id_column(ar_id: int) -> str:
    return "index" if ar_id == 5 else "comment_id_researcher"


def get_model_suffix(model: str) -> str:
    if "llama" in model.lower():
        return "llama-3.3-70b-versatile"
    if "openai" in model.lower() or "gpt" in model.lower():
        return "openai_gpt-oss-120b"
    return model.replace("/", "_")


def get_base_input_file(ar_id: int, model: str, test_csv: bool = False) -> str:
    """
    Path to base CSV for comment classification join.
    Base is always component classification output so final CSV has
    discourse + extraction + comp_* (component classification) + comment_* (comment classification).
    Column naming: comp_technical_*, comp_behavioral_*, comp_moral_* = component-level lenses;
    comment_technical_*, comment_behavioral_*, comment_moral_* = comment-level lenses.

    FULL:     classified_ar{ar_id}_{model}.csv (2. component_classification/results_parsed)
    TEST-CSV: classified_TESTCSV_ar{ar_id}_{model}.csv
    """
    suffix = get_model_suffix(model)
    if test_csv:
        return os.path.join(COMPONENT_CLASSIFICATION_PARSED, f"classified_TESTCSV_ar{ar_id}_{suffix}.csv")
    return os.path.join(COMPONENT_CLASSIFICATION_PARSED, f"classified_ar{ar_id}_{suffix}.csv")


def parse_classification_results(ar_id: int, model: str, test_mode: bool = False, test_csv: bool = False):
    """Parse comment classification results into structured CSV."""

    if test_mode and test_csv:
        print("❌ Error: Use only one of --test-mode or --test-csv, not both.")
        return False

    model_safe = model.replace("/", "_")
    id_col = get_id_column(ar_id)
    raw_results_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_{model_safe}"
    base_input_file = get_base_input_file(ar_id, model, test_csv=test_csv)

    print(f"\n{'='*80}")
    print(f"📄 PARSING COMMENT CLASSIFICATION RESULTS")
    print(f"{'='*80}")
    print(f"  AR Version: {ar_id}")
    print(f"  Model: {model}")
    print(f"  Mode: FULL={not (test_mode or test_csv)}, TEST={test_mode}, TEST-CSV={test_csv}")
    print(f"  ID column: {id_col}")
    print(f"{'='*80}")

    print("\n📂 Loading base table (component classification output)...")
    print(f"   File: {base_input_file}")
    if not os.path.exists(base_input_file):
        print(f"❌ Input file not found: {base_input_file}")
        print("   Run component classification first (2. component_classification): create batches, submit, download, then 4_parse_results.py")
        return False

    base_df = pd.read_csv(base_input_file)
    print(f"✅ Loaded {len(base_df):,} rows")

    if id_col not in base_df.columns:
        print(f"❌ ID column '{id_col}' not found in base table")
        print(f"   Available: {', '.join(base_df.columns)}")
        return False
    base_df[id_col] = base_df[id_col].astype(str)

    retry_files = []
    if test_mode:
        print(f"\n🧪 TEST MODE (sampling): Loading TEST results only")
        test_file = f"{raw_results_dir}/TEST_results.jsonl"
        if not os.path.exists(test_file):
            print(f"❌ TEST results not found: {test_file}")
            print("\n💡 Download first:")
            print(f"   python 3_download_results.py --ar-id {ar_id} --model {model} --test-mode")
            return False
        result_files = [test_file]
    elif test_csv:
        print(f"\n🧪 TEST-CSV MODE: Loading TESTCSV results (same sample as component extraction)")
        pattern = f"{raw_results_dir}/TESTCSV_*_results.jsonl"
        result_files = sorted(glob.glob(pattern))
        if not result_files:
            print(f"❌ No TEST-CSV result files found matching {pattern}")
            print("\n💡 Download first:")
            print(f"   python 3_download_results.py --ar-id {ar_id} --model {model} --test-csv")
            return False
        print(f"   📋 Found {len(result_files)} TEST-CSV result file(s)")
    else:
        print(f"\n📥 FULL MODE: Loading result files from {raw_results_dir}")
        pattern = f"{raw_results_dir}/*_results.jsonl"
        result_files = sorted(glob.glob(pattern))
        result_files = [f for f in result_files if "TEST" not in os.path.basename(f).upper()]
        if not result_files:
            print(f"❌ No result files found in {raw_results_dir}")
            print("\n💡 Download first:")
            print(f"   python 3_download_results.py --ar-id {ar_id} --model {model}")
            return False
        print(f"   📋 Found {len(result_files)} FULL result file(s)")

        retry_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_RETRY_{model_safe}"
        retry_files = []
        retry_path = os.path.join(retry_dir, "RETRY_results.jsonl")
        if os.path.exists(retry_path):
            retry_files = [retry_path]
            print(f"   📋 Retry file found: {retry_path} (will merge after main)")

    print(f"\n🔄 Parsing classification results...")

    classifications = {}
    result_count = {}  # comment_id -> number of result lines parsed (expected 3 per comment)
    received_custom_ids = set()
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
                    if custom_id is None:
                        parse_errors += 1
                        continue
                    parts = str(custom_id).split("|")
                    if len(parts) != 2:
                        parse_errors += 1
                        continue
                    comment_id, lens = str(parts[0]).strip(), str(parts[1]).strip().lower()

                    if "error" in result and result["error"] is not None:
                        parse_errors += 1
                        continue

                    response = result.get("response", {})
                    body = response.get("body", {})
                    choices = body.get("choices", [])
                    if not choices:
                        parse_errors += 1
                        continue

                    message = choices[0].get("message", {})
                    content = message.get("content", "")

                    try:
                        obj = json.loads(content)
                    except json.JSONDecodeError:
                        parse_errors += 1
                        continue

                    cc = obj.get("comment", {})
                    if not isinstance(cc, dict):
                        parse_errors += 1
                        continue

                    row_dict = classifications.setdefault(comment_id, {})

                    if lens == "technical":
                        row_dict["comment_technical_classification"] = cc.get("technical_classification", "")
                        row_dict["comment_technical_reasoning"] = clean_text(cc.get("reasoning", ""))
                        row_dict["comment_technical_confidence_score"] = cc.get("confidence_score", "")
                    elif lens == "behavioral":
                        row_dict["comment_behavioral_classification"] = cc.get("behavioral_classification", "")
                        row_dict["comment_behavioral_reasoning"] = clean_text(cc.get("reasoning", ""))
                        row_dict["comment_behavioral_confidence_score"] = cc.get("confidence_score", "")
                    elif lens == "moral":
                        row_dict["comment_moral_classification"] = cc.get("moral_classification", "")
                        row_dict["comment_moral_implicit"] = cc.get("moral_implicit", "")
                        row_dict["comment_moral_reasoning"] = clean_text(cc.get("reasoning", ""))
                        row_dict["comment_moral_confidence_score"] = cc.get("confidence_score", "")
                    else:
                        parse_errors += 1
                        continue
                    result_count[comment_id] = result_count.get(comment_id, 0) + 1
                    received_custom_ids.add(custom_id)
                    file_rows += 1

                except Exception:
                    parse_errors += 1
                    continue

        print(f"   ✅ {file_name}: {file_rows:,} results")

    # Merge retry results (only add if custom_id not already received from main)
    if not test_mode and not test_csv and retry_files:
        for retry_file in retry_files:
            file_name = os.path.basename(retry_file)
            retry_rows = 0
            with open(retry_file, "r") as f:
                for line in f:
                    if not line.strip():
                        continue
                    try:
                        result = json.loads(line)
                        custom_id = result.get("custom_id")
                        if custom_id is None or custom_id in received_custom_ids:
                            continue
                        parts = str(custom_id).split("|")
                        if len(parts) != 2:
                            continue
                        comment_id, lens = str(parts[0]).strip(), str(parts[1]).strip().lower()
                        if "error" in result and result["error"] is not None:
                            continue
                        response = result.get("response", {})
                        body = response.get("body", {})
                        choices = body.get("choices", [])
                        if not choices:
                            continue
                        message = choices[0].get("message", {})
                        content = message.get("content", "")
                        try:
                            obj = json.loads(content)
                        except json.JSONDecodeError:
                            continue
                        cc = obj.get("comment", {})
                        if not isinstance(cc, dict):
                            continue
                        row_dict = classifications.setdefault(comment_id, {})
                        if lens == "technical":
                            row_dict["comment_technical_classification"] = cc.get("technical_classification", "")
                            row_dict["comment_technical_reasoning"] = clean_text(cc.get("reasoning", ""))
                            row_dict["comment_technical_confidence_score"] = cc.get("confidence_score", "")
                        elif lens == "behavioral":
                            row_dict["comment_behavioral_classification"] = cc.get("behavioral_classification", "")
                            row_dict["comment_behavioral_reasoning"] = clean_text(cc.get("reasoning", ""))
                            row_dict["comment_behavioral_confidence_score"] = cc.get("confidence_score", "")
                        elif lens == "moral":
                            row_dict["comment_moral_classification"] = cc.get("moral_classification", "")
                            row_dict["comment_moral_implicit"] = cc.get("moral_implicit", "")
                            row_dict["comment_moral_reasoning"] = clean_text(cc.get("reasoning", ""))
                            row_dict["comment_moral_confidence_score"] = cc.get("confidence_score", "")
                        else:
                            continue
                        result_count[comment_id] = result_count.get(comment_id, 0) + 1
                        received_custom_ids.add(custom_id)
                        retry_rows += 1
                    except Exception:
                        continue
            print(f"   ✅ {file_name} (retry merge): {retry_rows:,} results")

    print(f"\n✅ Parsing complete")
    print(f"   Total comments with classifications: {len(classifications):,}")
    print(f"   Parse errors: {parse_errors:,}")

    # Keep all base rows; comm_class_status = success only if all 3 lens results received
    EXPECTED_COMMENT_LENSES = 3
    df = base_df.copy()
    df["comm_class_status"] = df[id_col].map(
        lambda cid: "success" if result_count.get(cid, 0) == EXPECTED_COMMENT_LENSES else "failure"
    )

    comment_cols = [
        "comment_technical_classification", "comment_technical_reasoning", "comment_technical_confidence_score",
        "comment_behavioral_classification", "comment_behavioral_reasoning", "comment_behavioral_confidence_score",
        "comment_moral_classification", "comment_moral_implicit", "comment_moral_reasoning", "comment_moral_confidence_score",
    ]
    for col in comment_cols:
        df[col] = df[id_col].map(lambda cid: classifications.get(cid, {}).get(col, ""))

    n_success = (df["comm_class_status"] == "success").sum()
    n_failure = (df["comm_class_status"] == "failure").sum()
    print(f"   Output rows: {len(df):,} (all base rows preserved)")
    print(f"   comm_class_status success: {n_success:,}, failure: {n_failure:,}")

    os.makedirs(RESULTS_PARSED_DIR, exist_ok=True)

    if test_mode:
        output_file = f"{RESULTS_PARSED_DIR}/comment_classified_TEST_ar{ar_id}_{model_safe}.csv"
    elif test_csv:
        output_file = f"{RESULTS_PARSED_DIR}/comment_classified_TESTCSV_ar{ar_id}_{model_safe}.csv"
    else:
        output_file = f"{RESULTS_PARSED_DIR}/comment_classified_ar{ar_id}_{model_safe}.csv"

    print(f"\n💾 Saving to {output_file}...")
    df.to_csv(output_file, index=False)
    file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
    print(f"✅ Saved: {file_size_mb:.1f} MB")

    print(f"\n{'='*80}")
    print("🎉 COMMENT CLASSIFICATION PARSING COMPLETE")
    print(f"{'='*80}")
    print(f"\n✅ Output file: {output_file}")
    print(f"   Total comments with classifications: {len(df):,}")

    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Parse comment classification results")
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
