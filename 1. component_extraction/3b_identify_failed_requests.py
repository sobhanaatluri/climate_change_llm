"""
Identify Failed Requests from Downloaded Batch Results
======================================================

Run after 3_download_results.py. Scans raw JSONL result files and records
which custom_ids had errors (failed API requests). Output is used by
1_create_batches.py --retry-failed to create retry batches.

Usage:
    python 3b_identify_failed_requests.py --ar-id 5 --model llama-3.3-70b-versatile
    python 3b_identify_failed_requests.py --ar-id 6 --model openai/gpt-oss-120b

Arguments:
    --ar-id: AR version (5 or 6) [REQUIRED]
    --model: Model name [REQUIRED]

Output:
    - Prints: number of failed requests and percentage of total
    - Saves: metadata/failed_custom_ids_ar{ar_id}_{model}.json (list of custom_ids)

Next step:
    python 1_create_batches.py --ar-id 5 --model llama-3.3-70b-versatile --retry-failed
"""

import json
import os
import glob
import argparse


# =============================================================================
# CONFIGURATION - paths relative to script (works from Iteration 2 / Dropbox)
# =============================================================================
_script_dir = os.path.dirname(os.path.abspath(__file__))
RESULTS_RAW_DIR = os.path.join(_script_dir, "results_raw")
METADATA_DIR = os.path.join(_script_dir, "metadata")
# =============================================================================


parser = argparse.ArgumentParser(description="Identify failed requests from downloaded batch results")
parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True,
                   help="AR version (5 or 6)")
parser.add_argument("--model", type=str, required=True,
                   help="Model name")
args = parser.parse_args()


def identify_failed_requests(ar_id, model):
    """
    Groq puts successful requests in the output file and failed requests in a
    separate error file. We read failed custom_ids from chunk*_errors.jsonl.
    Total = lines in result files + lines in error files.
    If no error files exist, re-run step 3 (download) so error files are fetched.
    """
    model_safe = model.replace("/", "_")
    raw_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_{model_safe}"

    if not os.path.isdir(raw_dir):
        print(f"❌ Raw results directory not found: {raw_dir}")
        print("   Run step 3 first: python 3_download_results.py --ar-id {} --model {}".format(ar_id, model))
        return None, None

    result_files = sorted(glob.glob(f"{raw_dir}/chunk*_results.jsonl"))
    error_files = sorted(glob.glob(f"{raw_dir}/chunk*_errors.jsonl"))

    total_success = 0
    for path in result_files:
        with open(path, "r") as f:
            total_success += sum(1 for line in f if line.strip())

    failed_ids = []
    total_failed = 0
    for path in error_files:
        with open(path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                total_failed += 1
                try:
                    obj = json.loads(line)
                    cid = obj.get("custom_id")
                    if cid is not None:
                        failed_ids.append(str(cid))
                except json.JSONDecodeError:
                    pass

    total = total_success + total_failed
    if total == 0 and not result_files:
        print(f"❌ No chunk result files in {raw_dir}")
        return None, None, False
    if total == 0:
        total = total_success  # only results, no error files yet
    return failed_ids, total, len(error_files) > 0


def main():
    ar_id = args.ar_id
    model = args.model

    print("\n" + "=" * 80)
    print("🔍 IDENTIFYING FAILED REQUESTS")
    print("=" * 80)
    print("  AR: {}  Model: {}".format(ar_id, model))
    print("=" * 80)

    failed_ids, total, had_error_files = identify_failed_requests(ar_id, model)
    if failed_ids is None:
        return 1

    n_failed = len(failed_ids)
    pct = (100.0 * n_failed / total) if total else 0

    print("\n📊 Results:")
    print("   Total requests:  {:,}".format(total))
    print("   Failed requests: {:,} ({:.2f}%)".format(n_failed, pct))
    print("   Successful:      {:,}".format(total - n_failed))

    os.makedirs(METADATA_DIR, exist_ok=True)
    model_safe = model.replace("/", "_")
    out_file = f"{METADATA_DIR}/failed_custom_ids_ar{ar_id}_{model_safe}.json"
    with open(out_file, "w") as f:
        json.dump(failed_ids, f, indent=2)

    print("\n💾 Saved failed custom_ids to: {}".format(out_file))

    if not had_error_files and total > 0:
        print("\n⚠️  No error files found. Failed requests are in a separate Groq file.")
        print("   Re-run step 3 to download error files:")
        print("   python 3_download_results.py --ar-id {} --model {} --redownload".format(ar_id, model))
        print("   Then run this script again.")
        # Still save empty list so script doesn't break
        with open(out_file, "w") as f:
            json.dump([], f, indent=2)
        return 0

    if n_failed == 0:
        print("\n✅ No failed requests; no retry needed.")
        return 0

    print("\n✅ Next step (create retry batch):")
    print("   python 1_create_batches.py --ar-id {} --model {} --retry-failed".format(ar_id, model))
    print("=" * 80)
    return 0


if __name__ == "__main__":
    exit(main())
