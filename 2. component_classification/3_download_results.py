"""
Download Completed Batch Results from Groq (Component Classification)
====================================================================

Downloads the result files for completed component classification batches.

Usage:
    # Download FULL classification batch results (default)
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile

    # Download TEST (sampling) batch results (Test mode B)
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode

    # Download TEST-CSV (built from TEST extraction) classification results (Test mode A)
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-csv

    # Re-download all results (even if already downloaded)
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --redownload
"""

import os
import json
import argparse
from groq import Groq


# =============================================================================
# CONFIGURATION - PATHS (relative to script directory)
# =============================================================================
_script_dir = os.path.dirname(os.path.abspath(__file__))
METADATA_DIR = os.path.join(_script_dir, "metadata")
RESULTS_RAW_DIR = os.path.join(_script_dir, "results_raw")
# =============================================================================


# Parse arguments
parser = argparse.ArgumentParser(
    description="Download component classification batch results from Groq"
)
parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True, help="AR version (5 or 6)")
parser.add_argument("--model", type=str, required=True, help="Model name")
parser.add_argument(
    "--test-mode",
    action="store_true",
    help="Download sampling TEST batches instead of full batches (Test mode B)",
)
parser.add_argument(
    "--test-csv",
    action="store_true",
    help="Download TEST-CSV batches (built from TEST extraction, Test mode A)",
)
parser.add_argument(
    "--redownload",
    action="store_true",
    help="Re-download all results even if already downloaded",
)
parser.add_argument("--retry", action="store_true", help="Download RETRY batch results")
args = parser.parse_args()


# Initialize Groq client (hardcoded key)
os.environ["GROQ_API_KEY"] = "your-groq-api-key-here"
client = Groq()


def download_results(
    ar_id: int, model: str, test_mode: bool = False, test_csv: bool = False, redownload: bool = False, retry: bool = False
):
    """Download results for all completed component classification batches."""

    if test_mode and test_csv:
        print("❌ Error: Use only one of --test-mode or --test-csv, not both.")
        return False

    model_safe = model.replace("/", "_")

    # Choose metadata file and batch type label
    if retry:
        metadata_file = f"{METADATA_DIR}/batch_metadata_retry_ar{ar_id}_{model_safe}.json"
        batch_type = "RETRY"
    elif test_mode:
        metadata_file = f"{METADATA_DIR}/batch_metadata_TEST_ar{ar_id}_{model_safe}.json"
        batch_type = "TEST (sampling)"
    elif test_csv:
        metadata_file = f"{METADATA_DIR}/batch_metadata_TESTCSV_ar{ar_id}_{model_safe}.json"
        batch_type = "TEST-CSV"
    else:
        metadata_file = f"{METADATA_DIR}/batch_metadata_ar{ar_id}_{model_safe}.json"
        batch_type = "FULL"

    if not os.path.exists(metadata_file):
        print(f"❌ No {batch_type} metadata file found")
        print(f"   Looking for: {metadata_file}")
        print("\n💡 Submit batches first:")
        if test_mode:
            print(
                f"   python 2_submit_batches.py --ar-id {ar_id} --model {model} --test-mode"
            )
        elif test_csv:
            print(
                f"   python 2_submit_batches.py --ar-id {ar_id} --model {model} --use-test-extraction"
            )
        else:
            print(f"   python 2_submit_batches.py --ar-id {ar_id} --model {model}")
        return False

    with open(metadata_file, "r") as f:
        batch_metadata = json.load(f)

    # Create output directory
    if retry:
        output_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_RETRY_{model_safe}"
    else:
        output_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_{model_safe}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"📥 DOWNLOADING {batch_type.upper()} COMPONENT CLASSIFICATION RESULTS")
    print(f"{'='*80}")
    print(f"  AR Version: {ar_id}")
    print(f"  Model: {model}")
    print(f"  Metadata: {metadata_file}")
    print(f"  Output dir: {output_dir}")
    print(f"  Batches: {len(batch_metadata)}")
    print(f"{'='*80}")

    downloaded = 0
    skipped = 0
    failed = 0
    not_ready = 0

    for chunk_id, info in batch_metadata.items():
        # Skip if no batch_id (failed submission)
        if "batch_id" not in info:
            print(f"\n⏭️  Skipping {chunk_id} (no batch_id - submission failed)")
            skipped += 1
            continue

        batch_id = info["batch_id"]

        # Determine output filename
        if chunk_id == "RETRY":
            output_file = f"{output_dir}/RETRY_results.jsonl"
        elif test_mode:
            output_file = f"{output_dir}/TEST_results.jsonl"
        elif test_csv:
            output_file = f"{output_dir}/TESTCSV_{chunk_id}_results.jsonl"
        else:
            output_file = f"{output_dir}/{chunk_id}_results.jsonl"

        # Check if already downloaded
        if os.path.exists(output_file) and not redownload:
            print(f"\n✅ {chunk_id}: Already downloaded, skipping")
            print("   (use --redownload to force re-download)")
            skipped += 1
            continue

        print(f"\n📥 Downloading {chunk_id}...")
        print(f"   Batch ID: {batch_id}")

        try:
            # Get batch status
            batch = client.batches.retrieve(batch_id)

            print(f"   Status: {batch.status}")

            if batch.status != "completed":
                print("   ⏳ Not completed yet, skipping")
                not_ready += 1
                continue

            if not batch.output_file_id:
                print("   ❌ No output file ID")
                failed += 1
                continue

            print(f"   Output file ID: {batch.output_file_id}")

            # Download the output file
            file_response = client.files.content(batch.output_file_id)

            # Save to file - handle different response types
            with open(output_file, "wb") as f:
                if hasattr(file_response, "content"):
                    f.write(file_response.content)
                elif isinstance(file_response, bytes):
                    f.write(file_response)
                else:
                    f.write(str(file_response).encode("utf-8"))

            file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
            print(f"   ✅ Downloaded: {file_size_mb:.2f} MB")
            print(f"   📄 Saved to: {output_file}")

            # Download error file if present (failed requests)
            if getattr(batch, "error_file_id", None):
                error_file = f"{output_dir}/{chunk_id}_errors.jsonl"
                try:
                    err_response = client.files.content(batch.error_file_id)
                    with open(error_file, "wb") as ef:
                        if hasattr(err_response, "content"):
                            ef.write(err_response.content)
                        elif isinstance(err_response, bytes):
                            ef.write(err_response)
                        else:
                            ef.write(str(err_response).encode("utf-8"))
                    err_lines = sum(1 for _ in open(error_file))
                    print(f"   ✅ Error file: {error_file} ({err_lines:,} failed requests)")
                except Exception as e:
                    print(f"   ⚠️  Could not download error file: {e}")

            # Update metadata with download info
            info["output_file_id"] = batch.output_file_id
            info["downloaded_at"] = getattr(batch, "completed_at", None)
            info["local_file"] = output_file

            downloaded += 1

        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
            failed += 1
            continue

    # Save updated metadata
    with open(metadata_file, "w") as f:
        json.dump(batch_metadata, f, indent=2)

    print(f"\n{'='*80}")
    print("🎉 DOWNLOAD COMPLETE")
    print(f"{'='*80}")
    print("\n📊 Summary:")
    print(f"   • Downloaded: {downloaded}")
    print(f"   • Skipped (already exists): {skipped}")
    print(f"   • Not ready (still processing): {not_ready}")
    print(f"   • Failed: {failed}")
    print(f"   • Total batches: {len(batch_metadata)}")

    if downloaded > 0:
        print("\n✅ Next step:")
        if retry:
            print("   Parse results (merges main + retry): python 4_parse_results.py --ar-id {} --model {}".format(ar_id, model))
        elif test_mode:
            print("   Parse TEST results for component classification.")
        elif test_csv:
            print("   Parse TEST-CSV results for component classification.")
        else:
            print("   Parse FULL results for component classification.")

    if not_ready > 0:
        print(f"\n⏳ {not_ready} batch(es) still processing. Check status before retrying.")

    if failed > 0:
        print("\n⚠️  Some downloads failed. Check errors above.")

    return downloaded > 0


if __name__ == "__main__":
    ok = download_results(args.ar_id, args.model, args.test_mode, args.test_csv, args.redownload, args.retry)
    if not ok:
        exit(1)

