"""
Download Completed Batch Results from Groq (Comment Classification)
====================================================================

Downloads the result files for completed comment classification batches.

Usage:
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-csv
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --redownload
"""

import os
import json
import argparse
from groq import Groq


_script_dir = os.path.dirname(os.path.abspath(__file__))
METADATA_DIR = os.path.join(_script_dir, "metadata")
RESULTS_RAW_DIR = os.path.join(_script_dir, "results_raw")


parser = argparse.ArgumentParser(description="Download comment classification batch results from Groq")
parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True, help="AR version (5 or 6)")
parser.add_argument("--model", type=str, required=True, help="Model name")
parser.add_argument("--test-mode", action="store_true", help="Download sampling TEST batches (Test mode B)")
parser.add_argument("--test-csv", action="store_true", help="Download TEST-CSV batches (Test mode A)")
parser.add_argument("--redownload", action="store_true", help="Re-download even if file exists")
parser.add_argument("--retry", action="store_true", help="Download RETRY batch results")
args = parser.parse_args()

if args.test_mode and args.test_csv:
    print("❌ Error: Use only one of --test-mode or --test-csv, not both.")
    exit(1)

# Initialize Groq client (hardcoded key)
os.environ["GROQ_API_KEY"] = "your-groq-api-key-here"
client = Groq()


def getattr_safe(obj, name, default=None):
    return getattr(obj, name, default)


def download_results(ar_id, model, test_mode=False, test_csv=False, redownload=False, retry=False):
    if test_mode and test_csv:
        return False

    model_safe = model.replace("/", "_")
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
        if retry:
            print(f"   python 2_submit_batches.py --ar-id {ar_id} --model {model} --retry")
        elif test_mode:
            print(f"   python 2_submit_batches.py --ar-id {ar_id} --model {model} --test-mode")
        elif test_csv:
            print(
                f"   python 2_submit_batches.py --ar-id {ar_id} --model {model} --use-test-extraction"
            )
        else:
            print(f"   python 2_submit_batches.py --ar-id {ar_id} --model {model}")
        return False

    with open(metadata_file, "r") as f:
        batch_metadata = json.load(f)

    output_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_RETRY_{model_safe}" if retry else f"{RESULTS_RAW_DIR}/ar{ar_id}_{model_safe}"
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*80}")
    print(f"📥 DOWNLOADING {batch_type.upper()} COMMENT CLASSIFICATION RESULTS")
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
        if "batch_id" not in info:
            print(f"\n⏭️  Skipping {chunk_id} (no batch_id - submission failed)")
            skipped += 1
            continue

        batch_id = info["batch_id"]
        if chunk_id == "RETRY":
            output_file = f"{output_dir}/RETRY_results.jsonl"
        elif test_mode:
            output_file = f"{output_dir}/TEST_results.jsonl"
        elif test_csv:
            output_file = f"{output_dir}/TESTCSV_{chunk_id}_results.jsonl"
        else:
            output_file = f"{output_dir}/{chunk_id}_results.jsonl"

        if os.path.exists(output_file) and not redownload:
            print(f"\n✅ {chunk_id}: Already downloaded, skipping")
            print("   (use --redownload to force re-download)")
            skipped += 1
            continue

        print(f"\n📥 Downloading {chunk_id}...")
        print(f"   Batch ID: {batch_id}")

        try:
            batch = client.batches.retrieve(batch_id)
            print(f"   Status: {batch.status}")

            if batch.status != "completed":
                print("   ⏳ Not completed yet, skipping")
                not_ready += 1
                continue

            if not getattr_safe(batch, "output_file_id"):
                print("   ❌ No output file ID")
                failed += 1
                continue

            print(f"   Output file ID: {batch.output_file_id}")
            file_response = client.files.content(batch.output_file_id)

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

            if getattr_safe(batch, "error_file_id"):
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

            info["output_file_id"] = batch.output_file_id
            info["downloaded_at"] = getattr_safe(batch, "completed_at")
            info["local_file"] = output_file
            downloaded += 1

        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
            failed += 1
            continue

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
        else:
            print("   Parse results with 4_parse_results.py")
    if not_ready > 0:
        print(f"\n⏳ {not_ready} batch(es) still processing. Check status before retrying.")
    if failed > 0:
        print("\n⚠️  Some downloads failed. Check errors above.")

    return downloaded > 0


if __name__ == "__main__":
    ok = download_results(args.ar_id, args.model, args.test_mode, args.test_csv, args.redownload, args.retry)
    if not ok:
        exit(1)
