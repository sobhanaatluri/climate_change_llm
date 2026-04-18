"""
Check Batch Job Status for Comment Classification
===================================================

Check the status of comment classification batch jobs.

Usage:
    python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile
    python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
    python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile --test-csv
    python 2b_check_status.py --check-all
"""

import json
import os
import glob
import argparse
from groq import Groq


_script_dir = os.path.dirname(os.path.abspath(__file__))
METADATA_DIR = os.path.join(_script_dir, "metadata")


parser = argparse.ArgumentParser(description="Check comment classification batch job status")
parser.add_argument("--ar-id", type=int, choices=[5, 6], help="AR version (5 or 6)")
parser.add_argument("--model", type=str, help="Model name")
parser.add_argument("--check-all", action="store_true", help="Check all submitted comment classification batches")
parser.add_argument("--test-mode", action="store_true", help="Check sampling TEST batches (TEST metadata)")
parser.add_argument("--test-csv", action="store_true", help="Check TEST-CSV batches (TESTCSV metadata)")
parser.add_argument("--retry", action="store_true", help="Check RETRY batch (failed-requests retry)")
args = parser.parse_args()

if args.test_mode and args.test_csv:
    print("❌ Error: Use only one of --test-mode or --test-csv, not both.")
    exit(1)
if not args.check_all and (not args.ar_id or not args.model):
    print("❌ Error: Must specify --ar-id and --model, or use --check-all")
    exit(1)

# Initialize Groq client (hardcoded key)
os.environ["GROQ_API_KEY"] = "your-groq-api-key-here"
client = Groq()


def check_batch_status(metadata_file: str):
    """Check status for batches in a single metadata file."""
    if not os.path.exists(metadata_file):
        print(f"⚠️  Metadata file not found: {metadata_file}")
        return None

    with open(metadata_file, "r") as f:
        batch_metadata = json.load(f)

    filename = os.path.basename(metadata_file)
    name_part = filename.replace("batch_metadata_", "").replace(".json", "")

    is_retry = False
    is_sampling_test = False
    is_test_csv = False
    if name_part.startswith("retry_"):
        is_retry = True
        name_part = name_part.replace("retry_", "")
    elif name_part.startswith("TESTCSV_"):
        is_test_csv = True
        name_part = name_part.replace("TESTCSV_", "")
    elif name_part.startswith("TEST_"):
        is_sampling_test = True
        name_part = name_part.replace("TEST_", "")

    parts = name_part.split("_")
    ar_part = parts[0]
    model_safe = "_".join(parts[1:])
    ar_id = ar_part.replace("ar", "")
    model = model_safe.replace("_", "/")

    if is_retry:
        mode_label = "RETRY"
    elif is_sampling_test:
        mode_label = "TEST (sampling)"
    elif is_test_csv:
        mode_label = "TEST-CSV"
    else:
        mode_label = "FULL"

    print(f"\n{'='*80}")
    print(f"📊 {mode_label} - AR{ar_id} Comment Classification + {model}")
    print(f"{'='*80}")

    completed = 0
    in_progress = 0
    failed = 0
    other = 0
    total_requests = 0
    completed_requests = 0

    for chunk_id, info in batch_metadata.items():
        if "error" in info:
            print(f"\n❌ {chunk_id}")
            print(f"   Error during submission: {info['error']}")
            failed += 1
            continue
        if "batch_id" not in info:
            print(f"\n❓ {chunk_id}")
            print("   No batch ID found")
            other += 1
            continue

        batch_id = info["batch_id"]
        num_requests = info.get("num_requests", 0)
        total_requests += num_requests

        try:
            batch = client.batches.retrieve(batch_id)
            status = batch.status
            if status == "completed":
                status_emoji = "✅"
                completed += 1
                completed_requests += num_requests
            elif status in ["validating", "in_progress", "finalizing"]:
                status_emoji = "⏳"
                in_progress += 1
            elif status in ["failed", "expired", "cancelled"]:
                status_emoji = "❌"
                failed += 1
            else:
                status_emoji = "❓"
                other += 1

            print(f"\n{status_emoji} {chunk_id} ({num_requests:,} requests)")
            print(f"   Status: {status}")
            print(f"   Batch ID: {batch_id}")
            if hasattr(batch, "request_counts") and batch.request_counts:
                counts = batch.request_counts
                if counts.total > 0:
                    percent = (counts.completed / counts.total) * 100
                    print(f"   Progress: {counts.completed:,}/{counts.total:,} ({percent:.1f}%)")
                    if counts.failed > 0:
                        print(f"   ⚠️  Failed requests: {counts.failed:,}")

            if status == "completed" and hasattr(batch, "output_file_id") and batch.output_file_id:
                print(f"   Output file: {batch.output_file_id}")
                batch_metadata[chunk_id]["output_file_id"] = batch.output_file_id
                batch_metadata[chunk_id]["status"] = "completed"
            batch_metadata[chunk_id]["status"] = status

        except Exception as e:
            print(f"\n❌ {chunk_id}")
            print(f"   Error checking status: {str(e)}")
            failed += 1

    with open(metadata_file, "w") as f:
        json.dump(batch_metadata, f, indent=2)

    total_batches = len(batch_metadata)
    print(f"\n{'='*80}")
    print(f"Summary for AR{ar_id} + {model} ({mode_label}):")
    print(
        f"  ✅ Completed: {completed}/{total_batches} batches "
        f"({completed_requests:,}/{total_requests:,} requests)"
    )
    print(f"  ⏳ In Progress: {in_progress}/{total_batches}")
    print(f"  ❌ Failed: {failed}/{total_batches}")
    if other > 0:
        print(f"  ❓ Other: {other}/{total_batches}")

    return {
        "ar_id": ar_id,
        "model": model,
        "mode_label": mode_label,
        "completed": completed,
        "in_progress": in_progress,
        "failed": failed,
        "total": total_batches,
        "total_requests": total_requests,
        "completed_requests": completed_requests,
    }


def main():
    if args.check_all:
        metadata_files = glob.glob(f"{METADATA_DIR}/batch_metadata_*.json")
        if not metadata_files:
            print("❌ No comment classification batch metadata files found.")
            print(f"   Looking in: {METADATA_DIR}")
            exit(1)
        print("🔍 CHECKING ALL COMMENT CLASSIFICATION BATCH JOBS")
        print("=" * 80)
        print(f"Found {len(metadata_files)} metadata file(s)")
        all_results = []
        for metadata_file in sorted(metadata_files):
            result = check_batch_status(metadata_file)
            if result:
                all_results.append(result)
        print(f"\n{'='*80}")
        print("📈 OVERALL SUMMARY (Comment Classification)")
        print(f"{'='*80}")
        total_completed = sum(r["completed"] for r in all_results)
        total_in_progress = sum(r["in_progress"] for r in all_results)
        total_failed = sum(r["failed"] for r in all_results)
        total_batches = sum(r["total"] for r in all_results)
        total_requests = sum(r["total_requests"] for r in all_results)
        completed_requests = sum(r["completed_requests"] for r in all_results)
        print(f"  AR/Model combinations: {len(all_results)}")
        print(f"  Total batches: {total_batches}")
        print(f"  Total requests: {total_requests:,}")
        print(
            f"  ✅ Completed: {total_completed}/{total_batches} batches "
            f"({completed_requests:,} requests)"
        )
        print(f"  ⏳ In Progress: {total_in_progress}/{total_batches}")
        print(f"  ❌ Failed: {total_failed}/{total_batches}")
        if total_completed == total_batches and total_batches > 0:
            print("\n🎉 All comment classification batches completed! Ready to download results.")
        elif total_failed > 0:
            print("\n⚠️  Some batches failed. Review errors above.")
    else:
        model_safe = args.model.replace("/", "_")
        if args.retry:
            metadata_file = f"{METADATA_DIR}/batch_metadata_retry_ar{args.ar_id}_{model_safe}.json"
            batch_type = "RETRY"
        elif args.test_mode:
            metadata_file = f"{METADATA_DIR}/batch_metadata_TEST_ar{args.ar_id}_{model_safe}.json"
            batch_type = "TEST (sampling)"
        elif args.test_csv:
            metadata_file = f"{METADATA_DIR}/batch_metadata_TESTCSV_ar{args.ar_id}_{model_safe}.json"
            batch_type = "TEST-CSV"
        else:
            metadata_file = f"{METADATA_DIR}/batch_metadata_ar{args.ar_id}_{model_safe}.json"
            batch_type = "FULL"

        if not os.path.exists(metadata_file):
            print(f"❌ No {batch_type} metadata file found")
            print(f"   Looking for: {metadata_file}")
            print("\nHave you submitted any comment classification batches?")
            if args.retry:
                print(f"   python 2_submit_batches.py --ar-id {args.ar_id} --model {args.model} --retry")
            elif args.test_mode:
                print(f"   python 2_submit_batches.py --ar-id {args.ar_id} --model {args.model} --test-mode")
            elif args.test_csv:
                print(
                    f"   python 2_submit_batches.py --ar-id {args.ar_id} --model {args.model} --use-test-extraction"
                )
            else:
                print(f"   python 2_submit_batches.py --ar-id {args.ar_id} --model {args.model}")
            exit(1)
        check_batch_status(metadata_file)


if __name__ == "__main__":
    main()
