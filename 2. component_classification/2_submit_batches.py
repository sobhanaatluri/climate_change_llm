"""
Submit Batch Jobs to Groq for Component Classification
=====================================================

Submit classification batch files for a specific AR/model combination to Groq.
Supports:
- Normal mode: submit all classification batch chunks.
- Test mode B: submit a random sample of requests across all chunks.
- Test mode A: submit classification batches built from TEST extraction CSVs.

Usage:
    # Test mode B - random sample to verify classification pipeline
    python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
    python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode --test-size 100 --seed 123

    # Test mode A - use TEST extraction batches
    python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile --use-test-extraction

    # Normal mode - submit all classification batches from full extraction
    python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile
    python 2_submit_batches.py --ar-id 5 --model openai/gpt-oss-120b
"""

import os
import json
import time
import random
import argparse
import glob
from groq import Groq


# =============================================================================
# CONFIGURATION - PATHS (relative to script directory)
# =============================================================================
_script_dir = os.path.dirname(os.path.abspath(__file__))
BATCH_DIR = os.path.join(_script_dir, "batch_files")
METADATA_DIR = os.path.join(_script_dir, "metadata")
# =============================================================================


# Parse arguments
parser = argparse.ArgumentParser(description="Submit component classification batch jobs to Groq")
parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True, help="AR version (5 or 6)")
parser.add_argument(
    "--model",
    type=str,
    required=True,
    help="Model name (e.g., llama-3.3-70b-versatile, openai/gpt-oss-120b)",
)
parser.add_argument(
    "--batch-window",
    type=int,
    default=168,
    help="Batch processing window in hours (24-168, default: 168 = 7 days)",
)
parser.add_argument(
    "--test-mode",
    action="store_true",
    help="Test mode B: Submit random sample of classification requests",
)
parser.add_argument(
    "--use-test-extraction",
    action="store_true",
    help="Test mode A: Use batches built from TEST extraction CSV (ar{ar_id}_TEST_{model_safe} subdir)",
)
parser.add_argument(
    "--test-size",
    type=int,
    default=50,
    help="Number of requests for test mode B (default: 50)",
)
parser.add_argument(
    "--seed",
    type=int,
    default=42,
    help="Random seed for test sampling (default: 42)",
)
parser.add_argument("--retry", action="store_true", help="Submit retry batch (run 1_create_batches --retry-failed first)")
args = parser.parse_args()


# Validate batch window
if not (24 <= args.batch_window <= 168):
    print("❌ Error: batch-window must be between 24 and 168 hours")
    exit(1)


# Initialize Groq client (hardcoded key)
os.environ["GROQ_API_KEY"] = "your-groq-api-key-here"
client = Groq()


def create_test_batch(ar_id: int, model: str, test_size: int, seed: int, use_test_extraction: bool = False):
    """Create a test batch file with random samples from all classification chunk files."""
    model_safe = model.replace("/", "_")
    mode_tag = "TEST_" if use_test_extraction else ""
    batch_subdir = f"{BATCH_DIR}/ar{ar_id}_{mode_tag}{model_safe}"

    # Check if batch directory exists
    if not os.path.exists(batch_subdir):
        print(f"❌ Error: Batch directory not found: {batch_subdir}")
        print("\nRun this first:")
        print(f"   python 1_create_batches.py --ar-id {ar_id} --model {model}")
        exit(1)

    # Find all classification chunk files
    chunk_files = sorted(glob.glob(f"{batch_subdir}/classification_batch_chunk*.jsonl"))

    if not chunk_files:
        print(f"❌ Error: No classification batch chunk files found in {batch_subdir}")
        exit(1)

    print("📝 Creating random test batch for component classification...")
    print(f"   Source directory: {batch_subdir}")
    print(f"   Found {len(chunk_files)} chunk file(s)")

    # Read all lines from all chunk files
    all_lines = []
    for chunk_file in chunk_files:
        with open(chunk_file, "r") as f:
            all_lines.extend(f.readlines())

    total_available = len(all_lines)
    print(f"   Total requests available: {total_available:,}")

    if total_available == 0:
        print("❌ Error: No classification requests found in chunk files.")
        exit(1)

    # Random sample with seed
    random.seed(seed)
    actual_test_size = min(test_size, total_available)
    sampled_lines = random.sample(all_lines, actual_test_size)

    print(f"   Sampling {actual_test_size} requests (seed={seed})")

    # Create test file
    test_file = f"{batch_subdir}/TEST_batch.jsonl"

    with open(test_file, "w") as f:
        for line in sampled_lines:
            f.write(line)

    file_size_mb = os.path.getsize(test_file) / (1024 * 1024)
    print(f"   ✅ Created: {test_file}")
    print(f"   ✅ Size: {file_size_mb:.2f} MB")

    return test_file, actual_test_size


def submit_test_batch(
    ar_id: int, model: str, batch_window: int, test_size: int, seed: int, use_test_extraction: bool = False
):
    """Submit a test batch for pipeline verification (component classification)."""

    print("\n🧪 TEST MODE B - COMPONENT CLASSIFICATION")
    print("=" * 80)
    print("Submitting test batch to verify component classification pipeline")
    print("=" * 80)
    print(f"  AR Version: {ar_id}")
    print(f"  Model: {model}")
    print(f"  Test size: {test_size}")
    print(f"  Random seed: {seed}")
    print(f"  Batch window: {batch_window} hours")

    # Create test batch file
    test_file, actual_size = create_test_batch(
        ar_id, model, test_size, seed, use_test_extraction=use_test_extraction
    )

    model_safe = model.replace("/", "_")
    file_size_mb = os.path.getsize(test_file) / (1024 * 1024)

    print(f"\n📤 Submitting test batch... ({file_size_mb:.2f} MB, {actual_size} requests)")

    try:
        # Upload the test file
        with open(test_file, "rb") as f:
            batch_input_file = client.files.create(file=f, purpose="batch")

        print(f"   ✅ File uploaded: {batch_input_file.id}")

        # Create batch job
        batch = client.batches.create(
            input_file_id=batch_input_file.id,
            endpoint="/v1/chat/completions",
            completion_window=f"{batch_window}h",
            metadata={
                "ar_id": str(ar_id),
                "model": model,
                "type": "component_classification",
                "mode": "TEST",
                "description": (
                    f"AR{ar_id} Component Classification TEST - {model} "
                    f"({actual_size} requests)"
                ),
            },
        )

        print(f"   ✅ Batch created: {batch.id}")
        print(f"   📊 Status: {batch.status}")

        # Ensure metadata directory exists
        os.makedirs(METADATA_DIR, exist_ok=True)

        # Save test metadata
        test_metadata = {
            "TEST": {
                "batch_id": batch.id,
                "input_file_id": batch_input_file.id,
                "status": batch.status,
                "submitted_at": time.time(),
                "completion_window_hours": batch_window,
                "ar_id": ar_id,
                "model": model,
                "file_size_mb": file_size_mb,
                "num_requests": actual_size,
                "test_size_requested": test_size,
                "seed": seed,
                "test_file": test_file,
            }
        }

        metadata_file = f"{METADATA_DIR}/batch_metadata_TEST_ar{ar_id}_{model_safe}.json"
        with open(metadata_file, "w") as f:
            json.dump(test_metadata, f, indent=2)

        print(f"\n{'='*80}")
        print("🎉 TEST BATCH SUBMITTED!")
        print(f"{'='*80}")
        print(f"\n📋 Batch ID: {batch.id}")
        print(f"📄 Metadata saved: {metadata_file}")
        print("\n⏱️  Expected completion: 5–60 minutes (test batches usually process quickly)")

        return True

    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        return False


def submit_retry_batch(ar_id: int, model: str, batch_window: int):
    """Submit the single retry batch file."""
    model_safe = model.replace("/", "_")
    batch_subdir = f"{BATCH_DIR}/ar{ar_id}_RETRY_{model_safe}"
    retry_file = f"{batch_subdir}/retry_batch.jsonl"
    metadata_file = f"{METADATA_DIR}/batch_metadata_retry_ar{ar_id}_{model_safe}.json"
    if not os.path.exists(retry_file):
        print("❌ Retry batch not found:", retry_file)
        print("   Run: python 1_create_batches.py --ar-id {} --model {} --retry-failed".format(ar_id, model))
        return False
    with open(retry_file, "r") as f:
        num_lines = sum(1 for _ in f)
    file_size_mb = os.path.getsize(retry_file) / (1024 * 1024)
    print("\n" + "=" * 80)
    print("🔄 SUBMITTING RETRY BATCH (COMPONENT CLASSIFICATION)")
    print("=" * 80)
    print("  AR: {}  Model: {}  Requests: {}".format(ar_id, model, num_lines))
    print("=" * 80)
    try:
        with open(retry_file, "rb") as f:
            batch_input_file = client.files.create(file=f, purpose="batch")
        batch = client.batches.create(
            input_file_id=batch_input_file.id,
            endpoint="/v1/chat/completions",
            completion_window="{}h".format(batch_window),
            metadata={
                "ar_id": str(ar_id),
                "model": model,
                "type": "component_classification_retry",
                "chunk": "RETRY",
                "description": "AR{} Component Classification RETRY - {} ({} requests)".format(ar_id, model, num_lines),
            },
        )
        os.makedirs(METADATA_DIR, exist_ok=True)
        with open(metadata_file, "w") as f:
            json.dump({
                "RETRY": {
                    "batch_id": batch.id,
                    "input_file_id": batch_input_file.id,
                    "status": batch.status,
                    "submitted_at": time.time(),
                    "completion_window_hours": batch_window,
                    "ar_id": ar_id,
                    "model": model,
                    "file_size_mb": file_size_mb,
                    "num_requests": num_lines,
                    "chunk_file": retry_file,
                }
            }, f, indent=2)
        print("   ✅ Batch submitted:", batch.id)
        print("   Check: python 2b_check_status.py --ar-id {} --model {} --retry".format(ar_id, model))
        print("   Download: python 3_download_results.py --ar-id {} --model {} --retry".format(ar_id, model))
        return True
    except Exception as e:
        print("   ❌ Error:", str(e))
        return False


def submit_batches(ar_id: int, model: str, batch_window: int, use_test_extraction: bool = False):
    """Submit all classification batch chunks for the specified AR/model."""

    model_safe = model.replace("/", "_")
    mode_tag = "TEST_" if use_test_extraction else ""
    batch_subdir = f"{BATCH_DIR}/ar{ar_id}_{mode_tag}{model_safe}"

    # Check if batch directory exists
    if not os.path.exists(batch_subdir):
        print(f"❌ Error: Batch directory not found: {batch_subdir}")
        print("\nRun this first:")
        print(f"   python 1_create_batches.py --ar-id {ar_id} --model {model}")
        exit(1)

    batch_metadata = {}

    print("🚀 SUBMITTING COMPONENT CLASSIFICATION BATCHES TO GROQ")
    print("=" * 80)
    print(f"  AR Version: {ar_id}")
    print(f"  Model: {model}")
    print(f"  Batch window: {batch_window} hours ({batch_window/24:.1f} days)")
    print(f"  Batch directory: {batch_subdir}")
    print("=" * 80)

    # Find all chunk files (exclude TEST files)
    chunk_files = sorted(glob.glob(f"{batch_subdir}/classification_batch_chunk*.jsonl"))

    if not chunk_files:
        print(f"❌ Error: No classification batch chunk files found in {batch_subdir}")
        exit(1)

    print(f"\n📋 Found {len(chunk_files)} batch file(s) to submit")

    for i, chunk_file in enumerate(chunk_files, 1):
        chunk_filename = os.path.basename(chunk_file)

        # Extract chunk number from filename (e.g., "classification_batch_chunk1.jsonl" -> "chunk1")
        chunk_id = chunk_filename.replace("classification_batch_", "").replace(".jsonl", "")
        display_name = f"classification_{chunk_id}"

        file_size_mb = os.path.getsize(chunk_file) / (1024 * 1024)

        # Count lines (one request per line)
        with open(chunk_file, "r") as f:
            num_lines = sum(1 for _ in f)

        print(f"\n📤 [{i}/{len(chunk_files)}] Submitting {display_name}...")
        print(f"   Size: {file_size_mb:.1f} MB, {num_lines:,} requests")

        # Warn if too large
        if file_size_mb > 180:
            print(f"   ⚠️  WARNING: File is {file_size_mb:.1f} MB (Groq limit is ~200 MB)")

        try:
            # Upload the batch file
            with open(chunk_file, "rb") as f:
                batch_input_file = client.files.create(file=f, purpose="batch")

            print(f"   ✅ File uploaded: {batch_input_file.id}")

            # Create batch job
            batch = client.batches.create(
                input_file_id=batch_input_file.id,
                endpoint="/v1/chat/completions",
                completion_window=f"{batch_window}h",
                metadata={
                    "ar_id": str(ar_id),
                    "model": model,
                    "type": "component_classification",
                    "chunk": chunk_id,
                    "description": f"AR{ar_id} Component Classification {chunk_id} - {model}",
                },
            )

            print(f"   ✅ Batch created: {batch.id}")
            print(f"   📊 Status: {batch.status}")

            # Store metadata
            batch_metadata[chunk_id] = {
                "batch_id": batch.id,
                "input_file_id": batch_input_file.id,
                "status": batch.status,
                "submitted_at": time.time(),
                "completion_window_hours": batch_window,
                "ar_id": ar_id,
                "model": model,
                "file_size_mb": file_size_mb,
                "num_requests": num_lines,
                "chunk_file": chunk_file,
            }

            # Small delay between submissions
            time.sleep(1)

        except Exception as e:
            error_msg = str(e)
            print(f"   ❌ Error: {error_msg}")

            # Helpful guidance for common errors
            if "413" in error_msg or "too large" in error_msg.lower():
                print("   💡 File too large! Re-run batch creation with smaller chunk size:")
                print(
                    f"      python 1_create_batches.py --ar-id {ar_id} "
                    f"--model {model} --chunk-size 5000"
                )
            elif "502" in error_msg or "bad gateway" in error_msg.lower():
                print("   💡 Server error. Try again or reduce chunk size.")

            batch_metadata[chunk_id] = {
                "error": error_msg,
                "submitted_at": time.time(),
                "file_size_mb": file_size_mb,
                "num_requests": num_lines,
            }
            continue

    # Ensure metadata directory exists
    os.makedirs(METADATA_DIR, exist_ok=True)

    # Save metadata (distinguish TEST-extraction vs full)
    if use_test_extraction:
        metadata_file = f"{METADATA_DIR}/batch_metadata_TESTCSV_ar{ar_id}_{model_safe}.json"
    else:
        metadata_file = f"{METADATA_DIR}/batch_metadata_ar{ar_id}_{model_safe}.json"
    with open(metadata_file, "w") as f:
        json.dump(batch_metadata, f, indent=2)

    print(f"\n{'='*80}")
    print("🎉 SUBMISSION COMPLETE!")
    print(f"{'='*80}")

    # Summary
    successful = sum(1 for v in batch_metadata.values() if "batch_id" in v)
    failed = len(batch_metadata) - successful
    total_requests = sum(
        v.get("num_requests", 0) for v in batch_metadata.values() if "batch_id" in v
    )

    print("\n📊 Summary:")
    print(f"   • Batches submitted: {successful}/{len(batch_metadata)}")
    print(f"   • Failed submissions: {failed}")
    print(f"   • Total requests: {total_requests:,}")
    print(f"   • Metadata saved: {metadata_file}")

    if successful > 0:
        print("\n📋 Batch IDs:")
        for chunk_id, info in batch_metadata.items():
            if "batch_id" in info:
                print(f"   {chunk_id}: {info['batch_id']}")

    if failed > 0:
        print(f"\n⚠️  {failed} file(s) failed to submit. Check errors above.")

    return successful, failed


if __name__ == "__main__":
    if args.retry:
        exit(0 if submit_retry_batch(args.ar_id, args.model, args.batch_window) else 1)
    if args.test_mode:
        # Test mode B - submit random sample
        success = submit_test_batch(
            args.ar_id,
            args.model,
            args.batch_window,
            args.test_size,
            args.seed,
            use_test_extraction=args.use_test_extraction,
        )
        if not success:
            print("\n❌ Test batch submission failed")
            exit(1)
    else:
        # Normal mode - submit all classification batches
        successful, failed = submit_batches(
            args.ar_id,
            args.model,
            args.batch_window,
            use_test_extraction=args.use_test_extraction,
        )

        if failed > 0:
            print(f"\n⚠️  Warning: {failed} batch(es) failed to submit.")
            exit(1)

