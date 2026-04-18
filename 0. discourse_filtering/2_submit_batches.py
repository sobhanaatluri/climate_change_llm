"""
Submit Batch Jobs to Groq
=========================

Submit batch files for a specific AR/model combination to Groq.
Supports test mode to verify pipeline before full submission.

Usage:
    # Test mode - submit 50 lines to verify pipeline
    python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
    
    # Normal mode - submit all batches
    python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile
    python 2_submit_batches.py --ar-id 5 --model openai/gpt-oss-120b
    
Arguments:
    --ar-id: AR version (5 or 6) [REQUIRED]
    --model: Model name [REQUIRED]
    --batch-window: Processing window in hours (24-168, default: 168 = 7 days)
    --test-mode: Submit only 50 lines to test pipeline

Output:
    Normal mode: batch_metadata_ar{ar_id}_{model}.json
    Test mode: batch_metadata_TEST_ar{ar_id}_{model}.json

Examples:
    # Test first (recommended!)
    python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
    # Wait 15 min, check status, download results
    # If successful, submit all:
    python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile
"""

import os
import json
import time
import argparse
import glob
from groq import Groq

# Parse arguments
parser = argparse.ArgumentParser(description="Submit batch jobs to Groq for specific AR/model combination")
parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True,
                   help="AR version (5 or 6)")
parser.add_argument("--model", type=str, required=True,
                   help="Model name (e.g., llama-3.3-70b-versatile, openai/gpt-oss-120b)")
parser.add_argument("--batch-window", type=int, default=168,
                   help="Batch processing window in hours (24-168, default: 168 = 7 days)")
parser.add_argument("--test-mode", action="store_true",
                   help="Test mode: Submit only 50 lines from reference_related_batch_chunk1.jsonl")
args = parser.parse_args()

# Validate batch window
if not (24 <= args.batch_window <= 168):
    print("❌ Error: batch-window must be between 24 and 168 hours")
    exit(1)

# Initialize Groq client
os.environ["GROQ_API_KEY"] = "your-groq-api-key-here"
client = Groq()

def create_test_batch(ar_id, model, test_size=55):
    """Create a small test batch file with random samples from consolidated file."""
    
    model_safe = model.replace('/', '_')
    batch_dir = f"batch_files/ar{ar_id}_{model_safe}/"
    
    # Check if batch directory exists
    if not os.path.exists(batch_dir):
        print(f"❌ Error: Batch directory not found: {batch_dir}")
        print(f"\nRun this first:")
        print(f"   python 1c_create_chunked_batches.py --ar-id {ar_id} --model {model}")
        exit(1)
    
    # Use consolidated file for random sampling
    consolidated_file = f"{batch_dir}ALL_PROMPTS_consolidated.jsonl"
    
    if not os.path.exists(consolidated_file):
        print(f"❌ Error: Consolidated file not found: {consolidated_file}")
        print(f"\nThe consolidated file should be created when you run batch creation.")
        print(f"Run this command:")
        print(f"   python 1c_create_chunked_batches.py --ar-id {ar_id} --model {model}")
        exit(1)
    
    # Read all lines from consolidated file
    print(f"📝 Creating random test batch...")
    print(f"   Source: {os.path.basename(consolidated_file)}")
    
    with open(consolidated_file, 'r') as f:
        all_lines = f.readlines()
    
    total_available = len(all_lines)
    print(f"   Available prompts: {total_available:,}")
    
    # Random sample
    import random
    random.seed(42)  # For reproducibility
    
    test_size = min(test_size, total_available)
    sampled_lines = random.sample(all_lines, test_size)
    
    # Create test file
    test_file = f"{batch_dir}TEST_batch.jsonl"
    
    with open(test_file, 'w') as test:
        for line in sampled_lines:
            test.write(line)
    
    file_size_mb = os.path.getsize(test_file) / (1024 * 1024)
    print(f"   ✅ Created: {test_size} random samples (seed=42), {file_size_mb:.2f} MB")
    print(f"   💡 Samples are randomly drawn from all categories and all comments")
    
    return test_file

def submit_test_batch(ar_id, model, batch_window):
    """Submit a single test batch for verification."""
    
    print(f"\n🧪 TEST MODE")
    print(f"="*80)
    print(f"Submitting 50-line test batch to verify pipeline")
    print(f"="*80)
    
    # Create test batch file
    test_file = create_test_batch(ar_id, model)
    
    model_safe = model.replace('/', '_')
    file_size_mb = os.path.getsize(test_file) / (1024 * 1024)
    
    print(f"\n📤 Submitting test batch... ({file_size_mb:.2f} MB)")
    
    try:
        # Upload the test file
        with open(test_file, 'rb') as f:
            batch_input_file = client.files.create(
                file=f,
                purpose='batch'
            )
        
        print(f"   ✅ File uploaded: {batch_input_file.id}")
        
        # Create batch job
        batch = client.batches.create(
            input_file_id=batch_input_file.id,
            endpoint="/v1/chat/completions",
            completion_window=f"{batch_window}h",
            metadata={
                "ar_id": str(ar_id),
                "model": model,
                "category": "TEST",
                "description": f"AR{ar_id} TEST - {model} (50 lines)"
            }
        )
        
        print(f"   ✅ Batch created: {batch.id}")
        print(f"   📊 Status: {batch.status}")
        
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
                "lines": 50,
                "test_file": test_file
            }
        }
        
        metadata_file = f"batch_metadata_TEST_ar{ar_id}_{model_safe}.json"
        with open(metadata_file, 'w') as f:
            json.dump(test_metadata, f, indent=2)
        
        print(f"\n{'='*80}")
        print(f"🎉 TEST BATCH SUBMITTED!")
        print(f"{'='*80}")
        print(f"\n📋 Batch ID: {batch.id}")
        print(f"📄 Metadata saved: {metadata_file}")
        
        print(f"\n⏱️  Expected completion: 5-60 minutes")
        print(f"   (Test batches usually process faster than large batches)")
        
        print(f"\n✅ Next steps to verify pipeline:")
        print(f"   1. Wait ~15 minutes")
        print(f"   2. Check status:")
        print(f"      python 2b_check_status.py --ar-id {ar_id} --model {model}")
        print(f"   3. Look for 'TEST' batch in output")
        print(f"   4. When completed, download results:")
        print(f"      python 3_download_results.py --ar-id {ar_id} --model {model}")
        print(f"   5. Parse and verify:")
        print(f"      python 4_parse_and_classify.py --ar-id {ar_id} --model {model}")
        
        print(f"\n💡 If test succeeds, submit full batches:")
        print(f"   python 2_submit_batches.py --ar-id {ar_id} --model {model}")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Error: {str(e)}")
        return False

def submit_batches(ar_id, model, batch_window):
    """Submit all batches (including chunks) for the specified AR/model combination."""
    
    model_safe = model.replace('/', '_')
    batch_dir = f"batch_files/ar{ar_id}_{model_safe}/"
    
    # Check if batch directory exists
    if not os.path.exists(batch_dir):
        print(f"❌ Error: Batch directory not found: {batch_dir}")
        print(f"\nRun this first:")
        print(f"   python 1_create_all_batch_files.py")
        exit(1)
    
    batch_metadata = {}
    
    print(f"🚀 SUBMITTING BATCHES TO GROQ")
    print(f"="*80)
    print(f"  AR Version: {ar_id}")
    print(f"  Model: {model}")
    print(f"  Batch window: {batch_window} hours ({batch_window/24:.1f} days)")
    print(f"  Batch directory: {batch_dir}")
    print(f"="*80)
    
    # Find all batch files (including chunks)
    import glob
    all_batch_files = glob.glob(f"{batch_dir}*_batch*.jsonl")
    
    # Filter out _ORIGINAL files
    all_batch_files = [f for f in all_batch_files if '_ORIGINAL' not in f]
    
    # Sort files
    all_batch_files.sort()
    
    print(f"\n📋 Found {len(all_batch_files)} batch files to submit")
    
    for i, batch_file in enumerate(all_batch_files, 1):
        batch_filename = os.path.basename(batch_file)
        
        # Extract category and chunk info from filename
        if '_chunk' in batch_filename:
            # e.g., "reference_related_batch_chunk1.jsonl"
            parts = batch_filename.replace('_batch_chunk', '|').replace('.jsonl', '').split('|')
            category = parts[0]
            chunk_id = parts[1]
            display_name = f"{category} (chunk {chunk_id})"
            metadata_key = f"{category}_chunk{chunk_id}"
        else:
            # e.g., "reference_related_batch.jsonl"
            category = batch_filename.replace('_batch.jsonl', '')
            display_name = category
            metadata_key = category
        
        file_size_mb = os.path.getsize(batch_file) / (1024 * 1024)
        print(f"\n📤 [{i}/{len(all_batch_files)}] Submitting {display_name}... ({file_size_mb:.1f} MB)")
        
        # Check file size (Groq limit is 200 MB)
        if file_size_mb > 180:
            print(f"   ⚠️  WARNING: File is {file_size_mb:.1f} MB (Groq limit is 200 MB)")
            print(f"   💡 Split with smaller chunks: python 1b_split_large_batches.py --ar-id {ar_id} --model {model} --chunk-size 20000")
        
        try:
            # Upload the batch file
            with open(batch_file, 'rb') as f:
                batch_input_file = client.files.create(
                    file=f,
                    purpose='batch'
                )
            
            print(f"   ✅ File uploaded: {batch_input_file.id}")
            
            # Create batch job
            batch = client.batches.create(
                input_file_id=batch_input_file.id,
                endpoint="/v1/chat/completions",
                completion_window=f"{batch_window}h",
                metadata={
                    "ar_id": str(ar_id),
                    "model": model,
                    "category": category,
                    "description": f"AR{ar_id} {display_name} - {model}"
                }
            )
            
            print(f"   ✅ Batch created: {batch.id}")
            print(f"   📊 Status: {batch.status}")
            
            # Store metadata
            batch_metadata[metadata_key] = {
                "batch_id": batch.id,
                "input_file_id": batch_input_file.id,
                "status": batch.status,
                "submitted_at": time.time(),
                "completion_window_hours": batch_window,
                "ar_id": ar_id,
                "model": model,
                "file_size_mb": file_size_mb,
                "category": category,
                "display_name": display_name
            }
            
            # Small delay between submissions
            time.sleep(1)
            
        except Exception as e:
            error_msg = str(e)
            print(f"   ❌ Error: {error_msg}")
            
            # Provide helpful guidance for common errors
            if "413" in error_msg or "too large" in error_msg.lower():
                print(f"   💡 File too large! Split it:")
                print(f"      python 1b_split_large_batches.py --ar-id {ar_id} --model {model}")
            elif "502" in error_msg or "bad gateway" in error_msg.lower():
                print(f"   💡 Server error (file may be too large). Try splitting:")
                print(f"      python 1b_split_large_batches.py --ar-id {ar_id} --model {model}")
            
            batch_metadata[metadata_key] = {
                "error": error_msg,
                "submitted_at": time.time(),
                "file_size_mb": file_size_mb,
                "display_name": display_name
            }
            continue
    
    # Save metadata
    metadata_file = f"batch_metadata_ar{ar_id}_{model_safe}.json"
    with open(metadata_file, 'w') as f:
        json.dump(batch_metadata, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"🎉 SUBMISSION COMPLETE!")
    print(f"{'='*80}")
    
    # Summary
    successful = sum(1 for v in batch_metadata.values() if 'batch_id' in v)
    failed = len(batch_metadata) - successful
    
    print(f"\n📊 Summary:")
    print(f"   • Batches submitted: {successful}/{len(batch_metadata)}")
    print(f"   • Failed submissions: {failed}/{len(batch_metadata)}")
    print(f"   • Metadata saved: {metadata_file}")
    
    if successful > 0:
        print(f"\n📋 Sample Batch IDs:")
        count = 0
        for key, info in batch_metadata.items():
            if 'batch_id' in info and count < 5:
                print(f"   {info['display_name']}: {info['batch_id']}")
                count += 1
        if len(batch_metadata) > 5:
            print(f"   ... and {len(batch_metadata) - 5} more")
    
    print(f"\n✅ Next steps:")
    print(f"   1. Wait 24-48 hours for processing")
    print(f"   2. Check status: python 2b_check_status.py --ar-id {ar_id} --model {model}")
    print(f"   3. Download results: python 3_download_results.py --ar-id {ar_id} --model {model}")
    print(f"   4. Parse results: python 4_parse_and_classify.py --ar-id {ar_id} --model {model}")
    
    if failed > 0:
        print(f"\n⚠️  {failed} files failed to submit. Check errors above.")
        print(f"💡 If files are too large, run:")
        print(f"   python 1b_split_large_batches.py --ar-id {ar_id} --model {model}")
    
    return successful, failed

if __name__ == "__main__":
    if args.test_mode:
        # Test mode - submit single small batch
        success = submit_test_batch(args.ar_id, args.model, args.batch_window)
        if not success:
            print(f"\n❌ Test batch submission failed")
            exit(1)
    else:
        # Normal mode - submit all batches
        successful, failed = submit_batches(args.ar_id, args.model, args.batch_window)
        
        if failed > 0:
            print(f"\n⚠️  Warning: {failed} batches failed to submit. Check errors above.")
            exit(1)
