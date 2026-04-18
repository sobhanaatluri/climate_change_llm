"""
Download Completed Batch Results from Groq
==========================================

Downloads the result files for completed element extraction batches.

Usage:
    # Download FULL batch results (default)
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile
    
    # Download TEST batch results
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
    
    # Re-download all results (even if already downloaded)
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --redownload

Arguments:
    --ar-id: AR version (5 or 6) [REQUIRED]
    --model: Model name [REQUIRED]
    --test-mode: Download TEST batches instead of full batches
    --redownload: Re-download all results even if already downloaded

Output:
    results_raw/{chunk}_results_ar{ar_id}_{model}.jsonl for each completed batch
    results_raw/TEST_results_ar{ar_id}_{model}.jsonl for test batch
"""

import os
import json
import argparse
from groq import Groq


# =============================================================================
# CONFIGURATION - paths relative to script (works from Iteration 2 / Dropbox)
# =============================================================================
_script_dir = os.path.dirname(os.path.abspath(__file__))
METADATA_DIR = os.path.join(_script_dir, "metadata")
RESULTS_RAW_DIR = os.path.join(_script_dir, "results_raw")
# =============================================================================


# Parse arguments
parser = argparse.ArgumentParser(description="Download element extraction batch results from Groq")
parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True,
                   help="AR version (5 or 6)")
parser.add_argument("--model", type=str, required=True,
                   help="Model name")
parser.add_argument("--test-mode", action="store_true",
                   help="Download TEST batches instead of full batches")
parser.add_argument("--redownload", action="store_true",
                   help="Re-download all results even if already downloaded")
parser.add_argument("--retry", action="store_true",
                   help="Download RETRY batch results (failed-requests retry)")
args = parser.parse_args()

# Initialize Groq client
os.environ["GROQ_API_KEY"] = "your-groq-api-key-here"
client = Groq()


def download_results(ar_id, model, test_mode=False, redownload=False):
    """Download results for all completed batches."""
    
    model_safe = model.replace('/', '_')
    
    # Choose metadata file based on mode
    if args.retry:
        metadata_file = f"{METADATA_DIR}/batch_metadata_retry_ar{ar_id}_{model_safe}.json"
        batch_type = "RETRY"
    elif test_mode:
        metadata_file = f"{METADATA_DIR}/batch_metadata_TEST_ar{ar_id}_{model_safe}.json"
        batch_type = "TEST"
    else:
        metadata_file = f"{METADATA_DIR}/batch_metadata_ar{ar_id}_{model_safe}.json"
        batch_type = "FULL"
    
    if not os.path.exists(metadata_file):
        print(f"❌ No {batch_type} metadata file found")
        print(f"   Looking for: {metadata_file}")
        print(f"\n💡 Submit batches first:")
        if test_mode:
            print(f"   python 2_submit_batches.py --ar-id {ar_id} --model {model} --test-mode")
        else:
            print(f"   python 2_submit_batches.py --ar-id {ar_id} --model {model}")
        return False
    
    with open(metadata_file, 'r') as f:
        batch_metadata = json.load(f)
    
    # Create output directory
    if args.retry:
        output_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_RETRY_{model_safe}"
    elif test_mode:
        output_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_TEST_{model_safe}"
    else:
        output_dir = f"{RESULTS_RAW_DIR}/ar{ar_id}_{model_safe}"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"📥 DOWNLOADING {batch_type} ELEMENT EXTRACTION RESULTS")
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
        if 'batch_id' not in info:
            print(f"\n⏭️  Skipping {chunk_id} (no batch_id - submission failed)")
            skipped += 1
            continue
        
        batch_id = info['batch_id']
        
        # Determine output filename
        if chunk_id == "RETRY":
            output_file = f"{output_dir}/RETRY_results.jsonl"
        elif test_mode and chunk_id == "TEST":
            output_file = f"{output_dir}/TEST_results.jsonl"
        elif test_mode:
            output_file = f"{output_dir}/{chunk_id}_results.jsonl"
        else:
            output_file = f"{output_dir}/{chunk_id}_results.jsonl"
        
        # Check if already downloaded
        if os.path.exists(output_file) and not redownload:
            print(f"\n✅ {chunk_id}: Already downloaded, skipping")
            print(f"   (use --redownload to force re-download)")
            skipped += 1
            continue
        
        print(f"\n📥 Downloading {chunk_id}...")
        print(f"   Batch ID: {batch_id}")
        
        try:
            # Get batch status
            batch = client.batches.retrieve(batch_id)
            
            print(f"   Status: {batch.status}")
            
            if batch.status != "completed":
                print(f"   ⏳ Not completed yet, skipping")
                not_ready += 1
                continue
            
            if not batch.output_file_id:
                print(f"   ❌ No output file ID")
                failed += 1
                continue
            
            print(f"   Output file ID: {batch.output_file_id}")
            
            # Download the output file
            file_response = client.files.content(batch.output_file_id)
            
            # Save to file - handle different response types
            with open(output_file, 'wb') as f:
                if hasattr(file_response, 'content'):
                    f.write(file_response.content)
                elif isinstance(file_response, bytes):
                    f.write(file_response)
                else:
                    f.write(str(file_response).encode('utf-8'))
            
            file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
            print(f"   ✅ Downloaded: {file_size_mb:.2f} MB")
            print(f"   📄 Saved to: {output_file}")
            
            # Download error file if present (failed requests; Groq puts them in a separate file)
            if getattr(batch, 'error_file_id', None):
                error_file = f"{output_dir}/{chunk_id}_errors.jsonl"
                try:
                    err_response = client.files.content(batch.error_file_id)
                    with open(error_file, 'wb') as ef:
                        if hasattr(err_response, 'content'):
                            ef.write(err_response.content)
                        elif isinstance(err_response, bytes):
                            ef.write(err_response)
                        else:
                            ef.write(str(err_response).encode('utf-8'))
                    err_lines = sum(1 for _ in open(error_file))
                    print(f"   ✅ Error file: {error_file} ({err_lines:,} failed requests)")
                except Exception as e:
                    print(f"   ⚠️  Could not download error file: {e}")
            
            # Update metadata with download info
            info['output_file_id'] = batch.output_file_id
            info['downloaded_at'] = batch.completed_at
            info['local_file'] = output_file
            
            downloaded += 1
            
        except Exception as e:
            print(f"   ❌ Error: {str(e)}")
            failed += 1
            continue
    
    # Save updated metadata
    with open(metadata_file, 'w') as f:
        json.dump(batch_metadata, f, indent=2)
    
    print(f"\n{'='*80}")
    print(f"🎉 DOWNLOAD COMPLETE")
    print(f"{'='*80}")
    print(f"\n📊 Summary:")
    print(f"   • Downloaded: {downloaded}")
    print(f"   • Skipped (already exists): {skipped}")
    print(f"   • Not ready (still processing): {not_ready}")
    print(f"   • Failed: {failed}")
    print(f"   • Total batches: {len(batch_metadata)}")
    
    if downloaded > 0:
        print(f"\n✅ Next step:")
        if args.retry:
            print(f"   Parse results (merges main + retry):")
            print(f"   python 4_parse_results.py --ar-id {ar_id} --model {model}")
        elif test_mode:
            print(f"   Parse TEST results:")
            print(f"   python 4_parse_results.py --ar-id {ar_id} --model {model} --test-mode")
        else:
            print(f"   Parse results:")
            print(f"   python 4_parse_results.py --ar-id {ar_id} --model {model}")
    
    if not_ready > 0:
        print(f"\n⏳ {not_ready} batch(es) still processing.")
        print(f"   Check status: python 2b_check_status.py --ar-id {ar_id} --model {model}")
    
    if failed > 0:
        print(f"\n⚠️  {failed} download(s) failed. Check errors above.")
    
    return downloaded > 0


if __name__ == "__main__":
    success = download_results(args.ar_id, args.model, args.test_mode, args.redownload)
    
    if not success:
        exit(1)
