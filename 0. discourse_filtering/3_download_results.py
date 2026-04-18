"""
Download Completed Batch Results from Groq
==========================================

Downloads the result files for completed batches.

Usage:
    # Download FULL batch results (default)
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile
    
    # Download TEST batch results
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
    
    # Re-download all results
    python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --download-all

Arguments:
    --ar-id: AR version (5 or 6) [REQUIRED]
    --model: Model name [REQUIRED]
    --test-mode: Download TEST batches instead of full batches
    --download-all: Re-download all results even if already downloaded
    
Output:
    batch_results/{category}_results_ar{ar_id}_{model}.jsonl for each completed batch
    batch_results/TEST_results_ar{ar_id}_{model}.jsonl for test batch
"""

import os
import json
import argparse
from groq import Groq

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument("--ar-id", type=int, choices=[5, 6], required=True)
parser.add_argument("--model", type=str, required=True)
parser.add_argument("--test-mode", action="store_true",
                   help="Download TEST batches instead of full batches")
parser.add_argument("--download-all", action="store_true",
                   help="Re-download all results even if already downloaded")
args = parser.parse_args()

# Initialize Groq client
os.environ["GROQ_API_KEY"] = "your-groq-api-key-here"
client = Groq()

def download_results(ar_id, model, test_mode=False, download_all=False):
    """Download results for all completed batches."""
    
    model_safe = model.replace('/', '_')
    
    # Choose which metadata file to use based on --test-mode flag
    if test_mode:
        # User explicitly wants TEST batches
        metadata_file = f"batch_metadata_TEST_ar{ar_id}_{model_safe}.json"
        batch_type = "TEST"
    else:
        # Default: use regular (full) batch metadata
        metadata_file = f"batch_metadata_ar{ar_id}_{model_safe}.json"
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
    
    print(f"📂 Found {batch_type} metadata: {metadata_file}")
    is_test = test_mode
    
    # Create output directory
    output_dir = "batch_results/"
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"📥 DOWNLOADING {batch_type} BATCH RESULTS")
    print(f"{'='*80}")
    print(f"  AR Version: {ar_id}")
    print(f"  Model: {model}")
    print(f"  Output dir: {output_dir}")
    print(f"  Batches: {len(batch_metadata)}")
    print(f"{'='*80}")
    
    downloaded = 0
    skipped = 0
    failed = 0
    
    for category, info in batch_metadata.items():
        # Skip if no batch_id (failed submission)
        if 'batch_id' not in info:
            print(f"\n⏭️  Skipping {category} (no batch_id)")
            skipped += 1
            continue
        
        batch_id = info['batch_id']
        
        # Check if already downloaded
        if is_test:
            output_file = f"{output_dir}TEST_results_ar{ar_id}_{model_safe}.jsonl"
        else:
            output_file = f"{output_dir}{category}_results_ar{ar_id}_{model_safe}.jsonl"
        
        if os.path.exists(output_file) and not download_all:
            print(f"\n✅ {category}: Already downloaded, skipping")
            skipped += 1
            continue
        
        print(f"\n📥 Downloading {category}...")
        print(f"   Batch ID: {batch_id}")
        
        try:
            # Get batch status
            batch = client.batches.retrieve(batch_id)
            
            print(f"   Status: {batch.status}")
            
            if batch.status != "completed":
                print(f"   ⏳ Not completed yet, skipping")
                skipped += 1
                continue
            
            if not batch.output_file_id:
                print(f"   ❌ No output file ID")
                failed += 1
                continue
            
            print(f"   Output file ID: {batch.output_file_id}")
            
            # Download the output file
            file_response = client.files.content(batch.output_file_id)
            
            # Save to file - handle both response object and direct bytes/string
            with open(output_file, 'wb') as f:
                if hasattr(file_response, 'content'):
                    # Response object with .content attribute
                    f.write(file_response.content)
                elif isinstance(file_response, bytes):
                    # Direct bytes response
                    f.write(file_response)
                else:
                    # String response - encode to bytes
                    f.write(str(file_response).encode('utf-8'))
            
            file_size_mb = os.path.getsize(output_file) / (1024 * 1024)
            print(f"   ✅ Downloaded: {file_size_mb:.2f} MB")
            print(f"   📄 Saved to: {output_file}")
            
            # Update metadata with output file info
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
    print(f"   • Skipped: {skipped}")
    print(f"   • Failed: {failed}")
    print(f"   • Total: {len(batch_metadata)}")
    
    if downloaded > 0:
        print(f"\n✅ Next step:")
        if test_mode:
            print(f"   Parse TEST results: python 4_parse_and_classify.py --ar-id {ar_id} --model {model} --test-mode")
            print(f"\n💡 Test successful! Now submit full batches:")
            print(f"   python 2_submit_batches.py --ar-id {ar_id} --model {model}")
        else:
            print(f"   Parse results: python 4_parse_and_classify.py --ar-id {ar_id} --model {model}")
    
    if failed > 0:
        print(f"\n⚠️  {failed} downloads failed. Check errors above.")
    
    return downloaded > 0

if __name__ == "__main__":
    success = download_results(args.ar_id, args.model, args.test_mode, args.download_all)
    
    if not success:
        exit(1)
