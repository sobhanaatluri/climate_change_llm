"""
Check Batch Job Status for Element Extraction
==============================================

Check the status of element extraction batch jobs.

Usage:
    # Check specific AR/model combination
    python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile
    
    # Check TEST batches
    python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
    
    # Check all submitted batches
    python 2b_check_status.py --check-all

Arguments:
    --ar-id: AR version (5 or 6)
    --model: Model name
    --check-all: Check all submitted batches (ignores --ar-id and --model)
    --test-mode: Check TEST batches instead of full batches

Output:
    Displays current status of all batches and updates metadata files with output_file_id
"""

import json
import os
import glob
import argparse
from groq import Groq
from datetime import datetime


# =============================================================================
# CONFIGURATION - paths relative to script (works from Iteration 2 / Dropbox)
# =============================================================================
_script_dir = os.path.dirname(os.path.abspath(__file__))
METADATA_DIR = os.path.join(_script_dir, "metadata")
# =============================================================================


# Parse arguments
parser = argparse.ArgumentParser(description="Check element extraction batch job status")
parser.add_argument("--ar-id", type=int, choices=[5, 6],
                   help="AR version (5 or 6)")
parser.add_argument("--model", type=str,
                   help="Model name")
parser.add_argument("--check-all", action="store_true",
                   help="Check all submitted batches")
parser.add_argument("--test-mode", action="store_true",
                   help="Check TEST batches instead of full batches")
parser.add_argument("--retry", action="store_true",
                   help="Check RETRY batch (failed-requests retry)")
args = parser.parse_args()

# Validate arguments
if not args.check_all and (not args.ar_id or not args.model):
    print("❌ Error: Must specify --ar-id and --model, or use --check-all")
    exit(1)

# Initialize Groq client
os.environ["GROQ_API_KEY"] = "your-groq-api-key-here"
client = Groq()


def check_batch_status(metadata_file):
    """Check status for batches in a metadata file."""
    
    if not os.path.exists(metadata_file):
        print(f"⚠️  Metadata file not found: {metadata_file}")
        return None
    
    with open(metadata_file, 'r') as f:
        batch_metadata = json.load(f)
    
    # Extract info from filename
    filename = os.path.basename(metadata_file)
    name_part = filename.replace('batch_metadata_', '').replace('.json', '')
    
    # Check if TEST or RETRY file
    is_test = False
    is_retry = False
    if name_part.startswith('TEST_'):
        is_test = True
        name_part = name_part.replace('TEST_', '')
    elif name_part.startswith('retry_'):
        is_retry = True
        name_part = name_part.replace('retry_', '')

    # Parse ar and model from name (e.g. ar5_llama-3.3-70b-versatile)
    parts = name_part.split('_')
    ar_part = parts[0]  # ar5 or ar6
    model_parts = parts[1:]
    model_safe = '_'.join(model_parts)
    model = model_safe.replace('_', '/')

    ar_id = ar_part.replace('ar', '')

    if is_retry:
        mode_label = "RETRY"
    elif is_test:
        mode_label = "TEST"
    else:
        mode_label = "FULL"
    
    print(f"\n{'='*80}")
    print(f"📊 {mode_label} - AR{ar_id} Element Extraction + {model}")
    print(f"{'='*80}")
    
    completed = 0
    in_progress = 0
    failed = 0
    other = 0
    total_comments = 0
    completed_comments = 0
    
    for chunk_id, info in batch_metadata.items():
        if 'error' in info:
            print(f"\n❌ {chunk_id}")
            print(f"   Error during submission: {info['error']}")
            failed += 1
            continue
        
        if 'batch_id' not in info:
            print(f"\n❓ {chunk_id}")
            print(f"   No batch ID found")
            other += 1
            continue
        
        batch_id = info['batch_id']
        num_comments = info.get('num_comments', 0)
        total_comments += num_comments
        
        try:
            batch = client.batches.retrieve(batch_id)
            
            status = batch.status
            if status == "completed":
                status_emoji = "✅"
                completed += 1
                completed_comments += num_comments
            elif status in ["validating", "in_progress", "finalizing"]:
                status_emoji = "⏳"
                in_progress += 1
            elif status in ["failed", "expired", "cancelled"]:
                status_emoji = "❌"
                failed += 1
            else:
                status_emoji = "❓"
                other += 1
            
            print(f"\n{status_emoji} {chunk_id} ({num_comments:,} comments)")
            print(f"   Status: {status}")
            print(f"   Batch ID: {batch_id}")
            
            # Show progress if available
            if hasattr(batch, 'request_counts') and batch.request_counts:
                counts = batch.request_counts
                if counts.total > 0:
                    percent = (counts.completed / counts.total) * 100
                    print(f"   Progress: {counts.completed:,}/{counts.total:,} ({percent:.1f}%)")
                    if counts.failed > 0:
                        print(f"   ⚠️  Failed requests: {counts.failed:,}")
            
            # Update metadata with output file if completed
            if status == "completed" and hasattr(batch, 'output_file_id') and batch.output_file_id:
                print(f"   Output file: {batch.output_file_id}")
                batch_metadata[chunk_id]['output_file_id'] = batch.output_file_id
                batch_metadata[chunk_id]['status'] = 'completed'
            
            # Update status in metadata
            batch_metadata[chunk_id]['status'] = status
            
        except Exception as e:
            print(f"\n❌ {chunk_id}")
            print(f"   Error checking status: {str(e)}")
            failed += 1
    
    # Save updated metadata (with output_file_ids)
    with open(metadata_file, 'w') as f:
        json.dump(batch_metadata, f, indent=2)
    
    # Summary
    total_batches = len(batch_metadata)
    print(f"\n{'='*80}")
    print(f"Summary for AR{ar_id} + {model} ({mode_label}):")
    print(f"  ✅ Completed: {completed}/{total_batches} batches ({completed_comments:,}/{total_comments:,} comments)")
    print(f"  ⏳ In Progress: {in_progress}/{total_batches}")
    print(f"  ❌ Failed: {failed}/{total_batches}")
    if other > 0:
        print(f"  ❓ Other: {other}/{total_batches}")
    
    return {
        'ar_id': ar_id,
        'model': model,
        'is_test': is_test,
        'completed': completed,
        'in_progress': in_progress,
        'failed': failed,
        'total': total_batches,
        'total_comments': total_comments,
        'completed_comments': completed_comments
    }


def main():
    """Main function to check batch status."""
    
    if args.check_all:
        # Find all metadata files
        metadata_files = glob.glob(f"{METADATA_DIR}/batch_metadata_*.json")
        
        if not metadata_files:
            print("❌ No batch metadata files found.")
            print(f"   Looking in: {METADATA_DIR}")
            print("\nHave you submitted any batches?")
            print("Run: python 2_submit_batches.py --ar-id X --model Y")
            exit(1)
        
        print(f"🔍 CHECKING ALL ELEMENT EXTRACTION BATCH JOBS")
        print(f"="*80)
        print(f"Found {len(metadata_files)} metadata file(s)")
        
        all_results = []
        for metadata_file in sorted(metadata_files):
            result = check_batch_status(metadata_file)
            if result:
                all_results.append(result)
        
        # Overall summary
        print(f"\n{'='*80}")
        print(f"📈 OVERALL SUMMARY")
        print(f"{'='*80}")
        
        total_completed = sum(r['completed'] for r in all_results)
        total_in_progress = sum(r['in_progress'] for r in all_results)
        total_failed = sum(r['failed'] for r in all_results)
        total_batches = sum(r['total'] for r in all_results)
        total_comments = sum(r['total_comments'] for r in all_results)
        completed_comments = sum(r['completed_comments'] for r in all_results)
        
        print(f"  AR/Model combinations: {len(all_results)}")
        print(f"  Total batches: {total_batches}")
        print(f"  Total comments: {total_comments:,}")
        print(f"  ✅ Completed: {total_completed}/{total_batches} batches ({completed_comments:,} comments)")
        print(f"  ⏳ In Progress: {total_in_progress}/{total_batches}")
        print(f"  ❌ Failed: {total_failed}/{total_batches}")
        
        if total_completed == total_batches:
            print(f"\n🎉 All batches completed! Ready to download results.")
            print(f"Next step: python 3_download_results.py --download-all")
        elif total_failed > 0:
            print(f"\n⚠️  Some batches failed. Review errors above.")
        else:
            print(f"\n⏳ Batches still processing. Check again later.")
    
    else:
        # Check specific AR/model combination
        model_safe = args.model.replace('/', '_')
        
        if args.retry:
            metadata_file = f"{METADATA_DIR}/batch_metadata_retry_ar{args.ar_id}_{model_safe}.json"
            batch_type = "RETRY"
        elif args.test_mode:
            metadata_file = f"{METADATA_DIR}/batch_metadata_TEST_ar{args.ar_id}_{model_safe}.json"
            batch_type = "TEST"
        else:
            metadata_file = f"{METADATA_DIR}/batch_metadata_ar{args.ar_id}_{model_safe}.json"
            batch_type = "FULL"
        
        if not os.path.exists(metadata_file):
            print(f"❌ No {batch_type} metadata file found")
            print(f"   Looking for: {metadata_file}")
            print(f"\n💡 Submit batches first:")
            if args.retry:
                print(f"   python 2_submit_batches.py --ar-id {args.ar_id} --model {args.model} --retry")
            elif args.test_mode:
                print(f"   python 2_submit_batches.py --ar-id {args.ar_id} --model {args.model} --test-mode")
            else:
                print(f"   python 2_submit_batches.py --ar-id {args.ar_id} --model {args.model}")
            return
        
        print(f"🔍 CHECKING {batch_type} BATCH STATUS")
        result = check_batch_status(metadata_file)
        
        if result:
            if result['completed'] == result['total']:
                print(f"\n🎉 All {batch_type} batches for AR{args.ar_id} + {args.model} completed!")
                if args.retry:
                    print(f"\nNext step: python 3_download_results.py --ar-id {args.ar_id} --model {args.model} --retry")
                    print(f"Then: python 4_parse_results.py --ar-id {args.ar_id} --model {args.model}")
                elif args.test_mode:
                    print(f"\n✅ Test successful! Next steps:")
                    print(f"   1. Download test results:")
                    print(f"      python 3_download_results.py --ar-id {args.ar_id} --model {args.model} --test-mode")
                    print(f"   2. Verify results look correct")
                    print(f"   3. Submit full batches:")
                    print(f"      python 2_submit_batches.py --ar-id {args.ar_id} --model {args.model}")
                else:
                    print(f"\nNext step: python 3_download_results.py --ar-id {args.ar_id} --model {args.model}")
            elif result['failed'] > 0:
                print(f"\n⚠️  Some {batch_type} batches failed. Review errors above.")
            else:
                print(f"\n⏳ {batch_type} batches still processing. Check again later.")


if __name__ == "__main__":
    main()
