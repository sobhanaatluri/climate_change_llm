# Element Extraction Pipeline

This pipeline extracts structured information from IPCC review comments that passed discourse filtering. It identifies four elements: **Context Objects**, **Problems**, **Solutions**, and **Justifications**.

## Overview

The element extraction pipeline processes discourse-filtered comments through an LLM to extract:

| Element | Description | Word Limit |
|---------|-------------|------------|
| **CONTEXT_OBJECT** | Real-world objects, entities, ideas, systems, actors, concepts under discussion | 1-4 words |
| **PROBLEM** | Real-world issues, risks, limitations, challenges, or adverse conditions | 3-8 words |
| **SOLUTION** | Proposed actions, interventions, or changes to address problems | 3-8 words |
| **JUSTIFICATION** | Reasoning for why the problem matters or solution is warranted | 3-8 words |

Each extraction includes:
- `items`: The extracted text
- `source_spans`: Original text from the comment supporting the extraction
- `confidence`: Score (0-1) indicating extraction certainty

## Pipeline Steps

```
Discourse-Filtered CSV
         │
         ▼
┌─────────────────────┐
│ 1. Create Batches   │  ← Chunk comments into JSONL files
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│ 2. Submit Batches   │  ← Upload to Groq API
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│ 3. Check Status     │  ← Monitor batch completion
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│ 4. Download Results │  ← Retrieve completed batches
└─────────────────────┘
         │
         ▼
┌─────────────────────┐
│ 5. Parse & Structure│  ← Create final comment-level dataset
└─────────────────────┘
         │
         ▼
    Final CSV with
    element columns
```

## Files

| File | Description | Status |
|------|-------------|--------|
| `ipcc_prompts_element_extraction.py` | Prompt generation function | ✅ Complete |
| `1_create_batches.py` | Create chunked JSONL batch files | ✅ Complete |
| `2_submit_batches.py` | Submit batches to Groq API | ✅ Complete |
| `2b_check_status.py` | Monitor batch processing status | ✅ Complete |
| `3_download_results.py` | Download completed batch results | ✅ Complete |
| `4_parse_results.py` | Parse and structure final dataset | ✅ Complete |
| `CPSJ Prompt.txt` | Source prompt template | ✅ Reference |
| `OUTPUT_COLUMNS.md` | Documentation of output CSV columns | ✅ Reference |

---

## Detailed Usage

### Prerequisites

1. Discourse-filtered CSV files from the `0. discourse_filtering` step
2. Python 3.8+ with packages: `pandas`, `json`, `argparse`
3. Groq API key (for batch submission)

### Configuration

Each script has placeholder paths at the top that need to be modified:

```python
# In 1_create_batches.py (lines 30-32)
INPUT_DIR = "/path/to/discourse_filtered_results"
OUTPUT_DIR = "/path/to/element_extraction/batch_files"
```

---

### Step 1: Create Batches (`1_create_batches.py`)

Creates JSONL batch files from discourse-filtered comments.

**Input:** Discourse-filtered CSV files  
**Output:** Chunked JSONL files for Groq batch API

#### Usage

```bash
# Single AR/model combination
python 1_create_batches.py --ar-id 5 --model llama-3.3-70b-versatile
python 1_create_batches.py --ar-id 6 --model llama-3.3-70b-versatile

# All combinations
python 1_create_batches.py --create-all

# Custom chunk size (default: 10,000)
python 1_create_batches.py --ar-id 5 --model llama-3.3-70b-versatile --chunk-size 5000
```

#### Arguments

| Argument | Description |
|----------|-------------|
| `--ar-id` | AR version: 5 or 6 |
| `--model` | Model name (e.g., `llama-3.3-70b-versatile`) |
| `--create-all` | Process all AR/model combinations |
| `--chunk-size` | Lines per batch file (default: 10,000) |

#### Output Structure

```
batch_files/
├── ar5_llama-3.3-70b-versatile/
│   ├── extraction_batch_chunk1.jsonl
│   ├── extraction_batch_chunk2.jsonl
│   └── ...
├── ar5_openai_gpt-oss-120b/
│   └── ...
├── ar6_llama-3.3-70b-versatile/
│   └── ...
└── ar6_openai_gpt-oss-120b/
    └── ...
```

#### Groq API Limits

- Maximum file size: **200 MB**
- Maximum lines: **50,000**
- Default chunk size (10,000) stays well within limits

#### Batch Request Format

Each line in the JSONL file is a JSON object:

```json
{
  "custom_id": "12345",
  "method": "POST",
  "url": "/v1/chat/completions",
  "body": {
    "model": "llama-3.3-70b-versatile",
    "messages": [{"role": "user", "content": "...prompt..."}],
    "temperature": 0.1,
    "top_p": 0.1,
    "response_format": {"type": "json_object"}
  }
}
```

The `custom_id` is the comment identifier:
- **AR5**: `index` column
- **AR6**: `comment_id_researcher` column

---

### Step 2: Submit Batches (`2_submit_batches.py`)

Submits batch files to Groq API. Has two modes: test mode (verify pipeline) and normal mode (submit all).

**Input:** JSONL batch files from Step 1  
**Output:** Batch metadata JSON with job IDs

#### Configuration

```python
# In 2_submit_batches.py (lines 40-42)
BATCH_DIR = "/path/to/element_extraction/batch_files"
METADATA_DIR = "/path/to/element_extraction/metadata"
```

#### Environment Setup

```bash
# Set Groq API key
export GROQ_API_KEY="your_api_key_here"
```

#### Usage

```bash
# TEST MODE - Verify pipeline first (recommended!)
python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode

# Test mode with custom settings
python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile \
    --test-mode --test-size 100 --seed 123

# NORMAL MODE - Submit all batches
python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile
python 2_submit_batches.py --ar-id 5 --model openai/gpt-oss-120b

# Custom batch window
python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile --batch-window 72
```

#### Arguments

| Argument | Required | Default | Description |
|----------|----------|---------|-------------|
| `--ar-id` | Yes | - | AR version: 5 or 6 |
| `--model` | Yes | - | Model name |
| `--batch-window` | No | 168 | Processing window in hours (24-168) |
| `--test-mode` | No | False | Enable test mode |
| `--test-size` | No | 50 | Number of comments for test (test mode only) |
| `--seed` | No | 42 | Random seed for sampling (test mode only) |

#### Test Mode

Test mode randomly samples comments to verify the pipeline works before committing to full submission:

1. Randomly samples `--test-size` comments from all chunk files
2. Uses `--seed` for reproducible sampling
3. Creates `TEST_batch.jsonl` in the batch directory
4. Submits to Groq with "TEST" metadata
5. Saves metadata to `batch_metadata_TEST_ar{id}_{model}.json`

**Recommended workflow:**
```bash
# 1. Submit test batch
python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode

# 2. Wait ~15 minutes, then check status
python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode

# 3. Download and verify results
python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode

# 4. If successful, submit all
python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile
```

#### Output Files

**Test mode:**
```
metadata/batch_metadata_TEST_ar6_llama-3.3-70b-versatile.json
```

**Normal mode:**
```
metadata/batch_metadata_ar6_llama-3.3-70b-versatile.json
```

#### Metadata Structure

```json
{
  "chunk1": {
    "batch_id": "batch_abc123",
    "input_file_id": "file_xyz789",
    "status": "validating",
    "submitted_at": 1704067200.0,
    "completion_window_hours": 168,
    "ar_id": 6,
    "model": "llama-3.3-70b-versatile",
    "file_size_mb": 45.2,
    "num_comments": 10000,
    "chunk_file": "/path/to/extraction_batch_chunk1.jsonl"
  }
}

---

### Step 2b: Check Status (`2b_check_status.py`)

Monitors batch processing status and updates metadata with output file IDs when complete.

**Input:** Batch metadata JSON from Step 2  
**Output:** Status display; updates metadata with `output_file_id` when complete

#### Configuration

```python
# In 2b_check_status.py (line 37)
METADATA_DIR = "/path/to/element_extraction/metadata"
```

#### Usage

```bash
# Check specific AR/model
python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile

# Check TEST batches
python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode

# Check ALL submitted batches
python 2b_check_status.py --check-all
```

#### Arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--ar-id` | Yes* | AR version: 5 or 6 |
| `--model` | Yes* | Model name |
| `--test-mode` | No | Check TEST batches |
| `--check-all` | No | Check all batches (ignores --ar-id/--model) |

*Required unless using `--check-all`

#### Status Types

| Status | Emoji | Meaning |
|--------|-------|---------|
| `completed` | ✅ | Ready to download |
| `validating` | ⏳ | Being validated |
| `in_progress` | ⏳ | Processing |
| `finalizing` | ⏳ | Almost done |
| `failed` | ❌ | Error occurred |
| `expired` | ❌ | Timed out |
| `cancelled` | ❌ | Manually cancelled |

#### Example Output

```
🔍 CHECKING FULL BATCH STATUS
================================================================================
📊 FULL - AR6 Element Extraction + llama-3.3-70b-versatile
================================================================================

✅ chunk1 (10,000 comments)
   Status: completed
   Batch ID: batch_abc123
   Progress: 10000/10000 (100.0%)
   Output file: file_xyz789

⏳ chunk2 (10,000 comments)
   Status: in_progress
   Batch ID: batch_def456
   Progress: 5234/10000 (52.3%)

================================================================================
Summary for AR6 + llama-3.3-70b-versatile (FULL):
  ✅ Completed: 1/2 batches (10,000/20,000 comments)
  ⏳ In Progress: 1/2
  ❌ Failed: 0/2
```

---

### Step 3: Download Results (`3_download_results.py`)

Downloads completed batch results from Groq API.

**Input:** Batch metadata JSON from Step 2  
**Output:** Raw JSONL files in `results_raw/`

#### Configuration

```python
# In 3_download_results.py (lines 35-37)
METADATA_DIR = "/path/to/element_extraction/metadata"
RESULTS_RAW_DIR = "/path/to/element_extraction/results_raw"
```

#### Usage

```bash
# Download full batch results
python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile

# Download TEST results
python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode

# Force re-download (even if files exist)
python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --redownload
```

#### Arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--ar-id` | Yes | AR version: 5 or 6 |
| `--model` | Yes | Model name |
| `--test-mode` | No | Download TEST results only |
| `--redownload` | No | Re-download even if files exist |

#### Output Structure

```
results_raw/
├── ar5_llama-3.3-70b-versatile/
│   ├── chunk1_results.jsonl
│   ├── chunk2_results.jsonl
│   └── TEST_results.jsonl
└── ar6_llama-3.3-70b-versatile/
    └── ...
```

---

### Step 4: Parse & Structure (`4_parse_results.py`)

Parses JSONL results and creates structured CSV output with element columns.

**Input:** Raw JSONL from Step 3 + Discourse-filtered CSV  
**Output:** Parsed CSV in `results_parsed/`

#### Configuration

```python
# In 4_parse_results.py (lines 44-47)
INPUT_DIR = "/path/to/discourse_filtered_results"
RESULTS_RAW_DIR = "/path/to/element_extraction/results_raw"
RESULTS_PARSED_DIR = "/path/to/element_extraction/results_parsed"
```

#### Usage

```bash
# Parse full results
python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile

# Parse TEST results (includes sample preview)
python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
```

#### Arguments

| Argument | Required | Description |
|----------|----------|-------------|
| `--ar-id` | Yes | AR version: 5 or 6 |
| `--model` | Yes | Model name |
| `--test-mode` | No | Parse TEST results only |

#### Output Columns

| Column | Description |
|--------|-------------|
| `index` or `comment_id_researcher` | Comment identifier |
| `comment_text` | Original comment text |
| `positive_categories` | Discourse categories from filtering |
| `rule_set1` - `rule_set4` | Which rule sets passed |
| `context_objects_items` | Extracted context objects (pipe-separated) |
| `context_objects_source_spans` | Source text for each (pipe-separated) |
| `context_objects_confidence` | Confidence scores (comma-separated) |
| `context_objects_count` | Number of context objects |
| `problem_items` | Extracted problems |
| `problem_source_spans` | Source text |
| `problem_confidence` | Confidence scores |
| `problem_count` | Number of problems |
| `solution_items` | Extracted solutions |
| `solution_source_spans` | Source text |
| `solution_confidence` | Confidence scores |
| `solution_count` | Number of solutions |
| `justification_items` | Extracted justifications |
| `justification_source_spans` | Source text |
| `justification_confidence` | Confidence scores |
| `justification_count` | Number of justifications |

#### Summary Statistics

The parser displays:
- Total comments processed
- Per-element counts (total, comments with ≥1, average)
- Distribution of total elements per comment
- Sample extractions (in test mode)

---

## Final Output Schema

The final dataset will have one row per comment with the following columns:

| Column | Type | Description |
|--------|------|-------------|
| `index` or `comment_id_researcher` | str | Unique comment identifier |
| `comment_text` | str | Original comment text |
| `context_objects_items` | list | Extracted context objects |
| `context_objects_source_spans` | list | Source text for each object |
| `context_objects_confidence` | list | Confidence scores |
| `problem_items` | list | Extracted problems |
| `problem_source_spans` | list | Source text for each problem |
| `problem_confidence` | list | Confidence scores |
| `solution_items` | list | Extracted solutions |
| `solution_source_spans` | list | Source text for each solution |
| `solution_confidence` | list | Confidence scores |
| `justification_items` | list | Extracted justifications |
| `justification_source_spans` | list | Source text for each justification |
| `justification_confidence` | list | Confidence scores |

---

## Model Routing

Comments are processed by the same model that classified them in discourse filtering:

| Discourse Filter Model | Element Extraction Model |
|------------------------|--------------------------|
| Llama (llama-3.3-70b-versatile) | Llama (llama-3.3-70b-versatile) |
| OpenAI (gpt-oss-120b) | OpenAI (gpt-oss-120b) |

---

## Troubleshooting

### Common Issues

1. **"Input file not found"**
   - Verify `INPUT_DIR` path is correct
   - Check that discourse-filtered CSV exists

2. **"Required column not found"**
   - Ensure CSV has `comment_text` column
   - AR5 needs `index`, AR6 needs `comment_id_researcher`

3. **Chunk too large (>200 MB)**
   - Reduce `--chunk-size` argument
   - Element extraction prompts are longer than classification prompts

---

## Prompt Details

The prompt (`ipcc_prompts_element_extraction.py`) follows these principles:

1. **Fidelity**: Use exact wording from comment; minimize paraphrasing
2. **Completeness**: Extract ALL instances of each element
3. **Exclusions**: No paper titles, references, citations, author names
4. **Real-world focus**: Only extract real-world conditions, not report-directed requests
5. **Confidence scoring**: High (0.8-1) for verbatim, lower for inferred

See `CPSJ Prompt.txt` for the complete prompt template.
