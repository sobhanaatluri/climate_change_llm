# Comment Classification Pipeline

This folder runs **comment-level classification** on IPCC review comments: one API request per comment. It supports the same three operational modes as component classification (FULL, TEST-CSV, TEST sampling), and **TEST-CSV uses the same comment sample as component extraction and component classification**.

---

## Three Modes

| Mode | Description | Input source | Output |
|------|-------------|--------------|--------|
| **FULL** | All comments that passed discourse filtering | `0b. discourse_filtered_results/discourse_filtered_ar{ar_id}_{model}.csv` | `comment_classified_ar{ar_id}_{model}.csv` |
| **TEST-CSV** | Same fixed sample as component extraction/classification | `1b. component_extraction_results/extracted_TEST_ar{ar_id}_{model}.csv` | `comment_classified_TESTCSV_ar{ar_id}_{model}.csv` |
| **TEST** (sampling) | Random sample of requests for smoke tests | Sampled from FULL or TEST-CSV batches | `comment_classified_TEST_ar{ar_id}_{model}.csv` |

### Shared TEST-CSV sample

The **TEST-CSV** comment set is **identical** across:

- **Component extraction** (when you run extraction in TEST mode and parse → `extracted_TEST_ar...csv`)
- **Component classification** (TEST-CSV mode reads `extracted_TEST_ar...csv` from `1b. component_extraction_results/`)
- **Comment classification** (TEST-CSV mode reads the **same** `extracted_TEST_ar...csv` from `1b. component_extraction_results/`)

So:

1. Run component extraction in TEST mode once; parse to get `extracted_TEST_ar{ar_id}_{model}.csv` in `1b. component_extraction_results/`.
2. Use that file for both component classification TEST-CSV and comment classification TEST-CSV. No separate test sample is created for comment classification.

---

## Files in this directory

- **`ipcc_prompts_comment_classification.py`**  
  - Three prompt templates (Technical, Behavioral, Moral), same flow as component classification but classifying the entire comment.  
  - `create_comment_classification_prompt(lens, comment)` returns the prompt for the given lens (`"technical"`, `"behavioral"`, or `"moral"`).

- **`1_create_batches.py`**  
  - Builds JSONL batch files: three lines per comment (one per lens: Technical, Behavioral, Moral).  
  - **FULL:** reads `0b. discourse_filtered_results/discourse_filtered_ar{ar_id}_{model}.csv`.  
  - **TEST-CSV:** reads `1b. component_extraction_results/extracted_TEST_ar{ar_id}_{model}.csv` (same sample as component extraction).

- **`2_submit_batches.py`**  
  - Submits batches to Groq.  
  - `--use-test-extraction` = TEST-CSV (submit batches from TEST-CSV batch dir).  
  - `--test-mode` = TEST (random sample of requests).

- **`2b_check_status.py`**  
  - Checks batch job status. Use `--test-mode` or `--test-csv` to match the mode you submitted.

- **`3_download_results.py`**  
  - Downloads result JSONL files. Use `--test-mode` or `--test-csv` as appropriate.

- **`4_parse_results.py`**  
  - Parses JSONL results and merges with the base table.  
  - **FULL:** base = discourse_filtered CSV.  
  - **TEST-CSV:** base = `extracted_TEST_ar...csv` from 1b (same sample).  
  - **TEST:** base = discourse_filtered; only rows with results are kept.

---

## Quick usage

### FULL mode

```bash
cd "3. comment classification"
python 1_create_batches.py --ar-id 6 --model llama-3.3-70b-versatile
python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile
python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile
python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile
python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile
```

Output: `results_parsed/comment_classified_ar6_llama-3.3-70b-versatile.csv`

### TEST-CSV mode (same sample as component extraction)

Ensure `1b. component_extraction_results/extracted_TEST_ar{ar_id}_{model}.csv` exists (from component extraction TEST run + parse). Then:

```bash
python 1_create_batches.py --ar-id 6 --model llama-3.3-70b-versatile --use-test-extraction
python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile --use-test-extraction
python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile --test-csv
python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-csv
python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-csv
```

Output: `results_parsed/comment_classified_TESTCSV_ar6_llama-3.3-70b-versatile.csv`

### TEST mode (random sample for smoke test)

```bash
python 1_create_batches.py --ar-id 6 --model llama-3.3-70b-versatile
# Optional: or use --use-test-extraction to sample from TEST-CSV batches
python 2_submit_batches.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode --test-size 50 --seed 42
python 2b_check_status.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
python 3_download_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
python 4_parse_results.py --ar-id 6 --model llama-3.3-70b-versatile --test-mode
```

Output: `results_parsed/comment_classified_TEST_ar6_llama-3.3-70b-versatile.csv`

---

## Output columns (parsed CSV)

In addition to all columns from the base table, the parser adds (one set per lens):

- **Technical:** `comment_technical_classification`, `comment_technical_reasoning`, `comment_technical_confidence_score`
- **Behavioral:** `comment_behavioral_classification`, `comment_behavioral_reasoning`, `comment_behavioral_confidence_score`
- **Moral:** `comment_moral_classification`, `comment_moral_implicit`, `comment_moral_reasoning`, `comment_moral_confidence_score`

Each lens classification is true or false only (report-directed or other-lens content is classified as false). Reasoning and confidence_score per lens. Moral lens also has moral_implicit (true/false) when classified as Moral (true).

---

## Directory layout

```
3. comment classification/
├── ipcc_prompts_comment_classification.py
├── 1_create_batches.py
├── 2_submit_batches.py
├── 2b_check_status.py
├── 3_download_results.py
├── 4_parse_results.py
├── README.md
├── batch_files/
│   ├── ar{ar_id}_{model_safe}/                    # FULL
│   │   └── comment_classification_batch_chunk*.jsonl
│   └── ar{ar_id}_TEST_{model_safe}/               # TEST-CSV
│       └── comment_classification_batch_chunk*.jsonl
├── metadata/
│   ├── batch_metadata_ar{ar_id}_{model_safe}.json
│   ├── batch_metadata_TESTCSV_ar{ar_id}_{model_safe}.json
│   └── batch_metadata_TEST_ar{ar_id}_{model_safe}.json
├── results_raw/
│   └── ar{ar_id}_{model_safe}/
│       ├── chunk*_results.jsonl
│       ├── TESTCSV_chunk*_results.jsonl
│       └── TEST_results.jsonl
└── results_parsed/
    ├── comment_classified_ar{ar_id}_{model_safe}.csv
    ├── comment_classified_TESTCSV_ar{ar_id}_{model_safe}.csv
    └── comment_classified_TEST_ar{ar_id}_{model_safe}.csv
```
