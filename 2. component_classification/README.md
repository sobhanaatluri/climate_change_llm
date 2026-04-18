## Component Classification Pipeline

This folder contains the prompt templates and batching script for **classifying extracted components** from IPCC review comments under three lenses:

- **Technical**
- **Behavioral**
- **Moral**

Each comment can have up to **4 component types**:

- **objects** (context objects)
- **problems**
- **solutions**
- **justifications**

For each non‑empty component type and each lens, we send **one classification request**. That yields **up to 12 prompts per comment** (4 components × 3 lenses), but only where that component was actually extracted.

---

## Files in this directory

- **`ipcc_prompts_component_classification.py`**  
  - Contains the 12 prompt templates (3 lenses × 4 component types).  
  - Provides `create_component_classification_prompt(lens, component_type, comment, items)` which formats a complete prompt.

- **`Iteration 2b - component classification.txt`**  
  - Source‑of‑truth text for all classification prompts.  
  - The Python templates mirror this file as closely as possible (only differences are placeholder names and escaped `{`/`}` for `.format`).

- **`1_create_batches.py`**  
  - Creates **JSONL batch files** for component classification from the extraction results CSVs.  
  - One line in the JSONL = one classification request (one comment × one component type × one lens).

---

## Inputs to classification

Classification runs **after** the element‑extraction pipeline.

- **Upstream extraction output (conceptual)**  
  `4_parse_results.py` produces final extraction CSVs with the columns described in `1. component_extraction/OUTPUT_COLUMNS.md`.

- **Classification‑ready CSVs (used by `1_create_batches.py`)**  
  `1_create_batches.py` expects files named:
  - **Full mode:** `extracted_ar{ar_id}_{model}.csv`
  - Located in:  
    `1b. component_extraction_results/`

  Each row should contain at least:

  - **Identifiers**
    - `index` (for AR5) or `comment_id_researcher` (for AR6)
    - `comment_text`
  - **Extracted components** (pipe‑separated strings):
    - `context_objects_items`
    - `problem_items`
    - `solution_items`
    - `justification_items`

These `_items` columns come directly from extraction. They are pipe‑separated in the CSV and are converted to **JSON lists** inside `1_create_batches.py` before being inserted into the prompts.

---

## Items format (pipe‑separated → JSON list)

Extraction writes items as **pipe‑separated strings**, e.g.:

```text
"coastal ecosystems | sea-level rise | renewable energy"
```

In `1_create_batches.py`:

- **Pipe‑separated input**
  - Read from `context_objects_items`, `problem_items`, `solution_items`, `justification_items`.
  - Split on `" | "`, strip whitespace, drop empty pieces.

- **JSON array string passed to prompts**
  - Converted to a JSON array string, e.g.:  
    `["coastal ecosystems", "sea-level rise", "renewable energy"]`
  - This JSON array string is passed as the `items` argument to  
    `create_component_classification_prompt(...)`.

So the **prompts see a JSON list of items** for each component type, and are asked to classify each element in that list.

---

## How `1_create_batches.py` works

### High‑level behavior

- **Input CSV:**  
  `1b. component_extraction_results/extracted_ar{ar_id}_{model}.csv`

- **Per row (comment):**
  - Clean `comment_text` (decode escapes, normalize whitespace, remove control sequences).
  - For each **component type**:
    - **objects** → `context_objects_items`
    - **problems** → `problem_items`
    - **solutions** → `solution_items`
    - **justifications** → `justification_items`
  - If the `_items` column is **non‑empty** (at least one item after splitting on `|`):
    - Convert the pipe‑separated string to a JSON array string.
    - For each **lens** in `["technical", "behavioral", "moral"]`:
      - Call `create_component_classification_prompt(lens, component_type, comment, items_json_string)`.
      - Write one batch request line (one JSON object) to the current JSONL chunk.

- **Per comment:**
  - Up to 3 prompts per non‑empty component type.
  - Up to **12** prompts total if all four component types are present.

- **Output:**
  - JSONL batch files in:

    ```text
    2. component_classification/batch_files/ar{ar_id}_{model_safe}/classification_batch_chunk{N}.jsonl
    ```

  - Each line is a `{"custom_id", "method", "url", "body": {...}}` object suitable for a `/v1/chat/completions` batch API.
  - Each **`custom_id`** encodes `(comment_id, lens, component_type)` as:

    ```text
    "{comment_id}|{lens}|{component_type}"
    ```

### Required columns

`1_create_batches.py` will check that the input CSV contains:

- **Identifier + text**
  - `index` **or** `comment_id_researcher` (depending on AR5/AR6)
  - `comment_text`
- **Component item columns**
  - `context_objects_items`
  - `problem_items`
  - `solution_items`
  - `justification_items`

If any required column is missing, the script exits with an error and prints the available columns.

---

## Usage – creating classification batches (full mode)

From inside `2. component_classification/`:

- **Single AR/model:**

```bash
python 1_create_batches.py --ar-id 5 --model llama-3.3-70b-versatile
python 1_create_batches.py --ar-id 6 --model openai/gpt-oss-120b
```

- **All AR/model combinations that have input CSVs:**

```bash
python 1_create_batches.py --create-all
```

- **Optional: change chunk size (requests per JSONL file):**

```bash
python 1_create_batches.py \
  --ar-id 6 \
  --model llama-3.3-70b-versatile \
  --chunk-size 5000
```

**Arguments:**

- **`--ar-id`**: `5` or `6`  
- **`--model`**: e.g. `llama-3.3-70b-versatile` or `openai/gpt-oss-120b`  
- **`--create-all`**: run for all AR/model pairs that have matching input CSVs  
- **`--chunk-size`**: number of classification requests per JSONL output file (default `10000`)

---

## Test strategies (conceptual design)

The existing **extraction** pipeline already supports:

- A **TEST extraction CSV**:  
  `results_parsed/extracted_TEST_ar{ar_id}_{model}.csv`  
- A **sampling‑based `--test-mode`** in `1. component_extraction/2_submit_batches.py` that draws a random subset of prompts from the batch JSONL files.

For **component classification**, we plan to mirror that with two complementary test modes:

### 1. Test mode A – use the TEST extraction CSV (no sampling)

- Intended behavior:
  - Point `1_create_batches.py` at the **TEST** extraction CSV (same schema, fewer rows).
  - Generate classification batches for **all rows** in that TEST file.
  - Submit those batches normally with a classification `2_submit_*` script.

- Conceptual CLI (not yet implemented in code):

```bash
python 1_create_batches.py \
  --ar-id 6 \
  --model llama-3.3-70b-versatile \
  --use-test-extraction
```

This mode tests the full classification logic on a **small, curated subset** from extraction, without random sampling.

### 2. Test mode B – random sample from full classification batches

- Intended behavior:
  - First, create **full** classification batches from the main CSV:

    ```bash
    python 1_create_batches.py --ar-id 6 --model llama-3.3-70b-versatile
    ```

  - Then, the classification submission script (`2_submit_batches.py`) would:
    - Gather all `classification_batch_chunk*.jsonl` files for that AR/model.
    - Randomly sample `N` requests across all chunks.
    - Write them to a `TEST_batch.jsonl`.
    - Submit only that test batch and record metadata as TEST.

- Conceptual CLI (again, not yet implemented here):

```bash
python 2_submit_batches.py \
  --ar-id 6 \
  --model llama-3.3-70b-versatile \
  --test-mode \
  --test-size 100 \
  --seed 123
```

This mirrors the **sampling‑based test mode** from the extraction pipeline, but applied to classification.

---

## Summary

- **Extraction** finds components and writes them to CSV (pipe‑separated `_items` columns).  
- **Classification batching**:
  - Reads those CSVs.
  - Converts each non‑empty `_items` string into a **JSON list**.
  - For each (comment, component type, lens) combination, builds a prompt using `create_component_classification_prompt` and writes one JSONL request.
  - Produces chunked batch files ready for submission to your LLM provider.

Future work can wire up the two **test modes** described above so you can:

- Run classification on **TEST extraction CSVs** end‑to‑end.  
- Or sample a **small random subset** of classification prompts from the full batches before paying for a full run.

