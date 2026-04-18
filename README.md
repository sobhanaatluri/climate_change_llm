# IPCC Climate Change Comment Analysis Pipeline

A multi-stage LLM-powered pipeline for extracting and classifying structured information from IPCC (Intergovernmental Panel on Climate Change) expert review comments. The pipeline covers two assessment cycles: **AR5** (Fifth Assessment Report, 2014) and **AR6** (Sixth Assessment Report, 2023). The system processes comments across four sequential stages to characterize how climate scientists discuss climate issues in peer review, analyzed through Technical, Behavioral, and Moral lenses.

> **Note:** Input data files and intermediary files generated between pipeline stages have not been uploaded to this repository due to size limitations. Each stage produces output CSVs/JSONLs that serve as inputs to the next stage.

> **API Key:** The scripts that interact with the Groq API (`2_submit_batches.py`, `2b_check_status.py`, `3_download_results.py`) contain a placeholder API key (`your-groq-api-key-here`). Before running, replace this placeholder with your actual Groq API key in each script.

---

## Overview

The pipeline processes IPCC Assessment Report (AR5 and AR6) review comments through four stages:

1. **Discourse Filtering** — Classify comments into 11 discourse categories to identify substantive climate discourse
2. **Component Extraction** — Extract structured elements (Problems, Solutions, Contexts, Justifications) from each comment
3. **Component Classification** — Classify each extracted element under three analytical lenses
4. **Comment Classification** — Classify entire comments under the same three lenses

Each stage follows the same execution pattern:
```
Create Batches → Submit to API → Poll Status → Download Results → Parse into CSV
```

---

## Models

All LLM inference is run via the **Groq Batch API**, using two models in parallel across all stages:

- `llama-3.3-70b-versatile` (Meta Llama)
- `openai/gpt-oss-120b` (GPT OSS model, accessed via Groq-compatible API)

Comments are **routed consistently**: if a comment was filtered by Llama in Stage 0, it continues through all subsequent stages with Llama, and similarly for GPT. Both AR5 and AR6 datasets are processed with both models.

---

## Datasets

- **AR5** — IPCC Fifth Assessment Report review comments (identified by `index` column)
- **AR6** — IPCC Sixth Assessment Report review comments (identified by `comment_id_researcher` column)

---

## Pipeline Stages

### Stage 0: Discourse Filtering (`0. discourse_filtering/`)

Classifies each comment into one of 11 discourse categories to identify substantive climate content worth further analysis.

**Discourse Categories:**
1. Reference-related (suggestion, correction, request, repetition, arrangement)
2. Stylistic
3. Editorial
4. Metacomment
5. Non-comment
6. Review Process
7. Appreciative
8. Data/Factual
9. Concept Definition
10. Observation
11. Substantive

**Output fields:** `comment_type`, `issue`, `reasoning`, `confidence_score`, and extracted keywords (issue, change, modal, audience, appreciative).

**Scripts:**
| Script | Purpose |
|---|---|
| `1c_create_chunked_batches.py` | Create JSONL batch files (chunked for API limits) |
| `2_submit_batches.py` | Submit batches to Groq API |
| `2b_check_status.py` | Poll batch completion status |
| `3_download_results.py` | Download completed batch results |
| `4_parse_and_classify.py` | Parse JSONL results into output CSV |
| `ipcc_prompts_discourse_identification.py` | Prompt templates for all 11 categories |

---

### Stage 0b: Discourse Filter Post-Processing (`0b_discourse_filter_final.ipynb`)

This notebook bridges Stage 0 and Stage 1. It takes the raw batch-level LLM outputs from discourse filtering and transforms them into comment-level filtered datasets ready for component extraction.

**Step 1 — Comment-level aggregation:** Each comment is classified against all 11 discourse categories in separate batch requests. The notebook pivots these into a single row per comment, with all 11 category results stored as ordered lists. Missing categories (from incomplete batches) are filled with a `'missing'` placeholder.

**Step 2 — Hierarchical filtering:** Four rule sets of increasing permissiveness are applied to determine which comments contain substantive discourse. Each rule set evaluates comments using a hierarchical priority order (Substantive → Observation → Data/Factual → Concept Definition → Appreciative) and requires both a positive LLM classification and explicit argument/audience signals.

| Rule Set | Philosophy | N_c Logic |
|---|---|---|
| **Most Restrictive** | Maximize precision | N_c=1: auto-pass; N_c=2: no non-discourse co-occurrence; N_c≥3: max 1 non-discourse |
| **Moderate** | Balance precision and recall | N_c≤2: auto-pass; N_c=3: max 1 non-discourse; N_c≥4: max 2 non-discourse |
| **Most Permissive** | Maximize recall | Same as Moderate + Path 2: no signal required if all categories are substantive/observation/data_factual |
| **Maximum Recall** | Capture all potential discourse | Same as Most Permissive + Path 3: recover non-discourse-only comments that show argument/audience signals |

**Output:** Four filtered CSVs (AR5/AR6 × Llama/GPT), one row per comment, with binary columns `rule_set1`–`rule_set4` indicating which rule sets the comment passes. These serve as the input to Stage 1.

**Scale processed:**
| Dataset | Total Comments | Rule Set 1 | Rule Set 4 |
|---|---|---|---|
| AR5 – Llama | 152,624 | 66,863 | 88,709 |
| AR5 – GPT | 152,624 | 64,727 | 90,519 |
| AR6 – Llama | 181,367 | 81,019 | 106,593 |
| AR6 – GPT | 181,367 | 77,590 | 107,296 |

**Dependencies:** `duckdb`, `pandas`

---

### Stage 1: Component Extraction (`1. component_extraction/`)

Extracts four structured elements from each comment, collectively referred to as **CPSJ**:

| Element | Length | Description | Examples |
|---|---|---|---|
| **Context Object** | 1–4 words | What the comment discusses | *coastal ecosystems, renewable energy systems* |
| **Problem** | 3–8 words | Real-world issues or adverse conditions | *communities lacking access to climate data* |
| **Solution** | 3–8 words | Proposed actions or interventions | *invest in efficient production systems* |
| **Justification** | 3–8 words | Reasoning behind problems or solutions | *fairness requires burden sharing* |

**Extraction rules:**
- High fidelity to source text — minimize paraphrasing
- Extract ALL instances of each element per comment
- Exclude paper titles, references, citations, author names
- Exclude report-directed (meta) requests; focus on real-world content
- Confidence scoring: 0.8–1.0 for verbatim, lower for inferred

**Output fields per element:** `{element}_items`, `{element}_source_spans`, `{element}_confidence`, `{element}_count`

**Scripts:**
| Script | Purpose |
|---|---|
| `1_create_batches.py` | Create JSONL batch files |
| `2_submit_batches.py` | Submit batches to Groq API |
| `2b_check_status.py` | Poll batch completion status |
| `3_download_results.py` | Download completed batch results |
| `3b_identify_failed_requests.py` | Identify failed requests for retry |
| `4_parse_results.py` | Parse JSONL results into output CSV |
| `ipcc_prompts_element_extraction.py` | CPSJ extraction prompt template |

---

### Stage 2: Component Classification (`2. component_classification/`)

Classifies each extracted element (from Stage 1) under three analytical lenses. Generates up to 12 prompts per comment (4 element types × 3 lenses), skipping empty elements.

**Classification Lenses:**

| Lens | Focus | Sub-domains |
|---|---|---|
| **Technical** | Biological, ecological, physical, scientific, engineering aspects | Technologies, research/evidence/models, climate/environmental phenomena, measurement tools |
| **Behavioral** | Human/organizational behavior, decisions, institutions, markets | Actor activities, adaptation/mitigation responses, policy/governance, communication, economic activities |
| **Moral** | Equity, ethics, justice, fairness, rights, responsibility, vulnerability | Fairness/equity, rights/dignity, responsibility, vulnerability, justice concerns |

**Output fields per element × lens:** `{element}_{lens}_classification` (true/false/report-related), `{element}_{lens}_reasoning`, `{element}_{lens}_confidence_score`

**Scripts:**
| Script | Purpose |
|---|---|
| `1_create_batches.py` | Create JSONL batch files |
| `2_submit_batches.py` | Submit batches to Groq API |
| `2b_check_status.py` | Poll batch completion status |
| `3_download_results.py` | Download completed batch results |
| `3b_identify_failed_requests.py` | Identify failed requests for retry |
| `4_parse_results.py` | Parse JSONL results into output CSV |
| `ipcc_prompts_component_classification.py` | 12 prompt templates (4 elements × 3 lenses) |

---

### Stage 3: Comment Classification (`3. comment classification/`)

Classifies entire comments (not just extracted elements) under the same three lenses, producing one classification per lens per comment.

**Output fields:** `comment_{lens}_classification`, `comment_{lens}_reasoning`, `comment_{lens}_confidence_score`
- Moral lens also includes: `comment_moral_implicit` (true/false for implicitly moral content)

**Processing modes:**
- **FULL** — Process all discourse-filtered comments
- **TEST-CSV** — Process the same sample used in component extraction (reproducible cross-stage testing)
- **TEST** — Random sampling for smoke tests

**Scripts:**
| Script | Purpose |
|---|---|
| `1_create_batches.py` | Create JSONL batch files |
| `2_submit_batches.py` | Submit batches to Groq API |
| `2b_check_status.py` | Poll batch completion status |
| `3_download_results.py` | Download completed batch results |
| `3b_identify_failed_requests.py` | Identify failed requests for retry |
| `4_parse_results.py` | Parse JSONL results into output CSV |
| `ipcc_prompts_comment_classification.py` | 3 prompt templates (one per lens) |

---

## Data Flow

```
IPCC Review Comments (AR5 / AR6)
            │
            ▼
 ┌─────────────────────┐
 │  Stage 0            │  Discourse Filtering
 │  (filtered CSV)     │  → identify substantive comments
 └────────┬────────────┘
          │
          ▼
 ┌─────────────────────┐
 │  Stage 1            │  Component Extraction
 │  (CPSJ CSV)         │  → extract Problems, Solutions, Contexts, Justifications
 └────────┬────────────┘
          │
          ▼
 ┌─────────────────────┐
 │  Stage 2            │  Component Classification
 │  (classified CSV)   │  → classify elements as Technical / Behavioral / Moral
 └────────┬────────────┘
          │
          ▼
 ┌─────────────────────┐
 │  Stage 3            │  Comment Classification
 │  (final CSV)        │  → classify full comments as Technical / Behavioral / Moral
 └─────────────────────┘
```

---

## Batch File Format

Each JSONL line submitted to the Groq Batch API follows this format:

```json
{
  "custom_id": "<comment_id>|<lens>|<component_type>",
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

API limits: 200 MB max file size, 50,000 max requests per file.

---

## Key Design Principles

- **Modular:** Each stage is independent; data flows through CSV/JSONL files between stages
- **Model-consistent routing:** Comments stay with the same model (Llama or GPT) across all stages
- **Reproducible testing:** TEST-CSV mode ensures the same sample is used across all stages
- **Retry support:** Failed batch requests can be identified and resubmitted via `3b_identify_failed_requests.py`
- **Confidence scoring:** All outputs include a confidence score (0–1) for quality assessment
- **Real-world focus:** Meta-commentary directed at the report itself is explicitly excluded
