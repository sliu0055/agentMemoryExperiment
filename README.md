# Agent Memory Experiment

A benchmark comparing three LLM agent memory strategies on the [MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench) dataset, inspired by the [Mem0 paper](https://arxiv.org/abs/2504.19413).

## Overview

Long-term memory is a critical capability for LLM agents. This project evaluates how different memory architectures perform when an agent must ingest a large context incrementally (session by session) and then answer questions about it.

### Memory Strategies

| Strategy | Description |
|---|---|
| **RAG** | Chunks context into overlapping windows, stores them in a local FAISS vector index, and retrieves the top-k most relevant chunks at query time using OpenAI embeddings. No LLM cost at ingestion. |
| **Local File** | Simulates a `CLAUDE.md`-style always-loaded file. An LLM extracts bullet-point key facts from each session and appends them to a Markdown file. The entire file is included as context for every query. |
| **AWS Self-Managed** | An LLM extracts structured JSON facts from each session and stores them in DynamoDB (with embeddings) and raw text in S3. Includes automatic conflict resolution — when a new fact contradicts an existing one, the LLM reconciles them. Retrieval uses cosine similarity over stored embeddings. |

### Dataset

[MemoryAgentBench](https://huggingface.co/datasets/ai-hyz/MemoryAgentBench) contains 146 examples across four competency splits:

| Split | Examples | Tests |
|---|---|---|
| `AR` — Accurate Retrieval | 22 | Precise information lookup |
| `TTL` — Test-Time Learning | 6 | Learning new facts mid-session |
| `LRU` — Long-Range Understanding | 110 | Global comprehension |
| `CR` — Conflict Resolution | 8 | Handling contradictory information |

### Evaluation

Answers are scored by an **LLM-as-Judge** (GPT-4o-mini) using a 0–5 rubric, normalised to 0–1. Latency and token usage are also recorded per question.

---

## Project Structure

```
agentMemoryExperiment/
├── config.py                 # API keys, AWS config, experiment parameters
├── data_loader.py            # Download MemoryAgentBench from HuggingFace
├── llm_client.py             # OpenAI API client (chat + embeddings)
├── agent.py                  # MemoryAgent: ingest context, answer questions
├── evaluator.py              # LLM-as-judge scorer
├── run_experiment.py         # Main CLI runner
├── analyze_results.py        # Load results JSON, print tables and charts
├── memory/
│   ├── base_memory.py        # Abstract interface
│   ├── rag_memory.py         # FAISS + OpenAI embeddings
│   ├── local_file_memory.py  # Claude.md-style Markdown file
│   └── aws_memory.py         # DynamoDB + S3 + conflict resolution
├── requirements.txt
├── .env.example              # API key template (committed to git)
└── .env                      # Your actual keys (ignored by git)
```

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure API keys

A template is included in the repo. Copy it to `.env` and fill in your keys:

```bash
cp .env.example .env
```

Then edit `.env`:

```
OPENAI_API_KEY=sk-...           # required
OPENAI_MODEL=gpt-4o-mini

# AWS — only needed for the 'aws' strategy
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_REGION=us-east-1
```

> `.env` is listed in `.gitignore` and will never be committed. Only `.env.example` (with placeholder values) is tracked by git.

### 3. (Optional) Preview the dataset

```bash
python data_loader.py
```

---

## Running the Experiment

### Quick smoke test — RAG and local file only, 1 example per split

```bash
python run_experiment.py --strategies rag local_file --max_per_split 1
```

### Full run — all 3 strategies, 3 examples per split (default)

```bash
python run_experiment.py
```

### Custom options

```bash
python run_experiment.py \
  --strategies rag local_file aws \
  --splits AR CR \
  --max_per_split 5 \
  --max_questions 30
```

| Flag | Default | Description |
|---|---|---|
| `--strategies` | `rag local_file aws` | Which memory strategies to run |
| `--splits` | `AR TTL LRU CR` | Which dataset splits to evaluate |
| `--max_per_split` | `3` | Max dataset examples per split |
| `--max_questions` | `20` | Max questions per example (cost control) |

Results are saved to `results/results_<timestamp>.json`.

---

## Analysing Results

```bash
# Auto-selects the latest results file
python analyze_results.py

# Or specify a file explicitly
python analyze_results.py results/results_20240101_120000.json
```

Outputs:
- Accuracy table grouped by strategy × split
- Median latency and token usage per strategy
- Three charts saved to `results/`:
  - `accuracy_by_split.png`
  - `latency_tokens.png`
  - `score_distribution.png`

---

## Estimated Cost (GPT-4o-mini)

For the default run (3 examples × 4 splits, 20 questions each, all 3 strategies):

| Strategy | Approx. tokens | Approx. cost |
|---|---|---|
| RAG | ~300K | ~$0.05 |
| Local File | ~600K | ~$0.10 |
| AWS | ~420K | ~$0.07 |
| **Total** | **~1.3M** | **~$0.22** |

> Use `--max_per_split 1` for a minimal smoke test at < $0.05.
