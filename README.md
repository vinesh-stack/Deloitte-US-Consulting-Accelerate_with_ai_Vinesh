# IDAMP — Intent-Driven Agentic Medallion Pipeline

A hands-on trainee quick-start guide for building a complete multi-agent data pipeline from scratch using raw CSV files, an AI coding assistant, and 4 LLM calls total.

## Project Structure

```
.
├── core/                      # Core infrastructure (config, state, audit)
│   ├── __init__.py
│   ├── config.py             # Path constants, LLM config, ensure_dirs()
│   ├── state.py              # PipelineState dataclass
│   └── audit.py              # AuditLogger for run tracking
├── agents/                     # Data transformation agents
│   ├── __init__.py
│   ├── profiler.py           # Phase 1a: Profile raw data
│   ├── sttm_generator.py     # Phases 1b/2b/3b: Generate STTMs (LLM 1-3)
│   ├── bronze_agent.py       # Phase 2a: Type casting
│   ├── silver_agent.py       # Phase 3a: Cleansing
│   ├── gold_agent.py         # Phase 4a: Joins & aggregation
│   └── reporter.py           # Phase 4b: HTML report (LLM 4)
├── data/
│   ├── landing/              # Raw CSV files (3 files)
│   ├── profiles/             # Profile JSON outputs
│   ├── sttm/                 # STTM CSVs (Bronze, Silver, Gold)
│   ├── bronze_layer/         # Bronze Parquet files
│   ├── silver_layer/         # Silver Parquet files
│   ├── gold_layer/           # Gold Parquet files
│   └── traces/               # Debug traces
├── reports/                   # HTML + JSON reports
├── audit_logs/               # Run audit trails (JSONL)
├── cli.py                    # Main orchestrator with HITL gates
├── requirements.txt          # Python dependencies
├── .env                      # GitHub token (create from .env.template)
├── .gitignore
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure your GitHub token

1. Go to https://github.com/settings/tokens
2. Generate new token → classic (no scopes needed)
3. Copy the token
4. Create `.env` file:

```bash
cp .env.template .env
# Edit .env and paste your token (starts with ghp_...)
```

### 3. Run the pipeline

```bash
python cli.py \
  --files data/landing/sales_data.csv data/landing/products.csv data/landing/stores.csv \
  --intent "Which product category generated the highest total sales revenue?"
```

The pipeline is **interactive**:
- After generating each STTM (transformation contract), it pauses at a HITL gate
- You can approve (`y`), edit the CSV and re-review (`e`), or abort (`n`)
- All outputs are timestamped with the same `run_id` for traceability

### 4. View the report

Open the HTML report in your browser:

```bash
# Or use Python's built-in server
python -m http.server 8080 --directory reports
# Then visit http://localhost:8080
```

## The Pipeline: 4 Phases, 4 LLM Calls

### Phase 1: Profile + Bronze STTM (LLM call 1)
- **Profiler**: Scans raw CSVs, detects data quality issues, finds join keys → JSON profile
- **STTM Generator**: LLM converts profile into Bronze transformation rules (type casting, metadata)
- **HITL Gate 1**: You review and approve the rules

### Phase 2: Bronze Execution + Silver STTM (LLM call 2)
- **Bronze Agent**: Applies type casts, injects metadata columns, writes Parquet
- **STTM Generator**: LLM generates Silver cleansing rules (nulls, dates, dedup)
- **HITL Gate 2**: You approve the Silver rules

### Phase 3: Silver Execution + Gold STTM (LLM call 3)
- **Silver Agent**: Applies cleansing, adds surrogate keys, writes Parquet
- **STTM Generator**: LLM generates Gold rules (joins, grouping, aggregation)
- **HITL Gate 3**: You approve the Gold rules

### Phase 4: Gold Execution + Report (LLM call 4)
- **Gold Agent**: Joins tables, groups, aggregates → analytics table
- **Reporter**: LLM generates SQL + narrative + charts → HTML report

## Key Concepts

### STTM (Source-to-Target Mapping)
A CSV where each row is one transformation rule: which column → what rule → output column.
- **Separates concern**: LLM writes STTM (the "what"), Python executes it (the "how")
- **Cheap & reproducible**: LLM calls only 4 times; Python does all the heavy lifting
- **Auditable**: Humans review each STTM at a HITL gate

### Medallion Architecture
- **Bronze**: Raw data with type casting (row count unchanged)
- **Silver**: Clean data with business rules (deduped, standardized)
- **Gold**: Analytics-ready aggregates shaped by the business question

### HITL Gates
After generating each STTM, the pipeline stops and shows you the transformation rules.
- Approve (`y`) → proceed
- Edit (`e`) → opens the CSV in your editor, re-displays after save
- Abort (`n`) → stop the pipeline

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `401 Unauthorized` | Token wrong/expired | Regenerate at github.com/settings/tokens, update .env |
| `404` model not found | Model ID missing prefix | config.py normalizes to `openai/gpt-4.1-mini` |
| `ModuleNotFoundError: langchain_openai` | Dependencies not installed | `pip install -r requirements.txt` |
| Empty STTM (0 rows) | LLM returned malformed CSV | Re-run the phase; LLM should retry |
| .env values not picked up | `load_dotenv()` not called | core/config.py calls it at import time |

## Example: Re-running with a Different Question

Since Bronze and Silver are intent-agnostic quality rules, you can re-run the pipeline with the same CSV files but a different business question:

```bash
python cli.py \
  --files data/landing/sales_data.csv data/landing/products.csv data/landing/stores.csv \
  --intent "How does revenue break down by region?"
```

Only the **Gold STTM** will change (different grouping/aggregation).

## Code Patterns

### LLM Client (used in sttm_generator.py and reporter.py)

```python
from langchain_openai import ChatOpenAI
from core.config import GITHUB_TOKEN, GITHUB_BASE_URL, GITHUB_MODEL

_llm = None

def _make_llm():
    global _llm
    if _llm is None:
        _llm = ChatOpenAI(
            api_key=GITHUB_TOKEN,
            base_url=GITHUB_BASE_URL,
            model=GITHUB_MODEL,
            temperature=0,
        )
    return _llm

def _call_llm(prompt: str) -> str:
    return _make_llm().invoke(prompt).content
```

### Audit Logging

```python
from core.audit import AuditLogger, new_run_id

run_id = new_run_id()  # e.g., "20260718_191117"
logger = AuditLogger(run_id)

logger.log(agent="bronze_agent", action="table_transformed", table_name="sales_data")

# Later, read all logs for a run:
logs = logger.get_logs()
```

## Sample Data

The project includes 3 intentionally realistic CSV files:

- **sales_data.csv**: 186 rows with intentionally dirty data (mixed date formats, abbreviations)
- **products.csv**: 20 rows, clean product catalog
- **stores.csv**: 10 rows, clean store locations

The quality issues in sales_data are exactly what the profiler detects and the pipeline fixes.

## What the Audit Log Tracks

Each run creates a JSONL file (`audit_logs/<run_id>.jsonl`) with timestamped entries:

```json
{"timestamp": "2026-07-18T19:11:17.123456+00:00", "run_id": "20260718_191117", "agent": "profiler", "action": "completed", "tables_profiled": 3}
{"timestamp": "...", "run_id": "...", "agent": "sttm_generator", "action": "bronze_sttm_generated", "sttm_path": "..."}
```

All outputs share the same run_id for instant traceability.

## Extension Challenges

1. **Swap the LLM provider**: Change `LLM_PROVIDER=groq` in .env; add a branch in `_make_llm()` for Groq's LangChain client.
2. **Add a second dataset**: Introduce `customers.csv` and wire its join through the Gold STTM.
3. **Category normalization**: Add a Silver rule that unifies abbreviations into canonical values.
4. **Add a returns filter**: Let users exclude negative transactions.

## References

- LangChain docs: https://python.langchain.com
- DuckDB: https://duckdb.org/docs
- Plotly: https://plotly.com/python
- GitHub Models (free gpt-4.1-mini): https://github.com/marketplace/models

---

**Total build time**: ~2 hours | **LLM calls**: 4 | **Artifact files**: ~15 per run | **Trainees can run this on a laptop in one sitting.**
