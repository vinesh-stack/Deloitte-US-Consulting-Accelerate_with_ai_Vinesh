"""
STTM Generator - generates Source-to-Target Mapping (transformation contracts) via LLM.
Three public functions for Bronze, Silver, and Gold transformation CSVs.
Uses GitHub Models or Groq via LangChain for LLM calls 1-3.
"""

import json
import csv
from io import StringIO
from pathlib import Path
from typing import Optional

import pandas as pd

from core.config import STTM_DIR, GITHUB_TOKEN, GITHUB_BASE_URL, GITHUB_MODEL, LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL
from core.audit import AuditLogger


# LLM client pattern
_llm = None


def _make_llm():
    """Initialize and cache the LLM client (GitHub Models or Groq)."""
    global _llm
    if _llm is None:
        if LLM_PROVIDER == "groq":
            from langchain_groq import ChatGroq
            _llm = ChatGroq(
                api_key=GROQ_API_KEY,
                model=GROQ_MODEL,
                temperature=0,
            )
        else:
            from langchain_openai import ChatOpenAI
            _llm = ChatOpenAI(
                api_key=GITHUB_TOKEN,
                base_url=GITHUB_BASE_URL,
                model=GITHUB_MODEL,
                temperature=0,
            )
    return _llm


def _call_llm(prompt: str) -> Optional[str]:
    """Call the LLM and return the response content."""
    try:
        return _make_llm().invoke(prompt).content
    except Exception as e:
        print(f"[LLM] call failed: {e}")
        return None


def _extract_csv(text: str) -> str:
    """Extract CSV content from LLM response.
    
    Looks for a ```csv code fence first, then returns raw CSV if not found.
    """
    if "```csv" in text:
        start = text.find("```csv") + 6
        end = text.find("```", start)
        if end > start:
            return text[start:end].strip()
    
    # Try to return the whole text (may be raw CSV)
    return text.strip()


def _validate_and_save(csv_text: str, out_path: Path) -> bool:
    """Validate CSV has required columns and save to file.
    
    Returns:
        bool: True if valid and saved, False otherwise
    """
    required_columns = {
        "source_schema", "source_table", "source_column",
        "target_schema", "target_table", "target_column",
        "transformation_type", "transformation_logic"
    }
    
    # Parse CSV to check columns
    try:
        reader = csv.DictReader(StringIO(csv_text))
        if reader.fieldnames is None:
            print("[STTM] Empty CSV response")
            return False
        
        headers = set(reader.fieldnames)
        if not required_columns.issubset(headers):
            missing = required_columns - headers
            print(f"[STTM] Missing columns: {missing}")
            return False
        
        # Write to file
        with open(out_path, "w", newline="") as f:
            f.write(csv_text)
        
        return True
    except Exception as e:
        print(f"[STTM] Validation error: {e}")
        return False


def generate_bronze_sttm(profile_path: str, business_intent: str, run_id: str) -> str:
    """Generate Bronze STTM (fidelity layer - type casting).
    
    Args:
        profile_path: Path to the profile JSON from the profiler
        business_intent: The user's business question
        run_id: The run id for audit logging
        
    Returns:
        str: Path to the generated Bronze STTM CSV
    """
    logger = AuditLogger(run_id)
    
    # Load the profile
    with open(profile_path, "r") as f:
        profile = json.load(f)
    
    # Build context for the LLM
    table_schemas = []
    for table_name, table_info in profile["tables"].items():
        schema_text = f"Table: {table_name} ({table_info['row_count']} rows)\n"
        for col_name, col_info in table_info["columns"].items():
            schema_text += f"  {col_name}: {col_info['dtype']}"
            if col_info.get("quality_flags"):
                schema_text += f" [FLAGS: {', '.join(col_info['quality_flags'])}]"
            schema_text += f" | samples: {', '.join(col_info['sample_values'][:3])}\n"
        table_schemas.append(schema_text)
    
    prompt = f"""You are a data engineering expert. Generate a Bronze STTM (Source-to-Target Mapping) CSV.

Bronze is the FIDELITY LAYER - no business logic, just type casting.
Rules:
1. One row per column (source_column, target_column)
2. Add TWO metadata_inject rows per source table (_load_timestamp, _source_file)
3. transformation_type: type_cast or metadata_inject
4. For type_cast, infer transformation_logic from the dtype and quality flags:
   - object with mixed dates -> "datetime"
   - object -> "str"
   - int64 -> "int"
   - float64 -> "float"
   - datetime64 -> "datetime"

Schema:
{chr(10).join(table_schemas)}

Generate a CSV with these 8 columns:
source_schema,source_table,source_column,target_schema,target_table,target_column,transformation_type,transformation_logic

Output ONLY the CSV (with ```csv fence), no explanation."""

    response = _call_llm(prompt)
    if not response:
        print("[STTM] Bronze generation failed")
        return ""
    
    csv_content = _extract_csv(response)
    output_path = STTM_DIR / f"sttm_bronze_{run_id}.csv"
    
    if _validate_and_save(csv_content, output_path):
        logger.log(
            agent="sttm_generator",
            action="bronze_sttm_generated",
            sttm_path=str(output_path)
        )
        return str(output_path)
    
    return ""


def generate_silver_sttm(bronze_paths: list[str], bronze_sttm_path: str,
                        business_intent: str, run_id: str) -> str:
    """Generate Silver STTM (cleansing rules).
    
    Args:
        bronze_paths: List of paths to Bronze parquet files
        bronze_sttm_path: Path to the Bronze STTM CSV
        business_intent: The user's business question
        run_id: The run id for audit logging
        
    Returns:
        str: Path to the generated Silver STTM CSV
    """
    logger = AuditLogger(run_id)
    
    # Load Bronze STTM for context
    bronze_sttm = pd.read_csv(bronze_sttm_path)
    bronze_context = bronze_sttm.to_string(index=False)
    
    # Read Bronze parquet schemas
    schemas = []
    for bp in bronze_paths:
        df = pd.read_parquet(bp)
        table_name = Path(bp).stem.replace("_bronze_", "_").replace(f"_{run_id}", "")
        schema_text = f"Table: {table_name} ({len(df)} rows)\n"
        schema_text += f"Columns: {', '.join(df.columns)}\n"
        # Sample values
        for col in df.columns:
            samples = df[col].dropna().unique()[:3]
            schema_text += f"  {col}: {samples.tolist()}\n"
        schemas.append(schema_text)
    
    prompt = f"""You are a data quality expert. Generate a Silver STTM (cleansing layer).

Silver applies quality transformations: null handling, date standardization, text normalization, deduplication.

Bronze STTM context (for column mapping):
{bronze_context}

Silver table schemas:
{chr(10).join(schemas)}

Generate transformation rules with these columns:
source_schema,source_table,source_column,target_schema,target_table,target_column,transformation_type,transformation_logic

For Silver, transformation_type can be: type_cast, drop null, fill null, date, lowercase, uppercase, title case, strip, deduplicate
Example transformation_logic values:
- "drop null"
- "fill null with 0"
- "fill null with mean"
- "date" (normalize to YYYY-MM-DD)
- "lowercase"
- "strip"
- "deduplicate"

Output ONLY the CSV (with ```csv fence), no explanation."""

    response = _call_llm(prompt)
    if not response:
        print("[STTM] Silver generation failed")
        return ""
    
    csv_content = _extract_csv(response)
    output_path = STTM_DIR / f"sttm_silver_{run_id}.csv"
    
    if _validate_and_save(csv_content, output_path):
        logger.log(
            agent="sttm_generator",
            action="silver_sttm_generated",
            sttm_path=str(output_path)
        )
        return str(output_path)
    
    return ""


def generate_gold_sttm(silver_paths: list[str], silver_sttm_path: str,
                      business_intent: str, run_id: str) -> str:
    """Generate Gold STTM (analytics layer shaped by business intent).
    
    Args:
        silver_paths: List of paths to Silver parquet files
        silver_sttm_path: Path to the Silver STTM CSV
        business_intent: The user's business question
        run_id: The run id for audit logging
        
    Returns:
        str: Path to the generated Gold STTM CSV
    """
    logger = AuditLogger(run_id)
    
    # Load Silver STTM for context
    silver_sttm = pd.read_csv(silver_sttm_path)
    silver_context = silver_sttm.to_string(index=False)
    
    # Read Silver parquet schemas
    schemas = []
    for sp in silver_paths:
        df = pd.read_parquet(sp)
        table_name = Path(sp).stem.replace("_silver_", "_").replace(f"_{run_id}", "")
        schema_text = f"Table: {table_name} ({len(df)} rows)\n"
        schema_text += f"Columns: {', '.join(df.columns)}\n"
        # Sample values
        for col in list(df.columns)[:10]:  # limit to first 10 columns for brevity
            samples = df[col].dropna().unique()[:2]
            schema_text += f"  {col}: {samples.tolist()}\n"
        schemas.append(schema_text)
    
    prompt = f"""You are a business analytics expert. Generate a Gold STTM (analytics layer).

Gold shapes data to answer the business question: "{business_intent}"

Silver STTM context:
{silver_context}

Silver table schemas:
{chr(10).join(schemas)}

Generate Gold transformation rules. For joins, use format: "join_left:table_a:table_b:key"

Columns:
source_schema,source_table,source_column,target_schema,target_table,target_column,transformation_type,transformation_logic

Gold transformation_type values:
- join (logic: "join_left:sales_table:products:product_id")
- group_by
- aggregate (logic: "SUM(amount) AS total_revenue" or "AVG(...)" or "COUNT(...)")

The goal is to answer: {business_intent}
Design joins, groupings, and aggregations to directly answer that question.

Output ONLY the CSV (with ```csv fence), no explanation."""

    response = _call_llm(prompt)
    if not response:
        print("[STTM] Gold generation failed")
        return ""
    
    csv_content = _extract_csv(response)
    output_path = STTM_DIR / f"sttm_gold_{run_id}.csv"
    
    if _validate_and_save(csv_content, output_path):
        logger.log(
            agent="sttm_generator",
            action="gold_sttm_generated",
            sttm_path=str(output_path),
            business_intent=business_intent
        )
        return str(output_path)
    
    return ""
