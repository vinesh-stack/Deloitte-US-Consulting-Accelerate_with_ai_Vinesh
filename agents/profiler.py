"""
Profiler Agent - scans raw CSV files and computes quality statistics.
Pure Python - no LLM calls. Output is a single JSON profile for downstream processing.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from core.config import PROFILES_DIR
from core.audit import AuditLogger


def profile(file_paths: list[str], run_id: str) -> str:
    """Profile raw CSV files and generate quality statistics.
    
    Computes for each column: dtype, null percentage, unique count, sample values,
    and numeric min/max/mean. Also detects quality flags and candidate join keys.
    
    Args:
        file_paths: List of paths to CSV files to profile
        run_id: The run id for audit logging
        
    Returns:
        str: Path to the written profile JSON file
    """
    logger = AuditLogger(run_id)
    
    profile_data = {
        "run_id": run_id,
        "tables": {},
        "candidate_join_keys": {}
    }
    
    # Track all column names ending in "_id" across tables
    id_columns = {}
    
    # Profile each CSV file
    for fp in file_paths:
        file_path = Path(fp)
        table_name = file_path.stem  # e.g., "sales_data.csv" -> "sales_data"
        
        # Read CSV with low_memory=False to avoid mixed type warnings
        df = pd.read_csv(fp, low_memory=False)
        
        table_profile = {
            "row_count": len(df),
            "columns": {}
        }
        
        # Profile each column
        for col in df.columns:
            col_series = df[col]
            
            # Basic stats
            dtype_str = str(col_series.dtype)
            null_count = col_series.isna().sum()
            null_pct = (null_count / len(df)) * 100 if len(df) > 0 else 0
            unique_count = col_series.nunique()
            
            # Sample values (up to 5 distinct non-null values)
            sample_vals = col_series.dropna().unique()[:5].tolist()
            
            col_profile = {
                "dtype": dtype_str,
                "null_count": int(null_count),
                "null_pct": round(null_pct, 2),
                "unique_count": int(unique_count),
                "sample_values": [str(v) for v in sample_vals]
            }
            
            # Numeric stats
            if pd.api.types.is_numeric_dtype(col_series):
                non_null = col_series.dropna()
                if len(non_null) > 0:
                    col_profile["min"] = float(non_null.min())
                    col_profile["max"] = float(non_null.max())
                    col_profile["mean"] = float(non_null.mean())
            
            # Quality flags
            flags = []
            
            # Check for mixed date formats (MM/DD/YYYY vs YYYY-MM-DD)
            if dtype_str == "object":
                non_null_str = col_series.dropna().astype(str)
                if len(non_null_str) > 0:
                    # Count values matching MM/DD/YYYY pattern
                    mdy_pattern = non_null_str.str.match(r"^\d{1,2}/\d{1,2}/\d{4}$").sum()
                    mdy_pct = (mdy_pattern / len(non_null_str)) * 100 if len(non_null_str) > 0 else 0
                    
                    # Count values matching YYYY-MM-DD pattern
                    ymd_pattern = non_null_str.str.match(r"^\d{4}-\d{1,2}-\d{1,2}$").sum()
                    ymd_pct = (ymd_pattern / len(non_null_str)) * 100 if len(non_null_str) > 0 else 0
                    
                    if mdy_pct > 10 and ymd_pct > 10:
                        flags.append("mixed_date_formats")
                    
                    # Check for abbreviations (avg string length < 6)
                    avg_len = non_null_str.str.len().mean()
                    if avg_len < 6 and len(non_null_str) > 5:
                        flags.append("possible_abbreviations")
            
            if flags:
                col_profile["quality_flags"] = flags
            
            table_profile["columns"][col] = col_profile
            
            # Track ID columns for join key detection
            if col.endswith("_id"):
                if col not in id_columns:
                    id_columns[col] = []
                id_columns[col].append(table_name)
        
        profile_data["tables"][table_name] = table_profile
    
    # Find candidate join keys (columns ending in "_id" that appear in 2+ tables)
    for col_name, tables in id_columns.items():
        if len(tables) >= 2:
            profile_data["candidate_join_keys"][col_name] = tables
    
    # Write profile to file
    output_path = PROFILES_DIR / f"profile_combined_{run_id}.json"
    with open(output_path, "w") as f:
        json.dump(profile_data, f, indent=2)
    
    # Log the profiling action
    logger.log(
        agent="profiler",
        action="completed",
        profile_path=str(output_path),
        tables_profiled=len(profile_data["tables"]),
        candidate_keys=len(profile_data["candidate_join_keys"])
    )
    
    return str(output_path)
