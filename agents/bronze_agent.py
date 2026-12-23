"""
Bronze Agent - executes Bronze STTM (type casting and metadata injection).
Pure Python - no LLM. Converts raw CSVs to typed Parquet with metadata columns.
"""

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from core.config import BRONZE_DIR
from core.audit import AuditLogger


def run(input_files: list[str], sttm_path: str, run_id: str) -> list[str]:
    """Execute Bronze transformation: type casting + metadata injection.
    
    Reads each CSV with the Bronze STTM rules, applies type casts, adds
    _load_timestamp and _source_file columns, and writes Parquet files.
    
    Args:
        input_files: List of paths to raw CSV files
        sttm_path: Path to the Bronze STTM CSV
        run_id: The run id for audit logging
        
    Returns:
        list[str]: Paths to written Bronze Parquet files
    """
    logger = AuditLogger(run_id)
    
    # Load the STTM
    sttm_df = pd.read_csv(sttm_path)
    
    output_paths = []
    
    # Process each input CSV
    for input_file in input_files:
        input_path = Path(input_file)
        table_name = input_path.stem  # e.g., "sales_data"
        
        # Read the CSV
        df = pd.read_csv(input_file)
        input_shape = df.shape
        
        # Filter STTM rows for this table
        table_sttm = sttm_df[sttm_df["source_table"] == table_name].copy()
        
        # Apply type casting rules
        for _, row in table_sttm.iterrows():
            if row["transformation_type"] != "type_cast":
                continue
            
            source_col = row["source_column"]
            target_col = row["target_column"]
            logic = row["transformation_logic"]
            
            if source_col not in df.columns:
                continue
            
            # Apply transformation based on logic
            if logic == "datetime":
                df[source_col] = pd.to_datetime(df[source_col], errors="coerce")
            elif logic == "float":
                df[source_col] = pd.to_numeric(df[source_col], errors="coerce")
            elif logic == "int":
                df[source_col] = pd.to_numeric(df[source_col], errors="coerce").astype("Int64", errors="ignore")
            elif logic == "str":
                df[source_col] = df[source_col].astype(str)
            
            # Rename if target differs from source
            if source_col != target_col:
                df = df.rename(columns={source_col: target_col})
        
        # Inject metadata columns
        df["_load_timestamp"] = datetime.now(timezone.utc).isoformat()
        df["_source_file"] = str(input_file)
        
        # Write to Parquet
        output_path = BRONZE_DIR / f"{table_name}_bronze_{run_id}.parquet"
        df.to_parquet(output_path, index=False)
        output_paths.append(str(output_path))
        
        # Log the transformation
        logger.log(
            agent="bronze_agent",
            action="table_transformed",
            table_name=table_name,
            input_shape=f"{input_shape[0]}x{input_shape[1]}",
            output_shape=f"{df.shape[0]}x{df.shape[1]}",
            output_path=str(output_path)
        )
    
    return output_paths
