"""
Silver Agent - executes Silver STTM (cleansing, standardization, deduplication).
Pure Python - no LLM. Applies quality rules and adds surrogate keys.
"""

from pathlib import Path

import pandas as pd

from core.config import SILVER_DIR
from core.audit import AuditLogger


def run(bronze_paths: list[str], sttm_path: str, run_id: str) -> list[str]:
    """Execute Silver transformation: cleanse, standardize, deduplicate.
    
    Reads Bronze Parquet files, applies Silver STTM cleansing rules,
    adds surrogate keys, and writes Silver Parquet files.
    
    Args:
        bronze_paths: List of paths to Bronze Parquet files
        sttm_path: Path to the Silver STTM CSV
        run_id: The run id for audit logging
        
    Returns:
        list[str]: Paths to written Silver Parquet files
    """
    logger = AuditLogger(run_id)
    
    # Load the STTM
    sttm_df = pd.read_csv(sttm_path)
    
    output_paths = []
    
    # Process each Bronze Parquet file
    for bronze_file in bronze_paths:
        bronze_path = Path(bronze_file)
        
        # Extract base table name (e.g., "sales_data_bronze_20260718_191117" -> "sales_data")
        stem = bronze_path.stem
        # Remove "_bronze_" and the run_id suffix
        base_name = stem.replace(f"_bronze_{run_id}", "").replace("_bronze_", "")
        
        # Read the Bronze Parquet
        df = pd.read_parquet(bronze_file)
        input_shape = df.shape
        
        # Filter STTM rows for this table (flexible matching)
        table_sttm = sttm_df[
            (sttm_df["source_table"] == base_name) |
            (sttm_df["source_table"] == f"{base_name}_bronze") |
            (sttm_df["source_table"].str.contains(base_name, na=False))
        ].copy()
        
        # Apply cleansing rules
        for _, row in table_sttm.iterrows():
            source_col = row["source_column"]
            target_col = row["target_column"]
            trans_type = row["transformation_type"]
            logic = str(row["transformation_logic"]).lower()
            
            if source_col not in df.columns:
                continue
            
            col = df[source_col]
            
            # Null handling
            if trans_type in ["drop null", "remove null"] or "drop null" in logic or "remove null" in logic:
                df = df.dropna(subset=[source_col])
            
            elif "fill null" in logic:
                if "mean" in logic:
                    if pd.api.types.is_numeric_dtype(col):
                        df[source_col] = col.fillna(col.mean())
                elif "median" in logic:
                    if pd.api.types.is_numeric_dtype(col):
                        df[source_col] = col.fillna(col.median())
                elif "mode" in logic:
                    mode_val = col.mode()
                    if len(mode_val) > 0:
                        df[source_col] = col.fillna(mode_val[0])
                else:
                    # Default to 0
                    df[source_col] = col.fillna(0)
            
            # Date standardization
            if "date" in logic or "datetime" in logic:
                df[source_col] = pd.to_datetime(df[source_col], errors="coerce").dt.strftime('%Y-%m-%d')
            
            # Numeric conversions
            elif "integer" in logic or "int" in logic:
                df[source_col] = pd.to_numeric(df[source_col], errors="coerce")
            elif "float" in logic or "numeric" in logic:
                df[source_col] = pd.to_numeric(df[source_col], errors="coerce")
            
            # Text normalization
            if "lowercase" in logic:
                if pd.api.types.is_object_dtype(df[source_col]):
                    df[source_col] = df[source_col].str.lower()
            elif "uppercase" in logic:
                if pd.api.types.is_object_dtype(df[source_col]):
                    df[source_col] = df[source_col].str.upper()
            elif "title case" in logic:
                if pd.api.types.is_object_dtype(df[source_col]):
                    df[source_col] = df[source_col].str.title()
            
            # Strip whitespace
            if "strip" in logic or "trim" in logic:
                if pd.api.types.is_object_dtype(df[source_col]):
                    df[source_col] = df[source_col].str.strip()
            
            # Rename if target differs from source
            if source_col != target_col:
                df = df.rename(columns={source_col: target_col})
        
        # Deduplication
        dedup_rows_before = len(df)
        if "deduplicate" in sttm_df["transformation_logic"].str.lower().values:
            df = df.drop_duplicates()
        
        # Insert surrogate key as first column
        surrogate_col = f"pk_{base_name}_silver_id"
        df.insert(0, surrogate_col, range(1, len(df) + 1))
        
        # Keep only STTM-approved target columns (plus surrogate key and metadata)
        sttm_target_cols = table_sttm["target_column"].unique().tolist()
        metadata_cols = [c for c in df.columns if c.startswith("_")]
        keep_cols = [surrogate_col] + sttm_target_cols + metadata_cols
        # Deduplicate keep_cols while preserving order
        keep_cols = list(dict.fromkeys([c for c in keep_cols if c in df.columns]))
        df = df[keep_cols]
        
        # Write to Parquet
        output_path = SILVER_DIR / f"{base_name}_silver_{run_id}.parquet"
        df.to_parquet(output_path, index=False)
        output_paths.append(str(output_path))
        
        # Log the transformation
        logger.log(
            agent="silver_agent",
            action="table_cleansed",
            table_name=base_name,
            input_shape=f"{input_shape[0]}x{input_shape[1]}",
            output_shape=f"{df.shape[0]}x{df.shape[1]}",
            deduped_rows=dedup_rows_before - len(df),
            output_path=str(output_path)
        )
    
    return output_paths
