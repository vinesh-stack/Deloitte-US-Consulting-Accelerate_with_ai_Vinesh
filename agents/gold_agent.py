"""
Gold Agent - executes Gold STTM (joins, grouping, aggregation for analytics).
Pure Python - no LLM. Purpose-built tables for the business question.
"""

from pathlib import Path

import pandas as pd

from core.config import GOLD_DIR
from core.audit import AuditLogger


def run(silver_paths: list[str], sttm_path: str, business_intent: str, run_id: str) -> list[str]:
    """Execute Gold transformation: join, group, aggregate for analytics.
    
    Reads Silver Parquet files, executes Gold STTM rules (joins, grouping, aggregation),
    and writes Gold Parquet files shaped to answer the business question.
    
    Args:
        silver_paths: List of paths to Silver Parquet files
        sttm_path: Path to the Gold STTM CSV
        business_intent: The user's business question
        run_id: The run id for audit logging
        
    Returns:
        list[str]: Paths to written Gold Parquet files
    """
    logger = AuditLogger(run_id)
    
    # Load the STTM
    sttm_df = pd.read_csv(sttm_path)
    
    # Load all Silver tables into a dict
    tables = {}
    for silver_file in silver_paths:
        silver_path = Path(silver_file)
        stem = silver_path.stem
        # Extract base name
        base_name = stem.replace(f"_silver_{run_id}", "").replace("_silver_", "")
        
        df = pd.read_parquet(silver_file)
        tables[base_name] = df
        # Add variants for flexible matching
        tables[f"{base_name}_silver"] = df
    
    output_paths = []
    
    # Group STTM rows by target_table to identify which Gold tables to build
    gold_tables = sttm_df["target_table"].unique()
    
    for gold_table_name in gold_tables:
        gold_sttm = sttm_df[sttm_df["target_table"] == gold_table_name].copy()
        
        # Start with an empty dataframe or the first table mentioned in joins
        df = None
        
        # Process join rules first
        join_rules = gold_sttm[gold_sttm["transformation_type"] == "join"]
        for _, rule in join_rules.iterrows():
            logic = rule["transformation_logic"]  # e.g., "join_left:sales_data_silver:sales_data:products_silver:product_id"
            
            if "join_left:" in logic:
                parts = logic.replace("join_left:", "").split(":")
                if len(parts) >= 4:
                    table_a_full = parts[0].strip()  # e.g., "sales_data_silver"
                    table_b_full = parts[2].strip()  # e.g., "products_silver"
                    key = parts[3].strip()           # e.g., "product_id"
                    
                    # Extract base table names (remove layer suffix)
                    table_a_base = table_a_full.replace("_silver", "").replace("_bronze", "").replace("_gold", "")
                    table_b_base = table_b_full.replace("_silver", "").replace("_bronze", "").replace("_gold", "")
                    
                    if table_a_base in tables and table_b_base in tables:
                        if df is None:
                            df = tables[table_a_base].copy()
                        
                        # Rename key column if it doesn't exist
                        if key not in df.columns and f"{table_b_base}_{key}" in df.columns:
                            key = f"{table_b_base}_{key}"
                        
                        df = df.merge(tables[table_b_base], on=key, how="left", suffixes=("_x", "_y"))
        
        # If no joins, start with the first available table
        if df is None and len(tables) > 0:
            df = list(tables.values())[0].copy()
        
        if df is None:
            continue
        
        # Process groupby and aggregate rules
        group_cols = []
        agg_dict = {}
        
        group_rules = gold_sttm[gold_sttm["transformation_type"] == "group_by"]
        for _, rule in group_rules.iterrows():
            col = rule["target_column"]
            if col in df.columns:
                group_cols.append(col)
        
        agg_rules = gold_sttm[gold_sttm["transformation_type"] == "aggregate"]
        for _, rule in agg_rules.iterrows():
            logic = rule["transformation_logic"]  # e.g., "SUM(total_amount) AS total_revenue"
            
            # Parse aggregation logic
            if "SUM(" in logic or "sum(" in logic:
                # Extract column name and alias
                import re
                match = re.search(r'SUM\s*\(\s*(\w+)\s*\)\s*(?:AS\s+(\w+))?', logic, re.IGNORECASE)
                if match:
                    col_name = match.group(1)
                    alias = match.group(2) or f"sum_{col_name}"
                    if col_name in df.columns:
                        agg_dict[col_name] = ("sum", alias)
            
            elif "AVG(" in logic or "avg(" in logic:
                import re
                match = re.search(r'AVG\s*\(\s*(\w+)\s*\)\s*(?:AS\s+(\w+))?', logic, re.IGNORECASE)
                if match:
                    col_name = match.group(1)
                    alias = match.group(2) or f"avg_{col_name}"
                    if col_name in df.columns:
                        agg_dict[col_name] = ("mean", alias)
            
            elif "COUNT(" in logic or "count(" in logic:
                import re
                match = re.search(r'COUNT\s*\(\s*(\w+)\s*\)\s*(?:AS\s+(\w+))?', logic, re.IGNORECASE)
                if match:
                    col_name = match.group(1)
                    alias = match.group(2) or f"count_{col_name}"
                    if col_name in df.columns:
                        agg_dict[col_name] = ("count", alias)
            
            elif "MAX(" in logic or "max(" in logic:
                import re
                match = re.search(r'MAX\s*\(\s*(\w+)\s*\)\s*(?:AS\s+(\w+))?', logic, re.IGNORECASE)
                if match:
                    col_name = match.group(1)
                    alias = match.group(2) or f"max_{col_name}"
                    if col_name in df.columns:
                        agg_dict[col_name] = ("max", alias)
            
            elif "MIN(" in logic or "min(" in logic:
                import re
                match = re.search(r'MIN\s*\(\s*(\w+)\s*\)\s*(?:AS\s+(\w+))?', logic, re.IGNORECASE)
                if match:
                    col_name = match.group(1)
                    alias = match.group(2) or f"min_{col_name}"
                    if col_name in df.columns:
                        agg_dict[col_name] = ("min", alias)
        
        # Apply group by and aggregation
        if group_cols and agg_dict:
            agg_spec = {col: op for col, (op, _) in agg_dict.items()}
            df = df.groupby(group_cols, as_index=False).agg(agg_spec)
            
            # Rename aggregation columns
            rename_dict = {}
            for col, (_, alias) in agg_dict.items():
                rename_dict[col] = alias
            df = df.rename(columns=rename_dict)
        
        # Insert surrogate key
        surrogate_col = "pk_gold_id"
        df.insert(0, surrogate_col, range(1, len(df) + 1))
        
        # Keep only STTM-approved target columns
        sttm_target_cols = gold_sttm["target_column"].unique().tolist()
        keep_cols = [surrogate_col] + [c for c in sttm_target_cols if c in df.columns]
        df = df[[c for c in keep_cols if c in df.columns]]
        
        input_shape = (len(gold_sttm), len(sttm_target_cols))
        output_shape = df.shape
        
        # Write to Parquet
        output_path = GOLD_DIR / f"{gold_table_name}_{run_id}.parquet"
        df.to_parquet(output_path, index=False)
        output_paths.append(str(output_path))
        
        # Log the transformation
        logger.log(
            agent="gold_agent",
            action="table_aggregated",
            table_name=gold_table_name,
            output_shape=f"{output_shape[0]}x{output_shape[1]}",
            output_path=str(output_path)
        )
    
    return output_paths
