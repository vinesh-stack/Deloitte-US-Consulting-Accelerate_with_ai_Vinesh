"""
Reporter Agent - generates an HTML analytics report from Gold layer data.
Uses LLM (call 4 of 4) to generate SQL, narrative, and chart specs.
DuckDB executes the SQL; Plotly renders the charts.
"""

import json
import re
from pathlib import Path
from typing import Optional, Any
from datetime import datetime

import pandas as pd
import plotly.express as px
import duckdb

from core.config import REPORTS_DIR, GITHUB_TOKEN, GITHUB_BASE_URL, GITHUB_MODEL, LLM_PROVIDER, GROQ_API_KEY, GROQ_MODEL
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
    """Call the LLM."""
    try:
        return _make_llm().invoke(prompt).content
    except Exception as e:
        print(f"[LLM] call failed: {e}")
        return None


def _extract_sql(text: str) -> str:
    """Extract SQL from LLM response (```sql fence)."""
    if "```sql" in text:
        start = text.find("```sql") + 6
        end = text.find("```", start)
        if end > start:
            sql = text[start:end].strip()
            # Remove leading SELECT if it appears after fence
            return sql
    
    # Fallback: look for SELECT
    if "SELECT" in text.upper():
        start = text.upper().find("SELECT")
        return text[start:].split("\n")[0] + " ..."
    
    return ""


def _extract_narrative(text: str) -> str:
    """Extract narrative from LLM response (after NARRATIVE:)."""
    if "NARRATIVE:" in text:
        start = text.find("NARRATIVE:") + 10
        # Find end (CHARTS: or end of string)
        end = text.find("CHARTS:", start)
        if end < 0:
            end = len(text)
        return text[start:end].strip()
    
    return "No narrative generated."


def _extract_json_block(text: str) -> list[dict]:
    """Extract JSON chart specs from LLM response (```json block)."""
    if "```json" in text:
        start = text.find("```json") + 7
        end = text.find("```", start)
        if end > start:
            json_str = text[start:end].strip()
            try:
                return json.loads(json_str)
            except:
                return []
    
    return []


def generate_report(gold_paths: list[str], business_intent: str, run_id: str) -> str:
    """Generate an HTML analytics report from Gold layer data.
    
    Calls the LLM to generate SQL, narrative, and chart specs.
    Executes SQL via DuckDB, renders charts with Plotly, assembles HTML.
    
    Args:
        gold_paths: List of paths to Gold Parquet files
        business_intent: The user's business question
        run_id: The run id for audit logging
        
    Returns:
        str: Path to the generated HTML report
    """
    logger = AuditLogger(run_id)
    
    # Create in-memory DuckDB connection
    conn = duckdb.connect(":memory:")
    
    # Register Gold tables
    table_names = []
    schema_context = "Gold tables available:\n"
    
    for gold_file in gold_paths:
        gold_path = Path(gold_file)
        df = pd.read_parquet(gold_file)
        
        # Register with DuckDB
        table_name = gold_path.stem.replace(f"_{run_id}", "")
        conn.register(table_name, df)
        table_names.append(table_name)
        
        # Build schema context
        schema_context += f"\nTable: {table_name}\n"
        schema_context += f"Columns: {', '.join(df.columns)}\n"
        schema_context += f"Rows: {len(df)}\n"
        
        # Add sample rows
        for idx, row in df.head(3).iterrows():
            schema_context += f"  Sample {idx}: {dict(row)}\n"
    
    # Call LLM to generate SQL, narrative, and charts
    prompt = f"""You are a data analyst. Generate an analysis of the Gold layer data.

Business Question: {business_intent}

{schema_context}

Generate THREE things:
1. SQL: A DuckDB SELECT query that answers the question
2. NARRATIVE: A 2-3 paragraph executive summary of findings
3. CHARTS: JSON array of Plotly chart specs

Output format:

SQL:
```sql
SELECT *
```

NARRATIVE:
[2-3 paragraphs answering the business question]

CHARTS:
```json
[
  {{"type": "bar", "x": "category", "y": "value", "title": "Chart Title"}},
  {{"type": "pie", "x": "category", "y": "value", "title": "Chart Title"}}
]
```

Keep the analysis concise and focused on answering: {business_intent}"""

    response = _call_llm(prompt)
    
    # Extract components from response
    sql_query = ""
    narrative = ""
    charts = []
    
    if response:
        sql_query = _extract_sql(response)
        narrative = _extract_narrative(response)
        charts = _extract_json_block(response)
    
    # Fallback narrative if LLM failed
    if not narrative:
        narrative = f"""<strong>Analysis Summary</strong><br>
        The data has been processed through the medallion pipeline (Bronze → Silver → Gold layers).
        The Gold layer contains aggregated results that answer your business question: 
        <em>{business_intent}</em><br>
        See the data table below for the detailed results."""
    
    # Execute SQL via DuckDB
    result_df = None
    try:
        if sql_query:
            # Clean up SQL (remove markdown artifacts)
            sql_query = sql_query.strip()
            result_df = conn.execute(sql_query).df()
    except Exception as e:
        print(f"[Reporter] SQL execution failed: {e}")
    
    # Fallback to first Gold table if no result
    if result_df is None or result_df.empty:
        try:
            if table_names:
                result_df = conn.execute(f"SELECT * FROM {table_names[0]} LIMIT 50").df()
            else:
                result_df = pd.DataFrame({"error": ["No data available"]})
        except Exception as e:
            print(f"[Reporter] Fallback query failed: {e}")
            result_df = pd.DataFrame({"error": ["No data available"]})
    
    # Render charts with Plotly
    chart_htmls = []
    
    if result_df is not None and not result_df.empty and "error" not in result_df.columns:
        for chart_spec in charts:
            try:
                chart_type = chart_spec.get("type", "bar")
                x_col = chart_spec.get("x")
                y_col = chart_spec.get("y")
                title = chart_spec.get("title", "Chart")
                
                if x_col and y_col and x_col in result_df.columns and y_col in result_df.columns:
                    if chart_type == "bar":
                        fig = px.bar(result_df, x=x_col, y=y_col, title=title)
                    elif chart_type == "pie":
                        fig = px.pie(result_df, names=x_col, values=y_col, title=title)
                    elif chart_type == "line":
                        fig = px.line(result_df, x=x_col, y=y_col, title=title)
                    else:
                        fig = px.bar(result_df, x=x_col, y=y_col, title=title)
                    
                    chart_html = fig.to_html(full_html=False, include_plotlyjs='cdn')
                    chart_htmls.append(chart_html)
            except Exception as e:
                print(f"[Reporter] Chart rendering failed: {e}")
    
    # Build data table HTML
    data_table_html = result_df.to_html(index=False, border=0, classes="data-table")
    
    # Build charts section
    charts_section = ""
    if chart_htmls:
        charts_grid = "".join(f'<div class="chart-container">{chart}</div>' for chart in chart_htmls)
        charts_section = f'<div class="card"><h2>📊 Visualizations</h2><div class="charts-grid">{charts_grid}</div></div>'
    
    # Assemble the complete HTML report
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>IDAMP Analytics Report - {run_id}</title>
    <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            background: #f5f5f5;
            color: #333;
            line-height: 1.6;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
        }}
        .header {{
            background: linear-gradient(135deg, #1e40af, #2563eb);
            color: white;
            padding: 40px;
            border-radius: 8px;
            margin-bottom: 30px;
            box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        }}
        .header h1 {{
            font-size: 2rem;
            margin-bottom: 10px;
        }}
        .header p {{
            opacity: 0.9;
            font-size: 1.1rem;
        }}
        .card {{
            background: white;
            border-radius: 8px;
            padding: 30px;
            margin-bottom: 30px;
            box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        }}
        .card h2 {{
            color: #1e40af;
            margin-bottom: 20px;
            border-bottom: 2px solid #e5e7eb;
            padding-bottom: 10px;
        }}
        .card h3 {{
            color: #374151;
            margin-top: 20px;
            margin-bottom: 10px;
        }}
        .narrative {{
            font-size: 1rem;
            line-height: 1.8;
            color: #4b5563;
        }}
        .charts-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(500px, 1fr));
            gap: 30px;
            margin: 30px 0;
        }}
        .chart-container {{
            background: #f9fafb;
            padding: 20px;
            border-radius: 6px;
            border: 1px solid #e5e7eb;
        }}
        .data-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            font-size: 0.9rem;
        }}
        .data-table th {{
            background: #f3f4f6;
            padding: 12px;
            text-align: left;
            border-bottom: 2px solid #e5e7eb;
            font-weight: 600;
            color: #374151;
        }}
        .data-table td {{
            padding: 10px 12px;
            border-bottom: 1px solid #e5e7eb;
        }}
        .data-table tr:hover {{
            background: #f9fafb;
        }}
        .sql-block {{
            background: #0f172a;
            color: #e2e8f0;
            padding: 15px;
            border-radius: 6px;
            overflow-x: auto;
            font-family: "SF Mono", "Fira Mono", monospace;
            font-size: 0.85rem;
            margin: 15px 0;
        }}
        .footer {{
            text-align: center;
            padding: 30px;
            color: #9ca3af;
            border-top: 1px solid #e5e7eb;
            margin-top: 40px;
        }}
        .meta {{
            font-size: 0.85rem;
            color: #9ca3af;
            margin: 10px 0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 Analytics Report</h1>
            <p><strong>Question:</strong> {business_intent}</p>
            <p class="meta">Run ID: {run_id} · Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}</p>
        </div>
        
        <div class="card">
            <h2>📈 Executive Summary</h2>
            <div class="narrative">
                {narrative}
            </div>
        </div>
        
        {charts_section}
        
        <div class="card">
            <h2>📊 Data Table</h2>
            {data_table_html}
        </div>
        
        <div class="card">
            <h2>🔍 Query</h2>
            <div class="sql-block">{sql_query or "No SQL query available."}</div>
        </div>
        
        <div class="footer">
            <p><strong>IDAMP Pipeline</strong> · Intent-Driven Agentic Medallion Pipeline</p>
            <p>Run ID: <code>{run_id}</code></p>
        </div>
    </div>
</body>
</html>"""
    
    # Write HTML report
    html_path = REPORTS_DIR / f"report_{run_id}.html"
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_content)
    
    # Write JSON summary
    json_summary = {
        "run_id": run_id,
        "business_intent": business_intent,
        "generated_at": datetime.now().isoformat(),
        "sql_query": sql_query,
        "narrative": narrative,
        "chart_count": len(chart_htmls),
        "data_rows": len(result_df) if result_df is not None else 0
    }
    
    json_path = REPORTS_DIR / f"report_{run_id}.json"
    with open(json_path, "w") as f:
        json.dump(json_summary, f, indent=2)
    
    # Log the report generation
    logger.log(
        agent="reporter",
        action="report_generated",
        html_path=str(html_path),
        json_path=str(json_path),
        chart_count=len(chart_htmls),
        data_rows=len(result_df) if result_df is not None else 0
    )
    
    return str(html_path)
