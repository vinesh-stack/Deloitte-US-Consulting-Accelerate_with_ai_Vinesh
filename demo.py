"""
Demo runner - executes the transformation pipeline without LLM calls.
Uses pre-generated STTM files to demonstrate the medallion architecture.
"""

from pathlib import Path
from datetime import datetime

from core.config import ensure_dirs
from core.audit import new_run_id, AuditLogger

import agents.profiler as profiler
import agents.bronze_agent as bronze_agent
import agents.silver_agent as silver_agent
import agents.gold_agent as gold_agent
import agents.reporter as reporter


def banner(text: str) -> None:
    """Print a highlighted header."""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")


def run_demo():
    """Run the demo pipeline with pre-generated STTMs."""
    banner("IDAMP Demo - Data Transformation Pipeline")
    
    ensure_dirs()
    
    # Use the run_id from the STTM files we created
    run_id = "20260813_123115"
    print(f"Run ID: {run_id}\n")
    
    logger = AuditLogger(run_id)
    
    # Input files
    landing_files = [
        "data/landing/sales_data.csv",
        "data/landing/products.csv",
        "data/landing/stores.csv"
    ]
    
    business_intent = "Which product category generated the highest total sales revenue?"
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 1: Profile (already done) + Bronze STTM (pre-generated)
    # ═══════════════════════════════════════════════════════════════════════════
    
    banner("Phase 1: Profiling & Bronze Transformation")
    
    # Run profiler
    profile_path = profiler.profile(landing_files, run_id)
    print(f"✓ Profile generated: {Path(profile_path).name}\n")
    
    # Bronze STTM is pre-generated
    bronze_sttm_path = f"data/sttm/sttm_bronze_{run_id}.csv"
    print(f"✓ Bronze STTM loaded (pre-generated): {Path(bronze_sttm_path).name}\n")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 2: Execute Bronze + Silver STTM (pre-generated)
    # ═══════════════════════════════════════════════════════════════════════════
    
    banner("Phase 2: Bronze Execution")
    bronze_paths = bronze_agent.run(landing_files, bronze_sttm_path, run_id)
    print(f"✓ Bronze layer complete: {len(bronze_paths)} tables\n")
    for bp in bronze_paths:
        print(f"  - {Path(bp).name}")
    print()
    
    silver_sttm_path = f"data/sttm/sttm_silver_{run_id}.csv"
    print(f"✓ Silver STTM loaded (pre-generated): {Path(silver_sttm_path).name}\n")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 3: Execute Silver + Gold STTM (pre-generated)
    # ═══════════════════════════════════════════════════════════════════════════
    
    banner("Phase 3: Silver Execution")
    silver_paths = silver_agent.run(bronze_paths, silver_sttm_path, run_id)
    print(f"✓ Silver layer complete: {len(silver_paths)} tables\n")
    for sp in silver_paths:
        print(f"  - {Path(sp).name}")
    print()
    
    gold_sttm_path = f"data/sttm/sttm_gold_{run_id}.csv"
    print(f"✓ Gold STTM loaded (pre-generated): {Path(gold_sttm_path).name}\n")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 4: Execute Gold + Generate Report
    # ═══════════════════════════════════════════════════════════════════════════
    
    banner("Phase 4: Gold Execution & Report Generation")
    gold_paths = gold_agent.run(silver_paths, gold_sttm_path, business_intent, run_id)
    print(f"✓ Gold layer complete: {len(gold_paths)} tables\n")
    for gp in gold_paths:
        print(f"  - {Path(gp).name}")
    print()
    
    banner("Generating HTML Report (LLM Call)")
    report_path = reporter.generate_report(gold_paths, business_intent, run_id)
    print(f"✓ Report generated: {Path(report_path).name}\n")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════════════
    
    banner("Demo Complete ✓")
    print(f"Run ID:        {run_id}")
    print(f"Report:        {report_path}")
    print(f"Audit Log:     audit_logs/{run_id}.jsonl")
    print(f"\nBusiness Question: {business_intent}\n")
    print("Open the HTML report in a browser to see the results!\n")


if __name__ == "__main__":
    run_demo()
