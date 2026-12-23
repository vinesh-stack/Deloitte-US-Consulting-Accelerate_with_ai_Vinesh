"""
CLI Orchestrator - interactive pipeline runner with HITL approval gates.
Phases: Profile → Bronze STTM [GATE] → Bronze Execution → Silver STTM [GATE] →
Silver Execution → Gold STTM [GATE] → Gold Execution → Report
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
from tabulate import tabulate

from core.config import ensure_dirs, LANDING_DIR
from core.state import PipelineState
from core.audit import new_run_id, AuditLogger

import agents.profiler as profiler
import agents.sttm_generator as sttm_gen
import agents.bronze_agent as bronze_agent
import agents.silver_agent as silver_agent
import agents.gold_agent as gold_agent
import agents.reporter as reporter


def banner(text: str) -> None:
    """Print a highlighted header line."""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")


def check_sttm_generation(sttm_path: str, layer: str) -> bool:
    """Check if STTM generation succeeded.
    
    Returns True if valid, False if failed (LLM error).
    Provides helpful guidance if LLM connection failed.
    """
    if not sttm_path or sttm_path == "":
        print(f"❌ {layer} STTM generation failed - LLM connection error.\n")
        print("To use the full LLM-powered pipeline, you need to:")
        print("1. Visit: https://github.com/settings/tokens")
        print("2. Click 'Generate new token (classic)' - no scopes needed")
        print("3. Copy the token (starts with 'ghp_')")
        print("4. Update your .env file: GITHUB_TOKEN=ghp_YOUR_TOKEN_HERE")
        print("5. Re-run the pipeline\n")
        print("Or use the demo.py script to see the full pipeline with pre-generated STTMs.\n")
        return False
    
    if not Path(sttm_path).exists():
        print(f"❌ {layer} STTM file not found: {sttm_path}\n")
        return False
    
    return True


def display_sttm(sttm_path: str, layer: str) -> None:
    """Display STTM table in formatted output."""
    sttm_df = pd.read_csv(sttm_path)
    print(f"\n{layer} STTM Preview ({len(sttm_df)} rows):")
    print(tabulate(sttm_df, headers="keys", tablefmt="rounded_outline", showindex=False))


def hitl_gate(layer: str, sttm_path: str) -> bool:
    """Human-in-the-loop approval gate.
    
    Displays STTM and prompts user to approve, edit, or abort.
    
    Args:
        layer: Layer name (Bronze, Silver, Gold)
        sttm_path: Path to the STTM CSV
        
    Returns:
        bool: True if approved, False if aborted
    """
    while True:
        display_sttm(sttm_path, layer)
        
        response = input("\n[HITL Gate] Review the transformations above.\n"
                        "[y]es / [e]dit then re-review / [n]o abort > ").strip().lower()
        
        if response == "y":
            print(f"✓ {layer} STTM approved. Proceeding...\n")
            return True
        
        elif response == "e":
            # Open in editor
            editor = os.getenv("EDITOR", "notepad" if sys.platform == "win32" else "nano")
            subprocess.run([editor, sttm_path])
            print("Reloading STTM after edit...\n")
            # Loop to re-display
        
        elif response == "n":
            print(f"✗ {layer} STTM rejected. Aborting pipeline.\n")
            return False
        
        else:
            print("Invalid response. Please enter y, e, or n.")


def run_pipeline(files: list[str], intent: str) -> PipelineState:
    """Execute the full medallion pipeline with HITL gates.
    
    Args:
        files: List of input CSV file paths
        intent: The business question
        
    Returns:
        PipelineState: Final state with all output paths
    """
    banner("IDAMP Pipeline - Starting")
    
    ensure_dirs()
    
    # Generate run id
    run_id = new_run_id()
    logger = AuditLogger(run_id)
    
    # Create pipeline state
    state = PipelineState(
        run_id=run_id,
        input_files=files,
        business_intent=intent
    )
    
    print(f"Run ID: {run_id}")
    print(f"Input files: {files}")
    print(f"Business intent: {intent}\n")
    
    # Copy input files to data/landing if needed
    landing_files = []
    for fp in files:
        src = Path(fp).resolve()
        dst = LANDING_DIR / src.name
        
        # Skip if already in landing
        if src == dst.resolve():
            landing_files.append(str(dst))
        else:
            # Copy file
            import shutil
            shutil.copy(src, dst)
            landing_files.append(str(dst))
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 1: Profile + Bronze STTM
    # ═══════════════════════════════════════════════════════════════════════════
    
    banner("Phase 1a: Profiling Raw Data")
    state.profile_path = profiler.profile(landing_files, run_id)
    print(f"✓ Profile: {state.profile_path}\n")
    
    banner("Phase 1b: Generating Bronze STTM (LLM Call 1/4)")
    state.bronze_sttm_path = sttm_gen.generate_bronze_sttm(
        state.profile_path, intent, run_id
    )
    print(f"✓ Bronze STTM: {state.bronze_sttm_path}\n")
    
    if not check_sttm_generation(state.bronze_sttm_path, "Bronze"):
        return state
    
    if not hitl_gate("Bronze", state.bronze_sttm_path):
        return state
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 2: Bronze Execution + Silver STTM
    # ═══════════════════════════════════════════════════════════════════════════
    
    banner("Phase 2a: Executing Bronze Transformation")
    state.bronze_paths = bronze_agent.run(landing_files, state.bronze_sttm_path, run_id)
    print(f"✓ Bronze files: {len(state.bronze_paths)} tables written\n")
    for bp in state.bronze_paths:
        print(f"  - {Path(bp).name}")
    print()
    
    banner("Phase 2b: Generating Silver STTM (LLM Call 2/4)")
    state.silver_sttm_path = sttm_gen.generate_silver_sttm(
        state.bronze_paths, state.bronze_sttm_path, intent, run_id
    )
    print(f"✓ Silver STTM: {state.silver_sttm_path}\n")
    
    if not check_sttm_generation(state.silver_sttm_path, "Silver"):
        return state
    
    if not hitl_gate("Silver", state.silver_sttm_path):
        return state
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 3: Silver Execution + Gold STTM
    # ═══════════════════════════════════════════════════════════════════════════
    
    banner("Phase 3a: Executing Silver Transformation")
    state.silver_paths = silver_agent.run(state.bronze_paths, state.silver_sttm_path, run_id)
    print(f"✓ Silver files: {len(state.silver_paths)} tables written\n")
    for sp in state.silver_paths:
        print(f"  - {Path(sp).name}")
    print()
    
    banner("Phase 3b: Generating Gold STTM (LLM Call 3/4)")
    state.gold_sttm_path = sttm_gen.generate_gold_sttm(
        state.silver_paths, state.silver_sttm_path, intent, run_id
    )
    print(f"✓ Gold STTM: {state.gold_sttm_path}\n")
    
    if not check_sttm_generation(state.gold_sttm_path, "Gold"):
        return state
    
    if not hitl_gate("Gold", state.gold_sttm_path):
        return state
    
    # ═══════════════════════════════════════════════════════════════════════════
    # PHASE 4: Gold Execution + Report
    # ═══════════════════════════════════════════════════════════════════════════
    
    banner("Phase 4a: Executing Gold Transformation")
    state.gold_paths = gold_agent.run(state.silver_paths, state.gold_sttm_path, intent, run_id)
    print(f"✓ Gold files: {len(state.gold_paths)} tables written\n")
    for gp in state.gold_paths:
        print(f"  - {Path(gp).name}")
    print()
    
    banner("Phase 4b: Generating HTML Report (LLM Call 4/4)")
    state.report_path = reporter.generate_report(state.gold_paths, intent, run_id)
    print(f"✓ Report: {state.report_path}\n")
    
    # ═══════════════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════════════
    
    banner("Pipeline Complete ✓")
    print(f"Run ID:        {run_id}")
    print(f"Report:        {state.report_path}")
    print(f"Audit Log:     audit_logs/{run_id}.jsonl")
    print("\nAll artifacts are timestamped with this run_id for traceability.\n")
    
    return state


def main():
    """Main entry point with CLI argument parsing."""
    parser = argparse.ArgumentParser(
        description="IDAMP - Intent-Driven Agentic Medallion Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py --files data/landing/sales_data.csv data/landing/products.csv --intent "What products sold most?"
  python cli.py --files *.csv --intent "Revenue by region"
        """
    )
    
    parser.add_argument(
        "--files",
        nargs="+",
        help="Paths to input CSV files"
    )
    parser.add_argument(
        "--intent",
        help="The business question to answer"
    )
    
    args = parser.parse_args()
    
    # Prompt for missing arguments
    if not args.files:
        print("Input CSV files:")
        files_input = input("  Enter file paths (space-separated): ").strip()
        args.files = files_input.split()
    
    if not args.intent:
        print("\nBusiness intent:")
        args.intent = input("  What question should the data answer? ").strip()
    
    if not args.files or not args.intent:
        print("Error: --files and --intent are required.")
        sys.exit(1)
    
    # Run the pipeline
    try:
        state = run_pipeline(args.files, args.intent)
    except Exception as e:
        print(f"\n❌ Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
