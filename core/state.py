"""
Pipeline state dataclass - carries all file paths between pipeline phases.
This is the shared baton passed through the medallion pipeline.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PipelineState:
    """Tracks all file paths and metadata through the medallion pipeline."""
    
    run_id: str                    # timestamp id for this run (e.g., "20260718_191117")
    input_files: list[str] = field(default_factory=list)  # paths to original CSV files
    business_intent: str = ""      # the user's business question
    
    # Phase 1: Profile
    profile_path: Optional[str] = None
    
    # Phase 1b: Bronze STTM (LLM call 1)
    bronze_sttm_path: Optional[str] = None
    
    # Phase 2: Bronze execution
    bronze_paths: list[str] = field(default_factory=list)
    
    # Phase 2b: Silver STTM (LLM call 2)
    silver_sttm_path: Optional[str] = None
    
    # Phase 3: Silver execution
    silver_paths: list[str] = field(default_factory=list)
    
    # Phase 3b: Gold STTM (LLM call 3)
    gold_sttm_path: Optional[str] = None
    
    # Phase 4: Gold execution
    gold_paths: list[str] = field(default_factory=list)
    
    # Phase 4b: Report (LLM call 4)
    report_path: Optional[str] = None
