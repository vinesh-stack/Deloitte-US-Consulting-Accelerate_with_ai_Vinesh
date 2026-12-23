"""
Audit logging module - append-only JSONL logger for pipeline activity.
One log file per run, named by a readable timestamp.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

from core.config import AUDIT_DIR


def new_run_id() -> str:
    """Generate a human-readable run id based on local time.
    
    Returns:
        str: Timestamp in format "YYYYMMDD_HHMMSS" (e.g., "20260718_191117")
    """
    return datetime.now().strftime("%Y%m%d_%H%M%S")


class AuditLogger:
    """Append-only JSONL logger for pipeline audit trail."""
    
    def __init__(self, run_id: str | None = None):
        """Initialize audit logger for a pipeline run.
        
        Args:
            run_id: The run id; if None, generates a new one
        """
        self.run_id = run_id or new_run_id()
        self.log_path = AUDIT_DIR / f"{self.run_id}.jsonl"
    
    def log(self, agent: str, action: str, **kwargs) -> None:
        """Append a JSON log entry to the audit trail.
        
        Args:
            agent: Name of the agent/component logging
            action: Description of the action performed
            **kwargs: Additional metadata to include in the log
        """
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "agent": agent,
            "action": action,
            **kwargs
        }
        
        # Append as a single JSON line
        with open(self.log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
    
    def get_logs(self) -> list[dict]:
        """Retrieve all logged entries for this run.
        
        Returns:
            list[dict]: List of log entries, or empty list if no logs exist
        """
        if not self.log_path.exists():
            return []
        
        entries = []
        with open(self.log_path, "r") as f:
            for line in f:
                line = line.strip()
                if line:
                    entries.append(json.loads(line))
        
        return entries
