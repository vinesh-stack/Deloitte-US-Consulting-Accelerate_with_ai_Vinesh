"""
Core configuration module for IDAMP pipeline.
Loads environment variables, defines all path constants, and ensures directories exist.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env at import time
load_dotenv()

# Base directory (project root)
BASE_DIR = Path(__file__).parent.parent

# Path constants for data layers
LANDING_DIR = BASE_DIR / "data" / "landing"
PROFILES_DIR = BASE_DIR / "data" / "profiles"
STTM_DIR = BASE_DIR / "data" / "sttm"
BRONZE_DIR = BASE_DIR / "data" / "bronze_layer"
SILVER_DIR = BASE_DIR / "data" / "silver_layer"
GOLD_DIR = BASE_DIR / "data" / "gold_layer"
TRACES_DIR = BASE_DIR / "data" / "traces"
REPORTS_DIR = BASE_DIR / "reports"
AUDIT_DIR = BASE_DIR / "audit_logs"

# GitHub Models configuration (OpenAI-compatible, free with a GitHub PAT)
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
GITHUB_BASE_URL = os.getenv("GITHUB_BASE_URL", "https://models.github.ai/inference")
GITHUB_MODEL = os.getenv("GITHUB_MODEL", "gpt-4.1-mini")

# Normalize model name to include publisher prefix if needed
if "/" not in GITHUB_MODEL:
    GITHUB_MODEL = f"openai/{GITHUB_MODEL}"

# Groq configuration (high-speed LLM API)
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# LLM provider
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "github").strip().lower()


def ensure_dirs() -> None:
    """Create all required directories with parents=True, exist_ok=True."""
    for dir_path in [LANDING_DIR, PROFILES_DIR, STTM_DIR, BRONZE_DIR, SILVER_DIR, 
                     GOLD_DIR, TRACES_DIR, REPORTS_DIR, AUDIT_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
