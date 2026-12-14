"""Shared input and output locations for the handoff builders."""

import os
from pathlib import Path


PROJECT = Path(__file__).resolve().parents[2]
FROZEN_LAYOUT = PROJECT / "Team_2-T1_课程项目数据与审查"
RAW_NAME = "WRDS数据_2004-2025"
AUDIT_RELATIVE = Path("Data Audit 2026-12-08") / "results"
PANEL_RELATIVE = Path("实验") / "01_月末底表" / "monthly_panel_base.csv"
DEFAULT_OUT = PROJECT / "results" / "handoff_rebuilt_v04"


RAW = Path(os.environ.get("TEAM2_HANDOFF_RAW", FROZEN_LAYOUT / RAW_NAME))
AUDIT = Path(os.environ.get("TEAM2_HANDOFF_AUDIT", FROZEN_LAYOUT / AUDIT_RELATIVE))
PANEL = Path(os.environ.get("TEAM2_HANDOFF_PANEL", FROZEN_LAYOUT / PANEL_RELATIVE))
OUTPUT = Path(os.environ.get("TEAM2_HANDOFF_OUTPUT", DEFAULT_OUT))
