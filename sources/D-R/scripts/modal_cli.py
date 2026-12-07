"""Run Modal CLI with project-local credentials only. Secret values never enter argv."""
import os
import sys
from pathlib import Path
from humanlm_project.credentials import project_environment
from humanlm_project.budget import Ledger

root = Path(__file__).resolve().parents[1]
env = project_environment(root, required=("MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"))
if len(sys.argv) > 1 and sys.argv[1] == "run":
    ledger = Ledger(root / "artifacts/budget.json")
    if not any(e["key"] == "storage-and-build-reserve" for e in ledger.snapshot()["entries"]):
        ledger.reserve_cost("storage-and-build-reserve", 2.0, "storage-build-network")
executable = root / ".venv/bin/modal"
os.execve(str(executable), [str(executable), *sys.argv[1:]], env)
