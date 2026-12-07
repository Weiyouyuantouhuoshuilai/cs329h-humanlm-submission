from pathlib import Path
from humanlm_project.budget import Ledger
root=Path(__file__).resolve().parents[1]
ledger=Ledger(root/"artifacts/budget.json")
if not any(e["key"]=="storage-and-build-reserve" for e in ledger.snapshot()["entries"]):
    ledger.reserve_cost("storage-and-build-reserve",2.0,"storage-build-network")
print("Infrastructure reserve present; budget ledger retained.")
