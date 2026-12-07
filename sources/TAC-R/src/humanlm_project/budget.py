import fcntl
import math
import time
from pathlib import Path
from .io import read_json, write_json

class BudgetExceeded(RuntimeError):
    pass

class Ledger:
    """Single-host durable reservations. Unknown/failed attempts retain full reservation."""
    def __init__(self, path, limit=25.0, reserve=3.0, max_entries=None, strict_limit=False):
        self.path = Path(path)
        self.limit, self.reserve = limit, reserve
        self.max_entries=max_entries
        self.strict_limit=strict_limit
    def _locked(self, fn):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            data = read_json(self.path) if self.path.exists() else {"entries": [], "limit_usd": self.limit}
            if self.strict_limit and data.get("limit_usd") != self.limit:
                raise BudgetExceeded("Shared ledger cap mismatch; reconcile before spending")
            result = fn(data)
            write_json(self.path, data)
            return result
    def reserve_cost(self, key, amount, kind):
        if not math.isfinite(amount) or amount < 0:
            raise ValueError("Negative reservation")
        def update(data):
            if self.max_entries is not None and len(data["entries"])>=self.max_entries:
                raise BudgetExceeded("API attempt cap reached; reservations are never reset on resume")
            if any(x["key"] == key for x in data["entries"]):
                raise ValueError("Duplicate reservation")
            committed = sum(x["actual_usd"] if x.get("actual_usd") is not None else x["reserved_usd"] for x in data["entries"])
            if committed + amount + self.reserve > self.limit:
                raise BudgetExceeded(f"Budget would exceed USD {self.limit}: committed={committed:.4f}, request={amount:.4f}, reserve={self.reserve}")
            data["entries"].append({"key": key, "kind": kind, "reserved_usd": amount, "actual_usd": None, "time": time.time()})
        self._locked(update)
    def settle(self, key, actual):
        def update(data):
            item = next(x for x in data["entries"] if x["key"] == key)
            if not math.isfinite(actual) or actual < 0 or actual > item["reserved_usd"] + 1e-8:
                raise BudgetExceeded("Actual cost outside reserved range; stop and reconcile")
            item["actual_usd"] = actual
        self._locked(update)
    def snapshot(self):
        return self._locked(lambda data: dict(data))


def api_ledger(out):
    """Shared research ledger when explicitly configured; historical default retained."""
    import os, math
    shared=os.environ.get("HUMANLM_API_LEDGER")
    if shared:
        cap=float(os.environ["HUMANLM_GLOBAL_API_CAP"])
        if not math.isfinite(cap) or cap<=0:raise ValueError("Explicit finite global API cap required")
        maximum=int(os.environ["HUMANLM_GLOBAL_API_MAX_REQUESTS"])
        if maximum<=0:raise ValueError("Explicit global API request ceiling required")
        return Ledger(shared,limit=cap,reserve=0,max_entries=maximum,strict_limit=True)
    return Ledger(Path(out)/"api_budget.json",limit=float(os.environ["HUMANLM_API_CAP"]),reserve=0,
                  max_entries=int(os.environ.get("HUMANLM_API_MAX_REQUESTS","0")) or None)
