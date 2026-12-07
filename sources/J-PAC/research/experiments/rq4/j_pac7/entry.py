"""J-PAC-7's independent CLI."""
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(PROJECT), str(PROJECT / "src")]
from humanlm_project.identity_mode import set_identity_fix
# This family deliberately preserves frozen J-orig native identity semantics.
set_identity_fix(False)
from humanlm_project.rq4.j_pac7.launch import main

if __name__ == "__main__":
    main()
