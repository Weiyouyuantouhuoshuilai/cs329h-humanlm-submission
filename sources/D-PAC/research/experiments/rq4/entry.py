"""D-PAC v1.1 offline and authorized runtime entry."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from humanlm_project.rq4.launch import main

if __name__ == "__main__":
    raise SystemExit(main())
