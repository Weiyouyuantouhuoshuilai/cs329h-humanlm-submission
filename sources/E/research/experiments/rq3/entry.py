"""RQ3 v2 local preparation; no paid execution action."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'src'))
from humanlm_project.rq3.cli import main
if __name__=='__main__':main()
