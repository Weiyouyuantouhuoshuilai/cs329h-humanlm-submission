"""RQ3 and shared RQ2 CPU acceptance; synthetic payloads only, no cloud calls."""
import importlib.util
import json
import sys
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests')]
PATTERNS = ['test_rq3.py', 'test_research_workflow.py', 'test_two_stage_prompt.py',
            'test_research_wiring.py', 'test_frozen_research_judge.py',
            'test_research_final_contracts.py', 'test_research_end_to_end.py']


def main():
    if not all(importlib.util.find_spec(name) for name in ('torch', 'torchdata')):
        import test_research_workflow
        cls = test_research_workflow.FreezeContracts
        name = 'test_cn_native_order_matches_and_too_small_full_horizon_is_blocked'
        setattr(cls, name, unittest.skip('Optional local torch/torchdata not installed; native sampler not executed')(getattr(cls, name)))
    suite = unittest.TestSuite(unittest.defaultTestLoader.discover(str(ROOT/'tests'), pattern=p) for p in PATTERNS)
    started = time.time()
    result = unittest.TextTestRunner(verbosity=1).run(suite)
    receipt = {'tests_run': result.testsRun, 'passed': result.testsRun-len(result.failures)-len(result.errors)-len(result.skipped),
               'failures': len(result.failures), 'errors': len(result.errors), 'skipped': len(result.skipped),
               'skip_reasons': [reason for _, reason in result.skipped], 'seconds': time.time()-started,
               'new_model_calls': 0, 'new_Judge_calls': 0, 'new_GPU_calls': 0,
               'real_training_validated': False, 'test_suites': PATTERNS}
    out = ROOT/'artifacts/rq3-local-acceptance.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2)+'\n')
    print(json.dumps(receipt))
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
