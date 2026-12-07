"""CPU boundary substitutes reused from the prior native gradient audit."""
import ast,copy,types
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[1]
class Cfg(dict):

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError:
            raise AttributeError(k)

class Batch:

    def __init__(self, b, nt=None, meta=None):
        self.batch = b
        self.non_tensor_batch = nt or {}
        self.meta_info = meta or {'global_steps': 37, 'temperature': 0.8, 'pad_token_id': 0}

    def __len__(self):
        return next(iter(self.batch.values())).shape[0]

    def select(self, batch_keys, non_tensor_batch_keys):
        return Batch({k: self.batch[k] for k in batch_keys}, {k: self.non_tensor_batch[k] for k in non_tensor_batch_keys}, self.meta_info.copy())

    def split(self, n):
        return [Batch({k: v[i:i + n] for k, v in self.batch.items()}, {k: v[i:i + n] for k, v in self.non_tensor_batch.items()}, self.meta_info.copy()) for i in range(0, len(self), n)]

    def to(self, *a):
        return self

def exec_functions(path, names, scope):
    tree = ast.parse(path.read_text())
    nodes = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node = copy.deepcopy(node)
            node.decorator_list = []
            node.returns = None
            for a in [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]:
                a.annotation = None
            if node.args.vararg:
                node.args.vararg.annotation = None
            if node.args.kwarg:
                node.args.kwarg.annotation = None
            nodes.append(node)
    assert {n.name for n in nodes} == set(names), (path, names)
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), 'exec'), scope)
    return {n.name: {'file': str(path.relative_to(ROOT)), 'first_line': n.lineno, 'last_line': n.end_lineno} for n in nodes}

def native_math(prefix):
    scope = {'torch': torch, 'np': np, 'defaultdict': defaultdict, 'AlgoConfig': type('UnrelatedAlgoConfig', (), {})}
    helper = {'torch': torch}
    refs = exec_functions(prefix / 'verl/utils/torch_functional.py', ['masked_sum', 'masked_mean'], helper)
    scope['verl_F'] = types.SimpleNamespace(masked_sum=helper['masked_sum'], masked_mean=helper['masked_mean'])
    refs.update(exec_functions(prefix / 'verl/trainer/ppo/core_algos.py', ['compute_grpo_outcome_advantage', 'agg_loss', 'compute_policy_loss_vanilla'], scope))
    scope.update(get_device_id=lambda: 'cpu', get_policy_loss_fn=lambda mode: scope['compute_policy_loss_vanilla'], append_to_dict=lambda d, x: [d.setdefault(k, []).append(v) for k, v in x.items()], DataProto=Batch)
    refs.update(exec_functions(prefix / 'verl/workers/actor/dp_actor.py', ['update_policy'], scope))
    return (scope, refs)
