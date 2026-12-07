"""Single W&B owner and explicit fit lifecycle; no training/reward changes."""
import ast


def finish_training_logging(tracker, exit_code=0):
    backend = tracker.logger.pop('wandb', None)
    if backend is None:
        return True
    try:
        backend.finish(exit_code=exit_code)
        return True
    except Exception as exc:
        print('W&B finalization failed; Pod JSONL remains authoritative:', type(exc).__name__, flush=True)
        return False


def patch_trainer_logging(source):
    if 'finish_training_logging(logger,' in source:
        raise ValueError('Trainer logging lifecycle already patched')
    tree=ast.parse(source)
    fits=[n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name=='fit']
    if len(fits)!=1:
        raise ValueError('Expected one native fit method')
    fit=fits[0]
    assignments=[n for n in fit.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='logger' for t in n.targets)]
    if len(assignments)!=1:
        raise ValueError('Expected native trainer-owned logger')
    lines=source.splitlines(keepends=True)
    start=assignments[0].end_lineno;end=fit.end_lineno
    indent=' '*(fit.col_offset+4)
    tail=lines[start:end]
    wrapped=[indent+'try:\n']+['    '+l if l.strip() else l for l in tail]
    if wrapped and not wrapped[-1].endswith('\n'):wrapped[-1]+='\n'
    wrapped += [indent+'finally:\n',indent+'    from humanlm_project.training_logging import finish_training_logging\n',indent+'    finish_training_logging(logger, exit_code=0 if __import__("sys").exc_info()[0] is None else 1)\n']
    result=''.join(lines[:start]+wrapped+lines[end:])
    compile(result,'<trainer-logging-lifecycle>','exec')
    return result