"""Find the read-only tool files and external weights needed by inference."""
import json
from pathlib import Path
import time


def read(path):
    return json.loads(Path(path).read_text())


def sealed_tool_mounts(initial, resolve_path=Path):
    """Restore pinned dependencies without colliding historical coding aliases."""
    mounts, targets, visited = [], {}, set()
    pending = list(initial)
    while pending:
        source, target = pending.pop(0)
        source = Path(source).resolve()
        if not source.exists():
            raise ValueError('Missing sealed tool dependency: ' + str(source))
        if target in targets:
            if targets[target] != source:
                raise ValueError('Conflicting sealed dependency target: ' + target)
            continue
        targets[target] = source
        mounts.append((str(source), target))
        sealed = source / 'sealed_candidate.json'
        if not source.is_dir() or not sealed.is_file() or source in visited:
            continue
        visited.add(source)
        record = read(sealed)
        proposal = record.get('proposal', {})
        training_files = {Path(arg).name for arg in proposal.get('train_argv', [])
                          if isinstance(arg, str) and arg.endswith('.py')}
        runtime_source = '\n'.join(
            safe_artifact(source, name).read_text(errors='replace')
            for name in record['code_sha256']
            if Path(name).suffix == '.py' and Path(name).name not in training_files
            and not Path(name).name.startswith(('train', 'test')))
        for child_source, child_target in record.get('mounts', []):
            history = child_target.startswith('/attempts/') or child_target == '/parent'
            if (child_target.startswith(('/tools/', '/priors/', '/weights/')) or
                    (history and child_target in runtime_source)):
                pending.append((resolve_path(child_source), child_target))
    return mounts


def artifact_relative(workspace, name):
    path = Path(name)
    if path.is_absolute():
        try:
            path = path.relative_to('/work')
        except ValueError:
            raise ValueError('candidate artifact escaped its workspace')
    path = (workspace / path).resolve()
    try:
        return str(path.relative_to(workspace.resolve()))
    except ValueError:
        raise ValueError('candidate artifact escaped its workspace')


def safe_artifact(workspace, relative):
    path = workspace / artifact_relative(workspace, relative)
    if not path.is_file():
        raise ValueError('missing candidate artifact: ' + relative)
    return path


def running(root):
    control = json.loads((Path(root)/'run_control.json').read_text())
    return (control['status']=='RUNNING' and (control.get('deadline_epoch') is None or time.time()<control['deadline_epoch'])
            and not (Path(root)/'STOP').exists())


def check_live(root):
    if not running(root):
        raise InterruptedError("Restoration stopped")
