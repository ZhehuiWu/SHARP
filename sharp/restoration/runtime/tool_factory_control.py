"""Persistent run limits and an emergency stop, independent of model decisions."""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
import uuid


DEFAULTS = dict(parallel=None, max_jobs=None, max_codex_calls=None, max_plan_calls=None,
                run_hours=None, max_total_tokens=None,
                plan_interval_s=1800, coding_interval_s=900, gpu_parallel=None)

# Conservative accounting estimates cannot establish an upstream token upper bound.
UNKNOWN_CALL_RESERVE = 1000000
MAX_UNKNOWN_CALLS = 3


def accounted_tokens(run):
    """Unknown-call reserves are estimates, never reported provider usage."""
    return run.get('total_tokens', 0) + sum(run.get('unreported_call_reservations', {}).values())


def model_block_reason(run, planner=False):
    marker=run.get('requested_delivery_first_marker')
    if planner and marker and not Path(marker).is_file():return 'REQUESTED_DELIVERY_BEFORE_ANOTHER_PAID_PLAN'
    if run.get('acceptance_error'):return 'ACCEPTANCE_HOST_ERROR_REQUIRES_REPAIR'
    if run.get('programs_only', False):return 'PROGRAMS_ONLY'
    if run.get('max_total_tokens') is not None and run.get('token_usage_unavailable'):
        return 'TOKEN_USAGE_UNAVAILABLE'
    if run.get('max_total_tokens') is not None and len(run.get('unreported_call_reservations', {})) >= MAX_UNKNOWN_CALLS:
        return 'TOKEN_USAGE_RECONCILIATION_REQUIRED'
    if run.get('max_total_tokens') is not None and accounted_tokens(run) >= run['max_total_tokens']:
        return 'TOKEN_BUDGET_RESERVED_OR_EXHAUSTED' if run.get('unreported_call_reservations') else 'CODEX_BUDGET_REACHED'
    if reached(run, 'codex_calls', 'max_codex_calls'):return 'CODEX_BUDGET_REACHED'
    if planner and reached(run, 'plan_calls', 'max_plan_calls'):return 'PLANNER_BUDGET_REACHED'
    return None


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    temporary = path.with_name(path.name + f'.{os.getpid()}.partial')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'run_control.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def research_direction(root):
    path = root / 'research_direction.json'
    if not path.exists():
        return dict(revision=0, enabled=False, text='')
    record = read(path)
    return {key: record[key] for key in ('revision', 'enabled', 'text', 'updated_utc')}


def set_research_direction(root, text=None, clear=False):
    """Persist operator priorities without starting a run or interrupting workers."""
    if not (root / 'config.json').is_file():
        raise ValueError('Initialize the factory before setting a direction')
    if clear == (text is not None):
        raise ValueError('Provide either direction text or clear')
    text = '' if clear else text.strip()
    if (not clear and not text) or len(text) > 2000:
        raise ValueError('Direction must contain 1..2000 characters')
    with locked(root):
        path = root / 'research_direction.json'
        previous = read(path) if path.exists() else {}
        record = dict(revision=previous.get('revision', 0) + 1, enabled=not clear,
                      text=text, updated_utc=datetime.now(timezone.utc).isoformat())
        save(path, dict(record, history=previous.get('history', []) + [record]))
    return record


def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (FileNotFoundError, ProcessLookupError):
        return None


@contextmanager
def launching(root, stopping=False):
    """Serialize process registration against the emergency stop."""
    with (root / 'launch.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        if not stopping and (root / 'STOP').exists():
            raise RuntimeError('USER_STOPPED')
        yield


def begin_run(root, limits=None, resume=False, programs_only=False):
    limits = dict(DEFAULTS, **(limits or {}))
    optional = ('max_jobs', 'max_codex_calls', 'max_plan_calls', 'parallel', 'gpu_parallel',
                'run_hours', 'max_total_tokens')
    intervals = ('plan_interval_s', 'coding_interval_s')
    if any((value is None and key not in optional) or
           (value is not None and (value < 0 or (value == 0 and key not in intervals) or not math.isfinite(value)))
           for key, value in limits.items()):
        raise ValueError('time, parallelism and token budget must be finite and positive')
    if limits['gpu_parallel'] is not None and limits['gpu_parallel'] <= 0:
        raise ValueError('gpu_parallel must be positive when specified')
    with locked(root):
        path = root / 'run_control.json'
        previous = read(path) if path.exists() else None
        if not resume and (root / 'STOP').exists():
            raise RuntimeError('Factory is stopped. Explicit --resume is required.')
        if previous and not resume:
            if previous['status'] != 'RUNNING' or deadline_reached(previous):
                raise RuntimeError('Run ended. Explicit --resume is required for a new run.')
            return previous
        if resume:
            # A new budget cannot be opened while any previous worker/call survives.
            paths = list((root / 'jobs').glob('*.json')) + [root / 'supervisor.json', root / 'host_repair_state.json']
            paths += list((root / 'rounds').glob('*/process.json'))
            paths += list((root / 'plans').glob('*/process.json'))
            paths += list((root / 'host_repairs').glob('*/process.json'))
            for item in paths:
                if item.exists():
                    record = read(item)
                    pid = record.get('pid', -1)
                    if _owned_process(record, root):
                        raise RuntimeError(f'Process {pid} is still active; run factory-stop first.')
        now = time.time()
        if previous:
            archive=root/'run_archives';archive.mkdir(exist_ok=True)
            path_previous=archive/(previous['run_id']+'.json')
            if not path_previous.exists():
                history=dict(previous)
                for name in ('agent_program_plan','run_schedule'):
                    source=root/(name+'.json')
                    if source.exists():history[name]=read(source)
                save(path_previous,history)
        result = dict(limits, run_id=uuid.uuid4().hex, status='RUNNING',
                      programs_only=programs_only,
                      started_utc=datetime.now(timezone.utc).isoformat(),
                      deadline_epoch=None if limits['run_hours'] is None else now + limits['run_hours'] * 3600,
                      jobs_started=0, codex_calls=0, plan_calls=0,
                      total_tokens=0, input_tokens=0, output_tokens=0,
                      cached_input_tokens=0, token_usage_events={})
        save(path, result)
        (root / 'STOP').unlink(missing_ok=True)
        return result


def authorize_manufacturing_window(root, hours=None, parallel=None, gpu_parallel=None):
    """Explicitly add a manufacturing window while preserving active programs."""
    if ((hours is not None and (not math.isfinite(hours) or hours<=0)) or
            (parallel is not None and parallel<=0) or
            (gpu_parallel is not None and gpu_parallel<=0)):
        raise ValueError('Positive finite window and concurrency limits required')
    with locked(root):
        run=allowance(root)
        if not run.get('programs_only') or run.get('active_codex_call') or run.get('active_codex_calls'):
            raise ValueError('Expected a program-only window without an active model call')
        # Keep the shared run identity, leases, workers and usage accounting intact.
        before=dict(run);now=time.time();window=uuid.uuid4().hex
        receipt=root/('manufacturing_authorization_'+window+'.json')
        save(receipt,dict(before=before,window_id=window,
            authorization='EXPLICIT_USER_MANUFACTURING_REQUEST',
            running_programs_preserved=True,usage_counters_preserved=True))
        run.update(programs_only=False,run_hours=hours,parallel=parallel,
            gpu_parallel=gpu_parallel,deadline_epoch=None if hours is None else now+hours*3600,
            manufacturing_window_id=window,manufacturing_started_epoch=now,
            manufacturing_started_utc=datetime.now(timezone.utc).isoformat(),
            authorization_receipt=str(receipt))
        save(root/'run_control.json',run)
        return run


def deadline_reached(record, key='deadline_epoch', now=None):
    deadline = record.get(key)
    return deadline is not None and (time.time() if now is None else now) >= deadline


def allowance(root):
    if (root / 'STOP').exists():
        raise RuntimeError('USER_STOPPED: explicit --resume required')
    path = root / 'run_control.json'
    if not path.exists():
        raise RuntimeError('No run authorization; start through harness.py')
    result = read(path)
    if result['status'] != 'RUNNING' or deadline_reached(result):
        raise RuntimeError('RUN_ENDED: explicit --resume required')
    return result


def claim_job(root):
    with locked(root):
        run = allowance(root)
        if reached(run, 'jobs_started', 'max_jobs'):
            raise RuntimeError('JOB_BUDGET_EXHAUSTED')
        run['jobs_started'] += 1
        save(root / 'run_control.json', run)
        return run['run_id']


def reached(run, counter, limit):
    return run.get(limit) is not None and run.get(counter, 0) >= run[limit]


def tokens_available(run):
    return (run.get('max_total_tokens') is None or (not run.get('token_usage_unavailable')
            and len(run.get('unreported_call_reservations', {})) < MAX_UNKNOWN_CALLS
            and accounted_tokens(run) < run['max_total_tokens']))


def model_available(run, planner=False):
    return model_block_reason(run, planner) is None


def capacity(run, active):
    slots = float('inf') if run.get('parallel') is None else max(0, run['parallel'] - active)
    if run.get('max_jobs') is not None:
        slots = min(slots, max(0, run['max_jobs'] - run['jobs_started']))
    return slots


def call_delay(run, role, now=None):
    now = time.time() if now is None else now
    failure = run.get('provider_failure', {})
    if role == 'repair':
        # Incident dedup bounds paid repairs. Do not let an infrastructure fix
        # queue behind every ordinary maker cooldown; service backoff remains.
        return max(0., failure.get('retry_after_epoch', 0) - now)
    if failure.get('role') == role:
        return max(0., failure['retry_after_epoch'] - now)
    interval = run.get('plan_interval_s' if role == 'planner' else 'coding_interval_s', 0)
    previous = run.get('last_plan_call_epoch' if role == 'planner' else 'last_coding_call_epoch', 0)
    return max(0., previous + interval - now,
               failure.get('retry_after_epoch', 0) - now)


@contextmanager
def gpu_slot(root, workspace):
    """Optionally limit GPU executions; otherwise use per-process leases."""
    directory=root/'gpu_slots';directory.mkdir(exist_ok=True)
    handle=None;phase_path=workspace/'phase.json'
    phase=read(phase_path) if phase_path.exists() else {}
    try:
        while handle is None:
            run=allowance(root)
            if (workspace/'STOP').exists():raise RuntimeError('USER_STOPPED')
            legacy=0
            for name,pid in run.get('legacy_gpu_workers',{}).items():
                path=root/'jobs'/(name+'.json')
                if path.exists():
                    job=read(path)
                    if job.get('pid')==pid and identity(pid) and job.get('status') in ('RUNNING','DISPATCHED'):
                        legacy+=1
            limit=run.get('gpu_parallel')
            if limit is None:
                indices=[os.getpid()*100000+threading.get_ident()]
                reserve=0
            else:
                total=max(0,limit-legacy)
                config=read(root/'config.json') if (root/'config.json').exists() else {}
                reserve=min(max(0,total-1),config.get('research_policy',{}).get('agent_program_gpu_reserve',0))
                job_path=root/'jobs'/(workspace.name+'.json')
                program=job_path.exists() and read(job_path).get('action',{}).get('action')=='program'
                indices=list(range(total-reserve,total))+list(range(total-reserve)) if program else list(range(total-reserve))
            for index in indices:
                stream=(directory/f'{index}.lock').open('a')
                try:
                    fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB);handle=stream;break
                except BlockingIOError:stream.close()
            if handle is None:
                save(phase_path,dict(phase='WAITING_FOR_GPU',next_phase=phase.get('phase')))
                time.sleep(1)
        save(phase_path,phase)
        yield
    finally:
        if handle is not None:handle.close()


def record_usage(root, event_id, usage):
    """Input already includes cache hits; output already includes reasoning."""
    names = ('input_tokens', 'output_tokens')
    if not isinstance(usage, dict) or any(type(usage.get(key)) is not int or usage[key] < 0 for key in names):
        raise ValueError('Codex did not report valid input/output token usage')
    with locked(root):
        run = read(root / 'run_control.json')
        events = run.setdefault('token_usage_events', {})
        if event_id in events:
            return run
        amount = usage['input_tokens'] + usage['output_tokens']
        events[event_id] = amount
        for key in names:
            run[key] = run.get(key, 0) + usage[key]
        cached = usage.get('cached_input_tokens', 0)
        run['cached_input_tokens'] = run.get('cached_input_tokens', 0) + (cached if type(cached) is int else 0)
        run.pop('provider_failure', None)
        run['total_tokens'] = run.get('total_tokens', 0) + amount
        save(root / 'run_control.json', run)
        return run


class TokenMeter:
    """Count reported usage; reserve bounded estimates for transient failed calls."""
    def __init__(self, root, logfile):
        self.root, self.logfile = root, logfile
        self.offset = logfile.stat().st_size if logfile.exists() else 0
        self.start_offset = self.offset
        self.reported = False
        self.transient_error = None
        self.failure_recorded = False

    def poll(self, final=False):
        with self.logfile.open('rb') as stream:
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line or (not line.endswith(b'\n') and not final):
                    break
                self.offset = stream.tell()
                try:
                    event = json.loads(line)
                except (ValueError, UnicodeDecodeError):
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get('type') in ('error', 'turn.failed'):
                    error = event.get('error', {})
                    message = event.get('message') or (error.get('message', '') if isinstance(error, dict) else str(error))
                    if any(term in message.lower() for term in
                           ('502 bad gateway', '503 service', '504 gateway', 'upstream service temporarily',
                            'stream disconnected', 'connection reset', 'connection timed out')):
                        self.transient_error = message[:800]
                    elif event.get('type') == 'turn.failed':
                        self.transient_error = None
                if event.get('type') == 'turn.completed':
                    try:
                        record_usage(self.root, f'{self.logfile.resolve()}:{self.offset}', event.get('usage'))
                        self.reported = True
                        self.transient_error = None
                    except ValueError:
                        self.block('INVALID_CODEX_USAGE')
        if final and self.transient_error:
            self.reserve_failed_call()
        elif final and not self.reported:
            self.block('CODEX_EXITED_WITHOUT_USAGE')
        return not tokens_available(read(self.root / 'run_control.json'))

    def block(self, reason):
        with locked(self.root):
            run = read(self.root / 'run_control.json')
            run['token_usage_unavailable'] = reason
            save(self.root / 'run_control.json', run)

    def reserve_failed_call(self):
        if self.failure_recorded:return
        with locked(self.root):
            run = read(self.root / 'run_control.json')
            key = f'{self.logfile.resolve()}:{self.start_offset}'
            reservations = run.setdefault('unreported_call_reservations', {})
            if key not in reservations:
                reservations[key] = UNKNOWN_CALL_RESERVE
                active = next((v for v in run.get('active_codex_calls', {}).values()
                               if v['workspace'] == str(self.logfile.parent)),
                              run.get('active_codex_call', {}))
                previous = run.get('provider_failure', {})
                count = previous.get('consecutive_failures', 0) + 1
                run['provider_failure'] = dict(role=active.get('role', 'planner'),
                    workspace=active.get('workspace'), message=self.transient_error,
                    consecutive_failures=count, retry_after_epoch=time.time() + min(900, 60 * 2 ** (count - 1)),
                    usage='UNKNOWN_RESERVED_ESTIMATE_NOT_REPORTED_TOKENS', reservation_tokens=UNKNOWN_CALL_RESERVE)
                save(self.root / 'run_control.json', run)
        self.failure_recorded = True


@contextmanager
def codex_call(root, workspace, role):
    """Register concurrent calls atomically; do not serialize their execution."""
    call_id = uuid.uuid4().hex
    while True:
        run = allowance(root)
        schedule_path = root / 'run_schedule.json'
        if role == 'maker' and schedule_path.exists():
            schedule = read(schedule_path)
            if schedule.get('run_id') == run['run_id'] and deadline_reached(schedule, 'manufacturing_cutoff_epoch'):
                raise RuntimeError('MANUFACTURING_WINDOW_CLOSED: preserve final Agent reporting reserve')
        if (workspace / 'STOP').exists():
            raise RuntimeError('USER_STOPPED')
        with locked(root):
            run = allowance(root)
            if (workspace / 'STOP').exists():
                raise RuntimeError('USER_STOPPED')
            if role == 'planner' and reached(run, 'plan_calls', 'max_plan_calls'):
                raise RuntimeError('PLANNER_BUDGET_EXHAUSTED')
            if not model_available(run, planner=role == 'planner'):
                raise RuntimeError('CODEX_CALL_BUDGET_EXHAUSTED_OR_TOKEN_USAGE_UNAVAILABLE')
            max_parallel = run.get('max_codex_parallel')
            repair_path = root / 'host_repair_state.json'
            repair = read(repair_path) if repair_path.exists() else {}
            repair_pending = (role != 'repair' and repair.get('status') in ('STARTING', 'RUNNING')
                and repair.get('pid_start_ticks') and identity(repair.get('pid', -1)) == repair['pid_start_ticks'])
            if repair_pending or max_parallel is not None and len(run.get('active_codex_calls', {})) >= max_parallel:
                # Keep GPU workers alive while a large-context Codex call
                # finishes. Release the ledger lock before waiting, so the
                # active call can finish and remove its own registration.
                pass
            elif call_delay(run, role) <= 0:
                now = time.time()
                run['codex_calls'] += 1
                run['plan_calls'] += int(role == 'planner')
                run['last_plan_call_epoch' if role == 'planner' else 'last_coding_call_epoch'] = now
                calls = run.setdefault('active_codex_calls', {})
                calls[call_id] = dict(role=role, workspace=str(workspace), started_epoch=now)
                if len(calls) == 1:
                    run['active_codex_call'] = calls[call_id]
                else:
                    run.pop('active_codex_call', None)
                save(root / 'run_control.json', run)
                with (root / 'codex_calls.jsonl').open('a') as log:
                    log.write(json.dumps(dict(run_id=run['run_id'], role=role,
                        call_id=call_id, workspace=str(workspace), time_epoch=now)) + '\n')
                break
        time.sleep(.5)
    try:
        yield
    finally:
        with locked(root):
            run = read(root / 'run_control.json')
            calls = run.get('active_codex_calls', {})
            calls.pop(call_id, None)
            if len(calls) == 1:
                run['active_codex_call'] = next(iter(calls.values()))
            else:
                run.pop('active_codex_call', None)
            save(root / 'run_control.json', run)


def _owned_process(record, root):
    pid = record.get('pid', -1)
    current = identity(pid)
    if not current:
        return False
    if record.get('pid_start_ticks'):
        return current == record['pid_start_ticks']
    # Legacy PID records require an exact factory command/root match.
    try:
        args = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        return (str(root).encode() in args and
                any(arg.endswith(b'/tool_factory.py') for arg in args) and
                any(arg in (b'_worker', b'_supervise') for arg in args))
    except (FileNotFoundError, ProcessLookupError):
        return False


def stop_all(root, reason='USER_STOPPED'):
    root.mkdir(parents=True, exist_ok=True)
    # Latch first: even a surviving supervisor cannot refill or clear this marker.
    (root / 'STOP').touch()
    with locked(root):
        path = root / 'run_control.json'
        if path.exists():
            run = read(path)
            run.update(status='STOPPED', stop_reason=reason)
            save(path, run)
    with launching(root, stopping=True):
        paths = [root / 'supervisor.json', root / 'host_repair_state.json'] + list((root / 'jobs').glob('*.json'))
        paths += list((root / 'rounds').glob('*/process.json'))
        paths += list((root / 'plans').glob('*/process.json'))
        paths += list((root / 'host_repairs').glob('*/process.json'))
        records = [read(path) for path in paths if path.exists()]
    targets = {record['pid']: record for record in records if _owned_process(record, root)}
    targets.pop(os.getpid(), None)
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for pid, record in targets.items():
            if _owned_process(record, root):
                try:
                    if os.getpgid(pid) == pid:
                        os.killpg(pid, sig)
                    else:
                        os.kill(pid, sig)
                except ProcessLookupError:
                    pass
        if sig == signal.SIGTERM and targets:
            until = time.monotonic() + 3
            while time.monotonic() < until and any(_owned_process(v, root) for v in targets.values()):
                time.sleep(.1)
    remaining = [pid for pid, record in targets.items() if _owned_process(record, root)]
    save(root / 'supervisor.json', dict(status='STOPPED', stop_reason=reason,
                                       remaining_pids=remaining))
    return dict(status='STOPPED' if not remaining else 'STOP_INCOMPLETE',
                signalled_pids=sorted(targets), remaining_pids=remaining,
                explicit_resume_required=True)
