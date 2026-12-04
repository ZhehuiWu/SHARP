"""Shared-GPU queue for image-shard inference and fine-tuning jobs.

Each task is a JSON object with ``id``, ``command`` (an argv list), and
``peak_memory_mib``.  The queue never kills or preempts an existing process;
it only starts a task when the selected GPU has the requested peak plus the
reserved headroom available.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time


def gpu_memory():
    output = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
        text=True)
    values = {}
    for line in output.splitlines():
        if not line.strip():
            continue
        index, free = line.split(',', 1)
        values[int(index.strip())] = int(float(free.strip()))
    return values


def load_tasks(path):
    tasks = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        task = json.loads(line)
        if not isinstance(task.get('command'), list) or not task['command']:
            raise ValueError('Each task needs a non-empty command list')
        if int(task.get('peak_memory_mib', 0)) <= 0:
            raise ValueError('Each task needs a positive peak_memory_mib')
        tasks.append(task)
    return tasks


def peer_reservations(output, proc_root=Path('/proc')):
    """Account for live sibling queues, including older queue implementations."""
    reserved = {}
    for process in proc_root.iterdir():
        if not process.name.isdigit():
            continue
        try:
            if process.stat().st_uid != os.getuid():
                continue
            command = [s.decode() for s in (process/'cmdline').read_bytes().split(b'\0') if s]
            if not any(Path(s).name == 'gpu_task_queue.py' for s in command) or '--output' not in command:
                continue
            queue = Path(command[command.index('--output')+1])
            if not queue.is_absolute():
                queue = (process/'cwd').resolve()/queue
            queue = queue.resolve()
            if queue == output.resolve():
                continue
        except (OSError, ValueError, IndexError, KeyError):
            continue
        for path in queue.glob('*/dispatch.json'):
            try:
                if (path.parent/'result.json').exists():
                    continue
                task = json.loads(path.read_text())
                child = proc_root/str(task['pid'])
                # A stale PID or a finished queue must not reserve a GPU forever.
                state = (child/'stat').read_text().rsplit(')',1)[1].split()
                if state[0] == 'Z' or int(state[1]) != int(process.name):
                    continue
                gpu = int(task['gpu'])
                reserved[gpu] = reserved.get(gpu,0)+int(task['peak_memory_mib'])
            except (OSError, ValueError, IndexError, KeyError):
                continue
    return reserved


def choose_task(pending,gpus,memory,own,peers,reserve_mib):
    """Preserve queue order among feasible jobs; a large head must not idle a GPU."""
    ordered=sorted(gpus,key=lambda gpu:memory.get(gpu,0),reverse=True)
    for index,task in enumerate(pending):
        need=int(task['peak_memory_mib'])+reserve_mib
        for gpu in ordered:
            available=memory.get(gpu,0)-own.get(gpu,0)-peers.get(gpu,0)
            if available>=need:return index,gpu
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpus', type=int, nargs='+', required=True)
    parser.add_argument('--max-workers', type=int, help='optional worker cap (default: no fixed limit)')
    parser.add_argument('--reserve-mib', type=int, default=0)
    parser.add_argument('--poll-s', type=float, default=10.)
    args = parser.parse_args()
    if args.max_workers is not None and args.max_workers < 1:
        parser.error('--max-workers must be positive when specified')
    if args.reserve_mib < 0:
        parser.error('--reserve-mib must be non-negative')
    tasks = load_tasks(args.tasks)
    args.output.mkdir(parents=True, exist_ok=True)
    lock_path = Path(__file__).resolve().parent/'output/gpu_task_queue.dispatch.lock'
    lock_path.parent.mkdir(exist_ok=True)
    dispatch_lock = lock_path.open('a')
    pending = list(tasks)
    worker_limit = args.max_workers or len(tasks)
    running = []
    results = []
    # Keep a conservative reservation for the declared peak of every task
    # already dispatched to a GPU.  This prevents a fast allocator from
    # launching another task before the first process reaches its peak.
    reserved_by_gpu = {gpu: 0 for gpu in args.gpus}

    while pending or running:
        memory = gpu_memory()
        while pending and len(running) < worker_limit:
            fcntl.flock(dispatch_lock, fcntl.LOCK_EX)
            memory = gpu_memory()
            peers = peer_reservations(args.output)
            selected=choose_task(pending,args.gpus,memory,reserved_by_gpu,peers,args.reserve_mib)
            if selected is None:
                fcntl.flock(dispatch_lock, fcntl.LOCK_UN)
                break
            index,chosen=selected
            task = pending.pop(index)
            need=int(task['peak_memory_mib'])+args.reserve_mib
            task_dir = args.output / str(task['id'])
            task_dir.mkdir(parents=True, exist_ok=True)
            log = (task_dir / 'run.log').open('a')
            env = os.environ.copy()
            # Avoid direct huge-page compaction on the shared, fragmented host.
            # This changes NumPy allocation policy, not numerical operators.
            env['NUMPY_MADVISE_HUGEPAGE'] = '0'
            env['CUDA_VISIBLE_DEVICES'] = str(chosen)
            env['SHARP_ASSIGNED_GPU'] = str(chosen)
            env['SHARP_GPU_RESERVE_MIB'] = str(args.reserve_mib)
            command = [str(value).replace('{gpu}', str(chosen)) for value in task['command']]
            process = subprocess.Popen(command, cwd=task.get('cwd'), env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            item = dict(task, command=command, gpu=chosen, pid=process.pid, started=time.time(), log=str(task_dir / 'run.log'),
                        reserved_mib=args.reserve_mib, cross_queue_reservations=True,
                        dispatch_rule='FIRST_FEASIBLE_TASK_WITH_RESERVED_HEADROOM',
                        numpy_madvise_hugepage=env['NUMPY_MADVISE_HUGEPAGE'])
            (task_dir / 'dispatch.json').write_text(json.dumps(item, indent=2) + '\n')
            running.append(dict(task=task, gpu=chosen, process=process, log=log, started=item['started']))
            reserved_by_gpu[chosen] = reserved_by_gpu.get(chosen, 0) + need
            fcntl.flock(dispatch_lock, fcntl.LOCK_UN)
            memory = gpu_memory()

        still = []
        for item in running:
            code = item['process'].poll()
            if code is None:
                still.append(item)
                continue
            item['log'].close()
            reserved_by_gpu[item['gpu']] = max(
                0, reserved_by_gpu.get(item['gpu'], 0)
                - int(item['task']['peak_memory_mib']) - args.reserve_mib)
            result = dict(item['task'], gpu=item['gpu'], pid=item['process'].pid,
                          returncode=code, elapsed_s=time.time() - item['started'])
            results.append(result)
            (args.output / str(item['task']['id']) / 'result.json').write_text(
                json.dumps(result, indent=2) + '\n')
        running = still
        if pending and not running:
            # A task may request more memory than any available GPU. Keep it
            # queued and recheck after another process or external workload changes.
            time.sleep(args.poll_s)
        elif pending or running:
            time.sleep(args.poll_s)
    dispatch_lock.close()
    (args.output / 'summary.json').write_text(json.dumps(
        {'tasks': len(tasks), 'completed': len(results), 'max_workers': worker_limit,
         'cross_queue_reservations': True,
         'reserve_mib': args.reserve_mib, 'gpus': args.gpus, 'results': results},
        indent=2) + '\n')
    raise SystemExit(0 if all(result['returncode'] == 0 for result in results) else 1)


if __name__ == '__main__':
    main()
