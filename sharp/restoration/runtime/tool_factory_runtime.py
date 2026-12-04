"""Filesystem-isolated process execution and the candidate inference interface.

The host verifier stays outside this environment. Candidate jobs can access
only explicitly mounted code, weights and inputs.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time


def authentication_mounts():
    """Mount only the credential file used by the configured Codex provider."""
    auth_home = Path(os.environ.get('CODEX_HOME', str(Path.home() / '.codex')))
    config_path = auth_home / 'config.toml'
    if not config_path.is_file():
        return []
    try:
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        config = tomllib.loads(config_path.read_text(encoding='utf-8'))
    except (ImportError, OSError, ValueError):
        return []
    provider = config.get('model_provider')
    auth = config.get('model_providers', {}).get(provider, {}).get('auth', {})
    command = auth.get('command')
    args = auth.get('args', [])
    if command != '/usr/bin/cat' or len(args) != 1:
        return []
    path = Path(args[0]).expanduser()
    if not path.is_absolute() or not path.is_file():
        return []
    return [(str(path.resolve()), str(path))]


def sandbox(workspace, mounts, command, gpu=None, codex=False):
    """Build an allowlist filesystem instead of exposing a read-only host root."""
    args = ['bwrap', '--die-with-parent', '--new-session', '--unshare-user',
            '--unshare-pid', '--unshare-ipc', '--unshare-uts', '--cap-drop', 'ALL']
    for directory in ('/usr', '/bin', '/sbin', '/lib', '/lib64'):
        if Path(directory).exists():
            args += ['--ro-bind', directory, directory]
    for path in ('/etc/ld.so.cache', '/etc/ssl', '/etc/resolv.conf', '/etc/hosts', '/etc/nsswitch.conf'):
        if Path(path).exists():
            args += ['--ro-bind', path, path]
    args += ['--proc', '/proc', '--dev', '/dev', '--tmpfs', '/tmp',
             '--dir', '/tmp/home', '--bind', str(workspace), '/work']
    # Mount only this Python environment, not its user's home directory.
    environment_root = Path(sys.executable).resolve().parent.parent
    args += ['--ro-bind', str(environment_root), str(environment_root)]
    args += ['--ro-bind', str(Path(__file__).resolve()), '/harness/runtime.py']
    rg_binary = shutil.which('rg')
    if rg_binary:
        rg_library = Path(rg_binary).parent.parent / 'lib' / 'libgcc_s.so.1'
        if rg_library.is_file():
            args += ['--dir', '/opt', '--dir', '/opt/hra-tools', '--dir', '/opt/lib',
                     '--ro-bind', rg_binary, '/opt/hra-tools/rg',
                     '--ro-bind', str(rg_library), '/opt/lib/libgcc_s.so.1']
    for source, target in mounts:
        args += ['--ro-bind', str(Path(source).resolve()), target]
    if not codex:
        args += ['--unshare-net']
    if gpu:
        for name in ('nvidiactl', 'nvidia-uvm', 'nvidia-uvm-tools', f'nvidia{gpu["index"]}'):
            path = Path('/dev') / name
            if path.exists():
                args += ['--dev-bind', str(path), str(path)]
    sandbox_path = f'{environment_root}/bin:/usr/bin:/bin'
    if rg_binary and rg_library.is_file():
        sandbox_path = f'/opt/hra-tools:{sandbox_path}'
    args += ['--chdir', '/work', '--clearenv',
             '--setenv', 'PATH', sandbox_path,
             '--setenv', 'HOME', '/tmp/home', '--setenv', 'TMPDIR', '/tmp',
             '--setenv', 'OMP_NUM_THREADS', '2', '--setenv', 'OPENBLAS_NUM_THREADS', '2',
             '--setenv', 'NUMPY_MADVISE_HUGEPAGE', '0',
             '--setenv', 'MKL_NUM_THREADS', '2', '--setenv', 'PYTHONUNBUFFERED', '1',
             '--setenv', 'PYTHONPATH', '/harness',
             '--setenv', 'CUDA_DEVICE_ORDER', 'PCI_BUS_ID',
             '--setenv', 'CUDA_VISIBLE_DEVICES', gpu['uuid'] if gpu else '']
    if gpu and gpu.get('memory_budget_mib'):
        args += ['--setenv', 'HRA_GPU_MEMORY_BUDGET_MIB', str(gpu['memory_budget_mib'])]
    if codex:
        for source, target in authentication_mounts():
            # Authentication is present only in the coding phase, not inference.
            args += ['--ro-bind', source, target]
        args += ['--setenv', 'CODEX_HOME', '/work/.codex-runtime']
        # Credentials remain opaque to the harness; only Codex reads its own auth.
        for name in ('HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'NO_PROXY'):
            if os.environ.get(name):
                args += ['--setenv', name, os.environ[name]]
    return args + ['--'] + list(command)


def restore_with_band_mask_compat(fn, image, wavelengths, valid, spatial):
    """Retry single-sample tools that expect an unbatched band mask."""
    try:
        return fn(image, wavelengths, valid, spatial)
    except RuntimeError as error:
        message = str(error)
        if (valid.ndim != 2 or valid.shape[0] != 1
                or 'size of tensor' not in message or 'must match' not in message):
            raise
        return fn(image, wavelengths, valid[0], spatial)


def execute(command, cwd, logfile, seconds, stop_path, request=None, extra_stop=None, gpu=None,
            phase_timeout=None):
    if gpu is not None:
        from .tool_factory_control import gpu_slot
        with gpu_slot(Path(stop_path).parent,Path(cwd)):
            return execute(command,cwd,logfile,seconds,stop_path,request,extra_stop,
                           phase_timeout=phase_timeout)
    """Enforce the global run deadline, stop signals and token accounting.

    seconds is retained for old callers; it no longer imposes a phase timeout.
    """
    started = time.monotonic()
    if (Path(stop_path).exists() or (Path(cwd) / 'STOP').exists()
            or extra_stop is not None and Path(extra_stop).exists()):
        return {'returncode': -signal.SIGTERM, 'reason': 'USER_STOPPED', 'elapsed_s': 0.}
    from .tool_factory_control import TokenMeter, deadline_reached
    control = Path(stop_path).parent / 'run_control.json'
    meter = TokenMeter(Path(stop_path).parent, Path(logfile)) if request and control.exists() else None
    with Path(logfile).open('ab') as log:
        from .tool_factory_control import identity, save, launching
        with launching(Path(stop_path).parent):
            process = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE if request else subprocess.DEVNULL,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            record = dict(pid=process.pid, pid_start_ticks=identity(process.pid),
                          status='RUNNING', command_kind='codex' if request else 'execution')
            save(Path(cwd) / 'process.json', record)
        if request:
            try:
                process.stdin.write(request.encode('utf-8'))
                process.stdin.close()
            except BrokenPipeError:
                pass
        reason = None
        try:
            while process.poll() is None:
                if meter and meter.poll():
                    reason = 'TOKEN_BUDGET_EXHAUSTED_OR_USAGE_UNAVAILABLE'
                    break
                if (Path(stop_path).exists() or (Path(cwd) / 'STOP').exists()
                        or extra_stop is not None and Path(extra_stop).exists()):
                    reason = 'USER_STOPPED'
                    break
                control = Path(stop_path).parent / 'run_control.json'
                if control.exists() and deadline_reached(json.loads(control.read_text())):
                    reason = 'RUN_DEADLINE_EXHAUSTED'
                    Path(stop_path).touch()
                    break
                if phase_timeout is not None and time.monotonic() - started >= phase_timeout:
                    reason = 'PHASE_TIMEOUT'
                    break
                time.sleep(.2)
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
            if reason is None and (process.returncode < 0 or 128 < process.returncode < 193):
                reason = 'EXTERNAL_TERMINATION_REQUIRES_REVIEW'
                Path(stop_path).touch()
            if meter:
                meter.poll(final=True)
                if meter.transient_error and reason is None:
                    reason = 'MODEL_SERVICE_TEMPORARILY_UNAVAILABLE'
            record.update(status='FINISHED', returncode=process.returncode, reason=reason)
            save(Path(cwd) / 'process.json', record)
    return {'returncode': process.returncode, 'reason': reason,
            'elapsed_s': time.monotonic() - started}


_FIT_STREAMS={}


def read_fit_batch(indices, device='cpu', path='/data/train.h5'):
    """Read arbitrary/duplicate Fit indices without h5py fancy-index pitfalls."""
    import h5py
    import numpy as np
    import torch
    indices = np.asarray(indices, dtype=np.int64).reshape(-1)
    unique, inverse = np.unique(indices, return_inverse=True)
    stat=Path(path).stat()
    identity=(os.getpid(),str(Path(path).resolve()),stat.st_ino,stat.st_mtime_ns)
    if identity not in _FIT_STREAMS:
        # Immutable Fit inputs can share one read-only handle per worker. Never
        # reuse an inherited HDF5 handle after fork or an atomically replaced file.
        if len(_FIT_STREAMS)>=4:_FIT_STREAMS.pop(next(iter(_FIT_STREAMS))).close()
        _FIT_STREAMS[identity]=h5py.File(path,'r')
    source=_FIT_STREAMS[identity]
    if source.attrs.get('training_preview_only',False):
        raise ValueError('This task uses full shared Train. Use read_shared_fit_batch, not the preview H5.')
    if not len(unique) or unique[0] < 0 or unique[-1] >= len(source['image']):
        raise IndexError('Fit batch indices outside the dataset')
    return tuple(torch.from_numpy(source[key][unique][inverse]).to(device) for key in
                 ('image', 'clean', 'wavelengths_nm', 'valid', 'spatial_valid'))


def read_shared_fit_batch(indices,device='cpu',epoch=0,address='/fit_stream/source.sock'):
    """Return a list of samples, preserving each sample's actual spectral B."""
    import io
    import socket
    import struct
    import numpy as np
    import torch
    indices=[int(i) for i in indices]
    # Bound each wire payload without imposing the service limit on callers.
    if len(indices)>8:
        return [sample for start in range(0,len(indices),8)
                for sample in read_shared_fit_batch(indices[start:start+8],device,epoch,address)]
    if not indices:
        return []
    request=json.dumps(dict(indices=indices,epoch=int(epoch))).encode()
    def receive(stream,length):
        chunks=[]
        while length:
            part=stream.recv(length)
            if not part:raise ConnectionError('Shared Fit service disconnected')
            chunks.append(part);length-=len(part)
        return b''.join(chunks)
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as stream:
        # The host owns STOP/deadline handling. Native raster reads can exceed
        # 120s; a client timeout discards valid work and creates repair loops.
        stream.settimeout(None)
        stream.connect(address)
        stream.sendall(struct.pack('!I',len(request))+request)
        status=receive(stream,1)
        length=struct.unpack('!Q',receive(stream,8))[0]
        if length>256*2**20:raise ValueError('Oversized shared Fit response')
        payload=receive(stream,length)
    if status!=b'\0':raise ValueError(payload.decode())
    with np.load(io.BytesIO(payload),allow_pickle=False) as data:
        metadata=json.loads(str(data['metadata_json']))
        return [dict(metadata=row,**{key:torch.from_numpy(data[str(i)+'_'+key].copy()).to(device)
            for key in ('image','clean','wavelengths_nm','valid','spatial_valid')}) for i,row in enumerate(metadata)]


def configure_gpu_budget(torch):
    # Resident jobs clear the host environment. Preserve the same allocation
    # policy inside the sealed tool, without changing numerical operations.
    os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE','0')
    import numpy as np
    setter=getattr(np.core.multiarray,'_set_madvise_hugepage',None)
    if setter is not None and os.environ['NUMPY_MADVISE_HUGEPAGE']=='0':
        setter(False)
    budget = int(os.environ.get('HRA_GPU_MEMORY_BUDGET_MIB', '0'))
    if budget:
        if not torch.cuda.is_available():
            raise RuntimeError('assigned GPU is unavailable; refusing silent CPU training')
        total = torch.cuda.get_device_properties(0).total_memory / 2**20
        torch.cuda.set_per_process_memory_fraction(min(1., max(256, budget - 512) / total), 0)


def safe_trilinear(value, size):
    """Keep mixed-precision 3D resize differentiable on older PyTorch kernels."""
    import torch
    import torch.nn.functional as F
    dtype = value.dtype
    source = value.float() if dtype in (torch.bfloat16, torch.float16) else value
    with torch.autocast(device_type=value.device.type, enabled=False):
        resized = F.interpolate(source, size=size, mode='trilinear', align_corners=False)
    return resized.to(dtype)


def cpu_rng_states(states):
    """RNG byte states must stay on CPU even after map_location='cuda'."""
    import torch
    result=[]
    for state in states:
        if not isinstance(state,torch.Tensor) or state.dtype!=torch.uint8:
            raise TypeError('Checkpoint CUDA RNG state must be a uint8 tensor')
        result.append(state.detach().cpu())
    return result


def train():
    """Observe updates without imposing a hidden per-task time budget."""
    import functools
    import runpy
    import threading
    import torch

    configure_gpu_budget(torch)
    original_rng_setter=torch.cuda.set_rng_state_all
    torch.cuda.set_rng_state_all=lambda states:original_rng_setter(cpu_rng_states(states))
    started = time.monotonic()
    state = {'optimizer_updates': 0, 'elapsed_s': 0., 'status': 'STARTING',
             'update_count_scope':'THIS_EXECUTION_ONLY', 'completion_is_not_convergence':True}
    optimizers={}
    last_update = [started]
    last_write = [0.]
    def save(status):
        state.update(status=status, elapsed_s=time.monotonic() - started)
        if torch.cuda.is_available():
            state['peak_reserved_mib'] = torch.cuda.max_memory_reserved() / 2**20
            state['peak_allocated_mib'] = torch.cuda.max_memory_allocated() / 2**20
        target = Path('/work/training_progress.json')
        temporary = target.with_suffix('.partial')
        temporary.write_text(json.dumps(state) + '\n')
        os.replace(temporary, target)
        last_write[0] = time.monotonic()
    def tracked(original):
        @functools.wraps(original)
        def step(self, *args, **kwargs):
            result = original(self, *args, **kwargs)
            state['optimizer_updates'] += 1
            last_update[0] = time.monotonic()
            if id(self) not in optimizers or last_update[0] - last_write[0] >= 5:
                params={id(p):p for group in self.param_groups for p in group['params']}
                optimizers[id(self)]=dict(
                    optimizer=type(self).__name__,parameter_elements=sum(p.numel() for p in params.values()),
                    trainable_parameter_elements=sum(p.numel() for p in params.values() if p.requires_grad),
                    parameter_elements_with_gradient=sum(p.numel() for p in params.values() if p.grad is not None),
                    learning_rates=[float(group['lr']) for group in self.param_groups])
                state['observed_optimizers']=list(optimizers.values())
                save('UPDATING')
            return result
        return step
    classes = {value for value in vars(torch.optim).values()
               if isinstance(value, type) and issubclass(value, torch.optim.Optimizer)}
    for cls in classes:
        if 'step' in cls.__dict__:
            cls.step = tracked(cls.step)
    save('STARTING')
    finished = threading.Event()
    def watchdog():
        while not finished.wait(15):
            if time.monotonic() - last_update[0] > 300 and state['status']!='WAITING_OR_LONG_STEP_REQUIRES_REVIEW':
                save('WAITING_OR_LONG_STEP_REQUIRES_REVIEW')
                print('HARNESS: no recent optimizer update; retaining trainer for host review (no task time limit).',flush=True)
    threading.Thread(target=watchdog, daemon=True).start()
    argv = sys.argv[2:]
    if not argv:
        raise ValueError('missing generated training entrypoint')
    sys.argv = argv
    sys.path.insert(0, str(Path(argv[0]).resolve().parent))
    try:
        runpy.run_path(argv[0], run_name='__main__')
        if not state['optimizer_updates']:
            raise RuntimeError('trainer exited without an optimizer update')
        save('COMPLETED')
    except BaseException:
        save('FAILED')
        raise
    finally:
        finished.set()
        torch.cuda.set_rng_state_all=original_rng_setter


def predict():
    """Run submitted model code where only label-free inputs are accessible."""
    import h5py
    import numpy as np
    import torch.nn.functional as F
    import torch

    parser = argparse.ArgumentParser()
    parser.add_argument('--module', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--second-module')
    parser.add_argument('--second-checkpoint')
    parser.add_argument('--composition', choices=('single', 'serial', 'blend'), default='single')
    parser.add_argument('--inputs', default='/data/validation_inputs.h5')
    parser.add_argument('--output', default='/work/predictions.h5')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--pad-multiple',type=int,default=1)
    args = parser.parse_args()
    if args.pad_multiple<1:raise ValueError('Positive padding multiple required')
    configure_gpu_budget(torch)
    torch.set_num_threads(2)
    cuda = args.device.startswith('cuda')
    if cuda:
        torch.cuda.set_device(args.device)
        torch.cuda.reset_peak_memory_stats(args.device)
    started = time.monotonic()

    def load(path, checkpoint, name):
        sys.path.insert(0, str(Path(path).resolve().parent))
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module.load_tool(checkpoint, args.device)
    restore = load(args.module, args.checkpoint, 'submitted_restoration_tool')
    second = load(args.second_module, args.second_checkpoint, 'second_restoration_tool') if args.second_module else None
    load_seconds = time.monotonic() - started
    times = []
    with h5py.File(args.inputs) as inputs, h5py.File(args.output, 'w') as outputs:
        if 'clean' in inputs:
            raise ValueError('candidate inference must never receive clean labels')
        outputs.create_dataset('image', inputs['image'].shape, dtype='float32',
                               chunks=(1, *inputs['image'].shape[1:]))
        outputs.create_dataset('key', data=inputs['key'].asstr()[:], dtype=h5py.string_dtype())
        for index in range(len(inputs['image'])):
            image, wavelengths, valid, spatial = [
                torch.from_numpy(np.asarray(inputs[name][index:index+1])).to(args.device)
                for name in ('image', 'wavelengths_nm', 'valid', 'spatial_valid')]
            # Dataset labels and true degradation types are not model inputs.
            if cuda:
                torch.cuda.synchronize(args.device)
            start = time.monotonic()
            height,width=image.shape[-2:]
            bottom,right=(-height)%args.pad_multiple,(-width)%args.pad_multiple
            padded=F.pad(image,(0,right,0,bottom),mode='reflect') if bottom or right else image
            padded_spatial=F.pad(spatial,(0,right,0,bottom),value=False) if bottom or right else spatial
            with torch.inference_mode():
                result = restore_with_band_mask_compat(restore, padded, wavelengths, valid, padded_spatial)
                if args.composition == 'serial':
                    result = restore_with_band_mask_compat(second, result, wavelengths, valid, padded_spatial)
                elif args.composition == 'blend':
                    other = restore_with_band_mask_compat(second, padded, wavelengths, valid, padded_spatial)
                    result = .5 * result + .5 * other
            if not torch.is_tensor(result) or result.shape!=padded.shape:
                raise ValueError('Padded inference changed output shape')
            result=result[...,:height,:width]
            if cuda:
                torch.cuda.synchronize(args.device)
            times.append(time.monotonic() - start)
            if not torch.is_tensor(result):
                raise ValueError('restore must return a tensor with the input NCHW shape')
            if result.shape != image.shape or not torch.isfinite(result).all():
                raise ValueError('non-finite prediction or changed native-band output shape')
            if not torch.equal(result[~valid[:, :, None, None].expand_as(result)],
                               image[~valid[:, :, None, None].expand_as(image)]):
                raise ValueError('invalid bands must be preserved')
            outputs['image'][index] = result[0].float().cpu().numpy()
        outputs.attrs['complete'] = True
    resources = {'states': len(times), 'model_load_s': load_seconds,
                 'mean_inference_s': float(np.mean(times)), 'p95_inference_s': float(np.quantile(times, .95)),
                 'peak_allocated_mib': torch.cuda.max_memory_allocated(args.device) / 2**20 if cuda else None,
                 'scope': 'complete supplied spatial region, excludes FR scoring',
                 'pad_multiple':args.pad_multiple,'resize':False,'internal_tiling_by_harness':False}
    Path('/work/resources.json').write_text(json.dumps(resources, indent=2) + '\n')


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'train':
        train()
    else:
        predict()
