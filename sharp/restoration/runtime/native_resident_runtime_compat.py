"""Versioned resident execution matching the factory's band-mask compatibility."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time


def atomic(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.partial')
    temp.write_text(json.dumps(value))
    temp.replace(path)


def serve(args):
    import h5py
    import numpy as np
    import torch
    from runtime import configure_gpu_budget,restore_with_band_mask_compat

    configure_gpu_budget(torch)
    torch.set_num_threads(2)
    sys.path.insert(0,str(Path(args.module).parent))
    definition=importlib.util.spec_from_file_location('sealed_resident_tool',args.module)
    module = importlib.util.module_from_spec(definition)
    sys.modules[definition.name] = module
    definition.loader.exec_module(module)

    tick = time.perf_counter()
    restore = module.load_tool(args.checkpoint, 'cuda:0')
    torch.cuda.synchronize()
    atomic('/work/server.ready.json',dict(model_load_s=time.perf_counter()-tick))
    done=set()
    while not Path('/work/server.finish').exists() and not Path('/work/STOP').exists():
        for request in sorted(Path('/work').glob('request_*.json')):
            if request.name in done:
                continue
            job = json.loads(request.read_text())
            number = job['number']
            output = Path('/work') / ('output_%06d.h5' % number)
            result=Path('/work')/('result_%06d.json'%number)
            try:
                inputs=Path('/work')/job['input_name']
                if inputs.parent!=Path('/work'):raise ValueError('Input escaped public workspace')
                with h5py.File(inputs) as stream:
                    if 'clean' in stream:raise ValueError('Clean labels must not enter inference')
                    x,w,v,s=[torch.as_tensor(stream[k][:],device='cuda:0') for k in
                        ('image','wavelengths_nm','valid','spatial_valid')]
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
                tick = time.perf_counter()
                with torch.inference_mode():
                    value = restore_with_band_mask_compat(restore, x, w, v, s)
                torch.cuda.synchronize()
                seconds = time.perf_counter() - tick
                if value.shape!=x.shape or not bool(torch.isfinite(value).all()):raise ValueError('Invalid restoration')
                resource=dict(status='MEASURED',inference_s=seconds,
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                    peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,
                    tool_calls=getattr(restore,'last_tool_calls',None),scope='RESIDENT_SYNCHRONIZED_RESTORATION_ONLY')
                array=value.float().cpu().numpy()
                temporary=output.with_suffix('.partial.h5')
                with h5py.File(temporary,'w') as stream:
                    stream.create_dataset('image', data=array, compression='lzf')
                    stream.attrs['complete'] = True
                temporary.replace(output)
                del x,w,v,s,value,array
            except Exception as error:
                resource=dict(status='EXECUTION_FAILED',error=repr(error))
            # Release workspace allocations before another resident tool acts.
            torch.cuda.empty_cache()
            atomic(result, resource)
            done.add(request.name)
        time.sleep(.02)


class ResidentTool:
    """Host handle. Tool source, weights and observed public inputs are sealed."""
    STARTUP_TIMEOUT_S = 120.
    REQUEST_TIMEOUT_S = 180.

    def __init__(self,root,tool,work,gpu,variant='original',spatial='full',spectral='overlap60',
                 control_root=None, resolve_path=Path):
        from .tool_mounts import artifact_relative, running, sealed_tool_mounts

        source = Path(__file__).parent
        from .tool_factory_runtime import execute,sandbox
        self.root,self.work,self.gpu=Path(root),Path(work),gpu
        self.control_root=Path(control_root) if control_root is not None else self.root
        self.work.mkdir(parents=True, exist_ok=True)
        self.number = 0
        self.result = None
        if not running(self.control_root) or (self.work/'STOP').exists():raise InterruptedError('Factory or workspace stopped')
        from .tool_factory_control import identity as process_identity
        prior=self.work/'process.json'
        if prior.exists():
            record=json.loads(prior.read_text())
            if record.get('status')=='RUNNING' and process_identity(record['pid'])==record.get('pid_start_ticks'):
                raise RuntimeError('A resident process already owns this workspace')
        for pattern in ('request_*.json','result_*.json','input_*.h5','output_*.h5'):
            for path in self.work.glob(pattern):path.unlink()
        workspace = Path(tool['workspace'])
        proposal = json.loads((workspace / 'proposal.json').read_text())
        checkpoint=str(Path(tool['checkpoint']).relative_to(workspace))
        original='/work/'+artifact_relative(workspace,proposal['inference_module'])
        atomic(self.work/'bridge_spec.json',dict(original_module=original,
            variant=variant,spatial=spatial,spectral=spectral))
        mounts=[(workspace,'/candidate'),(Path(__file__),'/harness/native_resident_runtime.py'),
            (source/'native_compact_bridge_compat.py','/harness/native_compact_bridge.py'),
            (source/'native_tool_bridge.py','/harness/native_tool_bridge.py')]
        mounts += [(workspace/name,'/work/'+name) for name in tool['code_sha256']]
        mounts.append((Path(tool['checkpoint']),'/work/'+checkpoint))
        mounts.extend(sealed_tool_mounts([(workspace,'/candidate')], resolve_path)[1:])
        # Anchor-phase mapping is a deliberate compatibility path for fixed
        # 60-band tools; it must pass through the bridge even on native-sized
        # spatial inputs.
        use_bridge = spatial != 'native' or spectral == 'anchor_phases160'
        module=original if not use_bridge else '/harness/native_compact_bridge.py'
        command=[sys.executable,'/harness/native_resident_runtime.py','--serve','--module',module,
            '--checkpoint','/candidate/'+checkpoint]
        for name in ['server.ready.json','server.finish']:(self.work/name).unlink(missing_ok=True)
        def run():
            try:self.result=execute(sandbox(self.work,mounts,command,gpu=gpu),self.work,self.work/'server.log',None,self.control_root/'STOP')
            except Exception as error:self.result=dict(returncode=1,error=repr(error))
        self.thread=threading.Thread(target=run,daemon=True);self.thread.start()
        deadline=time.monotonic()+self.STARTUP_TIMEOUT_S
        while not (self.work/'server.ready.json').exists():
            self.check();time.sleep(.1)
            if time.monotonic()>deadline:
                self.close()
                raise TimeoutError('Resident server startup timed out after %.1fs' % self.STARTUP_TIMEOUT_S)
        self.load_resources=json.loads((self.work/'server.ready.json').read_text())

    def check(self):
        from .tool_mounts import running

        if self.result is not None:raise RuntimeError('Resident server ended: '+str(self.result)+'; '+str(self.work/'server.log'))
        if not running(self.control_root):raise InterruptedError('Factory stopped')

    def predict(self,row):
        import h5py
        import numpy as np
        self.check();self.number+=1;number=self.number
        inputs=self.work/('input_%06d.h5'%number);tick=time.perf_counter()
        with h5py.File(inputs,'w') as stream:
            for k in ('image','wavelengths_nm','valid','spatial_valid'):
                stream.create_dataset(k,data=np.asarray(row[k])[None],compression='lzf')
            stream.attrs['clean_labels_included']=False
        # Reusing a worker directory after a clean shutdown must not read a
        # response from its previous lifetime.
        result=self.work/('result_%06d.json'%number);output=self.work/('output_%06d.h5'%number)
        result.unlink(missing_ok=True);output.unlink(missing_ok=True)
        atomic(self.work/('request_%06d.json'%number),dict(number=number,input_name=inputs.name))
        deadline=time.monotonic()+self.REQUEST_TIMEOUT_S
        while not result.exists():
            self.check();time.sleep(.02)
            if time.monotonic()>deadline:
                self.close()
                raise TimeoutError('Resident request timed out after %.1fs' % self.REQUEST_TIMEOUT_S)
        resource=json.loads(result.read_text())
        if resource['status']!='MEASURED':raise RuntimeError(str(resource)+'; '+str(self.work/'server.log'))
        with h5py.File(output) as stream:
            if not stream.attrs.get('complete'):raise ValueError('Incomplete resident output')
            value=stream['image'][0]
        resource['observed_request_wall_s']=time.perf_counter()-tick
        inputs.unlink();output.unlink()
        (self.work/('request_%06d.json'%number)).unlink();result.unlink()
        return value,resource

    def close(self):
        (self.work/'server.finish').touch();self.thread.join(timeout=20)
        if self.thread.is_alive():
            (self.work/'STOP').touch();self.thread.join(timeout=5)

    def __enter__(self):return self
    def __exit__(self,*args):self.close()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--serve',action='store_true')
    p.add_argument('--module',required=True);p.add_argument('--checkpoint',required=True)
    args=p.parse_args();serve(args)


if __name__=='__main__':main()
