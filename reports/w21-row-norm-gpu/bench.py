"""Frozen same-input row-norm operation benchmark on a guarded Colab host."""
import json, os, pathlib, platform, resource, subprocess, time
import torch
torch.set_num_threads(1)
pin='e909a56265593b2b19e49378b11701f7529c0f58'; root='/content/row-norm-source'
subprocess.run(['git','clone','https://github.com/JohnnyZPiggy/TorchOED.git',root],check=True,capture_output=True)
subprocess.run(['git','-C',root,'checkout',pin],check=True,capture_output=True)
p=pathlib.Path('/content/g1-crossover.json'); start=time.monotonic()
old=lambda G:G.square().sum(1)
new=lambda G:torch.einsum('ij,ij->i',G,G)
data=dict(status='FAIL',source_sha=subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip(),adapter_sha=os.getenv('SAE_CANDIDATE_SHA'),device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),environment=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,threads=torch.get_num_threads(),cpu=next(l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),ram_bytes=os.sysconf('SC_PHYS_PAGES')*os.sysconf('SC_PAGE_SIZE')),oracle=[],rows=[])
def save():p.write_text(json.dumps(data,indent=2)+'\n')
def sync(dev):
    if dev=='cuda':torch.cuda.synchronize()
try:
    for dev in ('cpu','cuda'):
        G=torch.tensor([[1,2,-3],[-2,0,5],[0,0,0]],dtype=torch.float64,device=dev)
        for fn in (old,new):torch.testing.assert_close(fn(G),G.new_tensor([14,29,0]),rtol=0,atol=0)
        data['oracle'].append(dict(device=dev,status='PASS',values=[14,29,0]))
    for m in (10000,100000,1000000):
        for seed in range(5):
            cpu=torch.randn(m,10,dtype=torch.float64,generator=torch.Generator().manual_seed(seed))
            for dev in ('cpu','cuda'):
                if time.monotonic()-start>=900:raise TimeoutError('science budget900s')
                G=cpu if dev=='cpu' else cpu.to('cuda'); a,b=old(G),new(G)
                torch.testing.assert_close(b,a,rtol=1e-12,atol=1e-12)
                row=dict(m=m,seed=seed,device=dev,status='PASS',load_before=os.getloadavg(),max_abs_error=float((a-b).abs().max()),max_relative_error=float(((a-b).abs()/a.abs().clamp_min(1e-300)).max()),old_seconds=[],new_seconds=[],gpu_memory=[])
                for _ in range(2):old(G);new(G)
                for repeat in range(5):
                    for name,fn in (('old',old),('new',new)):
                        sync(dev)
                        if dev=='cuda':torch.cuda.reset_peak_memory_stats(); before=torch.cuda.memory_allocated()
                        tick=time.perf_counter(); result=fn(G);sync(dev);row[name+'_seconds'].append(time.perf_counter()-tick)
                        if dev=='cuda':row['gpu_memory'].append(dict(operation=name,before_bytes=before,peak_bytes=torch.cuda.max_memory_allocated(),incremental_bytes=torch.cuda.max_memory_allocated()-before))
                row['paired_old_over_new']=[a/b for a,b in zip(row['old_seconds'],row['new_seconds'])]
                row['process_wide_peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
                data['rows'].append(row);save()
    data['status']='PASS'
finally:
    data['science_seconds']=time.monotonic()-start;save()
