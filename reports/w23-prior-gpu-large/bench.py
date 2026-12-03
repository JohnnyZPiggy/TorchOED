"""#865 frozen accepted-source shared-prior CPU/CUDA calls; bounded once-only trial."""
import json, os, pathlib, platform, resource, signal, subprocess, sys, time
os.environ['OMP_NUM_THREADS']=os.environ['MKL_NUM_THREADS']='1'
import torch as t
t.set_num_threads(1)
started=time.monotonic();p=pathlib.Path('/content/g1-crossover.json')
source='fc545c87995495374ea394ee9f4dd1ee4edeee5d'
rows=[dict(m=m,N=N,seed=seed,path=path,status='NOT_RUN') for m,N in [(10000,1024),(100000,1024)] for seed in range(5) for path in ['cpu','cuda']]
data=dict(status='RUNNING',source_sha=source,adapter_sha=os.environ['SAE_CANDIDATE_SHA'],rows=rows,comparisons=[],
 device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),environment=dict(python=platform.python_version(),torch=t.__version__,cuda=t.version.cuda,
 threads=t.get_num_threads(),interop_threads=t.get_num_interop_threads(),OMP=os.getenv('OMP_NUM_THREADS'),MKL=os.getenv('MKL_NUM_THREADS'),
 cpu=next(l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))))
def save():p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def timeout(*_):raise TimeoutError('3600s science budget, with shutdown reserve')
def sync(device):
 if device=='cuda':t.cuda.synchronize()
save();current=None;signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,3590)
try:
 repo=pathlib.Path('/content/torchoed865')
 subprocess.run(['git','clone','--filter=blob:none','--no-checkout','-q','https://github.com/JohnnyZPiggy/TorchOED.git',str(repo)],check=True,timeout=120)
 subprocess.run(['git','checkout','--detach','-q',source],cwd=repo,check=True,timeout=90)
 data['checkout_sha']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()
 sys.path.insert(0,str(repo/'src'))
 from torchoed import approximate_design,weighted_information,d_optimality
 def score(F,w):
  value=F.new_zeros(());s=F.new_zeros(F.shape[1])
  for X in F:
   M=weighted_information(X,w);H=t.linalg.inv(M)
   value+=d_optimality(M);s+=(X*(X@H)).sum(1)
  return float(value/len(F)),float(2/(s/len(F)).max())
 for m,N in [(10000,1024),(100000,1024)]:
  for seed in range(5):
   tick=time.perf_counter();g=t.Generator().manual_seed(seed)
   a=t.randn(N,generator=g,dtype=t.float64);b=.5+t.rand(N,generator=g,dtype=t.float64)
   x=t.linspace(-3,3,m,dtype=t.float64);prob=t.sigmoid(a[:,None]+b[:,None]*x)
   F=(prob*(1-prob)).sqrt()[...,None]*t.stack((t.ones_like(x),x),1)
   w=F.new_full((m,),1/m);generation=time.perf_counter()-tick
   tick=time.perf_counter();Fgpu,wgpu=F.cuda(),w.cuda();sync('cuda');transfer=time.perf_counter()-tick
   completed={}
   for device in (['cpu','cuda'] if seed%2==0 else ['cuda','cpu']):
    current=next(r for r in rows if (r['m'],r['N'],r['seed'],r['path'])==(m,N,seed,device))
    current.update(status='RUNNING',generation_seconds=generation,transfer_seconds=transfer,load_before=os.getloadavg());save()
    sync(device)
    if device=='cuda':t.cuda.reset_peak_memory_stats();before=t.cuda.memory_allocated()
    tick=time.perf_counter();result=approximate_design(F if device=='cpu' else Fgpu,'D',initial_weights=w if device=='cpu' else wgpu,max_iter=50,tol=1e-9,prior_batch_size=256);sync(device)
    seconds=time.perf_counter()-tick
    if device=='cuda':current['gpu_memory']=dict(before_bytes=before,peak_bytes=t.cuda.max_memory_allocated(),incremental_bytes=t.cuda.max_memory_allocated()-before)
    returned=result['weights'].detach().cpu();tick=time.perf_counter();value,beta=score(F,returned)
    current.update(status='PASS',seconds=seconds,scoring_seconds=time.perf_counter()-tick,fresh_value=value,fresh_bound=beta,
     returned_value=float(result['value']),returned_bound=result['efficiency_bound'],iterations=result['iterations'],weight_sum=float(returned.sum()),
     weight_min=float(returned.min()),nonnegative=bool((returned>=0).all()),process_wide_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    completed[device]=(value,beta);del result,returned;save()
   comparison=dict(m=m,N=N,seed=seed,status='PASS',errors={},failures=[])
   for k,name in enumerate(['value','bound']):
    actual=t.tensor(completed['cuda'][k],dtype=t.float64);expected=t.tensor(completed['cpu'][k],dtype=t.float64)
    comparison['errors'][name]=dict(absolute=float((actual-expected).abs()),relative=float((actual-expected).abs()/expected.abs()))
    try:t.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-10)
    except AssertionError as exc:comparison['status']='FAIL';comparison['failures'].append(str(exc))
   data['comparisons'].append(comparison);save()
 data['status']='PASS' if all(r['status']=='PASS' for r in rows+data['comparisons']) else 'FAIL'
except Exception as exc:
 data.update(status='TIMEOUT' if isinstance(exc,(TimeoutError,subprocess.TimeoutExpired)) else 'BLOCKED',error=repr(exc))
 if current is not None and current['status']=='RUNNING':current.update(status=data['status'],error=repr(exc))
finally:
 signal.setitimer(signal.ITIMER_REAL,0);data['science_seconds']=time.monotonic()-started;save()
