"""#822: frozen source-level calls, shared baseline CPU scoring, hard deadline."""
import importlib.util, json, os, pathlib, platform, resource, signal, subprocess, sys, time
import xml.etree.ElementTree as ET
os.environ['OMP_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import torch as t
t.set_num_threads(1)
started=time.monotonic(); p=pathlib.Path('/content/g1-crossover.json')
old_sha='2582ec39947adb6cf737363a87e579e6903d3b28'
new_sha='d09b87a483107d9259193428953fcc8265c577f9'
rows=[dict(m=m,seed=seed,criterion=c,path=path,status='NOT_RUN') for m in (10000,100000,1000000)
      for seed in range(5) for c in ('A','I') for path in ('baseline_cpu','baseline_cuda','new_cuda')]
data=dict(status='BLOCKED',baseline_sha=old_sha,candidate_sha=new_sha,adapter_sha=os.environ['SAE_CANDIDATE_SHA'],
    device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']),rows=rows,comparisons=[],
    cuda_tests=dict(status='NOT_RUN'),environment=dict(python=platform.python_version(),torch=t.__version__,cuda=t.version.cuda,
        threads=t.get_num_threads(),interop_threads=t.get_num_interop_threads(),OMP=os.getenv('OMP_NUM_THREADS'),MKL=os.getenv('MKL_NUM_THREADS'),
        cpu=next(l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))))
def save(): p.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
def timeout(*_): raise TimeoutError('1500s science budget, with shutdown reserve')
def sync(device):
    if device=='cuda': t.cuda.synchronize()
def package(name,root):
    spec=importlib.util.spec_from_file_location(name,root/'src/torchoed/__init__.py',submodule_search_locations=[str(root/'src/torchoed')])
    module=importlib.util.module_from_spec(spec); sys.modules[name]=module; spec.loader.exec_module(module)
    return module
save(); current=None
signal.signal(signal.SIGALRM,timeout); signal.setitimer(signal.ITIMER_REAL,1490)
try:
    repo=pathlib.Path('/content/torchoed822')
    subprocess.run(['git','clone','--filter=blob:none','--no-checkout','-q','https://github.com/JohnnyZPiggy/TorchOED.git',str(repo)],check=True,timeout=120)
    roots={}
    for name,sha in [('old',old_sha),('new',new_sha)]:
        root=pathlib.Path('/content/torchoed822-'+name); roots[name]=root
        subprocess.run(['git','worktree','add','--detach','-q',str(root),sha],cwd=repo,check=True,timeout=90)
        data[name+'_checkout_sha']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip()
    old,new=package('baseline_torchoed',roots['old']),package('candidate_torchoed',roots['new'])
    spec=importlib.util.spec_from_file_location('baseline_ai_dense',roots['old']/'tools/bench_ai_rank_update.py')
    helper=importlib.util.module_from_spec(spec); spec.loader.exec_module(helper)
    env=dict(os.environ,PYTHONPATH=str(roots['new']/'src'))
    if importlib.util.find_spec('pytest') is None:
        repair=subprocess.run([sys.executable,'-m','pip','install','pytest'],capture_output=True,text=True,timeout=120)
        data['environment_repair']=dict(command='python -m pip install pytest',exit_code=repair.returncode,log=repair.stdout[-2000:]+repair.stderr[-2000:])
        repair.check_returncode()
    tests=subprocess.run([sys.executable,'-m','pytest','tests/test_approximate.py','-q','-k','cuda','--junitxml=/content/cuda-checks.xml'],
                         cwd=roots['new'],env=env,capture_output=True,text=True,timeout=max(1,1485-(time.monotonic()-started)))
    cases=list(ET.parse('/content/cuda-checks.xml').iter('testcase'))
    names={c.attrib['name'] for c in cases}
    required={'test_square_closed_forms[cuda]'}|{'test_partial_iteration_certificate_direction[cuda-'+str(k)+']' for k in range(3)}
    passed=tests.returncode==0 and required<=names and all(not list(c) for c in cases)
    data['cuda_tests']=dict(status='PASS' if passed else 'FAIL',returncode=tests.returncode,names=sorted(names),
        missing=sorted(required-names),stdout=tests.stdout,stderr=tests.stderr)
    save()
    if not passed: raise RuntimeError('Required existing CUDA parametrizations missing/skipped/failing; curve NOT_RUN')
    for m in (10000,100000,1000000):
        for seed in range(5):
            tick=time.perf_counter()
            X=2*t.rand(m,3,generator=t.Generator().manual_seed(seed),dtype=t.float64)-1
            x,y,z=X.unbind(1)
            F=t.stack((t.ones(m),x,y,z,x*y,x*z,y*z,x*x,y*y,z*z),1)
            w=F.new_full((m,),1/m); B=F.mT@F/m; generation=time.perf_counter()-tick
            tick=time.perf_counter(); Fgpu,wgpu,Bgpu=F.to('cuda'),w.to('cuda'),B.to('cuda'); sync('cuda')
            transfer=time.perf_counter()-tick
            for criterion in ('A','I'):
                C=t.eye(10,dtype=F.dtype) if criterion=='A' else t.linalg.cholesky(B)
                paths=('baseline_cpu','baseline_cuda','new_cuda') if seed%2==0 else ('baseline_cpu','new_cuda','baseline_cuda')
                completed={}
                for path in paths:
                    current=next(r for r in rows if (r['m'],r['seed'],r['criterion'],r['path'])==(m,seed,criterion,path))
                    current.update(status='RUNNING',generation_seconds=generation,transfer_seconds=transfer,load_before=os.getloadavg())
                    device='cpu' if path=='baseline_cpu' else 'cuda'
                    library=new if path=='new_cuda' else old
                    features,weights,moment=(F,w,B) if device=='cpu' else (Fgpu,wgpu,Bgpu)
                    kwargs=dict(max_iter=200,tol=1e-9,initial_weights=weights)
                    if criterion=='I': kwargs['B']=moment
                    sync(device)
                    if device=='cuda': t.cuda.reset_peak_memory_stats(); before=t.cuda.memory_allocated()
                    tick=time.perf_counter(); result=library.approximate_design(features,criterion,**kwargs); sync(device)
                    seconds=time.perf_counter()-tick
                    if device=='cuda': current['gpu_memory']=dict(before_bytes=before,peak_bytes=t.cuda.max_memory_allocated(),incremental_bytes=t.cuda.max_memory_allocated()-before)
                    returned=result['weights'].detach().cpu()
                    tick=time.perf_counter(); M=old.weighted_information(F,returned,max_elements=F.numel())
                    trace=-float(old.a_optimality(M) if criterion=='A' else old.i_optimality(M,B))
                    _,s,tau=helper.dense(F,returned,C); bound=float(tau/s.max())
                    current.update(status='PASS',seconds=seconds,scoring_seconds=time.perf_counter()-tick,positive_trace=trace,
                        fresh_bound=bound,returned_value=float(result['value']),returned_bound=result['efficiency_bound'],iterations=result['iterations'],
                        weight_sum=float(returned.sum()),weight_min=float(returned.min()),nonnegative=bool((returned>=0).all()),
                        process_wide_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
                    completed[path]=(trace,bound); del result,returned,M,s,tau; save()
                comparison=dict(m=m,seed=seed,criterion=criterion,status='PASS',errors={},failures=[])
                for k,name in enumerate(('positive_trace','fresh_bound')):
                    actual=t.tensor(completed['new_cuda'][k],dtype=t.float64); expected=t.tensor(completed['baseline_cuda'][k],dtype=t.float64)
                    comparison['errors'][name]=dict(absolute=float((actual-expected).abs()),relative=float((actual-expected).abs()/expected.abs()))
                    try: t.testing.assert_close(actual,expected,rtol=1e-10,atol=1e-10)
                    except AssertionError as exc: comparison['status']='FAIL'; comparison['failures'].append(str(exc))
                data['comparisons'].append(comparison); save()
    data['status']='PASS' if all(r['status']=='PASS' for r in rows+data['comparisons']) else 'FAIL'
except Exception as exc:
    data.update(status='TIMEOUT' if isinstance(exc,(TimeoutError,subprocess.TimeoutExpired)) else 'BLOCKED',error=repr(exc))
    if current is not None and current['status']=='RUNNING': current.update(status=data['status'],error=repr(exc))
finally:
    signal.setitimer(signal.ITIMER_REAL,0); data['science_seconds']=time.monotonic()-started; save()
