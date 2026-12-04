"""#741 frozen FP32/TF32 multiplicative search; all certificates reverified float64."""
import datetime,hashlib,json,os,pathlib,platform,signal,subprocess,sys,time,traceback
import torch as t
t.set_num_threads(os.cpu_count());root=pathlib.Path('/content/torchoed741');source='0047dd42f2568a080030b283b0567316c8201a0f'
out=pathlib.Path('/content/fp32-results.json');started=time.monotonic()
rows=[dict(seed=seed,criterion=c,path=path,status='NOT_RUN') for seed in range(5) for c in ['D','A'] for path in ['fp64','fp32','tf32']]
data=dict(status='RUNNING',source_sha=source,adapter_sha=os.environ['SAE_CANDIDATE_SHA'],rows=rows,environment=dict(python=platform.python_version(),torch=t.__version__,cuda=t.version.cuda,threads=t.get_num_threads(),cpu=next(l.split(':',1)[1].strip() for l in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name'))),device_observed=json.loads(os.environ['SAE_DEVICE_OBSERVED']))
def save():
    raw=(json.dumps(data,indent=2,allow_nan=False)+'\n').encode();out.write_bytes(raw);pathlib.Path('/content/fp32-results.sha256').write_text(hashlib.sha256(raw).hexdigest())
def timeout(*_):raise TimeoutError('7200s declared science budget reached')
def clock():t.cuda.synchronize();return time.perf_counter()
signal.signal(signal.SIGALRM,timeout);signal.setitimer(signal.ITIMER_REAL,7200);current=None;save()
try:
    subprocess.run(['git','clone','--filter=blob:none','--no-checkout','-q','https://github.com/JohnnyZPiggy/TorchOED.git',str(root)],check=True,timeout=120)
    subprocess.run(['git','checkout','--detach','-q',source],cwd=root,check=True,timeout=90)
    data['checkout_sha']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip();sys.path.insert(0,str(root/'src'))
    from torchoed import approximate_design
    data.update(tf32_hardware=t.cuda.get_device_capability()[0]>=8,tf32_note='supported' if t.cuda.get_device_capability()[0]>=8 else 'no TF32 hardware')
    for seed in range(5):
        F=t.randn(100000,10,generator=t.Generator().manual_seed(seed),dtype=t.float64).to('cuda')
        for c in ['D','A']:
            baseline=None
            for path in ['fp64','fp32','tf32']:
                current=next(r for r in rows if (r['seed'],r['criterion'],r['path'])==(seed,c,path));current.update(status='RUNNING',started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
                try:
                    t.cuda.reset_peak_memory_stats();tick=clock()
                    if path=='fp64':
                        r=approximate_design(F,c,tol=1e-6);seconds=clock()-tick;baseline=seconds
                        current.update(search_seconds=seconds,reverification_seconds=0.,warm_finish_seconds=0.,efficiency_bound=r['efficiency_bound'],iterations=r['iterations'],total_over_fp64=1.)
                    else:
                        t.backends.cuda.matmul.allow_tf32=path=='tf32';F32=F.float();w=F32.new_full((len(F32),),1/len(F32))
                        for _ in range(2000):
                            M=F32.mT@(w[:,None]*F32);L=t.linalg.cholesky(M);H=t.cholesky_inverse(L)
                            if c=='D':score=(F32*(F32@H)).sum(1);w=w*score/10
                            else:
                                Y=F32@H;score=Y.square().sum(1);C=H.trace();w=w*(score/C).sqrt()
                            w=w/w.sum()
                        search=clock()-tick;tick=clock();w64=w.double();w64/=w64.sum()
                        verified=approximate_design(F,c,tol=1e-6,initial_weights=w64,max_iter=0);verify_seconds=clock()-tick;tick=clock()
                        final=approximate_design(F,c,tol=1e-6,initial_weights=w64);warm=clock()-tick
                        current.update(search_seconds=search,reverification_seconds=verify_seconds,warm_finish_seconds=warm,efficiency_bound=verified['efficiency_bound'],warm_efficiency_bound=final['efficiency_bound'],iterations=2000,extra_float64_iterations=final['iterations'],total_over_fp64=(search+warm)/baseline if baseline else None)
                    current.update(status='PASS',peak_gpu_bytes=t.cuda.max_memory_allocated());save()
                except TimeoutError:raise
                except Exception:current.update(status='BLOCKED',exception=traceback.format_exc());save()
    data['status']='PASS' if all(r['status']=='PASS' for r in rows) else 'BLOCKED'
except Exception:
    data.update(status='BLOCKED',exception=traceback.format_exc())
    if current is not None and current['status']=='RUNNING':current.update(status='BLOCKED',exception=data['exception'])
finally:
    signal.setitimer(signal.ITIMER_REAL,0);data['science_seconds']=time.monotonic()-started;save();pathlib.Path('/content/g1-driver.exit').write_text('0')
