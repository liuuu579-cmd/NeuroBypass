"""Direct physical timing of the K20 literature methods, balanced against the routed model."""
from stage55_paper_v1 import RANK,EVO,SEEDS,policies,FIT,EV,DIR,history
from stage54_llama_runtime_v1 import *
import stage51_runtime_v1 as opt
import stage55_opt_v1 as other
MODES55=['evo','sleb','shortgpt','trio','shortened_plus','shortened']
def opt_runner():
    out=opt.start()
    other.verify()
    warm,sample=opt.inputs()
    assert sha(opt.BANK)==opt.PRO['bank_sha256']
    static=other.policies()
    seeds=[read(d/'search.json') for d in history.RUNS]
    r=min(seeds,key=lambda x:x['kl266'])
    static['evo']=r['skips266']
    model=opt.AutoModelForCausalLM.from_pretrained(opt.MODEL,local_files_only=True,torch_dtype=torch.float16,
              attn_implementation='sdpa').eval().requires_grad_(False)
    store=opt.Store(model)
    paths=store.routes
    def setup(mode):
        if mode=='trio':
            store.routes=paths;store.select('trio24')
        else:
            keep=sorted(set(range(40))-set(static[mode]))
            assert len(keep)==20
            store.routes=[None,keep];store.select('static20')
        assert len(model.model.decoder.layers)==20
    def request(mode,item,count):
        y=store.request(item,count)
        return dict(mode=mode,index=y['sample'],p=y['prompt_length'],seconds=y['seconds'],first=y['first'],
               digest=y['output_sha256'],kv=y['kv'],peak=y['peak'],switch=mode=='trio' and y['route']!=1)
    return out,warm,sample,static,r['seed'],setup,request,read(opt.DIRS['trio']/'fit.json')['checkpoint_sha256']
def llama_runner():
    out=Path(os.environ['NEUROBYPASS_RUN_DIR'])
    verify_run(FIT);verify_run(EV)
    d=start(0,1,out,False)
    rows=d['held'];rng=np.random.default_rng(540584)
    old={r['sample']:r['choices'][-1] for r in map(json.loads,(EV/'private_k20_scores.jsonl').open())}
    sample=[]
    for p in [64,128,256,512]:
        sample.extend(rng.choice([i for i,r in enumerate(rows) if r['p']==p],8,replace=False).tolist())
    rng.shuffle(sample)
    warm=next(i for i,r in enumerate(rows) if r['p']==512 and i not in sample)
    cfg=read(FIT/'k20_selection.json')
    f=FIT/'private_k20_compact.pt'
    assert sha(f)==cfg['compact']['checkpoint'] and sha(FIT/'k20_bank.json')==cfg['bank']
    weights=torch.load(f,map_location='cpu',weights_only=True)
    default=cfg['fallback']
    routes=[sorted(set(range(40))-set(m)) for m in masks_of(read(FIT/'k20_bank.json'))]
    union=sorted(set().union(*routes))
    static=policies(RANK,'rank')
    winners=policies(EVO,'evo')
    seed=min(SEEDS,key=lambda s:read(EVO/f'evo_{s}.json')['full_kl'])
    static['evo']=winners[f'evo{seed}']
    model=load_model()
    layers=list(model.model.layers)
    student=current=None
    def setup(mode):
        nonlocal student,current
        keep=routes[default] if mode=='trio' else sorted(set(range(40))-set(static[mode]))
        pool=union if mode=='trio' else keep
        for i,layer in enumerate(layers):layer.to('cuda' if i in pool else 'cpu')
        bind(model,layers,keep)
        assert len(keep)==20 and sum(int(next(l.parameters()).is_cuda) for l in layers)==len(pool)
        current=default
        student=None
        if mode=='trio':
            student=Compact(3).cuda().eval().requires_grad_(False)
            student.load_state_dict(weights)
        gc.collect();torch.cuda.empty_cache()
    def request(mode,i,n):
        nonlocal current
        r=rows[i];x=torch.tensor([r['ids'][:r['p']]],device='cuda')
        sync();torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        action=default
        if mode=='trio':
            action=int(vote(student(model.model.embed_tokens(x)).argmax(-1),default).item())
            if action!=current:
                bind(model,layers,routes[action])
                current=action
        z,c=step(model,x)
        toks=[z.argmax(-1,keepdim=True)]
        first=sync()
        for _ in range(n-1):
            z,c=step(model,toks[-1],c)
            toks.append(z.argmax(-1,keepdim=True))
        end=sync()
        peak=torch.cuda.max_memory_allocated()
        size=cache_size(c,20,x.size(1)+n-1)
        if mode=='trio':assert action==old[r['sample']]
        digest=hashlib.sha256(torch.cat(toks,1).cpu().numpy().tobytes()).hexdigest()
        return dict(index=i,p=r['p'],mode=mode,switch=action!=default,seconds=end-t,first=first-t,peak=peak,kv=size,digest=digest)
    return out,warm,sample,static,seed,setup,request,cfg['compact']['checkpoint']
@torch.inference_mode()
def main(name):
    assert name in ('opt','llama')
    out,warm,sample,masks,seed,setup,request,checkpoint=(opt_runner if name=='opt' else llama_runner)()
    records=[];checks={}
    for r in range(2):
        for mode in MODES55[::1-2*r]:
            setup(mode)
            request(mode,warm,8);request(mode,warm,8)
            for item in sample[::1-2*r]:
                z=request(mode,item,64)
                assert checks.setdefault((mode,z['index']),z['digest'])==z['digest']
                assert z['kv']==20*(z['p']+63)*5120*4
                records.append(dict(rep=r,**z))
            print(name,r,mode,sum(x['seconds'] for x in records[-32:]),flush=True)
    path=out/'private_timings.json'
    write(path,records)
    assert len(checks)==192 and len(records)==384
    index=sorted({(x['index'],x['p']) for x in records})
    assert len(index)==32
    rng=np.random.default_rng(550581)
    draws=np.column_stack([rng.choice([i for i,(_,p) in enumerate(index) if p==length],(5000,8)) for length in (64,128,256,512)])
    summary={};costs={}
    for mode in MODES55:
        sub=[x for x in records if x['mode']==mode]
        cost=np.array([np.mean([x['seconds'] for x in sub if x['index']==j]) for j,_ in index])
        costs[mode]=np.r_[cost.mean(),cost[draws].mean(1)]
        summary[mode]=dict(rate=float(64/cost.mean()),ttft_ms=float(1000*np.mean([x['first'] for x in sub])),
           peak_gib=max(x['peak'] for x in sub)/2**30,kv_peak_mib=max(x['kv'] for x in sub)/2**20,
           switches=sum(int(x['switch']) for x in sub)//2)
    for mode in MODES55:
        ratios=costs[mode]/costs['trio']
        summary[mode].update(trio_over_method=float(ratios[0]),ci95=np.quantile(ratios[1:],[.025,.975]).tolist())
    write(out/'speed.json',dict(model=name,device=torch.cuda.get_device_name(),summary=summary,
        masks=masks,seed=seed,dynamic_checkpoint=checkpoint,n_requests=32,repetitions=2,tokens=64,
        script=sha(__file__),timings=sha(path),verified_digests=len(checks)))
if __name__=='__main__':main(sys.argv[1])
