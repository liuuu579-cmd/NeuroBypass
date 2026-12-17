"""Matched single-GPU Llama 2 rollout test, including routing, route binding and KV generation."""
from stage54_llama_fit_v1 import *
import gc,json,hashlib
MODES=['full','static','trio']
SEED=540584
def sync():
    torch.cuda.synchronize()
    return time.perf_counter()
def bind(model,layers,route):
    model.model.layers=torch.nn.ModuleList(layers[i] for i in route)
    model.config.num_hidden_layers=len(route)
    for j,layer in enumerate(model.model.layers):layer.self_attn.layer_idx=j

def step(model,x,cache=None):
    y=model(input_ids=x,use_cache=True,past_key_values=cache,logits_to_keep=1)
    return y.logits[:,-1],y.past_key_values
def cache_size(c,n,length):
    assert len(c)==n
    assert all(c.get_seq_length(i)==length for i in range(n))
    size=sum(t.numel()*t.element_size() for i in range(n) for t in c[i][:2])
    assert size==n*length*5120*4
    return size

def check_cache(model,layers,routes,x):
    errs=[]
    for route in routes:
        bind(model,layers,route)
        z,cache=step(model,x)
        w=z.argmax(-1,keepdim=True)
        a,cache=step(model,w,cache)
        cache_size(cache,len(route),x.size(1)+1)
        b=model(input_ids=torch.cat((x,w),1),use_cache=False,logits_to_keep=1).logits[:,-1]
        kl=float((b.float().softmax(-1)*(b.float().log_softmax(-1)-a.float().log_softmax(-1))).sum())
        assert abs(kl)<.005
        errs.append(kl)
    return errs

@torch.inference_mode()
def run(fit):
    out=Path(os.environ['NEUROBYPASS_RUN_DIR'])
    verify_run(fit)
    record_sources(out)
    d=start(0,1,out,False)
    rows=d['held']
    rng=np.random.default_rng(SEED)
    sample=[]
    for p in [64,128,256,512]:
        sample.extend(rng.choice([i for i,r in enumerate(rows) if r['p']==p],8,replace=False).tolist())
    rng.shuffle(sample)
    warm=next(i for i,r in enumerate(rows) if r['p']==512 and i not in sample)
    cfg=read(fit/'k20_selection.json')
    f=fit/'private_k20_compact.pt'
    assert sha(f)==cfg['compact']['checkpoint'] and sha(fit/'k20_bank.json')==cfg['bank']
    weights=torch.load(f,map_location='cpu',weights_only=True)
    default=cfg['fallback']
    routes=[sorted(set(range(40))-set(m)) for m in masks_of(read(fit/'k20_bank.json'))]
    union=sorted(set().union(*routes))
    model=load_model()
    layers=list(model.model.layers)
    def prompt(i):
        return torch.tensor([rows[i]['ids'][:rows[i]['p']]],device='cuda')
    errs=check_cache(model,layers,routes,prompt(warm)[:,:128])
    print('cache',errs,flush=True)
    def request(i,n):
        nonlocal current
        x=prompt(i)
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
        size=cache_size(c,40 if mode=='full' else 20,x.size(1)+n-1)
        digest=hashlib.sha256(torch.cat(toks,1).cpu().numpy().tobytes()).hexdigest()
        return dict(index=i,p=rows[i]['p'],mode=mode,route=-1 if mode=='full' else action,
                    seconds=end-t,first=first-t,peak=peak,kv=size,digest=digest)
    records=[];outputs={};decisions={}
    for r in range(2):
        for mode in MODES[::1-2*r]:
            pool={'full':list(range(40)),'trio':union,'static':routes[default]}[mode]
            for i,layer in enumerate(layers):
                layer.to('cuda' if i in pool else 'cpu')
            assert sum(int(next(l.parameters()).is_cuda) for l in layers)==len(pool)
            bind(model,layers,pool if mode=='full' else routes[default])
            current=default
            student=None
            if mode=='trio':
                student=Compact(3).cuda().eval().requires_grad_(False)
                student.load_state_dict(weights)
            gc.collect();torch.cuda.empty_cache()
            request(warm,8);request(warm,8)
            for i in sample[::1-2*r]:
                a=request(i,64)
                assert outputs.setdefault((i,a['route']),a['digest'])==a['digest']
                assert decisions.setdefault((i,mode),a['route'])==a['route']
                records.append(dict(repetition=r,**a))
            print(r,mode,sum(a['seconds'] for a in records[-32:]),flush=True)
    f=out/'private_runtime.json'
    write(f,records)
    costs={};summary={}
    for mode in MODES:
        sub=[a for a in records if a['mode']==mode]
        costs[mode]=np.array([np.mean([a['seconds'] for a in sub if a['index']==i]) for i in sample])
        summary[mode]=dict(rate=64/costs[mode].mean(),ttft_ms=1000*np.mean([a['first'] for a in sub]),
                           allocated_gib=max(a['peak'] for a in sub)/2**30,kv_mib=max(a['kv'] for a in sub)/2**20)
    draws=np.column_stack([rng.choice([j for j,i in enumerate(sample) if rows[i]['p']==p],(5000,8)) for p in [64,128,256,512]])
    for mode in ('static','full'):
        ratio=costs[mode][draws].mean(1)/costs['trio'][draws].mean(1)
        summary[mode]['trio_over_this']=dict(ratio=costs[mode].mean()/costs['trio'].mean(),
                                             ci95=np.quantile(ratio,[.025,.975]).tolist())
    result=dict(seed=SEED,device=torch.cuda.get_device_name(),requests=32,repetitions=2,generated=64,
                switches=sum(decisions[i,'trio']!=default for i in sample),cache_kl=errs,union=union,
                checkpoint=cfg['compact']['checkpoint'],traces=sha(f),program=sha(__file__),summary=summary)
    write(out/'runtime.json',result)
    print(result)
if __name__=='__main__':run(Path(sys.argv[1]).resolve())
