"""Stage57 OPT-6.7B K7. Adapted from the Stage54 search. No task labels."""
from stage54_llama_core_v1 import (ROOT,read,write,sha,Path,np,os,torch,dist,itertools,time,datetime,
     complementary_indices,pin_threads,batches,reduced)
from full_context_data_v1 import Records
from contextlib import contextmanager
from transformers import AutoModelForCausalLM
BASE=Path.home()/'opt-6.7b'
TRAIN=ROOT/'runs/stage19_parallel_20261112_03_codebook'
KS=(7,)
def training():
    cfg=read(TRAIN/'protocol.json')
    source=Records(cfg['data_run'])
    tr=cfg['train_ids'];dev=cfg['selection_ids']
    all_ids=[r['sample'] for r in source.rows if r['split']=='train']
    assert len(all_ids)==800 and len(tr)==256 and len(dev)==32 and set(tr)<=set(all_ids) and not set(dev)&set(all_ids)
    rows={}
    for i in all_ids+dev:
        ids,p=source[i]
        assert len(ids)==p+32
        rows[i]=dict(ids=ids.tolist(),p=p)
    eligible=[i for i in tr if rows[i]['p']>=128]
    calib=np.random.default_rng(570579).choice(eligible,48,replace=False).tolist()
    return dict(train=rows,train_ids=tr,selection_ids=dev,calib=calib)

def init(rank,world,out):
    cpus=list(map(int,os.environ['NEUROBYPASS_CPU_IDS'].split(',')))
    assert len(cpus)==64*world//6 and world==int(os.environ['NEUROBYPASS_GPU_COUNT'])
    pin_threads(cpus[10*rank:10*(rank+1)])
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
def start(rank,world,out):
    init(rank,world,out)
    dist.init_process_group('gloo',init_method=(out/'private_rendezvous').as_uri(),rank=rank,world_size=world,
                            timeout=datetime.timedelta(minutes=45))
    return training()
def launch(worker,*args):
    out=Path(os.environ['NEUROBYPASS_RUN_DIR'])
    world=int(os.environ['NEUROBYPASS_GPU_COUNT'])
    for item in ['vocab.json','merges.txt']:
        assert sha(BASE/item)==sha(Path.home()/'opt-13b'/item)
    write(out/'source.json',dict(program=sha(__file__),config=sha(BASE/'config.json'),train=sha(TRAIN/'protocol.json'),
        protocol=sha(ROOT/'analysis/STAGE57_PROTOCOL_20261218.zh-CN.md'),model='facebook/opt-6.7b',world=world))
    torch.multiprocessing.spawn(worker,nprocs=world,args=(world,out,*args))
    write(out/'complete.json',dict(passed=True,world=world))

def load_model():
    model=AutoModelForCausalLM.from_pretrained(BASE,local_files_only=True,torch_dtype=torch.float16,
                              attn_implementation='sdpa').eval().requires_grad_(False).cuda()
    assert len(model.model.decoder.layers)==32 and model.config.hidden_size==4096
    return model

@contextmanager
def active(model,skip):
    dec=model.model.decoder
    saved=dec.layers
    assert len(saved)==32 and len(skip)==len(set(skip)) and all(2<=j<32 for j in skip)
    try:
        if skip:dec.layers=torch.nn.ModuleList(m for j,m in enumerate(saved) if j not in skip)
        assert len(dec.layers)==32-len(skip)
        yield
    finally:dec.layers=saved
def logp(model,x,p,mask):
    with active(model,mask):
        h=model.model(input_ids=x[:,:-1],use_cache=False,return_dict=True).last_hidden_state
        return model.lm_head(h[:,p-1:]).float().log_softmax(-1)
def masks_of(bank):
    masks=[r['skips'] for r in bank['routes']]
    assert len(set(map(tuple,masks)))==8 and all(len(set(m))==len(m)==7 and min(m)>=2 and max(m)<32 for m in masks)
    return masks
def score(model,x,p,mask,teacher):
    y=logp(model,x,p,mask)
    kl=(teacher.exp()*(teacher-y)).sum(-1).double().mean(1)
    nll=-y.gather(-1,x[:,p:,None]).squeeze(-1).double().mean(1)
    return torch.stack((kl,nll),-1)

def check(model,records,n=32):
    row=records[0];p=row['p']
    x=torch.tensor([row['ids']],device='cuda')
    full=model(input_ids=x[:,:-1],use_cache=False).logits[:,-n:].float().log_softmax(-1)
    ref=logp(model,x,p,[])
    assert (ref-full).abs().mean()<.01 and full.isfinite().all()
    assert score(model,x,p,[],ref).abs()[0,0]<1.e-6
    print('HF sanity: mean absolute logp difference',float((ref-full).abs().mean()),flush=True)
def shard_docs(model,records,masks,n=32):
    """All paths for each local row. Gloo reduction concatenates disjoint rows."""
    rank=dist.get_rank();world=dist.get_world_size()
    local=records[rank::world]
    z=torch.zeros((len(records),len(masks),2),dtype=torch.float64,device='cuda')
    for ix,x,p in batches(local,n):
        ref=logp(model,x,p,[])
        vals=torch.stack([score(model,x,p,m,ref) for m in masks],1)
        z[[rank+world*i for i in ix]]=vals
    return reduced(z)
def pairs(base):
    return [(a,b) for a in sorted(base) for b in range(2,32) if b not in base]
def exchange(base,*swaps):
    keep,skip=map(set,zip(*swaps))
    ans=tuple(sorted((set(base)-keep)|skip))
    assert len(ans)==len(base)
    return ans

@torch.no_grad()
def worker(rank,world,out):
    d=start(rank,world,out)
    model=load_model()
    calib=[dict(p=128,ids=d['train'][i]['ids'][:160]) for i in d['calib']]
    train=[d['train'][i] for i in d['train_ids']]
    order=sorted(set(d['train'])-set(d['selection_ids']))+d['selection_ids']
    assert len(order)==832 and len(train)==256 and set(d['calib'])<=set(d['train_ids'])
    if rank==0:check(model,calib)
    pool=[(x,p,logp(model,x,p,[])) for _,x,p in batches(calib,32)]
    def estimate(options):
        z=torch.zeros(len(calib),len(options),device='cuda',dtype=torch.float64)
        for j in range(rank,len(options),world):
            z[:,j]=torch.cat([score(model,x,p,options[j],ref)[:,0] for x,p,ref in pool])
        return reduced(z)
    t=time.monotonic()
    def say(*args):
        if rank==0:print(round(time.monotonic()-t,1),*args,flush=True)
    greedy=[];base=()
    for k in range(1,max(KS)+1):
        options=[tuple(sorted((*base,i))) for i in range(2,32) if i not in base]
        z=estimate(options)
        pick=int(z.mean(0).argmin());base=options[pick]
        greedy.append(dict(k=k,skips=base,calibration_kl=float(z[:,pick].mean()),candidates=len(options)))
        say('greedy',greedy[-1])
    if rank==0:write(out/'greedy.json',dict(steps=greedy,calib=d['calib']))
    for k in KS:
        base=greedy[k-1]['skips']
        ab=pairs(base)
        singles=[exchange(base,s) for s in ab]
        z=estimate(singles)
        best=[ab[i] for i in complementary_indices(z,16)]
        doubles=sorted({exchange(base,u,v) for u,v in itertools.combinations(best,2)
                        if u[0]!=v[0] and u[1]!=v[1]})
        say(k,'singles',len(singles),'doubles',len(doubles))
        all_paths=[base]+singles+doubles
        all_cost=np.column_stack([estimate([base]),z,estimate(doubles)]) if doubles else np.column_stack([estimate([base]),z])
        pre=complementary_indices(all_cost,32)
        shortlist=[all_paths[i] for i in pre]
        assert len(set(shortlist))==32
        say(k,'shortlist',len(shortlist))
        z256=shard_docs(model,train,shortlist)[:,:,0]
        top=complementary_indices(z256,8)
        bank=dict(k=k,routes=[dict(index=j,skips=list(shortlist[h]),k=k) for j,h in enumerate(top)],
                  shortlist=shortlist,selected=top,training256=z256.mean(0).tolist(),
                  greedy_skips=base,single_count=len(singles),double_count=len(doubles),calibration=48)
        masks=masks_of(bank)
        costs=shard_docs(model,[d['train'][i] for i in order],masks)[:,:,0]
        avg=costs[:800].mean(0)
        bank.update(fallback=int(avg.argmin()),training800=avg.tolist(),
            train_oracle=float(costs[:800].min(1).mean()),resident=len(set.union(*(set(range(32))-set(m) for m in masks))))
        if rank==0:
            path=out/f'private_k{k}_costs.json'
            write(path,dict(zip(order,costs.tolist())))
            bank['costs_sha256']=sha(path)
            write(out/f'k{k}_bank.json',bank)
        say(k,'bank',avg.tolist(),'fallback',bank['fallback'],'oracle',bank['train_oracle'])
    dist.barrier()
    dist.destroy_process_group()
if __name__=='__main__':launch(worker)
