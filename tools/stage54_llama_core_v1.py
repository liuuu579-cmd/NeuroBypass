"""Stage54 Llama 2 common runner. Use the proportional launcher. Local safetensors only."""
from stage54_llama_data_v1 import BASE,DATA,TOK,ROOT,read,write,sha,tokenizer,Path,np,os
import sys,time,itertools,collections,datetime
import torch
import torch.distributed as dist
from stage54_llama_mc_v1 import active_layers
from horizontal_quality_v3 import pin_threads
from adaptive_choice_core_v3 import complementary_indices
KS=(20,16,24)
PAPER=ROOT/'analysis/STAGE54_LLAMA_PROTOCOL_20261218.zh-CN.md'
def record_sources(out):
    source=read(BASE/'source.json')
    assert source['repository']=='NousResearch/Llama-2-13b-hf'
    for name,f in source['files'].items():
        path=BASE/name
        assert path.stat().st_size==f['Size'] and path.stat().st_mtime_ns<=(BASE/'source.json').stat().st_mtime_ns
    programs=[p for p in (ROOT/'tools').glob('stage54_llama*.py')]
    programs+=[ROOT/'tools'/f for f in ['adaptive_choice_core_v3.py','deep_swap_core_v1.py','stage50_fit_v1.py']]
    write(out/'sources.json',dict(model=source,programs={p.name:sha(p) for p in programs},
                                 data=sha(DATA/'data.json'),protocol=sha(PAPER)))
def data():
    f=DATA/'private_data.pt'
    meta=read(DATA/'data.json')
    assert sha(f)==meta['sha256'] and sha(TOK/'tokenizer.json')==meta['source']['tokenizer.json']
    return torch.load(f,map_location='cpu',weights_only=True)
def start(rank,world,out,group=True):
    cpus=list(map(int,os.environ['NEUROBYPASS_CPU_IDS'].split(',')))
    assert len(cpus)==64*world//6 and world==int(os.environ['NEUROBYPASS_GPU_COUNT'])
    pin_threads(cpus[10*rank:10*(rank+1)])
    torch.set_num_threads(3);torch.set_num_interop_threads(1)
    torch.cuda.set_device(rank)
    if group:
        dist.init_process_group('gloo',init_method=(out/'private_rendezvous').as_uri(),
             world_size=world,rank=rank,timeout=datetime.timedelta(minutes=60))
    return data()
def launch(worker,*args):
    out=Path(os.environ['NEUROBYPASS_RUN_DIR'])
    world=int(os.environ['NEUROBYPASS_GPU_COUNT'])
    record_sources(out)
    torch.multiprocessing.spawn(worker,nprocs=world,args=(world,out,*args))
    write(out/'complete.json',dict(world=world,sources=sha(out/'sources.json'),passed=True))
def load_model():
    from transformers import AutoModelForCausalLM
    model=AutoModelForCausalLM.from_pretrained(str(BASE),torch_dtype=torch.float16,local_files_only=True,
                   use_safetensors=True,attn_implementation='sdpa').cuda().eval().requires_grad_(False)
    assert len(model.model.layers)==40 and model.model.embed_tokens.weight.shape==(32000,5120)
    assert next(model.parameters()).dtype==torch.float16
    return model

def batches(records,n,limit=4096):
    for p in sorted(set(r['p'] for r in records)):
        ix=[j for j,r in enumerate(records) if r['p']==p]
        bs=max(1,limit//(p+n))
        for j in range(0,len(ix),bs):
            q=ix[j:j+bs]
            x=torch.tensor([records[i]['ids'] for i in q],dtype=torch.long,device='cuda')
            assert x.size(1)==p+n
            yield q,x,p

def logp(model,x,p,mask):
    with active_layers(model,mask):
        h=model.model(input_ids=x[:,:-1],use_cache=False,return_dict=True).last_hidden_state
        return model.lm_head(h[:,p-1:]).float().log_softmax(-1)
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
def reduced(t):
    y=t.detach().cpu()
    dist.all_reduce(y,op=dist.ReduceOp.SUM)
    assert y.isfinite().all() and (y>0).all()
    return y.numpy()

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
def masks_of(bank):
    paths=[r['skips'] for r in bank['routes']]
    assert len({tuple(m) for m in paths})==8 and all(len(set(m))==len(m)==bank['k'] and min(m)>=2 and max(m)<40 for m in paths)
    return paths
def verify_run(folder):
    assert read(folder/'status.json')['exit_code']==0 and read(folder/'complete.json')['passed']
    sources=read(folder/'sources.json')
    assert sha(folder/'sources.json')==read(folder/'complete.json')['sources']
    assert sources['model']==read(BASE/'source.json') and sources['data']==sha(DATA/'data.json')
    assert all(sha(ROOT/'tools'/p)==h for p,h in sources['programs'].items())
