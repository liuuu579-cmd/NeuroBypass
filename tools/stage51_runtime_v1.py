"""Matched greedy generation with independent KV per request. New outputs only."""
import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import gc,copy,time,hashlib
from stage50_ttft_v1 import EV,student,DIRS,raw_prompt_embeddings,AutoModelForCausalLM,FixedRouteSession
from stage50_data_v1 import start,ROOT,MODEL,PRO,BANK,S48,read,write,require,np,torch,sha256,json
from torch import nn

MODES=['full40','static20','trio40','trio24','trio20']
SEED=510581
COUNT=64
def sync():
    torch.cuda.synchronize()
    return time.perf_counter()

def inputs():
    require(read(EV/'evaluation.json')['decisions_sha256']==sha256(EV/'private_decisions.npz')
        and sha256(S48/'private_inputs.jsonl')==PRO['input_sha256'],'evidence')
    routes=np.load(EV/'private_decisions.npz')['c4'][:,1]
    rows=[json.loads(l) for l in (S48/'private_inputs.jsonl').open()]
    rng=np.random.default_rng(SEED)
    sample=[]
    for p in [64,128,256,512]:
        sample.extend(rng.choice([i for i,r in enumerate(rows) if r['prompt_length']==p],8,replace=False).tolist())
    rng.shuffle(sample)
    warm=next(i for i in range(len(rows)) if i not in sample and routes[i]==1 and rows[i]['prompt_length']==512)
    def item(i):
        r=rows[i];p=r['prompt_length']
        return (i,r['ids'][:p],int(routes[i]))
    return item(warm),[item(i) for i in sample]

class Store:
    def __init__(self,model):
        self.model=model
        dec=model.model.decoder
        self.masters=list(dec.layers)
        dec.layers=nn.ModuleList()
        model.cuda()
        model.tie_weights()
        self.routes=[[i for i in range(40) if i not in r['skips']] for r in read(BANK)['routes']]
        self.union=sorted(set().union(*self.routes))
        require(len(self.union)==24 and all(len(x)==20 for x in self.routes),'bank')
        self.size=sum(p.numel()*p.element_size() for p in self.masters[0].parameters())
        self.reset()

    def reset(self):
        self.model.model.decoder.layers=nn.ModuleList()
        self.pool={}
        self.current=None
        self.router=None
        gc.collect();torch.cuda.empty_cache();sync()

    def select(self,mode):
        self.reset()
        self.mode=mode
        if mode.startswith('trio'):self.router=student(DIRS['trio'])
        start_time=sync()
        if mode!='trio20':
            ids=self.union if mode=='trio24' else self.routes[1] if mode=='static20' else list(range(40))
            for i in ids:self.pool[i]=self.make(i)
            self.bind(1)
        return sync()-start_time

    def make(self,i):
        dest=copy.deepcopy(self.masters[i]).to_empty(device='cuda')
        self.copy(i,dest)
        return dest

    def copy(self,i,dest):
        require(not list(dest.buffers()),'unexpected OPT buffers')
        for name,param in dest.named_parameters():
            param.copy_(self.masters[i].get_parameter(name),non_blocking=True)

    def bind(self,a):
        if self.current==a:return 0
        ids=self.routes[a] if self.mode!='full40' else list(range(40))
        moved=0
        if self.mode=='trio20':
            slots=sorted(set(self.pool)-set(ids))
            for j in sorted(set(ids)-set(self.pool)):
                if slots:
                    dest=self.pool.pop(slots.pop())
                    self.copy(j,dest);self.pool[j]=dest
                else:self.pool[j]=self.make(j)
                moved+=1
            require(set(self.pool)==set(ids),'residency')
        self.model.model.decoder.layers=nn.ModuleList([self.pool[i] for i in ids])
        self.model.config.num_hidden_layers=len(ids)
        for j,layer in enumerate(self.model.model.decoder.layers):layer.self_attn.layer_idx=j
        self.current=a
        return moved

    def request(self,item,count):
        i,ids,expected=item
        x=torch.tensor([ids],device='cuda')
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        t=time.perf_counter()
        a=1 if self.router is None else int(self.router.route(raw_prompt_embeddings(self.model,x)).item())
        moved=self.bind(a)
        session=FixedRouteSession(self.model,[])
        token=session.forward(x)[:,-1].argmax(-1,keepdim=True)
        first=sync()
        outputs=[token]
        for j in range(count-1):
            token=session.forward(token)[:,-1].argmax(-1,keepdim=True)
            outputs.append(token)
        end=sync()
        peak=torch.cuda.max_memory_allocated()
        reserved=torch.cuda.max_memory_reserved()
        n=40 if self.mode=='full40' else 20
        require(len(self.pool)==int(self.mode[-2:]) and (self.router is None or a==expected),'route')
        require(session.cache_bytes()==n*(len(ids)+count-1)*5120*4,'KV')
        digest=hashlib.sha256(torch.cat(outputs,1).cpu().numpy().tobytes()).hexdigest()
        return dict(sample=i,prompt_length=len(ids),route=a if self.mode!='full40' else -1,
           seconds=end-t,first=first-t,decode=end-first,kv=session.cache_bytes(),peak=peak,reserved=reserved,
           output_sha256=digest,loaded=moved,transfer_bytes=moved*self.size)

@torch.inference_mode()
def main():
    out=start()
    require(sha256(BANK)==PRO['bank_sha256'],'bank')
    warm,items=inputs()
    for f in MODEL.glob('pytorch_model-*.bin'):
        require(sha256(f)==PRO['source_sha256'][str(f)],'weights')
    model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.float16,
        attn_implementation='sdpa').eval().requires_grad_(False)
    s=Store(model)
    print('setup',s.union,s.size,'expected switches',sum(x[-1]!=1 for x in items))
    # All eight configurations including those absent from timed data.
    from prompt_fixed_core_v1 import fixed_route
    original=list(s.masters)
    ids=torch.tensor([warm[1][:128]],device='cuda')
    s.select('full40')
    refs=[]
    for keep in s.routes:
        sess=FixedRouteSession(model,[j for j in range(40) if j not in keep])
        logits=sess.forward(ids)[:,-1].clone()
        refs.append((logits.cpu(),sess.forward(logits.argmax(-1,keepdim=True))[:,-1].cpu()))
        del sess,logits
    for mode in ['trio20','trio24','trio40']:
        s.select(mode)
        for a,pair in enumerate(refs):
            s.bind(a)
            sess=FixedRouteSession(model,[])
            z=sess.forward(ids)[:,-1]
            z2=sess.forward(z.argmax(-1,keepdim=True))[:,-1]
            require(torch.equal(pair[0],z.cpu()) and torch.equal(pair[1],z2.cpu()),'physical mismatch')
            del z,z2,sess
    del ids
    print('all 24 path checks passed')
    records=[]
    cold=[]
    setup={}
    outputs={}
    path=out/'private_runtime.jsonl'
    with path.open('x') as f:
        for r,order in enumerate([MODES,MODES[::-1]]):
            sequence=items if r==0 else items[::-1]
            for mode in order:
                setup.setdefault(mode,[]).append(s.select(mode))
                initial=s.request(warm,4)
                if mode=='trio20':
                    require(initial['loaded']==20,'cold load')
                    cold.append(initial['first'])
                s.request(warm,8)
                for idx,item in enumerate(sequence):
                    row=s.request(item,COUNT)
                    key=(row['sample'],row['route'])
                    require(outputs.setdefault(key,row['output_sha256'])==row['output_sha256'],'generation mismatch')
                    row.update(method=mode,round=r)
                    f.write(json.dumps(row,allow_nan=False)+'\n')
                    records.append(row)
                    if idx%8==7:
                        f.flush();print('stage51',r,mode,idx+1,round(row['seconds'],3),round(row['peak']/2**30,3))
    write(out/'runtime.json',dict(passed=True,rows=len(records),seed=SEED,generated=COUNT,modes=MODES,setup_seconds=setup,
        cold_selective_first_seconds=cold,block_bytes=s.size,union=s.union,torch=torch.__version__,
        device=torch.cuda.get_device_name(),program_sha256=sha256(__file__),trace_sha256=sha256(path),
        all_path_checks=24,generated_digests_match=True,teacher_protocol=sha256(S48/'protocol.json'),
        checkpoint=read(DIRS['trio']/'fit.json')['checkpoint_sha256']))
if __name__=='__main__':main()
