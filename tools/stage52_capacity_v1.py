"""Stage52 direct first-token measurement at five GPU layer capacities."""
from stage51_runtime_v1 import Store,FixedRouteSession,student,DIRS,EV,PRO,S48,MODEL,ROOT,BANK,torch,AutoModelForCausalLM
from stage51_runtime_v1 import sync,nn,start,raw_prompt_embeddings,json,require,read,write,np,sha256
from stage52_residency_v1 import HIST,make_state,table,simulate
import time
from pathlib import Path

SEED=520580
CAPS=[20,21,22,23,24]
def workload():
    rng=np.random.default_rng(SEED)
    require(sha256(EV/'private_decisions.npz')==read(EV/'evaluation.json')['decisions_sha256']
        and sha256(S48/'private_inputs.jsonl')==PRO['input_sha256'],'inputs')
    decisions=np.load(EV/'private_decisions.npz')
    historical=list(map(json.loads,HIST.open()))
    c4=list(map(json.loads,(S48/'private_inputs.jsonl').open()))
    take=[]
    for p in [64,128,256,512]:
        ids=[i for i,r in enumerate(c4) if r['prompt_length']==p]
        take.extend([('c4',int(i),c4[i]['ids'][:p],int(decisions['c4'][i,1])) for i in rng.choice(ids,96,replace=False)])
    for t in ['hellaswag','piqa','winogrande','wikitext_conditional']:
        ids=[i for i,r in enumerate(historical) if r['task']==t]
        take.extend([(t,int(i),historical[i]['route_ids'],int(decisions['historical'][i,1])) for i in rng.choice(ids,96,replace=False)])
    rng.shuffle(take)
    return take

class Capacity(Store):
    def prepare(self,cap,priority):
        self.reset()
        self.cap=cap;self.priority=priority
        self.router=student(DIRS['trio'])
        base=set(self.routes[1])
        for j in self.routes[1]+[j for j in priority if j not in base][:cap-20]:
            self.pool[j]=self.make(j)
        self.bind(1)
        sync()

    def bind(self,a):
        if self.current==a:return 0
        active=self.routes[a]
        missing=sorted(set(active)-self.pool.keys())
        drop=[k for k in reversed(self.priority) if k in self.pool and k not in active]
        for j,k in zip(missing,drop):
            block=self.pool.pop(k)
            self.copy(j,block);self.pool[j]=block
        require(len(self.pool)==self.cap and set(active)<=self.pool.keys(),'residency')
        self.model.model.decoder.layers=nn.ModuleList([self.pool[i] for i in active])
        self.model.config.num_hidden_layers=20
        for j,layer in enumerate(self.model.model.decoder.layers):layer.self_attn.layer_idx=j
        self.current=a
        return len(missing)

    def first(self,x,force=None):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
        ts=time.perf_counter()
        a=force if force is not None else int(self.router.route(raw_prompt_embeddings(self.model,x)).item())
        loaded=self.bind(a)
        session=FixedRouteSession(self.model,[])
        z=session.forward(x)[:,-1]
        token=z.argmax(1).item()
        ms=(time.perf_counter()-ts)*1000
        peak=torch.cuda.max_memory_allocated()
        require(session.cache_bytes()==20*x.shape[1]*5120*4,'KV')
        return a,loaded,ms,peak,token,z

@torch.inference_mode()
def main():
    out=start()
    freq,paths,priority=make_state()
    take=workload()
    for f in MODEL.glob('pytorch_model-*.bin'):
        require(sha256(f)==PRO['source_sha256'][str(f)],'weights')
    model=AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.float16,
        attn_implementation='sdpa').eval().requires_grad_(False)
    s=Capacity(model)
    # Non-timed synthetic transitions across all combinations, followed by a clean reset.
    x=torch.tensor([next(row[2] for row in take if len(row[2])==512)],device='cuda')
    references={}
    for cap in CAPS[::-1]:
        s.prepare(cap,priority)
        for a in [0,3,1,7,2,4,6,5,1]:
            logits=s.first(x,a)[-1].cpu()
            require(torch.equal(logits,references.setdefault(a,logits)),'forced route mismatch')
    print('capacity replays passed')
    f=out/'private_capacity.jsonl'
    answers={}
    with f.open('x') as stream:
        for rnd in range(2):
            ids=list(range(len(take)))
            if rnd:ids.reverse()
            for cap in (CAPS[::-1] if rnd else CAPS):
                s.prepare(cap,priority)
                for _ in range(4):s.first(x,1)
                loads=simulate([take[i][3] for i in ids],table(paths,priority,cap))
                for j,i in enumerate(ids):
                    task,idx,ids_i,decision=take[i]
                    inp=torch.tensor([ids_i],device='cuda')
                    a,m,ms,peak,token,z=s.first(inp)
                    require(decision==a and m==loads[j] and answers.setdefault(i,token)==token,'replay')
                    del z,inp
                    stream.write(json.dumps([rnd,cap,i,a,m,ms,peak,token],allow_nan=False)+'\n')
                stream.flush();print('round',rnd,cap,'loads',sum(loads),'requests',len(ids))
    write(out/'capacity.json',dict(passed=True,seed=SEED,requests=len(take),rounds=2,capacities=CAPS,block=s.size,
        forced_checks=45,common_decisions=True,device=torch.cuda.get_device_name(),torch=torch.__version__,
        checkpoint=read(DIRS['trio']/'fit.json')['checkpoint_sha256'],trace=sha256(f),
        programs={name:sha256(ROOT/'tools'/name) for name in ['stage51_runtime_v1.py','stage52_residency_v1.py',Path(__file__).name]}))
if __name__=='__main__':main()
