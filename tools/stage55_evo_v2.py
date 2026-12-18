"""Stage55. Llama 2 K20 EvoPress whole-block adaptation. No test inputs in fitness."""
from stage54_llama_core_v1 import *
from stage51_evo_v1 import CFG,validate_trace
import literature_evolution_core_v1 as evo
import json,random,hashlib
from collections import OrderedDict
SEEDS=(579,580,581)
def calibration(d):
    front=read(ROOT/'runs/stage29_literature_20261113_01_main/protocol.json')['calibration_ids']
    train=sorted(set(d['train'])-set(d['selection_ids']))
    assert len(train)==800 and len(front)==128 and set(front)<=set(train)
    rest=[i for i in train if i not in front]
    random.Random(CFG['calibration_seed']).shuffle(rest)
    tokens=np.concatenate([d['train'][i]['ids'] for i in front+rest]).astype('<i4')[:131072]
    return tokens.reshape(64,2048)

class Fitness:
    def __init__(self,model,raw):
        self.model=model
        self.raw=dict(enumerate(raw))
        self.cache={};self.prefix=OrderedDict()
        self.ids=torch.as_tensor(raw.astype('int64'),device='cuda')
        self.pos=torch.arange(2047,device='cuda')[None]
        self.x=model.model.embed_tokens(self.ids[:,:-1])
        self.kw={}
        def capture(mod,args,kw):self.kw.update(kw)
        handle=model.model.layers[0].register_forward_pre_hook(capture,with_kwargs=True)
        try:model.model(input_ids=self.ids[:1,:-1],use_cache=False)
        finally:handle.remove()
        assert self.kw.get('past_key_value') is None
        self.teachers=[]
        self.calls=self.hits=self.blocks=0
        for i in self.raw:
            self.teachers.append(logp(model,self.ids[i:i+1],1,[]).cpu().pin_memory())
    def output(self,i,mask):
        # Each prefix depends only on the document and retained original block indices.
        seq=tuple(j for j in range(40) if j not in mask)
        first=0;h=self.x[i:i+1]
        for n in (16,12,8,4):
            key=(i,seq[:n])
            if key in self.prefix:
                h=self.prefix[key];self.prefix.move_to_end(key);first=n;break
        for j in range(first,20):
            h=self.model.model.layers[seq[j]](h,**self.kw)
            self.blocks+=1
            if j+1 in (4,8,12,16):
                self.prefix[i,seq[:j+1]]=h
                if len(self.prefix)>640:self.prefix.popitem(last=False)
        return self.model.lm_head(self.model.model.norm(h)).float().log_softmax(-1)
    def evaluate(self,mask,batch):
        self.calls+=1
        total=0.
        for i,n in batch:
            assert n==2048
            key=i,tuple(mask)
            if key not in self.cache:
                t=self.teachers[i].to('cuda',non_blocking=True)
                y=self.output(i,mask)
                kl=float((t.exp()*(t-y)).sum(-1).double().sum())
                assert np.isfinite(kl) and kl>=0
                self.cache[key]=kl
                del y,t
            else:self.hits+=1
            total+=self.cache[key]
        return total/(2047*len(batch))
    def probe(self,seed):
        a,b=evo.initial_masks(20,2,random.Random(seed))
        for mask in [a,a,b]:
            y=self.output(0,mask)
            ref=logp(self.model,self.ids[:1],1,mask)
            assert torch.equal(ref,y),float((ref-y).abs().max())
        self.prefix.clear();self.blocks=0

@torch.no_grad()
def worker(rank,world,out):
    assert world==3
    d=start(rank,world,out,False)
    seed=SEEDS[rank]
    raw=calibration(d)
    write(out/f'protocol_{seed}.json',dict(model='Llama 2 13B Base',k=20,seed=seed,config=CFG,
         train_sha256=hashlib.sha256(raw.tobytes()).hexdigest(),official=evo.OFFICIAL,
         programs={p.name:sha(p) for p in [Path(__file__),Path(evo.__file__),ROOT/'tools/stage51_evo_v1.py']}))
    fit=Fitness(load_model(),raw)
    fit.probe(seed)
    print('checked',seed,flush=True)
    path=out/f'private_trace_{seed}.jsonl'
    with path.open('x') as f:
        def log(r):f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
        def progress(r):
            n=r['generation']
            if n<=2 or n%10==0 or n==266:print(seed,n,round(r['elapsed_seconds'],1),fit.blocks,fit.hits,flush=True)
        result=evo.evolve(20,seed,fit,CFG,log,progress)
    winners=validate_trace(list(map(json.loads,path.open())),seed)
    assert result['skips']==winners[266] and all(r['skips']==winners[r['generation']] for r in result['history'])
    write(out/f'evo_{seed}.json',dict(seed=seed,skips=winners[266],full_kl=result['full_calibration_kl'],
        unique=result['unique_searched_masks'],trace=sha(path),seconds=result['search_seconds'],
        hits=fit.hits,blocks=fit.blocks,probe=True,verified_generations=len(winners)))
if __name__=='__main__':launch(worker)
