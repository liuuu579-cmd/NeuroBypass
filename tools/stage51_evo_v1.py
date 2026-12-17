"""Stage51. Full numeric EvoPress budget for OPT-13B K20. New immutable run per seed."""
import os
for k in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[k]='1'
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUDA_CACHE_DISABLE='1')
import math,sys,time,json,random,hashlib
from pathlib import Path
from collections import OrderedDict
import numpy as np
import torch
from transformers import AutoModelForCausalLM
from stage50_data_v1 import start,ROOT,read,write,sha256,require,MODEL,PRO,Records
from stage47_complete_bank_v1 import OLD,SEEDS,INPUT,logs,HIST
import literature_evolution_core_v1 as evo
from prompt_fixed_core_v1 import raw_prompt_embeddings

CFG=dict(initially_generated=64,initial_tokens=2048,offspring=32,stage_tokens=[2048,32768],
         generations=int(20*20/1.5),calibration_tokens=131072,calibration_seed=510579)
def calibration():
    old=read(OLD/'protocol.json')
    data=Records(Path(old['data_run']))
    for f,h in data.manifest['arrays_sha256'].items():
        require(PRO['source_sha256'][str(Path(old['data_run'])/f)]==h,'calibration source')
    train=[r['sample'] for r in data.rows if r['split']=='train']
    require(len(train)==800 and set(old['calibration_ids'])<=set(train),'TRAIN')
    rng=random.Random(CFG['calibration_seed'])
    front=list(old['calibration_ids'])
    rest=[i for i in train if i not in front]
    rng.shuffle(rest)
    stream=np.concatenate([data[i][0] for i in front+rest])[:CFG['calibration_tokens']]
    return stream.reshape(64,2048)

def load_model():
    return AutoModelForCausalLM.from_pretrained(str(MODEL),local_files_only=True,torch_dtype=torch.float16,
            attn_implementation='sdpa').eval().requires_grad_(False).cuda()

def sources():
    files=[Path(__file__),Path(evo.__file__),OLD/'protocol.json',INPUT,HIST,
           ROOT/'tools/prompt_fixed_core_v1.py',ROOT/'tools/evaluate_full_context_four_gpu_v1.py',
           ROOT/'tools/stage50_data_v1.py',*MODEL.glob('pytorch_model-*.bin')]
    hashes={str(f):sha256(f) for f in files}
    for f in files:
        if str(f) in PRO['source_sha256']:
            require(PRO['source_sha256'][str(f)]==hashes[str(f)],'source drift '+f.name)
    return hashes

class Scorer:
    def __init__(self,model,raw):
        self.model=model
        self.dec=model.model.decoder
        self.raw={i:row for i,row in enumerate(raw)}
        self.cache={}
        self.prefix=OrderedDict()
        self.ids=[torch.tensor(x,device='cuda',dtype=torch.long)[None] for x in raw]
        self.teacher=[]
        self.x=[]
        self.hits=0
        self.calls=0
        self.blocks=0
        require(self.dec.project_in is None and self.dec.project_out is None,'OPT projection')
        for i,ids in enumerate(self.ids):
            self.x.append(raw_prompt_embeddings(model,ids[:,:-1]))
            self.teacher.append(evo.log_probs(model,ids,[]).cpu())
        # Cache only complete chunk scores or the exact leading subsequence of active blocks.
        # 384 FP16 tensors of shape [1,2047,5120] occupy approximately 7.5 GiB.
    def output(self,i,mask):
        kept=tuple(k for k in range(40) if k not in mask)
        first=0
        h=self.x[i]
        for n in range(18,1,-1):
            key=(i,kept[:n])
            if key in self.prefix:
                h=self.prefix[key]
                self.prefix.move_to_end(key)
                first=n
                break
        for n in range(first,len(kept)):
            h=self.dec.layers[kept[n]](h,attention_mask=None,use_cache=False)[0]
            self.blocks+=1
            if n+1 in [4,9,14]:
                self.prefix[i,kept[:n+1]]=h
                if len(self.prefix)>384:self.prefix.popitem(last=False)
        return self.model.lm_head(self.dec.final_layer_norm(h)).float().log_softmax(-1)
    def evaluate(self,mask,batch):
        key=tuple(mask)
        self.calls+=1
        sums=[]
        for i,n in batch:
            require(n==2048,'chunk')
            if (i,key) not in self.cache:
                logits=self.output(i,key)
                teacher=self.teacher[i].to('cuda')
                v=(teacher.exp()*(teacher-logits)).sum(-1).double().sum().item()
                require(math.isfinite(v) and v>=0,'invalid KL')
                self.cache[i,key]=v
                del logits,teacher
            else:self.hits+=1
            sums.append(self.cache[i,key])
        return sum(sums)/(2047*len(batch))
    def probe(self,seed):
        masks=evo.initial_masks(20,2,random.Random(seed))
        for mask in [masks[0],masks[0],masks[1]]:
            actual=self.output(0,mask)
            reference=evo.log_probs(self.model,self.ids[0],mask)
            require(torch.equal(actual,reference),'prefix optimization differs from original model')
            expected=(self.teacher[0].cuda().exp()*(self.teacher[0].cuda()-reference)).sum(-1).double().mean().item()
            require(abs(self.evaluate(mask,[(0,2048)])-expected)<1e-10,'fitness')
        self.cache.clear();self.prefix.clear();self.hits=self.blocks=self.calls=0

def validate_trace(rows,seed):
    rng=random.Random(seed)
    lengths={i:2048 for i in range(64)}
    require(len(rows)==1+2*CFG['generations'],'trace count')
    def check(row,choices,stage,generation,tokens,survive):
        evo.minibatch(lengths,tokens,rng)
        require(row['seed']==seed and row['stage']==stage and row['generation']==generation and
                row['input_token_budget']==tokens and row['scored_positions']==tokens//2048*2047 and
                row['candidates']==list(map(list,choices)) and row['k']==20,'trace')
        f=row['fitnesses']
        require(len(f)==len(choices) and all(math.isfinite(v) and v>=0 for v in f),'scores')
        order=sorted(range(len(f)),key=lambda j:(f[j],choices[j]))[:survive]
        require(row['survivor_indices']==order,'elite')
        return [choices[j] for j in order]
    parent=check(rows[0],evo.initial_masks(20,64,rng),'initial',0,2048,1)[0]
    winners={}
    for g in range(1,CFG['generations']+1):
        child=check(rows[2*g-1],evo.offspring(parent,32,rng),'screen',g,2048,2)
        parent=check(rows[2*g],child+[parent],'elite',g,32768,1)[0]
        winners[g]=list(parent)
    return winners

def quality(model,out,masks):
    records=[json.loads(l) for l in INPUT.open()]
    require(len(records)==13893,'population')
    def score(r,mask):
        v=[logs(model,x,n,mask)[1] for x,n in zip(r['sequence_ids'],r['target_lengths'])]
        require(math.isfinite(sum(v)),'scores')
        return v
    # Check one historical K20 score on each task.
    first={}
    for i,r in enumerate(records):first.setdefault(r['task'],i)
    ref={ (r['task'],r['sample']):r for r in records if r['sample']==records[first[r['task']]]['sample']}
    replay=0
    prior={}
    fields={(r['task'],r['sample']):i for i,r in enumerate(records)}
    for row in map(json.loads,HIST.open()):
        key=(row['task'],row['sample'])
        if key in ref and row['policy']=='evopress_whole_opt' and row['seed']==579:
            require(score(ref[key],row['skips'])==row['scores'],'task replay')
            replay+=1
        if row['skips'] in masks:
            prior[fields[key],tuple(row['skips'])]=row['scores']
    require(replay==4,'missing task checks')
    f=out/'private_scores.jsonl'
    computed=0
    with f.open('x') as stream:
        for i,r in enumerate(records):
            cache={}
            for m in masks:
                k=tuple(m)
                if k not in cache:
                    if (i,k) in prior:cache[k]=prior[i,k]
                    else:cache[k]=score(r,m);computed+=1
            stream.write(json.dumps([i,*[cache[tuple(m)] for m in masks]],allow_nan=False)+'\n')
            if i%512==0:
                stream.flush();print('quality',i,len(records),computed)
    return dict(scored_records=len(records),computed= computed,replays=replay,sha256=sha256(f))

@torch.inference_mode()
def main():
    out=start();seed=int(sys.argv[1])
    require(seed in SEEDS,'seed')
    print('preflight',seed)
    raw=calibration()
    hashes=sources()
    write(out/'protocol.json',dict(seed=seed,config=CFG,sha256=hashes,train_hash=hashlib.sha256(raw.tobytes()).hexdigest(),
         method=evo.OFFICIAL,adaptation='OPT-13B SDPA FP16. 64 contiguous 2048-token chunks, Stage29 calibration TRAIN first then shuffled remaining TRAIN. Protect 0,1. Whole K20.'))
    model=load_model()
    fit=Scorer(model,raw)
    fit.probe(seed)
    print('ready',seed)
    path=out/'trace.jsonl'
    with path.open('x') as stream:
        def log(row):
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush()
        def progress(row):
            g=row['generation']
            if g<=3 or g%5==0 or g==266:
                print('generation',seed,g,round(row['elapsed_seconds'],1),fit.blocks,fit.hits,flush=True)
        res=evo.evolve(20,seed,fit,CFG,log,progress)
    winners=validate_trace(list(map(json.loads,path.open())),seed)
    require(res['skips']==winners[266] and all(r['skips']==winners[r['generation']] for r in res['history']),'history')
    masks=[winners[64],winners[266]]
    old64=fit.evaluate(masks[0],[(i,2048) for i in range(64)])
    write(out/'search.json',dict(seed=seed,skips64=masks[0],skips266=masks[1],kl64=old64,kl266=res['full_calibration_kl'],
          changes=[g for g in range(2,267) if winners[g]!=winners[g-1]],seen=res['unique_searched_masks'],
          blocks=fit.blocks,calls=fit.calls,hits=fit.hits,search_seconds=res['search_seconds'],trace_sha256=sha256(path)))
    del fit
    torch.cuda.empty_cache()
    receipt=quality(model,out,masks)
    require(hashes==sources(),'input drift')
    write(out/'done.json',dict(quality=receipt,search_sha256=sha256(out/'search.json'),sources_preserved=True))
if __name__=='__main__':main()
