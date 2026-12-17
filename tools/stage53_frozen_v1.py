"""Prospective C4 replication, frozen Stage50 students. Single-card runner."""
from stage50_data_v1 import (ROOT,MODEL,S48,PRO,S28,SEEDS,BANK,INPUT,Path,torch,read,write,sha256,sha,require,
                             json,Records,historic_keys,load_choice,np,start)
from stage50_eval_v1 import DATA,student,DIRS
from stage50_ttft_v1 import EV
from stage48_frozen_c4_v1 import score,prompt_embeddings,digest
from stage51_evo_v1 import load_model
from transformers import AutoTokenizer
from collections import Counter
import time

LENGTHS=[512,256,128,64]
N=1024
PAPER=ROOT/'analysis/STAGE53_PROTOCOL_20261217.zh-CN.md'
CORPUS=Path(PRO['sampling']['corpus'])
def fingerprints(text):
    cleaned=' '.join(text.split())
    return sha(cleaned.encode()),sha(' '.join(cleaned.casefold().split()[:32]).encode())

def exclude(tokenizer):
    data=Records(Path(read(S28/'protocol.json')['data_run']))
    docs,leads,prefix=historic_keys(data)
    reject=set()
    for x in map(json.loads,(S48/'private_inputs.jsonl').open()):
        docs.add(x['document_sha256']);leads.add(x['lead_sha256']);prefix.add(x['prefix64_sha256'])
        reject.add(x['prompt_sha256'])
    for x in map(json.loads,INPUT.open()):reject.add(digest(x['route_ids']))
    path=DATA/'private_distill.pt'
    require(sha256(path)==read(DATA/'distill.json')['cache_sha256'],'teacher cache')
    old=torch.load(path,map_location='cpu',weights_only=True)
    partial=[]
    with CORPUS.open('rb') as f:
        for p,(x,_,offsets) in old.items():
            for t,offset in zip(x.tolist(),offsets.tolist()):
                f.seek(offset)
                text=f.readline().decode('utf8').strip()
                doc,lead=fingerprints(text)
                docs.add(doc);leads.add(lead)
                reject.add(digest(t))
                if p>=64:prefix.add(digest(t[:64]))
                else:partial.append((text,t))
    for j in range(0,len(partial),256):
        batch=partial[j:j+256]
        encoded=tokenizer([x[0] for x in batch],truncation=True,max_length=63,add_special_tokens=False)['input_ids']
        for content,(_,t) in zip(encoded,batch):
            ids=[2]+content
            require(ids[:len(t)]==t,'distillation prefix')
            prefix.add(digest(ids))
    return docs,leads,prefix,reject

def sample():
    tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True)
    slow=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=False)
    docs,leads,prefix,reject=exclude(tok)
    size=CORPUS.stat().st_size
    lo=(size*80+99)//100;hi=size*89//100
    counts=Counter()
    rows=[]
    with CORPUS.open('rb') as f:
        f.seek(lo-1);f.readline()
        startpos=[]
        while f.tell()<hi:
            i=f.tell();f.readline()
            if f.tell()<=hi:startpos.append(i)
        np.random.default_rng(530579).shuffle(startpos)
        stream=iter(startpos)
        for p in LENGTHS:
            n=0
            for loc in stream:
                f.seek(loc);raw=f.readline()
                text=raw.decode('utf8').strip()
                doc,lead=fingerprints(text)
                if doc in docs or lead in leads:
                    counts['text']+=1;continue
                kw=dict(add_special_tokens=False,truncation=True,max_length=p+127)
                ids=[2]+tok.encode(text,**kw)
                if len(ids)!=p+128:
                    counts['length']+=1;continue
                pre=digest(ids[:64]);obs=digest(ids[:p])
                if pre in prefix or obs in reject:
                    counts['tokens']+=1;continue
                require(ids[1:]==slow.encode(text,**kw),'tokenization')
                prefix.add(pre);docs.add(doc);leads.add(lead);reject.add(obs)
                rows.append(dict(sample=len(rows),ids=ids,prompt_length=p,prompt_sha256=obs,
                   extended_sequence_sha256=digest(ids),source_start_byte=loc,source_raw_sha256=sha(raw),
                   document_sha256=doc,lead_sha256=lead,prefix64_sha256=pre))
                n+=1
                if n==N:break
            require(n==N,'input coverage')
            print('length',p,n)
    return rows,dict(seed=530579,lo=lo,hi=hi,available=len(startpos),rejected=dict(counts))

def hashes():
    files=[Path(__file__),PAPER,INPUT,BANK,CORPUS,S48/'private_inputs.jsonl',DATA/'distill.json',EV/'evaluation.json',
        ROOT/'tools/stage48_frozen_c4_v1.py',ROOT/'tools/stage50_fit_v1.py',ROOT/'tools/stage50_eval_v1.py',
        *[d/'fit.json' for d in DIRS.values()],*MODEL.glob('pytorch_model-*.bin')]
    h={str(f):sha256(f) for f in files}
    for path,x in h.items():
        if path in PRO['source_sha256']:require(x==PRO['source_sha256'][path],'drift '+path)
    require(h[str(S48/'private_inputs.jsonl')]==PRO['input_sha256'],'old inputs')
    return h

@torch.inference_mode()
def main():
    out=start()
    before=hashes()
    rows,sampling=sample()
    path=out/'private_inputs.jsonl'
    with path.open('x') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    teachers=[]
    for s in SEEDS:
        ck=PRO['checkpoints'][str(s)]
        require(sha256(ck['path'])==ck['sha256'],'checkpoint')
        teachers.append(load_choice(ck['path'],'cuda'))
    students=[student(DIRS[k]) for k in ('single','trio')]
    masks=[r['skips'] for r in read(BANK)['routes']]
    model=load_model()
    def compute(r):
        prompt=torch.tensor([r['ids'][:r['prompt_length']]],device='cuda')
        x=prompt_embeddings(model,prompt)
        votes=students[1](x).argmax(-1)[0].tolist()
        a=[int(m.route(x)) for m in students]
        require(a[1]==(votes[0] if len(set(votes))==1 else 1),'trio')
        y=score(model,teachers,masks,'cuda',r)
        y.update(compact=a,votes=votes)
        return y
    prev={r['sample']:r for f in S48.glob('private_labels*jsonl') for r in map(json.loads,f.open())}
    old=np.load(EV/'private_decisions.npz')['c4']
    verify=0
    for i,r in enumerate(map(json.loads,(S48/'private_inputs.jsonl').open())):
        if i%192:continue
        y=compute(r)
        require(y['compact']==old[i].tolist() and all(y[k]==v for k,v in prev[i].items()),'replay')
        verify+=1
    write(out/'protocol.json',dict(hashes=before,prompts=sha256(path),sampling=sampling,verified=verify,
        original_protocol=sha256(S48/'protocol.json'),compact=[read(DIRS[k]/'fit.json')['checkpoint_sha256'] for k in ('single','trio')]))
    labels=out/'private_scores.jsonl'
    begin=time.monotonic()
    with labels.open('x') as f:
        for j,row in enumerate(rows,1):
            result=compute(row)
            f.write(json.dumps(result,allow_nan=False)+'\n')
            if j%64==0:
                f.flush();print('scored',j,'/',len(rows),round(time.monotonic()-begin,1))
    require(before==hashes() and sha256(path)==read(out/'protocol.json')['prompts'],'input drift')
    write(out/'done.json',dict(protocol=sha256(out/'protocol.json'),scores=sha256(labels),
        records=len(rows),preserved=True,passed=True))
if __name__=='__main__':main()
