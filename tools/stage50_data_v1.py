"""Distillation prompts for Stage50. No LM targets and no teacher tuning."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:
    os.environ[k]='1'
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUDA_CACHE_DISABLE='1')
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from stage48_frozen_c4_v1 import ROOT,Records,historic_keys,load_choice,sha256,require,write,SEEDS,read,S28
from stage47_complete_bank_v1 import INPUT,BANK

S48=ROOT/'runs/stage48_frozen_c4_20261217_01_main'
S47=ROOT/'runs/stage47_bank_20261217_02_main'
PRO=read(S48/'protocol.json')
MODEL=Path(PRO['model'])
SHARD=MODEL/'pytorch_model-00001-of-00003.bin'
LENS=[8,16,32,48,64,128,256,512]
N=4096
DEV=256
SEED=500579
sha=lambda x:hashlib.sha256(x).hexdigest()
def start():
    require(os.environ['NEUROBYPASS_GPU_COUNT']=='1' and len(os.sched_getaffinity(0))==10,'quota')
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    return Path(os.environ['NEUROBYPASS_RUN_DIR'])
def setup():
    require(sha256(S48/'protocol.json')==read(S48/'done.json')['protocol_sha256'],'protocol')
    for f in [SHARD,BANK,INPUT]:
        require(sha256(f)==PRO['source_sha256'][str(f)],'hash '+str(f))
    ck=torch.load(SHARD,map_location='cpu',weights_only=True,mmap=True)
    token,pos=[ck['decoder.embed_'+k+'.weight'].half().cuda() for k in ['tokens','positions']]
    require(token.shape[1]==5120 and pos.shape==(2050,5120),'embedding')
    def emb(x):
        return token[x]+pos[None,2:2+x.shape[1]]
    teachers=[]
    for s in SEEDS:
        record=PRO['checkpoints'][str(s)]
        require(sha256(record['path'])==record['sha256'],'checkpoint')
        teachers.append(load_choice(record['path'],'cuda'))
    return emb,teachers

def sample():
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(MODEL,use_fast=True,local_files_only=True)
    corpus=Path(PRO['sampling']['corpus'])
    require(sha256(corpus)==PRO['sampling']['corpus_sha256'],'source')
    data=Records(Path(read(S28/'protocol.json')['data_run']))
    docs,leads,prefixes=historic_keys(data)
    require(sha256(S48/'private_inputs.jsonl')==PRO['input_sha256'],'history')
    block=set()
    def identity(ids):
        return sha(np.asarray(ids,dtype='<i4').tobytes())
    for line in (S48/'private_inputs.jsonl').open():
        r=json.loads(line)
        docs.add(r['document_sha256']);leads.add(r['lead_sha256']);prefixes.add(r['prefix64_sha256'])
        block.add(identity(r['ids'][:r['prompt_length']]))
    for line in INPUT.open():
        block.add(identity(json.loads(line)['route_ids']))
    rng=np.random.default_rng(SEED)
    high=corpus.stat().st_size*40//100
    with corpus.open('rb') as f:
        offsets=[]
        while f.tell()<high:
            begin=f.tell()
            f.readline()
            if f.tell()<=high:offsets.append(begin)
        rng.shuffle(offsets)
        pending=iter(offsets)
        output={}
        for p in reversed(LENS):
            group=[]
            while len(group)<N+DEV:
                loc=next(pending)
                f.seek(loc)
                text=f.readline().decode().strip()
                norm=' '.join(text.split())
                doc=sha(norm.encode());lead=sha(' '.join(norm.casefold().split()[:32]).encode())
                if doc in docs or lead in leads:continue
                ids=[2]+tok.encode(text,add_special_tokens=False,truncation=True,max_length=max(64,p)-1)
                if len(ids)<p or identity(ids[:64]) in prefixes or identity(ids[:p]) in block:continue
                docs.add(doc);leads.add(lead);prefixes.add(identity(ids[:64]));block.add(identity(ids[:p]))
                group.append((loc,ids[:p]))
            output[p]=group
            print('prepared',p,len(group),flush=True)
    return output

@torch.inference_mode()
def main():
    out=start()
    emb,teachers=setup()
    data=sample()
    cache={}
    counts={}
    for p,group in data.items():
        x=torch.tensor([x for _,x in group],device='cuda')
        vals=[]
        for b in x.split(min(128,8192//p)):
            h=emb(b)
            vals.append(torch.stack([t(h) for t in teachers],1))
        y=torch.cat(vals)
        require(y.isfinite().all().item() and y.shape==(N+DEV,3,8),'teacher')
        pick=y.argmin(-1)
        a=torch.where((pick==pick[:,:1]).all(1),pick[:,0],1)
        counts[p]=torch.bincount(a,minlength=8).tolist()
        cache[p]=(x.cpu(),y.cpu(),torch.tensor([loc for loc,_ in group]))
        print('teacher',p,counts[p])
    # Replay stored Stage48 choices using only the visible prefix and direct embedding lookup.
    expected={r['sample']:r['choices'] for f in S48.glob('private_labels_*.jsonl') for r in map(json.loads,f.open())}
    count=0
    for i,line in enumerate((S48/'private_inputs.jsonl').open()):
        if i%16:continue
        r=json.loads(line)
        h=emb(torch.tensor([r['ids'][:r['prompt_length']]],device='cuda'))
        require([int(t(h).argmin()) for t in teachers]==expected[i],'teacher replay')
        count+=1
    path=out/'private_distill.pt'
    with path.open('xb') as f:torch.save(cache,f)
    write(out/'distill.json',dict(seed=SEED,prompt_lengths=LENS,train=N*8,validation=DEV*8,
        region='C4 first 40 percent by byte, longest first. No targets. Last 256 per length for selection.',
        counts=counts,replay_prompts=count,cache_sha256=sha256(path),script_sha256=sha256(__file__),
        source_protocol=sha256(S48/'protocol.json'),teachers=PRO['checkpoints']))
if __name__=='__main__':main()
