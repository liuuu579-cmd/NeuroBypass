"""Llama 2 prompt construction. Re-encode raw C4 documents; no OPT labels or token IDs."""
import os
os.environ.update(HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OPENBLAS_NUM_THREADS='1',
                  OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_CACHE_DISABLE='1')
import hashlib,json,collections
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
BASE=Path(os.environ.get('NB_LLAMA2',Path.home()/'NeuroBypass-models/Llama-2-13b-hf'))
TOK=Path(os.environ.get('NB_LLAMA_TOKENIZER',Path.home()/'llama2-7b-base'))
S19=ROOT/'runs/stage19_parallel_20261112_03_codebook'
S53=ROOT/'runs/stage53_frozen_20261217_01'
DATA=ROOT/'runs/stage54_llama_data_20261218_01'
def read(p):return json.loads(Path(p).read_text())
def write(p,z):
    with Path(p).open('x') as stream:json.dump(z,stream,indent=2,allow_nan=False)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for part in iter(lambda:f.read(4<<20),b''):h.update(part)
    return h.hexdigest()
def tokenizer():
    from transformers import AutoTokenizer
    for f in ['tokenizer.model','tokenizer_config.json']:
        assert sha(BASE/f)==sha(TOK/f)
    t=AutoTokenizer.from_pretrained(TOK,use_fast=True,local_files_only=True)
    assert len(t)==32000 and t.bos_token_id==1 and t.is_fast
    return t
def main():
    import torch
    DATA.mkdir()
    tok=tokenizer()
    cfg=read(S19/'protocol.json')
    src=Path(cfg['data_run'])/'data_manifest.json'
    hist=read(src)
    corpus=Path(hist['corpus'])
    assert sha(corpus)==hist['corpus_sha256']
    old=S53/'private_inputs.jsonl'
    assert sha(old)==read(S53/'protocol.json')['prompts']
    docs,leads,prefixes,prompts=set(),set(),set(),set()
    def sample(f,offset,p,n,record=None,flex=False):
        f.seek(offset)
        raw=f.readline()
        if record:assert hashlib.sha256(raw).hexdigest()==record['source_raw_sha256']
        text=raw.decode('utf8').strip()
        norm=' '.join(text.split())
        lead=' '.join(norm.casefold().split()[:32])
        doc=hashlib.sha256(norm.encode()).digest()
        if doc in docs or lead in leads:return
        tokens=[1]+tok.encode(text,add_special_tokens=False,truncation=True,max_length=max(64,p+n)-1)
        if flex:p=max(k for k in [8,16,32,64,128,256,512] if k<=min(p,len(tokens)-n))
        if len(tokens)<p+n:return
        key=tuple(tokens[:64])
        prompt=tuple(tokens[:p])
        if key in prefixes or prompt in prompts:return
        docs.add(doc);leads.add(lead);prefixes.add(key);prompts.add(prompt)
        return dict(offset=offset,p=p,ids=tokens[:p+n])
    train={};held=[];distill={}
    with corpus.open('rb') as f:
        for r in hist['records']:
            i=r['sample']
            if r['split']=='train' or i in cfg['selection_ids']:
                x=sample(f,r['source_start_byte'],r['prompt_length'],32,r,True)
                assert x and (i in cfg['selection_ids'])==(r['split']=='validation'),i
                train[i]=x
        assert len(train)==832 and set(cfg['train_ids'])<set(train)-set(cfg['selection_ids'])
        eligible=[i for i in cfg['train_ids'] if train[i]['p']>=128]
        calib=np.random.default_rng(540580).choice(eligible,48,replace=False).tolist()
        counts=collections.Counter()
        for r in map(json.loads,old.open()):
            p=r['prompt_length']
            if counts[p]>=256:continue
            x=sample(f,r['source_start_byte'],p,128,r)
            if x:
                held.append(dict(sample=r['sample'],**x));counts[p]+=1
        assert counts=={k:256 for k in (64,128,256,512)}
        print('training',collections.Counter(r['p'] for r in train.values()),'held',counts)
        f.seek(0);high=corpus.stat().st_size*4//10;offsets=[]
        while f.tell()<high:
            start=f.tell();f.readline()
            if f.tell()<=high:offsets.append(start)
        np.random.default_rng(500579).shuffle(offsets)
        stream=iter(offsets)
        for p in [512,256,128,64,48,32,16,8]:
            rows=[]
            while len(rows)<4352:
                item=sample(f,next(stream),p,0)
                if item:rows.append(item)
            distill[p]=torch.tensor([r['ids'] for r in rows]),torch.tensor([r['offset'] for r in rows])
            print('distillation',p,len(rows))
    assert len(docs)==len(leads)==len(prefixes)==len(prompts)==832+1024+34816
    dest=DATA/'private_data.pt'
    with dest.open('xb') as f:
        torch.save(dict(train=train,calib=calib,held=held,distill=distill,
                        train_ids=cfg['train_ids'],selection_ids=cfg['selection_ids']),f)
    write(DATA/'data.json',dict(sha256=sha(dest),source={p.name:sha(p) for p in
        [corpus,src,old,Path(__file__),TOK/'tokenizer.json',TOK/'tokenizer.model',S19/'protocol.json']},
        train_and_dev_lengths=dict(collections.Counter(x['p'] for x in train.values())),
        calibration_size=len(calib),held_lengths=dict(counts),unique_documents=len(docs),
        distill_train=32768,distill_dev=2048))
if __name__=='__main__':main()
