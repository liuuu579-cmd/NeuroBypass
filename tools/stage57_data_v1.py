"""Read local benchmark corpora. Match the six official PuDDing harness task files."""
import os
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
                  HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1')
import sys,json,zipfile,collections,hashlib
from pathlib import Path
from horizontal_data_v1 import DATA,CACHE,question,read_dataset
from stage1_benchmark_v2 import sha256
from full_context_experiment_v1 import write
from transformers import AutoTokenizer
from datasets import Dataset
ROOT=Path(__file__).resolve().parents[1]
BASE=Path.home()/'opt-6.7b'
ARC=ROOT.parent/'NeuroBypass-data-57/ARC-V1-Feb2018.zip'
BOOL=next((CACHE/'aps___super_glue/boolq').rglob('super_glue-validation.arrow'))
TASKS=dict(arc_challenge=1172,arc_easy=2376,boolq=3270,hellaswag=10042,piqa=1838,winogrande=1267)
NORM=('arc_challenge','hellaswag')
def rows(t):
    if t.startswith('arc_'):
        part='ARC-'+t.split('_')[1].capitalize()
        with zipfile.ZipFile(ARC) as f:
            for r in map(json.loads,f.open(f'ARC-V1-Feb2018-2/{part}/{part}-Test.jsonl')):
                q=r['question']
                prompt='Question: '+q['stem']+'\nAnswer:'
                opts=[a['text'] for a in q['choices']]
                gold=[a['label'] for a in q['choices']].index(r['answerKey'])
                yield prompt,[(prompt,' '+a) for a in opts],opts,gold
    elif t=='boolq':
        for r in Dataset.from_file(str(BOOL)):
            prompt=r['passage']+'\nQuestion: '+r['question']+'?\nAnswer:'
            opts=['no','yes']
            yield prompt,[(prompt,' '+a) for a in opts],opts,int(r['label'])
    else:
        for r in read_dataset(t,'validation'):yield question(t,r)
def prepare(out):
    out.mkdir()
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True,use_fast=True)
    encode=lambda x:tok.encode(x,add_special_tokens=False)
    assert tok.bos_token_id==2
    dest=out/'private_tasks.jsonl'
    manifest={}
    with dest.open('x') as f:
        for t,n in TASKS.items():
            lengths=[]
            for i,(prompt,pairs,opts,gold) in enumerate(rows(t)):
                seq=[];ns=[]
                for ctx,tail in pairs:
                    c=ctx.rstrip()
                    x=encode(c)
                    full=encode(ctx+tail)
                    y=full[len(x):]
                    assert x and y and x==full[:len(x)] and len(full)<=2049,(t,i,len(x),len(y))
                    seq.append(full);ns.append(len(y))
                route=[2]+encode(prompt)
                assert len(route)<=2048 and 0<=gold<len(seq) and all(len(a) for a in opts)
                lengths.append(len(route))
                f.write(json.dumps(dict(task=t,index=i,route=route,seq=seq,targets=ns,
                   chars=list(map(len,opts)),gold=gold),separators=(',',':'))+'\n')
            print(t,len(lengths),max(lengths),flush=True)
            assert len(lengths)==n
            manifest[t]=dict(n=n,max_route=max(lengths),metric='acc_norm' if t in NORM else 'acc')
    sources=[ARC,BOOL]+[DATA[t]/f'{t}-validation.arrow' for t in ('piqa','winogrande','hellaswag')]
    write(out/'inputs.json',dict(tasks=manifest,sha256=sha256(dest),program=sha256(__file__),
       sources={f.name:sha256(f) for f in sources},model={f.name:sha256(f) for f in
       [BASE/'config.json',BASE/'vocab.json',BASE/'merges.txt',*sorted(BASE.glob('pytorch_model-*.bin'))]},
       format='No special token in scored pairs. BOS + prompt to router. WinoGrande common prefix only.'))
if __name__=='__main__':prepare(Path(sys.argv[1]))
