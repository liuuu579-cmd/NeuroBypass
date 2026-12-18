"""Read only the public source ZIP and validate every continuation. Never execute third-party sources."""
import zipfile,sys,json,hashlib
from stage57_data_v1 import *
def check(archive,dest):
    prefix='PuDDing-master/lm_evaluation_harness/lm_eval/'
    with zipfile.ZipFile(archive) as z:
        commit=z.comment.decode()
        assert commit=='1d80dabeba431d03e08949acf7ac4f26925ebaf8'
        task=z.read(prefix+'api/task.py').decode()
        assert 'target_delimiter: str = " "' in task and task.count('f"{target_delimiter}{cont}"')>=2
        templates=['arc/arc_challenge','arc/arc_easy','hellaswag/hellaswag','piqa/piqa','winogrande/default','super_glue/boolq/default']
        assert all('target_delimiter' not in z.read(prefix+'tasks/'+p+'.yaml').decode() for p in templates)
        hf=z.read(prefix+'models/huggingface.py').decode()
        assert 'self.tok_encode(context + continuation, add_special_tokens=False)' in hf
        evalpy=z.read('PuDDing-master/v23_eval.py').decode()
        for t in TASKS:
            expected='acc_norm' if t in NORM else 'acc'
            assert f"results['{t}']['{expected},none']" in evalpy
    src=ROOT/'runs/stage57_data_20261218_01'
    path=src/'private_tasks.jsonl'
    assert sha256(path)==read_json(src/'inputs.json')['sha256']
    tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True,use_fast=True)
    def encode(s):return tok.encode(s,add_special_tokens=False)
    pairs=0;questions=0
    with path.open() as f:
        for t,n in TASKS.items():
            for idx,(prompt,opts,texts,gold) in enumerate(rows(t)):
                r=json.loads(next(f))
                assert r['task']==t and idx==r['index'] and gold==r['gold'] and r['route']==[2]+encode(prompt)
                assert list(map(len,texts))==r['chars']
                for j,(context,tail) in enumerate(opts):
                    assert tail.startswith(' ')
                    if t!='winogrande':assert tail==' '+texts[j]
                    trimmed=context.rstrip()
                    target=context[len(trimmed):]+tail
                    a=encode(trimmed)
                    y=encode(trimmed+target)[len(a):]
                    assert r['seq'][j]==a+y and len(y)==r['targets'][j]
                    pairs+=1
                questions+=1
        assert not f.readline()
    assert questions==sum(TASKS.values()) and pairs==67106
    write(dest,dict(questions=questions,pairs=pairs,delimiter='space',zip_sha256=sha256(archive),
             official_commit=commit,program=sha256(__file__),scored_inputs=sha256(path)))
def read_json(path):return json.loads(path.read_text())
if __name__=='__main__':check(*map(Path,sys.argv[1:]))
