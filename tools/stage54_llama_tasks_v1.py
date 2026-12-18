"""Expanded K20 Llama 2 historical tasks after the registered pilot. No refitting."""
import json,sys
from stage54_llama_eval_v2 import policy
from stage54_llama_core_v1 import *
import stage54_llama_mc_v1 as mc
PRE=ROOT/'runs/stage54_llama_questions_20261218_01'
PILOT=ROOT/'runs/stage54_llama_eval_20261218_02/k20_mc'
def prepare():
    tok=mc.LlamaTokens(tokenizer())
    src=mc.REFERENCE/'data_manifest.json'
    assert sha(src)==mc.MANIFEST_SHA
    manifest=read(src)
    path=mc.REFERENCE/'private_inputs.jsonl'
    assert sha(path)==manifest['private_inputs_sha256']
    ref={(r['task'],r['sample']):r for r in map(json.loads,path.open()) if r['task'] in mc.TASKS}
    assert len(ref)==13147
    rows=[]
    for task in (*mc.TASKS,mc.WIKI):
        name,split=('wikitext','test') if task==mc.WIKI else (task,'validation')
        assert sha(mc.DATA[name]/f'{name}-{split}.arrow')==manifest['dataset_sha256'][task]
        dataset=mc.read_dataset(name,split)
        part=mc.wiki_windows(dataset,tok) if task==mc.WIKI else [
             mc.encode_full_question(task,r,i,tok) for i,r in enumerate(dataset)]
        print(task,len(part),flush=True)
        for r in part:
            if task!=mc.WIKI:
                old=ref[task,r['sample']]
                for key in ('document_sha256','gold','normalization_lengths'):assert r[key]==old[key]
            p=r['route_ids']
            for x,n in zip(r['sequence_ids'],r['target_lengths'],strict=True):
                assert 0<len(p)<=len(x)-n and p==x[:len(p)],(task,r['sample'])
        rows.extend(part)
    PRE.mkdir()
    save=PRE/'private_tasks.jsonl'
    with save.open('x') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    write(PRE/'inputs.json',dict(task_counts=dict(collections.Counter(r['task'] for r in rows)),
         source=mc.MANIFEST_SHA,sha256=sha(save),program=sha(__file__)))

@torch.inference_mode()
def worker(rank,world,out,fit):
    start(rank,world,out,False)
    model=load_model()
    masks,default,choose=policy(fit,20)
    f=PRE/'private_tasks.jsonl'
    assert sha(f)==read(PRE/'inputs.json')['sha256']
    seen=0;checked=0
    pilot=PILOT/'private_stage54_llama_mc.jsonl'
    assert sha(pilot)==read(PILOT/'stage54_llama_mc.json')['private_scores_sha256']
    old={(r['task'],r['sample']):r for r in map(json.loads,pilot.open()) if r['task'] in mc.TASKS}
    dest=out/f'private_{rank}.jsonl'
    t=time.monotonic()
    with dest.open('x') as stream:
        for i,line in enumerate(f.open()):
            if i%world!=rank:continue
            r=json.loads(line);task=r['task']
            x=torch.tensor([r['route_ids']],device='cuda')
            action=int(choose(model.model.embed_tokens(x))[0,-1])
            # Score default, alternative TRAIN256 path and deployed decision.
            seq=[(torch.tensor([ids],device='cuda'),n) for ids,n in zip(r['sequence_ids'],r['target_lengths'],strict=True)]
            values={}
            for j in sorted({default,0,action}):
                a=mc.scores(model,seq,masks[j])
                values[j]=mc.metric_value(dict(task=task,**mc.score_fields(r,a)))
            key=(task,r['sample'])
            if key in old:
                v=old[key]
                assert v['routes']['trio']==action and v['routes']['static']==default
                for label,j in [('static',default),('trio',action)]:
                    assert values[j]==mc.metric_value(dict(task=task,**v['results'][label]))
                checked+=1
            stream.write(json.dumps([i,action,values[default],values[0],values[action]],allow_nan=False)+'\n')
            seen+=1
            if seen%500==0:print(rank,seen,round(time.monotonic()-t),flush=True)
    write(out/f'mc_{rank}.json',dict(n=seen,checked=checked,sha256=sha(dest),selection=sha(fit/'k20_selection.json'),
                                   sha_inputs=sha(PRE/'inputs.json'),default=default))
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:
        fit=Path(sys.argv[1]).resolve()
        verify_run(fit)
        launch(worker,fit)
