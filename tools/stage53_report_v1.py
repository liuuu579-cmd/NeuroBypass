"""Stage53 stratified matching analysis. Input is the completed frozen-policy run."""
from stage53_frozen_v1 import *
import sys
METHODS=['trio','within_length_shuffle','fixed800','fixed256','original','single','oracle','matching','vs800','vs256','vs_original','vs_single']
def load_run(out):
    done=read(out/'done.json')
    cfg=read(out/'protocol.json')
    require(read(out/'status.json')['exit_code']==0 and done['passed'] and done['preserved'] and done['records']==4*N
        and done['protocol']==sha256(out/'protocol.json') and done['scores']==sha256(out/'private_scores.jsonl')
        and cfg['prompts']==sha256(out/'private_inputs.jsonl') and cfg['verified']==8,'artifacts')
    for path in [Path(__file__).parent/'stage53_frozen_v1.py',PAPER,BANK]:
        require(cfg['hashes'][str(path.resolve())]==sha256(path),'program')
    old=exclude(AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,use_fast=True))
    labels=[]
    with CORPUS.open('rb') as source:
        for i,(x,z) in enumerate(zip(map(json.loads,(out/'private_inputs.jsonl').open()),
                                   map(json.loads,(out/'private_scores.jsonl').open()),strict=True)):
            p=LENGTHS[i//N];ids=x['ids']
            source.seek(x['source_start_byte']);raw=source.readline()
            d,h=fingerprints(raw.decode('utf8').strip())
            require(sha(raw)==x['source_raw_sha256'] and x['document_sha256']==d and x['lead_sha256']==h and
                    x['prefix64_sha256']==digest(ids[:64]) and
                    cfg['sampling']['lo']<=x['source_start_byte']<source.tell()<=cfg['sampling']['hi'],'provenance')
            for cache,value in zip(old,[d,h,digest(ids[:64]),digest(ids[:p])]):
                require(value not in cache,'repeat')
                cache.add(value)
            require(x['sample']==z['sample']==i and x['prompt_length']==z['prompt_length']==p and
                    len(ids)==p+128 and digest(ids[:p])==x['prompt_sha256']==z['prompt_sha256'] and
                    digest(ids)==x['extended_sequence_sha256']==z['extended_sequence_sha256'],'identity')
            vote=z['votes']
            require(len(vote)==3 and z['compact'][1]==(vote[0] if vote.count(vote[0])==3 else 1),'decision')
            labels.append(z)
    require(len(labels)==N*4,'coverage')
    return labels

def summary(a):
    return {k:dict(estimate=float(v[0]),ci95=np.quantile(v[1:],[.025,.975]).tolist()) for k,v in zip(METHODS,a.T)}
def analyze(records):
    rng=np.random.default_rng(530581)
    perm=np.random.default_rng(530580)
    null=np.zeros(9999)
    stats={k:[] for k in ['kl','nll']}
    orig=np.array([r['choices'][0] if len(set(r['choices']))==1 else 1 for r in records])
    single,trio=np.array([r['compact'] for r in records],dtype=int).T
    require(all(c.min()>=0 and c.max()<8 for c in [trio,orig,single]),'routing')
    row=np.arange(N)
    for p in LENGTHS:
        mask=np.array([r['prompt_length']==p for r in records])
        t,o,s=trio[mask],orig[mask],single[mask]
        require(len(t)==N,'size')
        w=np.vstack([np.ones(N),rng.multinomial(N,np.full(N,1/N),size=5000)])/N
        for m in stats:
            z=np.array([r[m] for r,keep in zip(records,mask) if keep])
            require(z.shape==(N,4,8) and np.isfinite(z).all() and z.min()>-1e-6,'metrics')
            score=z.mean(1)
            y=score[row,t]
            shuffled=((w@score)*(w@np.eye(8)[t])).sum(1)
            fixed=w@np.column_stack([score[:,1],score[:,0],score[row,o],score[row,s],score.min(1)])
            actual=w@y
            values=np.column_stack([actual,shuffled,fixed,shuffled-actual,fixed[:,:4]-actual[:,None]])
            require(np.isclose(shuffled[0],np.mean(score[:,t])) and abs(actual[0]-y.mean())<1e-10,'algebra')
            stats[m].append(values)
            if m=='kl':
                for j in range(len(null)):null[j]+=score[row,perm.permutation(t)].mean()/4
    report={}
    for m,x in stats.items():
        report[m]=dict(average=summary(np.mean(x,axis=0)),by_length={p:summary(stats_p) for p,stats_p in zip(LENGTHS,x)})
    primary=report['kl']['average']['trio']['estimate']
    fidelity={}
    for k,c in [('original',orig),('trio',trio),('single',single)]:
        hit=int(((c==orig)&(c!=1)).sum())
        routes=set(c.tolist())
        bank=read(BANK)['routes']
        union=set().union(*[set(range(40))-set(bank[i]['skips']) for i in routes])
        fidelity[k]=dict(agreement=float(np.mean(c==orig)),hit=hit,
            switch_f1=float(2*hit/((c!=1).sum()+(orig!=1).sum())),switches=int((c!=1).sum()),
            histogram=np.bincount(c,minlength=8).tolist(),used_layers=sorted(union))
    return dict(metrics=report,policies=fidelity,p_one_sided=float((1+(null<=primary+1e-12).sum())/10000),
         null_kl=float(null.mean()),perm_seed=530580,bootstrap_seed=530581,permutations=9999,bootstrap=5000)

def report(d):
    def interval(x):
        lo,hi=x['ci95']
        return f"{x['estimate']:+.6f} [{lo:+.6f}, {hi:+.6f}]"
    m=d['metrics']
    k=m['kl']['average']
    v=k['matching']
    conclusion=('在这一批同源新文档上，按提示词分配路径比仅保留相同组合频率有收益。'
        if d['p_one_sided']<.05 and v['estimate']>0 else '此次主检验未能支持提示词匹配有收益。')
    rows=['# Stage53　冻结小型路由器后的新文档验证','',
       f"按[采样前确定的方案](STAGE53_PROTOCOL_20261217.zh-CN.md)，对 4,096 篇文档各预测 128 个位置。首要指标为同长度组内打乱路径相对三小模型的平均 KL 增量，结果为 {interval(v)}，单侧置换检验 p={d['p_one_sided']:.4f}。{conclusion}",
       '', '四档提示词长度各 1,024 篇。只在同长度内置换分配，保持组合使用次数并取精确期望。主检验随机打乱 9,999 次。按长度组内文档配对重采样 5,000 次，重算每个组合的出现频率，取 95% 区间。','',
       '|方案|全 128 KL ↓|全 128 NLL ↓|','|---|---:|---:|']
    for name,key in [('三小投票','trio'),('同长度打乱','within_length_shuffle'),('固定 800','fixed800'),('固定 256','fixed256'),('原三票','original'),('单路由器','single'),('逐篇 Oracle','oracle')]:
        rows.append(f"|{name}|{k[key]['estimate']:.6f}|{m['nll']['average'][key]['estimate']:.6f}|")
    rows+=['','## 其他比较','',
       '表中为对照损失减三小投票损失，正值有利于三小投票。每行使用相同文档直接配对。','',
       '|对照|KL 差及 95% 区间|NLL 差及 95% 区间|','|---|---:|---:|']
    for name,key in [('同长度打乱','matching'),('固定 800','vs800'),('固定 256','vs256'),('原三票','vs_original'),('单路由器','vs_single')]:
        rows.append(f"|{name}|{interval(k[key])}|{interval(m['nll']['average'][key])}|")
    rows+=['','|长度|三小模型 KL|打乱 KL|KL 匹配收益|','|---|---:|---:|---:|']
    for p,s in m['kl']['by_length'].items():
        rows.append(f"|{p}|{s['trio']['estimate']:.6f}|{s['within_length_shuffle']['estimate']:.6f}|{interval(s['matching'])}|")
    rows+=['','## 路由决策','',
       '|方案|换层篇数|与原三票一致|精确换层 F1|这批输入实际用过的层数|','|---|---:|---:|---:|---:|']
    for key,name in [('original','原三票'),('single','单路由器'),('trio','三小投票')]:
        z=d['policies'][key]
        rows.append(f"|{name}|{z['switches']}|{z['agreement']:.2%}|{z['switch_f1']:.2%}|{len(z['used_layers'])}|")
    rows+=['', f"三小模型在八条路径上的次数依次为 {d['policies']['trio']['histogram']}。换层以偏离固定 800 为准。精确换层 F1 只在原三票和学生都选择相同的非默认组合时计为命中。所有方案每次执行 20 层，整轮保持同一条路径。实际使用过的层数仅表示本批路径并集。",
       '', '同一 C4 存档的另一区间，按文档与词元前缀去重，不能排除近重复和预训练重合。输入分组的长度门槛不同。KL 以完整 OPT-13B 为参照，NLL 使用真实续写目标。Oracle 查看每条真实未来的损失，在同一 128 位置内选定单一最优组合。只给首要对照指定单侧检验，其余均为探索性结果，区间以当前训练模型为条件。不能用同源续写指标替代任务准确率、推理速度或跨模型验证。','',
       '[统计数据](stage53_results_20261217.json) · [采集程序](../tools/stage53_frozen_v1.py) · [核对与分析](../tools/stage53_report_v1.py)']
    return '\n'.join(rows)+'\n'
if __name__=='__main__':
    out=Path(sys.argv[1])
    labels=load_run(out)
    d=analyze(labels)
    d.update(script=sha256(__file__),run=out.name,done=sha256(out/'done.json'),stage=53)
    text=report(d)
    write(ROOT/'analysis/stage53_results_20261217.json',d)
    with (ROOT/'analysis/STAGE53_RESULTS_20261217.zh-CN.md').open('x') as f:f.write(text)
    print(text)
