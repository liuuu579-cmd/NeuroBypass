"""Frozen four-length C4 replication. Run after successful GPU collection."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

LENGTHS=[64,128,256,512]
N=1536
B=5000
P=9999
SEED=480581
ROOT=Path(__file__).resolve().parents[1]
read=lambda f:json.loads(f.read_text())
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
tok=lambda x:hashlib.sha256(np.array(x,dtype='<i4').tobytes()).hexdigest()

def check(cond,name):
    if not cond:
        raise ValueError(name)

def load(out):
    done=read(out/'done.json')
    proto=read(out/'protocol.json')
    check(read(out/'status.json')['exit_code']==0 and done['passed'] and done['source_hashes_preserved'],'run failed')
    check(done['protocol_sha256']==sha(out/'protocol.json') and proto['seeds']==[579,580,581]
          and proto['records']==N and proto['lengths']==LENGTHS and proto['k']==20,'protocol')
    source=out/'private_inputs.jsonl'
    check(done['input_sha256']==proto['input_sha256']==sha(source),'inputs')
    lines=[json.loads(x) for x in source.open()]
    check(len(lines)==N,'n')
    for key in ('document_sha256','lead_sha256','prefix64_sha256','source_start_byte'):
        check(len(set(x[key] for x in lines))==N,key)
    with Path(proto['sampling']['corpus']).open('rb') as stream:
        for i,x in enumerate(lines):
            ids=x['ids']
            p=x['prompt_length']
            check(x['sample']==i and len(ids)==p+128 and tok(ids[:p])==x['prompt_sha256']
                  and tok(ids)==x['extended_sequence_sha256'] and tok(ids[:64])==x['prefix64_sha256'],'id')
            stream.seek(x['source_start_byte'])
            raw=stream.readline()
            norm=' '.join(raw.decode('utf-8').split())
            check(stream.tell()==x['source_end_byte'] and hashlib.sha256(raw).hexdigest()==x['source_raw_sha256']
                  and hashlib.sha256(norm.encode()).hexdigest()==x['document_sha256'],'source')
    labels={}
    errors=[]
    for rank in range(3):
        f=out/f'private_labels_{rank:03d}.jsonl'
        receipt=read(out/f'worker_{rank:03d}.json')
        check(sha(f)==done['labels_sha256'][f.name]==receipt['labels_sha256'] and receipt['replay_count']==2,'labels')
        errors.append(receipt['replay_max_error'])
        for j,line in enumerate(f.open()):
            label=json.loads(line)
            i=rank+3*j
            check(all(label[k]==lines[i][k] for k in ('sample','prompt_length','prompt_sha256','extended_sequence_sha256')),'order')
            labels[i]=label
    check(sorted(labels)==list(range(N)) and max(errors)<=1.e-6,'replay')
    lengths=np.array([x['prompt_length'] for x in lines])
    check(all((lengths==p).sum()==384 for p in LENGTHS),'groups')
    c=np.array([labels[i]['choices'] for i in range(N)])
    y=np.array([[labels[i][k] for i in range(N)] for k in ['kl','nll']])
    check(c.shape==(N,3) and c.dtype.kind in 'iu' and c.min()>=0 and c.max()<8,'routes')
    check(y.shape==(2,N,4,8) and np.isfinite(y).all() and y.min()>-1e-5,'targets')
    return c,y,lengths,max(errors)

def estimate(z,c,w):
    # Each draw has total weight 1 within the current length.
    fixed=w@z
    selected=w@z[np.arange(len(z))[:,None],c]
    freq=(w@np.eye(8)[c].reshape(len(c),24)).reshape(-1,3,8)
    shuffled=(freq*fixed[:,None,:]).sum(-1)
    return np.column_stack([fixed[:,0],fixed[:,1],selected.mean(1),shuffled.mean(1),
                            w@z.min(1),fixed[:,0]-selected.mean(1),fixed[:,1]-selected.mean(1),
                            (shuffled-selected).mean(1),shuffled-selected,selected])

FIELDS=['static256','static800','dynamic','within_length_shuffle','oracle','vs256','vs800','matching',
        'match579','match580','match581','dyn579','dyn580','dyn581']
def summarize(values):
    intervals=np.quantile(values[1:],[.025,.975],axis=0)
    return {k:{'estimate':float(values[0,i]),'ci95':intervals[:,i].tolist()} for i,k in enumerate(FIELDS)}

def evaluate(c,y,lengths):
    rng=np.random.default_rng(SEED)
    shuffle_rng=np.random.default_rng(SEED+1)
    vals={}
    counts={}
    null=np.zeros(P)
    for p in LENGTHS:
        group=lengths==p
        n=int(group.sum())
        choices=c[group]
        counts[str(p)]=[np.bincount(col,minlength=8).tolist() for col in choices.T]
        weights=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=B)])/n
        for k,metric in enumerate(['kl','nll']):
            for segment,idx in [('first32',slice(0,1)),('later96',slice(1,4)),('all128',slice(0,4))]:
                z=y[k,group,idx].mean(1)
                stat=estimate(z,choices,weights)
                vals.setdefault(metric+'_'+segment,[]).append(stat)
                if metric=='kl' and segment=='first32':
                    for t in range(P):
                        null[t]+=z[np.arange(n)[:,None],choices[shuffle_rng.permutation(n)]].mean()/4
    results={}
    for k,blocks in vals.items():
        pooled=np.mean(blocks,axis=0)
        results[k]={'pooled':summarize(pooled),
                    'lengths':{str(p):summarize(block) for p,block in zip(LENGTHS,blocks)}}
        check(abs(pooled[0,7]-(pooled[0,3]-pooled[0,2]))<1e-12,'matching')
    for kind in ('kl','nll'):
        for k in FIELDS:
            if k=='oracle':
                continue
            first,later,full=[results[kind+'_'+key]['pooled'][k]['estimate'] for key in ['first32','later96','all128']]
            check(abs(first*.25+later*.75-full)<1e-10,'window identity')
    primary=results['kl_first32']['pooled']
    pvalue=float((1+np.sum(null<=primary['dynamic']['estimate']+1e-12))/(P+1))
    return {'metrics':results,'route_counts_by_length_and_seed':counts,'permutation_p_one_sided':pvalue,
            'null_mean':float(null.mean()),'bootstrap_repeats':B,'permutations':P,'bootstrap_seed':SEED,'permutation_seed':SEED+1}


def diagnose(c,y):
    result={}
    for name,s in [('first32',slice(0,1)),('later96',slice(1,4)),('all128',slice(0,4))]:
        z=y[0,:,s].mean(1)
        gap=z[:,0]-z[:,1]
        gain=z[:,1,None]-z[np.arange(len(z))[:,None],c]
        result[name]=dict(fixed256_better=int((gap<0).sum()),fixed800_better=int((gap>0).sum()),
            best_counts_first_tiebreak=np.bincount(z.argmin(1),minlength=8).tolist(),
            means=z.mean(0).tolist(),two_route_oracle=float(z[:,:2].min(1).mean()),
            gain_vs800=float(np.maximum(gain,0).mean()),loss_vs800=float(np.maximum(-gain,0).mean()),
            improved_vs800=int((gain>0).sum()),worse_vs800=int((gain<0).sum()),equal_vs800=int((gain==0).sum()))
    return result

def fmt(d):
    lo,hi=d['ci95']
    return f"{d['estimate']:+.6f} [{lo:+.6f}, {hi:+.6f}]"

def report(r):
    main=r['metrics']['kl_first32']
    rows=['# Stage48　同长度提示词能否帮冻结路由器选层','',
          '按[预先确定的方案](STAGE48_REPLICATION_PROTOCOL_20261217.zh-CN.md)，在同一 C4 存档新抽 1,536 篇文档，每档长度 384 篇。OPT-13B 每次跳过 20/40 层。Stage19 三个冻结路由器各自只看完整提示词，选一次组合，后续 128 个目标位置保持不变。按种子分别评分后取平均。','',
          '## 首要结果','',
          f"在首 32 个预测位置，同长度组内打乱路径相对动态的平均 KL 差为 {fmt(main['pooled']['matching'])}。联合置换三个种子的路径 9,999 次，单侧 p={r['permutation_p_one_sided']:.4f}。正差值表示动态路由降低损失。",'',
          '|提示词长度（含 BOS）|打乱 KL|动态 KL|匹配收益及 95% 区间|种子 579|580|581|',
          '|---|---:|---:|---:|---:|---:|---:|']
    for p,g in list(main['lengths'].items())+[('等权',main['pooled'])]:
        cd='|'.join(f"{g['match'+str(seed)]['estimate']:+.6f}" for seed in r['seeds'])
        rows.append(f"|{p}|{g['within_length_shuffle']['estimate']:.6f}|{g['dynamic']['estimate']:.6f}|{fmt(g['matching'])}|{cd}|")
    rows+=['','## 固定组合与续写窗口','',
           '固定 256 与固定 800 分别使用 256 和 800 篇训练文档确定同库索引 0 和 1。打乱保留每个长度组、每个种子的组合使用频率，报告其精确期望。Oracle 事后看到未来评分，按文档和指标从八个组合中取最小损失，整个对应窗口只选一次。','',
           '|指标与窗口|固定 256|固定 800|动态|组内打乱|Oracle|','|---|---:|---:|---:|---:|---:|']
    items=[(metric.upper()+' '+label,r['metrics'][metric+'_'+win]['pooled'])
           for metric in ('kl','nll') for win,label in [('first32','首 32'),('later96','后 96'),('all128','全 128')]]
    for label,g in items:
        rows.append('|'+label+'|'+'|'.join(f"{g[k]['estimate']:.6f}" for k in FIELDS[:5])+'|')
    rows+=['','各对照损失减动态损失，正值对动态有利。','',
           '|指标与窗口|固定 256 减动态|固定 800 减动态|打乱减动态|','|---|---:|---:|---:|']
    for label,g in items:
        rows.append('|'+label+'|'+'|'.join(fmt(g[k]) for k in FIELDS[5:8])+'|')
    d=r['diagnostic_kl']['first32']
    rows+=['','## 组合互补性诊断','',
           f"首 32 个位置，固定 256 在 {d['fixed256_better']} 篇上的 KL 更低，固定 800 在 {d['fixed800_better']} 篇上更低。事后逐篇在这两个组合间选优可得 {d['two_route_oracle']:.6f}。该值描述有答案时的机会空间，实际路由器无法查看这些答案。", '',
           f"以固定 800 为参照，在 4,608 次文档与种子配对中，动态改善 {d['improved_vs800']} 次，恶化 {d['worse_vs800']} 次，相同 {d['equal_vs800']} 次。将改善和恶化分别在全部配对上平均，两者对 KL 降幅的贡献分别为 +{d['gain_vs800']:.6f} 和 −{d['loss_vs800']:.6f}。同一文档的三次结果相关。",'',
           '## 证据范围','',
           '按长度分层、按文档配对重抽 5,000 次，每次重算路径频率，取 2.5% 和 97.5% 分位数。区间以三个现有模型为条件。除首要检验外，窗口、种子、长度、固定对照、NLL 及互补性诊断均作探索性分析。文档长度门槛不同，组间比较无法分离长度的因果作用。','',
           '对已有文档比对完整正文、开头 32 词和前 64 个 token，并隔离历史采样区间。近重复及预训练重叠仍可能存在。KL 以完整模型为参照，NLL 以真实续写为参照，均为逐 token 自然对数单位。采用真实前文逐位置评分，未测开放生成质量、吞吐量或显存。','',
           f"六篇历史训练文档重算最大误差为 {r['replay_max_error']:.3g}。原始记录与哈希位于 {r['run']}。采集和统计程序为 tools/stage48_frozen_c4_v1.py 与 tools/stage48_report_v1.py。详见[统计汇总](stage48_frozen_c4_20261217.json)。"]
    return '\n'.join(rows)+'\n'

def main():
    args=argparse.ArgumentParser()
    args.add_argument('out',type=Path)
    out=args.parse_args().out.resolve()
    c,y,lengths,err=load(out)
    result=evaluate(c,y,lengths)
    proto=read(out/'protocol.json')
    result.update(stage=48,run=str(out.relative_to(ROOT)),k=20,documents=N,seeds=proto['seeds'],
                  diagnostic_kl=diagnose(c,y),replay_max_error=err,bank_sha256=proto['bank_sha256'],
                  sampler_seed=proto['sampling']['seed'],region=[proto['sampling'][k] for k in ('region_start','region_end_exclusive')],
                  source_sha256={p.name:sha(p) for p in [Path(__file__),ROOT/'tools/stage48_frozen_c4_v1.py',
                  ROOT/'analysis/STAGE48_REPLICATION_PROTOCOL_20261217.zh-CN.md',out/'done.json',out/'protocol.json']},
                  direction='Positive deltas favor dynamic. Primary is kl_first32 matching.')
    check(result['source_sha256']['stage48_frozen_c4_v1.py']==proto['source_sha256'][str(ROOT/'tools/stage48_frozen_c4_v1.py')],'scorer')
    for name,d in result['diagnostic_kl'].items():
        check(abs(d['gain_vs800']-d['loss_vs800']-result['metrics']['kl_'+name]['pooled']['vs800']['estimate'])<1e-10,'balance')
    outputs={ROOT/'analysis/stage48_frozen_c4_20261217.json':json.dumps(result,indent=2,allow_nan=False)+'\n',
             ROOT/'analysis/STAGE48_FROZEN_C4_20261217.zh-CN.md':report(result)}
    check(not any(p.exists() for p in outputs),'new files only')
    for p,s in outputs.items():
        with p.open('x') as f:
            f.write(s)
    print(list(outputs.values())[-1])

if __name__=='__main__':
    main()
