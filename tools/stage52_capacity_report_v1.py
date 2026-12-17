"""Validate GPU capacity timings and summarize latency distributions."""
from stage52_capacity_v1 import *
import sys
def main():
    out=Path(sys.argv[1])
    manifest=read(out/'capacity.json')
    trace=out/'private_capacity.jsonl'
    require(read(out/'status.json')['exit_code']==0 and manifest['trace']==sha256(trace) and manifest['passed'],'run')
    require(all(sha256(ROOT/'tools'/k)==v for k,v in manifest['programs'].items()),'source')
    data=workload()
    freq,keep,priority=make_state()
    samples=list(map(json.loads,trace.open()))
    require(len(samples)==len(data)*10,'records')
    stats={};tokens={}
    val={}
    for cap in CAPS:
        cols=[]
        for rnd in [0,1]:
            chunk=[x for x in samples if x[:2]==[rnd,cap]]
            order=list(range(len(data)))
            if rnd:order.reverse()
            require(order==[x[2] for x in chunk],'row order')
            seq=[data[i][3] for i in order]
            require(seq==[x[3] for x in chunk] and simulate(seq,table(keep,priority,cap))==[x[4] for x in chunk],'actions')
            for _,_,i,_,_,ms,peak,token in chunk:
                require(tokens.setdefault(i,token)==token and peak>=manifest['block']*cap and ms>0,'measurement')
            cols.append(np.array([x[4:7] for x in sorted(chunk,key=lambda x:x[2])]))
        z=np.stack(cols)
        loaded=z[:,:,0];ms=z[:,:,1]
        val[cap]=ms.mean(0)
        stats[cap]=dict(peak_gib=float(z[:,:,2].max()/2**30),requests_with_load=int((loaded>0).sum()),
            layers=int(loaded.sum()),mean_ms=float(ms.mean()),median_ms=float(np.median(ms)),
            p95_ms=float(np.quantile(ms,.95)),p99_ms=float(np.quantile(ms,.99)),
            mean_load_ms=float(ms[loaded>0].mean()) if np.any(loaded>0) else None,
            mean_no_load_ms=float(ms[loaded==0].mean()),per_round_mean_ms=ms.mean(1).tolist(),
            by_layer_count={str(int(n)):dict(count=int((loaded==n).sum()),mean_ms=float(ms[loaded==n].mean())) for n in np.unique(loaded)})
    rng=np.random.default_rng(SEED+1)
    ix=rng.integers(len(data),size=(5000,len(data)))
    for k,d in stats.items():
        delta=val[k]-val[24]
        d.update(difference_to_24_ms=float(delta.mean()),ci95_difference=np.quantile(delta[ix].mean(1),[.025,.975]).tolist())
    info=dict(stage=52,sha256=sha256(__file__),receipt=sha256(out/'capacity.json'),capacities=stats,
              decisions=np.bincount([x[3] for x in data],minlength=8).tolist(),replayed=len(samples),seed=SEED+1)
    lines=['# Stage52　常驻 20 到 24 层的首 token 实测','',
        '本轮在同一张 RTX 6000 Ada 上固定执行 20 层。保持 Stage50 三小模型决策不变，测量 GPU 上多保留几层权重带来的延迟变化。每种容量都允许使用全部八个候选。','',
        '|常驻层数|峰值 GiB|有换入的请求 / 1,536|换入层数|平均 ms|中位数 ms|P95 ms|P99 ms|',
        '|---:|---:|---:|---:|---:|---:|---:|---:|']
    for k,r in stats.items():
        lines.append(f"|{k}|{r['peak_gib']:.3f}|{r['requests_with_load']}|{r['layers']}|{r['mean_ms']:.3f}|{r['median_ms']:.3f}|{r['p95_ms']:.3f}|{r['p99_ms']:.3f}|")
    lines+=['', '## 额外开销','',
        '逐条提示词平均两轮延迟，减去常驻 24 层的对应时间。正值表示需要额外等待。区间只描述固定请求顺序下的观测差异。','',
        '|常驻层数|相对 24 层的平均增量 ms|配对 95% 区间|有换入时均值 ms|无换入时均值 ms|',
        '|---:|---:|---:|---:|---:|']
    for k,r in stats.items():
        lo,hi=r['ci95_difference']
        moved='无样本' if r['mean_load_ms'] is None else f"{r['mean_load_ms']:.2f}"
        lines.append(f"|{k}|{r['difference_to_24_ms']:+.3f}|[{lo:+.3f}, {hi:+.3f}]|{moved}|{r['mean_no_load_ms']:.2f}|")
    lines+=['',f"输入为 768 条已评测提示词。C4 的四种长度、HellaSwag、PIQA、WinoGrande 和 Wiki 各随机抽取 96 条，打乱后正反序各跑一轮，同时反转容量顺序。八条路径的实际选择次数为 {info['decisions']}。每种容量都以默认路径加额外高频层热启动，缺层时才从 CPU 换入。使用 [Stage52 回放方案](STAGE52_RESIDENCY_20261217.zh-CN.md) 确定保留顺序。", '',
       '在 7,680 个请求上逐条核验了路由、换入数和预测 token。另对每档容量强制切换候选，预热与强制切换不计时。常驻 23 层在本批输入上未发生传输，仍可能在较少出现的组合上换入权重。24 层是覆盖整个候选库的最小常驻集合。',
       '', '单请求计时从 GPU 输入 ID 准备完成至 CPU 拿到第一个贪心 token，包括路由、换入和建立新 KV。峰值取 PyTorch 最大 CUDA 分配量。延迟分位数基于两轮全部单次观测，区间来自按输入配对重采样 5,000 次，未模拟新的换入顺序。不同容量的延迟差还会受到 GPU 状态和时段影响。与 Stage51 不同卡、不同样本，不能直接相减。这里没有测完整生成吞吐。','',
       f'[汇总](../runs/{out.name}/summary.json) · [采集程序](../tools/stage52_capacity_v1.py) · [统计与核对](../tools/stage52_capacity_report_v1.py)']
    write(out/'summary.json',info)
    with (ROOT/'analysis/STAGE52_CAPACITY_20261217.zh-CN.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print('\n'.join(lines))
if __name__=='__main__':main()
