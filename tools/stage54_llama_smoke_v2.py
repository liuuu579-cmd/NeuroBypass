"""Small random Llama integration checks. No checkpoint access or performance claims."""
from stage54_llama_core_v1 import *
from stage54_llama_runtime_v1 import step,bind,vote,Compact
@torch.no_grad()
def worker(rank,world,out):
    from transformers import LlamaConfig,LlamaForCausalLM
    d=start(rank,world,out)
    torch.manual_seed(579)
    cfg=LlamaConfig(vocab_size=32000,hidden_size=128,intermediate_size=256,num_hidden_layers=40,
                    num_attention_heads=4,num_key_value_heads=4,attn_implementation='sdpa')
    model=LlamaForCausalLM(cfg).half().cuda().eval().requires_grad_(False)
    sample=[dict(p=128,ids=d['train'][i]['ids'][:160]) for i in d['calib'][:12]]
    check(model,sample)
    paths=[tuple(range(j,j+20)) for j in [2,3,4]]
    z=shard_docs(model,sample,paths)
    assert z.shape==(12,3,2)
    layers=list(model.model.layers)
    x=torch.tensor([sample[0]['ids'][:128]],device='cuda')
    with active_layers(model,paths[0]):
        ref=model(input_ids=x,use_cache=False,logits_to_keep=1).logits[:,-1]
    bind(model,layers,[i for i in range(40) if i not in paths[0]])
    y,c=step(model,x)
    err=(y.float()-ref.float()).abs()
    pkl=(ref.float().softmax(-1)*(ref.float().log_softmax(-1)-y.float().log_softmax(-1))).sum().item()
    print('cached prefill delta',float(err.max()),float(err.mean()),pkl,flush=True)
    assert abs(pkl)<.0001 and float(err.mean())<.01
    y2,c=step(model,y.argmax(-1,keepdim=True),c)
    assert len(c)==20 and all(c.get_seq_length(j)==129 and c[j][0].size(-2)==129 for j in range(20))
    b=model(input_ids=torch.cat([x,y.argmax(-1,keepdim=True)],1),use_cache=False,logits_to_keep=1).logits[:,-1]
    assert float((y2-b).abs().mean())<.01
    a=Compact(3).cuda()
    v=a(torch.randn(1,128,5120,device='cuda',dtype=torch.float16)).argmax(-1)
    for i in range(8):assert int(vote(v,i))==(int(v[0,0]) if len(set(v[0].tolist()))==1 else i)
    write(out/f'check{rank}.json',dict(logits=True,kv=True,compact=True,simulation=True))
    dist.destroy_process_group()
if __name__=='__main__':
    out=Path(os.environ['NEUROBYPASS_RUN_DIR'])
    w=int(os.environ['NEUROBYPASS_GPU_COUNT'])
    torch.multiprocessing.spawn(worker,nprocs=w,args=(w,out))
