"""Check exact execution equivalence for different Llama calibration lengths."""
from stage55_evo_v1 import *
@torch.no_grad()
def main():
    d=start(0,1,Path(os.environ['NEUROBYPASS_RUN_DIR']),False)
    m=load_model();a=m.model
    raw=torch.tensor(calibration(d),dtype=torch.long,device='cuda')
    mask=evo.initial_masks(20,1,random.Random(579))[0]
    for n,b in [(2047,1),(160,8),(159,8)]:
        x=raw[:b,:n]
        captured={};states=[]
        def capture(mod,args,kw):captured.update(kw)
        def save(mod,args,out):states.append(out)
        with active_layers(m,mask):
            handles=[a.layers[0].register_forward_pre_hook(capture,with_kwargs=True)]
            handles.extend(layer.register_forward_hook(save) for layer in a.layers)
            ref=a(input_ids=x,use_cache=False,return_dict=True).last_hidden_state
            for handle in handles:handle.remove()
            h=a.embed_tokens(x)
            pos=torch.arange(n,device='cuda')[None]
            kw=dict(attention_mask=None,position_ids=pos,position_embeddings=a.rotary_emb(h,pos),use_cache=False,cache_position=pos[0])
            print(n,'mask',getattr(captured['attention_mask'],'shape',None),list(captured),captured['position_ids'].shape)
            for mode,z in [('manual',kw),('captured',captured)]:
                y=h
                for j,l in enumerate(a.layers):
                    y=l(y,**z)
                    if not torch.equal(y,states[j]):
                        print(mode,'first diff',j,float((y-states[j]).abs().max()));break
                else:print(mode,'exact',torch.equal(a.norm(y),ref))
if __name__=='__main__':main()
