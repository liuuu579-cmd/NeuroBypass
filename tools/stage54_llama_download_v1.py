"""Fetch only the Llama 2 13B base safetensors and metadata from ModelScope. New directory only."""
import concurrent.futures as cf,hashlib,os,sys,time,json,requests,shutil
from pathlib import Path
REPO='NousResearch/Llama-2-13b-hf'
base='https://modelscope.cn'
out=Path(sys.argv[1])
out.mkdir(exist_ok=False,parents=True)
r=requests.get(f'{base}/api/v1/models/{REPO}/repo/files?Recursive=true',timeout=25)
r.raise_for_status()
files={i['Path']:i for i in r.json()['Data']['Files'] if i['Path'].endswith(('.safetensors','.txt','.md','.model','.json','.pdf')) and not i['Path'].startswith('pytorch')}
assert len([k for k in files if k.endswith('.safetensors')])==3
def digest(f):
    h=hashlib.sha256()
    with f.open('rb') as src:
        for x in iter(lambda:src.read(4<<20),b''):h.update(x)
    return h.hexdigest()
def chunk(params):
    name,a,b=params
    f=files[name]
    url=f'{base}/models/{REPO}/resolve/master/{name}'
    for attempt in range(8):
        try:
            with requests.get(url,headers={'Range':f'bytes={a}-{b}','Accept-Encoding':'identity'},stream=True,timeout=(15,60)) as res:
                res.raise_for_status()
                if res.status_code==206:assert res.headers['Content-Range']==f"bytes {a}-{b}/{f['Size']}"
                else:assert a==0 and b==f['Size']-1
                with (out/name).open('r+b') as stream:
                    stream.seek(a)
                    for buf in res.iter_content(1<<20):
                        assert stream.tell()+len(buf)<=b+1
                        stream.write(buf)
                    assert stream.tell()==b+1
            return b+1-a
        except Exception as err:
            print('retry',name,a,type(err).__name__,attempt)
            if attempt==7:raise RuntimeError(name) from None
            time.sleep(1+attempt)
tasks=[]
for name,f in files.items():
    assert Path(name).name==name and f['Size']>0
    with (out/name).open('xb') as stream:stream.truncate(f['Size'])
    for a in range(0,f['Size'],64<<20):
        tasks.append((name,a,min(f['Size'],a+(64<<20))-1))
tasks.sort(key=lambda p:files[p[0]]['Size'])
t=time.monotonic()
with cf.ThreadPoolExecutor(8) as pool:
    done=0
    for i,v in enumerate(cf.as_completed([pool.submit(chunk,item) for item in tasks]),1):
        done+=v.result()
        if i%10==0:print(i,len(tasks),round(done/2**30,3),'GiB',round(done/(time.monotonic()-t)/1e6,1),'MB/s')
for name,f in files.items():
    assert digest(out/name)==f['Sha256'],name
    print('verified',name)
with (out/'source.json').open('x') as f:json.dump(dict(repository=REPO,files={k:{j:v[j] for j in ('Revision','Sha256','Size')} for k,v in files.items()}),f,indent=2)
