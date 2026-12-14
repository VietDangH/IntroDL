"""Matched evaluation with immutable test plan, content-checked row cache and paired contrasts."""
import gzip
import statistics as st
from collections import defaultdict
from study import (sys, Path, torch, read, save_json, sha256_file, DIGEST, CORPUS, DEVICE,
                   SEEDS, METHODS, CFG, asdict, ModelConfig, math, json, hashlib, source_sha256)
from reproduction.model import PositionPolicy
from reproduction.data import load_corpus,target_panel,atomic_write
from reproduction.evaluate import score_matched, score_windows, checkpoint_model, chunks
from reproduction.diagnostics import perturb_prefix,inputs_for
from reproduction.analysis import paired_interval
from rebuild17 import unpack

LENGTHS=(128,256,384,512)
NAMES=('sinusoidal','learned_absolute','grid','rope','pi','ntk')
OWNER=dict(zip(NAMES,('sinusoidal','learned_absolute','learned_absolute','rope','rope','rope'),strict=True))
POLICIES={'grid':PositionPolicy('learned_interpolation',extent=512),
          'pi':PositionPolicy('rope_pi',factor=2.0),'ntk':PositionPolicy('rope_ntk',factor=2.0)}

def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def require(ok,why):
    if not ok:
        raise ValueError(why)

def exclusive(path,item):
    if path.exists():
        require(read(path)==item,f"Locked file differs: {path}")
    else:
        save_json(path,item)

def panel_for(docs,split):
    panel=target_panel(docs,split,512,stride=64,cap=32,seed=57)
    n=1712 if split=='validation' else 1626
    require(len(panel)==len(set(panel))==n and len(set(a for a,t in panel))==60,'Target coverage')
    manifest=[]
    for a,t in panel:
        tokens=docs[a]
        assert 512<=t<len(tokens)
        for c in LENGTHS:
            assert torch.equal(tokens[t-c:t],tokens[t-512:t][-c:])
        manifest.append(dict(article=a,target_index=t,target_id=int(tokens[t])))
    return panel,manifest

def expected(split):
    keys=set()
    for seed in SEEDS:
        for name in NAMES:
            for c in LENGTHS:
                if name=='learned_absolute' and c>256:
                    continue
                keys.add((seed,name,'matched',c))
                if split=='test' and name not in ('pi','ntk') and c in (256,512):
                    keys.add((seed,name,'blocks',c))
        if split=='validation':
            for name in ('sinusoidal','rope'):
                keys.update(((seed,name,'B',256),(seed,name,'D',512)))
    return keys

def checkpoint_paths(root,out):
    fresh=not (out/'verified17.json').exists()
    trained=read(out/'training_complete.json')
    old={} if fresh else read(out/'verified17.json')
    paths={}
    for seed in SEEDS:
        init=set()
        sampler=set()
        orders=[]
        for arm in METHODS:
            name=f'{arm}-seed{seed}'
            legacy=seed==17 and not fresh
            info=old[arm] if legacy else trained[name]
            path=(root if legacy else out)/'runs'/name/'last.pt'
            require(sha256_file(path)==info['sha256'],name)
            init.add(info['init'])
            sampler.add(fingerprint(info['sampler']))
            if not legacy:
                trace=path.with_name('order.json')
                assert sha256_file(trace)==info['order_sha256']
                order=read(trace)
                assert [r['step'] for r in order]==list(range(1,2049))
                orders.append([r['sha256'] for r in order])
            paths[seed,arm]=(path,info['sha256'])
        require(len(init)==len(sampler)==1 and (not orders or orders[0]==orders[1]==orders[2]),'Unpaired training')
    return paths,fresh

def plan(paths,split,manifest,docs):
    return dict(split=split,corpus=DIGEST,scorer=sha256_file(Path(__file__)),source=source_sha256(),
        training=asdict(CFG),seeds=list(SEEDS),step=2048,checkpoints={f'{s}/{a}':h for (s,a),(_,h) in paths.items()},
        manifest=fingerprint(manifest),targets=len(manifest),article_lengths=[len(d) for d in docs],
        rows=[list(k) for k in sorted(expected(split))],dtype='FP32',batch=8,
        native_learned_above_256='unsupported',grid='255p/511',pi='p/2',ntk='10000*2**(64/62)',
        primary='(rope512-rope256)-(sinusoidal512-sinusoidal256)',metric='target-weighted NLL in nats',
        bootstrap=dict(seed=57,unit='article',draws=2000,interval='paired percentile 95% conditional on seeds'),
        secondary='all other comparisons',selection='equal-budget last.pt only',torch=str(torch.__version__))

def historical(root,manifest):
    raw=unpack(root/'phase2-validation/matched_per_target.json.gz')
    require(raw['target_panel']==manifest and raw['corpus_sha256']==DIGEST,'Phase 2 manifest changed')
    vals={}
    for r in raw['results']:
        if r['status']!='ok' or r['policy'] not in ('native','learned_interpolation'):
            continue
        name='grid' if r['policy']=='learned_interpolation' else r['method']
        key=(17,name,'matched',r['context'])
        assert key not in vals and r['seed']==17 and r['step']==2048
        if name=='grid':
            assert r['policy_settings']['extent']==512
        vals[key]=r['target_nll']
    for name in ('sinusoidal','rope'):
        cells=unpack(root/f'phase3-diagnostics/{name}__native_per_target.json.gz')['cells']
        for cell,c in [('A',256),('C',512)]:
            assert max(abs(a-b) for a,b in zip(vals[17,name,'matched',c],cells[cell],strict=True))<1e-4
        vals[17,name,'B',256]=cells['B']
        vals[17,name,'D',512]=cells['D_unrelated']
    return vals

@torch.inference_mode()
def intervention(model,docs,panel,mode):
    losses=[]
    for batch in chunks(panel,8):
        x,y=inputs_for(docs,batch,512,DEVICE)
        if mode=='B':
            z=model(x[:,256:],offset=256,final_only=True)
        else:
            assert mode=='D'
            _,changed=perturb_prefix(x,docs,batch,256)
            assert torch.equal(x[:,256:],changed[:,256:]) and (x[:,:256]!=changed[:,:256]).any(1).all()
            z=model(changed,final_only=True)
        losses.extend(torch.nn.functional.cross_entropy(z.float(),y,reduction='none').tolist())
    return losses

def put_row(path,record):
    def write(tmp):
        with gzip.open(tmp,'wt',encoding='utf8') as f:
            json.dump(record,f,allow_nan=False,separators=(',',':'))
    atomic_write(path,write)

def register(data,k,rec,token,n,nb):
    require(k not in data and rec['key']==list(k) and rec['lock']==token,'Duplicate or mismatched row')
    v=rec['value']
    require(rec['checksum']==fingerprint(v),'Row checksum')
    if k[2]=='blocks':
        require(v['targets']==nb and math.isclose(math.exp(v['mean_nll']),v['perplexity']),'Block accounting')
    else:
        require(len(v)==n and all(math.isfinite(x) and x>=0 for x in v),'Invalid loss vector')
    data[k]=v

def effect(x,articles):
    require(set(x)==set(SEEDS),'Incomplete seed matrix')
    mean=[st.fmean(t) for t in zip(*(x[s] for s in SEEDS),strict=True)]
    v=paired_interval(mean,articles,2000)
    seeds=[st.fmean(x[s]) for s in SEEDS]
    return dict(**v,seeds=seeds,sd=st.stdev(seeds),pct=100*math.expm1(v['mean']),
                pct_ci=[100*math.expm1(a) for a in v['article_ci95']])

def subtract(x,y):
    return {s:[a-b for a,b in zip(x[s],y[s],strict=True)] for s in SEEDS}

def summarize(data,panel,split):
    require(set(data)==expected(split),'Incomplete evaluation')
    ids=[a for a,t in panel]
    def series(name,c,kind='matched'):
        return {s:data[s,name,kind,c] for s in SEEDS}
    rows={}
    blocks={}
    changes={}
    contrasts={}
    cases={}
    for name in NAMES:
        for c in LENGTHS:
            if (17,name,'matched',c) not in data:
                continue
            key=f'{name}/{c}'
            current=series(name,c)
            row=effect(current,ids)
            row['ppl']=math.exp(row['mean'])
            row['vs256']=effect(subtract(current,series(name,256)),ids)
            rows[key]=row
            if (17,name,'blocks',c) in data:
                scores=[d['mean_nll'] for d in series(name,c,'blocks').values()]
                blocks[key]=dict(seeds=scores,mean=st.fmean(scores),sd=st.stdev(scores),ppl=math.exp(st.fmean(scores)))
        if name=='learned_absolute':
            continue
        A=series(name,256)
        C=series(name,512)
        changes[name]=subtract(C,A)
        if split=='validation' and name in ('sinusoidal','rope','grid'):
            if name!='grid':
                B=series(name,256,'B')
                D=series(name,512,'D')
                for label,x,y in [('B-A',B,A),('C-B',C,B),('C-D',C,D)]:
                    contrasts[name+'/'+label]=effect(subtract(x,y),ids)
            ds=list(map(st.fmean,zip(*(changes[name][s] for s in SEEDS),strict=True)))
            ranked=sorted(range(len(ds)),key=ds.__getitem__)
            for label,i in zip(('gain','median','harm'),(ranked[0],ranked[len(ds)//2],ranked[-1])):
                case=dict(article=panel[i][0],target=panel[i][1],delta=ds[i],
                          by_seed=[changes[name][s][i] for s in SEEDS],
                          p256=math.exp(-st.fmean(A[s][i] for s in SEEDS)),p512=math.exp(-st.fmean(C[s][i] for s in SEEDS)))
                if name!='grid':
                    case['intact_minus_donor']=st.fmean(C[s][i]-D[s][i] for s in SEEDS)
                cases[name+'/'+label]=case
    for left,right in [('rope','sinusoidal'),('grid','rope'),('pi','rope'),('ntk','rope'),('ntk','pi'),('grid','learned_absolute')]:
        label=left+'-'+right+'/'
        for c in LENGTHS:
            if (17,right,'matched',c) in data:
                contrasts[label+str(c)]=effect(subtract(series(left,c),series(right,c)),ids)
        if right in changes:
            contrasts[label+'change']=effect(subtract(changes[left],changes[right]),ids)
    return dict(split=split,targets=len(panel),articles=len(set(ids)),rows=rows,blocks=blocks,contrasts=contrasts,cases=cases)

def execute(root,action):
    out=root/'final-topic57'
    split='validation' if action=='validation' else 'test'
    assert sha256_file(CORPUS)==DIGEST and torch.cuda.is_available()
    corpus=load_corpus(CORPUS)
    docs=corpus['splits'][split]
    paths,fresh=checkpoint_paths(root,out)
    panel,manifest=panel_for(docs,split)
    directory=out/split
    directory.mkdir(exist_ok=True)
    lock=plan(paths,split,manifest,docs)
    if split=='test':
        val=read(out/'validation/complete.json')
        assert val['summary']==sha256_file(out/'validation/summary.json')
        valplan=read(out/'validation/lock.json')
        assert fingerprint(valplan)==val['lock']
        for k in ('source','scorer','training','checkpoints','seeds','torch','corpus'):
            assert lock[k]==valplan[k]
        lock['validation']=val
    if action=='test':
        require(read(directory/'lock.json')==lock and read(directory/'manifest.json')==manifest,'Test lock mismatch')
    else:
        exclusive(directory/'manifest.json',manifest)
        exclusive(directory/'lock.json',lock)
    token=fingerprint(lock)
    print(action,token,flush=True)
    if action=='freeze':
        return
    cached=historical(root,manifest) if split=='validation' and not fresh else {}
    data={}
    nb=sum(len(d)-1 for d in docs)
    for (seed,arm),(path,digest) in paths.items():
        model,ck=checkpoint_model(path,DIGEST,DEVICE)
        assert ck['seed']==seed and ck['step']==2048 and ck['training']==asdict(CFG)
        assert model.config==ModelConfig(arm) and not model.training
        if arm=='rope' and split=='validation':
            with torch.inference_mode():
                X,_=inputs_for(docs,panel[:8],512,DEVICE)
                z=model(X,final_only=True)
                for method in ('rope_pi','rope_ntk'):
                    assert torch.equal(z,model(X,policy=PositionPolicy(method,factor=1),final_only=True))
            print('direct identity passed',seed,flush=True)
        for key in sorted(expected(split)):
            s,name,kind,c=key
            if seed!=s or OWNER[name]!=arm:
                continue
            dest=directory/('%s-%s-%s-%s.json.gz'%key)
            if not dest.exists():
                policy=POLICIES.get(name,PositionPolicy())
                if key in cached:
                    v=cached[key]
                elif kind=='matched':
                    v=score_matched(model,docs,panel,c,8,policy)
                elif kind=='blocks':
                    v=score_windows(model,docs,c,8,corpus['metadata']['pad_id'],'blocks',policy)
                else:
                    v=intervention(model,docs,panel,kind)
                put_row(dest,dict(key=list(key),lock=token,value=v,checksum=fingerprint(v),reused=key in cached))
            register(data,key,unpack(dest),token,len(panel),nb)
        print('complete',seed,arm,len(data),flush=True)
        del model,ck
    summary=summarize(data,panel,split)
    exclusive(directory/'summary.json',summary)
    exclusive(directory/'complete.json',dict(summary=sha256_file(directory/'summary.json'),lock=token,count=len(data)))
    print('verified',split,summary['contrasts']['rope-sinusoidal/change'],flush=True)

if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('validation','freeze','test')
    execute(Path(sys.argv[2]).resolve(),sys.argv[1])
