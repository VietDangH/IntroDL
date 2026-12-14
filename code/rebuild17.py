"""Rebuild validation metrics from immutable Phase 2/4 token losses, without inference."""
import gzip
import statistics as st
from study import read, save_json, sha256_file, Path, json, math, sys, DIGEST, CORPUS
from reproduction.analysis import paired_interval
from reproduction.data import load_corpus,target_panel

def unpack(path):
    with gzip.open(path,'rt',encoding='utf8') as f:
        return json.load(f)

def rebuild(root):
    out=root/'final-topic57'
    assert len(read(out/'verified17.json'))==5
    d2=root/'phase2-validation'
    d4=root/'phase4-nope-alibi'
    manifest=d2/'target_manifest.json'
    assert sha256_file(manifest)==sha256_file(d4/manifest.name)=='4bb8128268c524908346102e5095f4dbbae149d2f2465ec62f691e1a66f44de5'
    panel=read(manifest)['targets']
    docs=load_corpus(CORPUS)['splits']['validation']
    assert panel==[dict(article=a,target_index=t,target_id=int(docs[a][t])) for a,t in target_panel(docs,'validation',512)]
    result={}
    sources={}
    for protocol in ('matched','blocks','sliding'):
        data={}
        articles=[r['article'] for r in panel] if protocol=='matched' else [i for i,d in enumerate(docs) for _ in range(len(d)-1)]
        for folder in (d2,d4):
            f=folder/(protocol+'_per_target.json.gz')
            raw=unpack(f)
            sources[str(f.relative_to(root))]=sha256_file(f)
            assert raw['protocol']==protocol and raw['split']=='validation' and raw['corpus_sha256']==DIGEST
            if protocol=='matched':
                assert raw['target_panel']==panel
            else:
                assert raw['window_article_ids']==list(range(60))
                assert read(folder/'window_target_manifest.json')['article_target_counts']==[len(d)-1 for d in docs]
            for r in raw['results']:
                assert r['seed']==17 and r['step']==2048
                if r['status']!='ok':
                    assert r['method']=='learned_absolute' and r['policy']=='native' and r['context']>256
                    continue
                k=(r['method'],r['policy'],r['policy_settings'].get('tail_seed'),r['context'])
                assert k not in data and len(r['target_nll'])==len(articles)
                data[k]=r['target_nll']
        old=read(d4/(protocol+'.json'))
        rows=[]
        for r in old['native_results']+old['learned_absolute_extensions']:
            if r['status']!='ok':
                rows.append(r)
                continue
            m,p,c=r['method'],r['policy'],r['context']
            tail=r['policy_settings'].get('tail_seed')
            def series(n):
                if p=='learned_frozen_tail_mean':
                    return list(map(st.fmean,zip(*(data[m,'learned_frozen_tail',s,n] for s in range(2000020,2000025)),strict=True)))
                return data[m,p,tail,n]
            values=series(c)
            mean=st.fmean(values)
            est=paired_interval([a-b for a,b in zip(values,series(256),strict=True)],articles)
            assert abs(mean-r['mean_nll'])<1e-9 and abs(est['mean']-r['delta_nll_vs_256'])<1e-9
            assert max(abs(x-y) for x,y in zip(est['article_ci95'],r['delta_nll_ci95']))<1e-8
            row={k:v for k,v in r.items() if k not in ('delta_nll_vs_train_context','percent_ppl_change','timing_reused_from')}
            row.update(mean_nll=mean,perplexity=math.exp(mean),delta_nll_vs_256=est['mean'],
                       percent_ppl_vs_256=100*math.expm1(est['mean']),delta_nll_ci95=est['article_ci95'],
                       percent_ppl_ci95=[100*math.expm1(x) for x in est['article_ci95']])
            rows.append(row)
        assert len(rows)==12*len(raw['contexts'])
        result[protocol]=rows
        print(protocol,len(rows),[r['percent_ppl_vs_256'] for r in rows if r['policy']=='learned_frozen_tail_mean' and r['context']==512],flush=True)
        del data,raw
    save_json(out/'regenerated.json',dict(verified=True,sources=sources,protocols=result))

if __name__=='__main__':
    assert __debug__
    rebuild(Path(sys.argv[1]))
