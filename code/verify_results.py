"""Offline integrity and statistics check. No GPU or model evaluation."""
import sys, json, statistics as st, math, csv
from pathlib import Path
from final_eval import (read, sha256_file, unpack, fingerprint, register, expected, summarize, SEEDS,
                        LENGTHS, NAMES, DIGEST, panel_for, load_corpus, CORPUS)
from reproduction.analysis import paired_interval

def verify(root,split,corpus=None):
    folder=root/split
    lock=read(folder/'lock.json')
    completion=read(folder/'complete.json')
    manifest=read(folder/'manifest.json')
    assert lock['split']==split and lock['seeds']==list(SEEDS)
    assert lock['corpus']==DIGEST and lock['manifest']==fingerprint(manifest)
    assert lock['step']==2048 and lock['training']['peak_lr']==1e-4
    assert completion['lock']==fingerprint(lock)
    assert completion['summary']==sha256_file(folder/'summary.json')
    assert completion['count']==len(expected(split))==len(list(folder.glob('*.json.gz')))
    assert lock['rows']==[list(k) for k in sorted(expected(split))]
    if split=='test':
        assert read(root/'validation/complete.json')==lock['validation']
    panel=[(r['article'],r['target_index']) for r in manifest]
    assert len(set(panel))==len(panel)==lock['targets']
    if corpus:
        assert manifest==panel_for(corpus['splits'][split],split)[1]
    data={}
    for k in sorted(expected(split)):
        rec=unpack(folder/('%s-%s-%s-%s.json.gz'%k))
        assert rec['reused']==(split=='validation' and k[0]==17 and k[1] not in ('pi','ntk') and (root/'verified17.json').exists())
        register(data,k,rec,completion['lock'],len(panel),sum(lock['article_lengths'])-60)
    saved=read(folder/'summary.json')
    rebuilt=summarize(data,panel,split)
    def compare(x,y):
        if isinstance(x,dict):
            assert x.keys()==y.keys()
            for k in x:compare(x[k],y[k])
        elif isinstance(x,list):
            for a,b in zip(x,y,strict=True):compare(a,b)
        elif isinstance(x,float):
            assert math.isclose(x,y,rel_tol=1e-10,abs_tol=1e-12),(x,y)
        else:
            assert x==y
    compare(saved,rebuilt)
    # Independent arithmetic from the per-seed absolute endpoint means.
    contrast=saved['contrasts']['rope-sinusoidal/change']
    for j,s in enumerate(SEEDS):
        def delta(m):
            return st.fmean(data[s,m,'matched',512])-st.fmean(data[s,m,'matched',256])
        assert abs(delta('rope')-delta('sinusoidal')-contrast['seeds'][j])<1e-12
    print(split,len(data),len(panel),contrast)
    return saved

def export(root):
    if CORPUS.is_file():
        assert sha256_file(CORPUS)==DIGEST
        corpus=load_corpus(CORPUS)
    else:
        corpus=None
    rows=[]
    for split in ('validation','test'):
        summary=verify(root,split,corpus)
        for protocol in ('rows','blocks'):
            for key,stats in summary[protocol].items():
                arm,c=key.split('/')
                for j,s in enumerate(SEEDS):
                    nll=stats['seeds'][j]
                    rows.append([split,'matched' if protocol=='rows' else protocol,arm,s,c,nll,math.exp(nll)])
    with (root/'metrics.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['split','protocol','method_or_policy','seed','context','nll','perplexity'])
        writer.writerows(rows)
    if (root/'regenerated.json').exists():
        rebuilt=read(root/'regenerated.json')
        assert rebuilt['verified']
        for mode,series in rebuilt['protocols'].items():
            for c in (256,512):
                group=[r for r in series if r['context']==c and r['policy']=='learned_frozen_tail']
                mean=next(r for r in series if r['context']==c and r['policy']=='learned_frozen_tail_mean')
                assert len(group)==5 and abs(st.mean(r['mean_nll'] for r in group)-mean['mean_nll'])<1e-10
                assert 'percent_ppl_change' not in mean
                assert abs(100*math.expm1(mean['delta_nll_vs_256'])-mean['percent_ppl_vs_256'])<1e-10

if __name__=='__main__':
    assert __debug__
    export(Path(sys.argv[1] if len(sys.argv)>1 else 'final_results'))
