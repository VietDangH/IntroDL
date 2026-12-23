"""Fixed Topic 57 production recipe, checkpoint verification and resumable replication."""
import json, math, sys
from dataclasses import asdict
from pathlib import Path
import torch
import reproduction.train as trainer
from reproduction.model import METHODS, ModelConfig, Decoder
from reproduction.train import initial_hash, learning_rate
from reproduction.data import sha256_file, save_json
from reproduction.phase1_gpu import source_sha256

CORPUS=Path("artifacts/wikitext2.pt")
from reproduction.config import CFG, SEEDS, DIGEST, BETAS, EPS, WEIGHT_DECAY, CLIP, MIN_LR
DEVICE=torch.device("cuda")

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

def verify(last,arm,seed,expected=None,check_init=True):
    digest=sha256_file(last)
    if expected:
        assert digest==expected, last
    state=torch.load(last,map_location='cpu',weights_only=True)
    cfg=ModelConfig(arm)
    assert state['model_config']==asdict(cfg) and state['training']==asdict(CFG)
    assert state['step']==CFG.updates and state['seed']==seed and state['corpus_sha256']==DIGEST
    groups=state['optimizer']['param_groups']
    assert [g['weight_decay'] for g in groups]==[WEIGHT_DECAY,0.]
    assert all(g['betas']==BETAS and g['eps']==EPS for g in groups)
    m=Decoder(cfg,seed)
    # CPU normal_ sampling rounds differently on Windows builds, so the
    # recorded hash is reproducible on Linux x86 (as on Colab) only.
    if check_init:
        assert state['shared_init_sha256']==initial_hash(m)
    m.load_state_dict(state['model'],strict=True)
    assert all(torch.isfinite(p).all() for p in m.parameters())
    hist=state['history']
    assert len(hist)==CFG.updates
    if last.name=='last.pt':
        assert hist==read(last.with_name('history.json'))
    for i,r in enumerate(hist,1):
        assert r['step']==i and r['supervised_targets']==CFG.targets_per_update*i
        assert math.isfinite(r['train_nll']) and math.isfinite(r['gradient_norm'])
        assert math.isclose(r['learning_rate'],learning_rate(i,CFG),rel_tol=1e-12)  # libm cos differs by 1 ulp across platforms
        assert ('validation' in r)==(i%CFG.validate_every==0)
        if i%CFG.validate_every==0:
            v=r['validation']
            assert v['targets']==1785 and math.isclose(math.exp(v['mean_nll']),v['perplexity'])
    print('verified',arm,seed,digest[:12],hist[-1]['validation']['perplexity'],flush=True)
    return dict(sha256=digest,seed=seed,method=arm,init=state['shared_init_sha256'],
                sampler=state['sampler'],elapsed=state['elapsed'],validation=hist[-1]['validation'])


def recipe():
    return dict(training=asdict(CFG), models=[asdict(ModelConfig(m)) for m in METHODS],
                seeds=list(SEEDS), corpus=DIGEST, betas=list(BETAS), eps=EPS,
                decay=WEIGHT_DECAY, clip=CLIP, min_lr=MIN_LR, source=source_sha256())

def fresh(root):
    if not torch.cuda.is_available():
        raise RuntimeError("The final recipe requires CUDA")
    assert sha256_file(CORPUS)==DIGEST
    out=root/'final-topic57'
    lock=out/'training_lock.json'
    spec=dict(recipe(),gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),
              driver=sha256_file(Path(__file__)))
    if lock.exists():
        assert read(lock)==spec, "Run directory belongs to a different configuration"
    else:
        if out.exists() and any(out.iterdir()):
            raise FileExistsError("Choose an empty study directory")
        save_json(lock,spec)
    completed={}
    for seed in SEEDS:
        paired=None
        for arm in METHODS:
            name=f'{arm}-seed{seed}'
            run=out/'runs'/name
            last=run/'last.pt'
            if (out/'training_complete.json').exists():
                assert sha256_file(last)==read(out/'training_complete.json')[name]['sha256']
            else:
                trainer.train(CORPUS,run,dict(method=arm),CFG,seed,DEVICE,resume=last.exists())
            info=verify(last,arm,seed)
            history=read(run/'history.json')
            trace=[dict(step=r['step'],sha256=r['order_sha256']) for r in history]
            check=(trace,info['init'],info['sampler'])
            if paired is None:
                paired=check
            assert check==paired, "Initialization or accepted target order differs"
            save_json(run/'order.json',trace)
            info['order_sha256']=sha256_file(run/'order.json')
            completed[name]=info
    save_json(out/'training_complete.json',completed)

if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=3 or sys.argv[1]!='fresh':
        sys.exit('Run python study.py fresh ROOT with assertions enabled')
    fresh(Path(sys.argv[2]))
