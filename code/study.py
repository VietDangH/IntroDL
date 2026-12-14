"""Fixed Topic 57 production recipe, checkpoint verification and resumable replication."""
import hashlib, json, math, sys, time, platform
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import torch
import reproduction.train as trainer
from reproduction.model import METHODS, ModelConfig, Decoder
from reproduction.train import TrainConfig, initial_hash, learning_rate
from reproduction.data import sha256_file, save_json
from reproduction.phase1_gpu import source_sha256

CORPUS=Path("artifacts/wikitext2.pt")
DIGEST="c6b95a8609d5d16e6ca4da732ec21f92ef4d67c06c58fe892b6d0ba0163fb95a"
SEEDS=(17,29,43)
CFG=TrainConfig(peak_lr=1e-4,precision="fp16")
DEVICE=torch.device("cuda")

def read(p):
    return json.loads(p.read_text(encoding="utf8"))

class AuditedBlocks(trainer.TrainingBlocks):
    active = False

    def start(self):
        self.identifiers = hashlib.sha256()
        self.targets = 0
        self.retries = 0
        self.active = True

    def take(self, remaining):
        cursor, order = self.cursor, self.order
        inputs, rows, labels, count = super().take(remaining)
        if self.active:
            offsets = rows.numpy()
            width = inputs.shape[1]
            refs = order[cursor:cursor + inputs.shape[0]]
            starts = torch.tensor([(a, start + 1) for a,start,_ in refs]).numpy()
            identifiers = starts[offsets // width].copy()
            identifiers[:,1] += offsets % width
            self.identifiers.update(identifiers.tobytes())
            self.targets += count
        return inputs, rows, labels, count

    def load_state_dict(self, state):
        if self.active:
            self.identifiers = hashlib.sha256()
            self.targets = 0
            self.retries += 1
        super().load_state_dict(state)



def verify(last,arm,seed,expected=None):
    digest=sha256_file(last)
    if expected:
        assert digest==expected, last
    state=torch.load(last,map_location='cpu',weights_only=True)
    cfg=ModelConfig(arm)
    assert state['model_config']==asdict(cfg) and state['training']==asdict(CFG)
    assert state['step']==2048 and state['seed']==seed and state['corpus_sha256']==DIGEST
    m=Decoder(cfg,seed)
    assert state['shared_init_sha256']==initial_hash(m)
    m.load_state_dict(state['model'],strict=True)
    assert all(torch.isfinite(p).all() for p in m.parameters())
    hist=state['history']
    assert len(hist)==2048 and hist==read(last.with_name('history.json'))
    for i,r in enumerate(hist,1):
        assert r['step']==i and r['supervised_targets']==8192*i
        assert math.isfinite(r['train_nll']) and math.isfinite(r['gradient_norm'])
        assert r['learning_rate']==learning_rate(i,CFG)
        assert ('validation' in r)==(i%256==0)
        if i%256==0:
            v=r['validation']
            assert v['targets']==1785 and math.isclose(math.exp(v['mean_nll']),v['perplexity'])
    print('verified',arm,seed,digest[:12],hist[-1]['validation']['perplexity'],flush=True)
    return dict(sha256=digest,seed=seed,method=arm,init=state['shared_init_sha256'],
                sampler=state['sampler'],elapsed=state['elapsed'],validation=hist[-1]['validation'])

def audit(root,out):
    meta=read(root/'phase2-validation/metadata.json')
    extra=root/'phase4-nope-alibi'
    lock=read(root/'phase1_launch.json')
    assert lock['training']==asdict(CFG) and lock['seed']==17
    assert sha256_file(CORPUS)==lock['corpus_sha256']==meta['corpus_sha256']==DIGEST
    assert source_sha256()==lock['source_sha256']==meta['source_sha256']
    hashes={v['method']:v['sha256'] for v in meta['checkpoints']}
    hashes.update({m:r['checkpoint_sha256'] for m,r in read(extra/'training_summary.json').items()})
    assert set(hashes)==set(METHODS)|{'nope','alibi'}
    verified={}
    for m,h in hashes.items():
        last=(root if m in METHODS else extra)/'runs'/f'{m}-seed17'/'last.pt'
        verified[m]=verify(last,m,17,h)
    assert all((v['init'],v['sampler'])==(verified['rope']['init'],verified['rope']['sampler']) for v in verified.values())
    save_json(out/'verified17.json',verified)

def replicate(out,seeds):
    assert sha256_file(CORPUS)==DIGEST and torch.cuda.is_available()
    env=dict(source=source_sha256(),corpus=DIGEST,training=asdict(CFG),gpu=torch.cuda.get_device_name(),
             torch=str(torch.__version__),cuda=torch.version.cuda,python=platform.python_version(),driver=sha256_file(Path(__file__)))
    lock=out/'training_lock.json'
    if lock.exists():
        assert read(lock)==env
    else:
        save_json(lock,env)
    summary={}
    for seed in seeds:
        reference=None
        for arm in METHODS:
            name=f'{arm}-seed{seed}'
            folder=out/'runs'/name
            last=folder/'last.pt'
            trace=folder/'order.json'
            records=[]
            if last.exists():
                step=torch.load(last,map_location="cpu",weights_only=True)['step']
                if step:
                    records=read(trace)[:step]
                    assert len(records)==step
            native_update=trainer.update
            def audited(model,optimizer,scaler,stream,device,recipe):
                stream.start()
                try:
                    result=native_update(model,optimizer,scaler,stream,device,recipe)
                finally:
                    stream.active=False
                assert stream.targets==8192
                digest=stream.identifiers.hexdigest()
                if reference:
                    assert digest==reference[0][len(records)]
                records.append(dict(step=len(records)+1,sha256=digest,retries=stream.retries))
                if len(records)%256==0:
                    save_json(trace,records)
                return result
            torch.cuda.reset_peak_memory_stats()
            if len(records)!=2048:
                with patch.object(trainer,'TrainingBlocks',AuditedBlocks),patch.object(trainer,'update',audited):
                    trainer.train(CORPUS,folder,dict(method=arm),CFG,seed,DEVICE,resume=last.exists())
            assert len(records)==2048
            info=verify(last,arm,seed)
            pair=([r['sha256'] for r in records],info['init'],info['sampler'])
            if reference is None:
                reference=pair
            assert pair==reference
            info['order_sha256']=sha256_file(trace)
            info['retries']=sum(r['retries'] for r in records)
            peak=folder/'peak.json'
            if not peak.exists():
                save_json(peak,dict(allocated=torch.cuda.max_memory_allocated(),reserved=torch.cuda.max_memory_reserved()))
            summary[name]=dict(**info,**read(peak))
            save_json(out/'training_summary.json',summary)
    save_json(out/'training_complete.json',summary)

if __name__=='__main__':
    assert __debug__
    action,folder=sys.argv[1:]
    root=Path(folder).resolve()
    out=root/'final-topic57'
    out.mkdir(exist_ok=True,parents=True)
    if action=='audit':
        audit(root,out)
    elif action=='replicate':
        assert len(read(out/'verified17.json'))==5 and read(out/'regenerated.json')['verified']
        replicate(out,SEEDS[1:])
    elif action=='fresh':
        replicate(out,SEEDS)
    else:
        raise ValueError(action)
