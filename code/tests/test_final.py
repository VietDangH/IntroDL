import math
import unittest
from unittest.mock import patch
from reproduction.analysis import losses_by_seed, paired_contrast, summarize
from reproduction.train import TrainConfig, learning_rate
import final_eval as f

class ProtocolTests(unittest.TestCase):
    def test_published_configuration(self):
        from pathlib import Path
        from study import recipe, read
        from reproduction.train import make_optimizer
        from reproduction.model import ModelConfig, Decoder
        snapshot = read(Path(__file__).resolve().parents[2]/'docs/measurements.json')
        for key,value in recipe().items():
            if key!='source':
                self.assertEqual(value,snapshot[key])
        cfg = ModelConfig("learned_absolute",vocab_size=32,width=16,heads=2,layers=1)
        self.assertEqual(cfg.dropout,0.1)
        model = Decoder(cfg,17)
        groups = make_optimizer(model,TrainConfig().peak_lr).param_groups
        self.assertEqual([g['weight_decay'] for g in groups],[0.1,0.0])
        self.assertTrue(all(g['betas']==(0.9,0.99) and g['eps']==1e-8 for g in groups))
        self.assertTrue(any(p is model.absolute for p in groups[1]['params']))

    def test_schedule(self):
        c = TrainConfig()
        self.assertEqual(c.peak_lr,3e-4)
        self.assertEqual(c.updates*c.targets_per_update,33554432)
        self.assertAlmostEqual(learning_rate(4096,c),3e-5)

    def test_no_partial_pairing(self):
        with self.assertRaises(ValueError):
            paired_contrast({17:[2],29:[2]}, {17:[3]}, [0], 100)
        rows=[dict(seed=s,policy_settings={'tail_seed':t},target_nll=[t])
              for s,t in [(17,1),(17,3),(29,4)]]
        with self.assertRaises(ValueError):
            losses_by_seed(rows)
        self.assertEqual(losses_by_seed(rows[:2]),{17:[2]})
        with self.assertRaises(ValueError):
            losses_by_seed(rows[:1]*2)

    def test_protocol_domain(self):
        val=f.expected('validation')
        test=f.expected('test')
        self.assertEqual((len(val),len(test)),(78,87))
        self.assertNotIn((17,'learned_absolute','matched',512),test)
        self.assertIn((43,'ntk','matched',128),test)
        self.assertNotIn((29,'ntk','blocks',512),test)
        self.assertNotIn((17,'rope','D',512),test)
        with self.assertRaises(ValueError):
            f.summarize({},[],'test')

    def test_cache(self):
        key=(17,'rope','matched',256)
        rec=dict(key=list(key),value=[1.,2.],lock='valid',checksum=f.fingerprint([1.,2.]))
        d={}
        f.register(d,key,rec,'valid',2,0)
        for data,lock in [(d,'valid'),({},'other')]:
            with self.assertRaises(ValueError):
                f.register(data,key,rec,lock,2,0)
        rec['value'][0]=0.
        with self.assertRaises(ValueError):
            f.register({},key,rec,'valid',2,0)

    def test_difference_of_changes(self):
        panel=[(0,512),(0,576),(1,512)]
        vals={}
        for k in f.expected('validation'):
            s,name,kind,c=k
            shift={17:0,29:1,43:2}[s] if name=='rope' and c==512 else 0
            vals[k]=[2.+shift,3.+shift,4.+shift]
        out=f.summarize(vals,panel,'validation')
        eff=out['contrasts']['rope-sinusoidal/change']
        self.assertEqual(eff['seeds'],[0.,1.,2.])
        self.assertEqual(eff['sd'],1.)
        self.assertEqual(eff['article_ci95'],[1.,1.])
        self.assertAlmostEqual(out['rows']['rope/512']['ppl'],math.exp(4.))
        self.assertEqual(out['contrasts']['rope/D-B']['seeds'],[0.,1.,2.])
        self.assertEqual(out['contrasts']['pi512-rope256']['mean'],0.)
        self.assertEqual(out['contrasts']['rope/C-D']['mean'],0.)

if __name__=='__main__':
    unittest.main()
