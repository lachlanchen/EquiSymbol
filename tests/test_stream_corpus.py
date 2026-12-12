import tempfile
import unittest
from unittest import mock
from pathlib import Path

import torch
from safetensors.torch import load_file
from radial.stream_language import LanguageConfig,StreamLM
from research.stream_shape import ShapeDictionary
from research import train_stream_corpus as train


class Training(unittest.TestCase):
    def test_exact_restored_update(self):
        with tempfile.TemporaryDirectory() as d:
            checkpoint=Path(d)/'resume.pt'
            machine=StreamLM(LanguageConfig(width=32,depth=1,heads=2,kv=1,context=8,
                        hidden=64,vocabulary=64,tail=48,tail_rank=16))
            opt=train.optimizer(machine,.0004)
            ids=torch.randint(0,64,(2,8))
            def advance(model,optimizer):
                optimizer.zero_grad()
                loss=model(ids[:,:-1],ids[:,1:])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                optimizer.step()
                return loss.item()
            pins={'key':'tag'}
            state=train.restore_or_init(checkpoint,machine,opt,pins)
            advance(machine,opt)
            state.update(step=train.INTERVAL)
            train.atomic_state(checkpoint,dict(**state,model=machine.state_dict(),optimizer=opt.state_dict()))
            other=StreamLM(machine.cfg)
            alt=train.optimizer(other,.00008)
            with self.assertRaises(ValueError):
                train.restore_or_init(checkpoint,other,alt,{'key':'different'})
            replay=train.restore_or_init(checkpoint,other,alt,pins)
            self.assertEqual(replay,state)
            self.assertEqual(advance(machine,opt),advance(other,alt))
            self.assertTrue(all(torch.equal(x,y) for x,y in zip(machine.parameters(),other.parameters())))

    def test_folded_export_continues_training(self):
        with tempfile.TemporaryDirectory() as work,mock.patch.object(train,'BASE',Path(work)):
            c=LanguageConfig(width=32,depth=2,heads=2,kv=1,context=8,hidden=64,vocabulary=64,tail=48,tail_rank=16)
            ids=torch.randint(0,64,(2,8))
            model=StreamLM(c,torch.randperm(64))
            model.dic=ShapeDictionary(model.dic,torch.randn(64,128))
            optimizer=train.optimizer(model,.0004)
            model(ids[:,:-1],ids[:,1:]).backward()
            optimizer.step()
            output=model(ids)
            ptr=model.dic
            for step in (1024,2048):
                meta=train.export(model,ids,step)
                self.assertEqual(train.sha(train.state_path(step)),meta['weights'])
                other=StreamLM(c)
                other.load_state_dict(load_file(str(train.state_path(step))))
                self.assertIs(ptr,model.dic)
                self.assertTrue(torch.equal(output,other(ids)))
                self.assertTrue(torch.equal(output,model(ids)))
                self.assertTrue(model.training)

    def test_order_is_rank_invariant(self):
        for step in (0,1,train.STEPS-1):
            full=torch.arange(step*train.B,(step+1)*train.B)
            for size in (1,2):
                rank=[full.reshape(-1,size,train.MB)[:,i].reshape(-1,train.MB) for i in range(size)]
                self.assertTrue(torch.equal(torch.stack(rank,1).flatten(),full))

    def test_selection(self):
        a,b,c={'loss':2.},{'loss':2.019},{'loss':2.021}
        self.assertIs(train.choose(a,b),b)
        self.assertIs(train.choose(a,c),a)
        self.assertAlmostEqual(train.rate(1024),.0008)
        self.assertAlmostEqual(train.rate(train.STEPS),.000064)
        self.assertEqual(train.STEPS*train.B*train.L,11811160064)
