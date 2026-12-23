import math
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import torch

from reproduction.data import TrainingBlocks, articles_from_rows, target_panel
from reproduction.evaluate import evaluate, evaluation_windows, metrics, score_matched, score_windows
from reproduction.model import LEGACY_DENSE, Decoder, ModelConfig, PositionPolicy, frozen_tail, phases, rotate_pairs
from reproduction.train import TrainConfig, initial_hash, train


torch.set_num_threads(2)


def model_options(method):
    return dict(method=method, train_context=4, layers=1, width=16, heads=2)


def fixture_model(method):
    return Decoder(ModelConfig(vocab_size=32, **model_options(method)), seed=17).eval()


class PositionsTest(unittest.TestCase):
    def test_roformer_rotation_matches_complex_reference(self):
        rng = torch.Generator().manual_seed(57)
        q, k = torch.randn(2, 64, generator=rng, dtype=torch.float64)
        positions = torch.tensor([17, 111], dtype=torch.float64)
        cos, sin = phases(positions, 64, 10_000)
        queries, keys = rotate_pairs(torch.stack((q, k)), cos, sin)
        complex_ref = torch.view_as_complex(torch.stack((q, k)).reshape(2, 32, 2)) * torch.complex(cos, sin)
        torch.testing.assert_close(torch.stack((queries, keys)), torch.view_as_real(complex_ref).flatten(1))
        self.assertAlmostEqual(float(queries.norm()), float(q.norm()), places=12)
        expected = q @ rotate_pairs(k, *phases(positions[1] - positions[0], 64, 10_000))
        self.assertAlmostEqual(float(queries @ keys), float(expected), places=12)
        shifted = rotate_pairs(torch.stack((q, k)), *phases(positions + 2048, 64, 10_000))
        self.assertAlmostEqual(float(shifted[0] @ shifted[1]), float(expected), places=11)

    def test_causality_shared_initialization_and_native_offsets(self):
        tokens = torch.tensor([[1, 2, 3, 4]])
        changed = torch.tensor([[1, 2, 9, 27]])
        methods = [fixture_model(name) for name in ("sinusoidal", "learned_absolute", "rope")]
        self.assertEqual(len({initial_hash(model) for model in methods}), 1)
        for model in methods:
            torch.testing.assert_close(model(tokens)[:, :2], model(changed)[:, :2])
            torch.testing.assert_close(model(tokens)[:, -1], model(tokens, final_only=True))
        rope = methods[-1]
        torch.testing.assert_close(rope(tokens), rope(tokens, offset=128))
        torch.testing.assert_close(rope(tokens), rope(tokens, policy=PositionPolicy("rope_pi", factor=1)))
        self.assertFalse(methods[1].supports(5))
        with self.assertRaisesRegex(ValueError, "index 4"):
            methods[1](torch.cat((tokens, tokens[:, :1]), dim=1))

    def test_learned_extension_endpoints_and_gradients(self):
        model = fixture_model("learned_absolute")
        tail = frozen_tail(model.config, 42, 8)
        frozen = PositionPolicy("learned_frozen_tail", tail=tail.requires_grad_())
        interp = PositionPolicy("learned_interpolation", extent=8)
        shorter = torch.tensor([[0, 1, 2, 3]])
        torch.testing.assert_close(model(shorter), model(shorter, policy=frozen), rtol=0, atol=0)
        torch.testing.assert_close(model(shorter), model(
            shorter, policy=PositionPolicy("learned_interpolation", extent=4)), rtol=0, atol=0)
        rows = model._learned_positions(torch.tensor([0, 7]), interp, 7)
        torch.testing.assert_close(rows, model.absolute[[0, 3]], rtol=0, atol=0)
        model(shorter.repeat(1, 2), policy=frozen).square().mean().backward()
        self.assertIsNone(tail.grad)
        self.assertGreater(float(model.absolute.grad.norm()), 0)
        self.assertGreater(float(model.blocks[0].to_q.weight.grad.norm()), 0)

    def test_performer_lm_embedding_and_head(self):
        model = fixture_model("rope")
        tokens = torch.tensor([[1, 2, 3, 4]])
        states = {}

        def capture_embedding(module, inputs, output):
            states["input"] = output

        def capture_final_norm(module, inputs, output):
            states["output"] = output

        with torch.inference_mode():
            embedding_hook = model.input_dropout.register_forward_hook(capture_embedding)
            norm_hook = model.final_norm.register_forward_hook(capture_final_norm)
            logits = model(tokens)
            embedding_hook.remove()
            norm_hook.remove()
            torch.testing.assert_close(states["input"], model.embedding(tokens), rtol=0, atol=0)
            torch.testing.assert_close(logits, model.output(states["output"]), rtol=0, atol=0)
        self.assertNotEqual(model.output.weight.data_ptr(), model.embedding.weight.data_ptr())
        block = model.blocks[0]
        self.assertIsNone(block.to_q.bias)
        self.assertIsNone(block.attention_out.bias)
        self.assertIsNotNone(block.mlp_in.bias)
        self.assertIsNotNone(block.mlp_out.bias)

    def test_untagged_checkpoint_uses_legacy_layout(self):
        old = ModelConfig.from_checkpoint({"method": "rope", "vocab_size": 32, "train_context": 4,
                                           "layers": 1, "width": 16, "heads": 2, "dropout": 0.1})
        model = Decoder(old, seed=17)
        self.assertEqual(old.backbone, LEGACY_DENSE)
        self.assertIsNone(model.output)
        self.assertIn("blocks.0.qkv.weight", model.state_dict())
        self.assertNotIn("output.weight", model.state_dict())

    def test_additive_arms_use_unscaled_position_inputs(self):
        tokens = torch.tensor([[1, 2, 3, 4]])
        for method in ("sinusoidal", "learned_absolute"):
            with self.subTest(method=method), torch.inference_mode():
                model = fixture_model(method)
                inputs = []
                hook = model.input_dropout.register_forward_hook(
                    lambda module, args, output: inputs.append(output)
                )
                model(tokens)
                hook.remove()
                if method == "sinusoidal":
                    expected = torch.cat((torch.zeros(8), torch.ones(8)))
                else:
                    expected = model.absolute[0]
                torch.testing.assert_close(inputs[0][0, 0], model.embedding(tokens)[0, 0] + expected,
                                           rtol=0, atol=0)


class DataEvaluationTest(unittest.TestCase):
    def test_reconstruct_articles_and_preserve_exact_quota(self):
        docs = articles_from_rows(["", " = Alpha = ", "", "= a = b =", "words",
                                   "", " = Beta = ", "", "end"])
        self.assertEqual(docs, ["= Alpha =\n\n= a = b =\nwords", "= Beta =\n\nend"])
        tensors = [torch.arange(10), torch.arange(11, 16)]
        stream = TrainingBlocks(tensors, context=4, microbatch=2, pad_id=0, seed=42)
        inputs, _, prefix, _ = stream.take(1)
        state = stream.state_dict()
        remainder = stream.take(100)
        stream.load_state_dict(state)
        replay = stream.take(100)
        self.assertTrue(torch.equal(inputs, replay[0]))
        self.assertTrue(torch.equal(remainder[2], replay[2]))
        self.assertEqual(len(replay[1]), replay[3])
        rest = stream.take(100)
        if stream.epoch == 0:
            rest_labels = torch.cat((rest[2], stream.take(100)[2]))
        else:
            rest_labels = rest[2]
        self.assertEqual(sorted(torch.cat((prefix, replay[2], rest_labels)).tolist()),
                         list(range(1, 10)) + list(range(12, 16)))

    def test_matched_windows_and_full_protocols(self):
        docs = [torch.arange(12), torch.arange(10)]
        panel = target_panel(docs, "test", 8)
        self.assertEqual(panel, [(0, 8), (1, 8)])
        model = fixture_model("rope")
        for context in (4, 8):
            scores = score_matched(model, docs, panel, context, 2)
            _, target = panel[0]
            with torch.inference_mode():
                logit = model(docs[0][target - context:target].unsqueeze(0))[0, -1]
            self.assertAlmostEqual(scores[0], float(-logit.log_softmax(0)[target]), places=5)
        for protocol in ("blocks", "sliding"):
            for context in (1, 4, 8):
                windows = list(evaluation_windows(docs, context, protocol, stride=2))
                for article, doc in enumerate(docs):
                    targets = [t for a, _, end, first in windows if a == article for t in range(first, end + 1)]
                    self.assertEqual(targets, list(range(1, len(doc))))
                output = score_windows(model, docs, context, 2, 0, protocol, PositionPolicy())
                self.assertEqual(output["targets"], 20)
        self.assertAlmostEqual(metrics([math.log(2), math.log(8)])["perplexity"], 4.0)

    def test_resume_matches_continuous_training_and_evaluate(self):
        root = Path("artifacts") / f"test-{uuid4().hex}"
        root.mkdir(parents=True)
        self.addCleanup(shutil.rmtree, root)
        self._check_resume(root)

    def _check_resume(self, root):
            corpus = root / "corpus.pt"
            docs = [torch.arange(14), torch.arange(12)]
            torch.save({"metadata": {"vocab_size": 32, "pad_id": 0},
                        "splits": dict(train=docs, validation=docs, test=docs)}, corpus)
            config = TrainConfig(precision="fp32", updates=3, warmup=1, targets_per_update=9, microbatch=2,
                                 validate_every=1)
            common = ({**model_options("learned_absolute"), "dropout": 0.1},
                      config, 17, torch.device("cpu"))
            full = train(corpus, root / "full", *common)
            from reproduction import train as train_module
            original = train_module.update
            calls = 0

            def interrupt(*args):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise KeyboardInterrupt()
                return original(*args)

            with patch("reproduction.train.update", side_effect=interrupt):
                with self.assertRaises(KeyboardInterrupt):
                    train(corpus, root / "resumed", *common)
            resumed = train(corpus, root / "resumed", *common, resume=True)
            legacy_options = {**common[0], "backbone": LEGACY_DENSE, "dropout": 0.1}
            with self.assertRaisesRegex(ValueError, "Cannot resume performer_dense weights as legacy_dense"):
                train(corpus, root / "resumed", legacy_options, *common[1:], resume=True)
            before, after = [torch.load(p, weights_only=True) for p in (full, resumed)]
            self.assertEqual(before["sampler"], after["sampler"])
            self.assertEqual([r["order_sha256"] for r in before["history"]],
                             [r["order_sha256"] for r in after["history"]])
            for name, tensor in before["model"].items():
                torch.testing.assert_close(tensor, after["model"][name], rtol=0, atol=0)
            result = evaluate(corpus, [resumed], split="test", contexts=[4, 8], protocol="matched",
                              batch_size=2, device=torch.device("cpu"), tail_draws=2, limit=None)
            rows = result["results"]
            self.assertEqual(rows[1]["status"], "unsupported")
            self.assertEqual(rows[1]["targets"], 0)
            for i in (0, 2, 3, 4, 5, 6, 7):
                self.assertEqual(rows[i]["targets"], 2)
                self.assertTrue(math.isfinite(rows[i]["perplexity"]))


if __name__ == "__main__":
    unittest.main()
