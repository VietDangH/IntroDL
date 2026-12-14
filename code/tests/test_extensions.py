import math
import unittest
from random import Random

import torch

from reproduction.analysis import paired_contrast, paired_interval
from reproduction.data import TrainingBlocks
from reproduction.diagnostics import diagnose_model
from reproduction.model import Decoder, ModelConfig, PositionPolicy, alibi_slopes, phases, rotate_prefix, yarn_phases
from reproduction.synthetic import FILLERS, VALUES, draw_mapping, episode, evaluation_rows, mapping_partition, oracle
from reproduction.train import gap_positions


torch.set_num_threads(2)


class ExtensionsTest(unittest.TestCase):
    def test_context_sweep_uses_identical_ordered_labels(self):
        docs = [torch.arange(29), torch.arange(100, 123)]
        label_sequences = []
        for context in (4, 8, 16):
            stream = TrainingBlocks(docs, context, 3, 0, seed=17, order_context=16)
            labels = []
            while stream.epoch == 0:
                labels.extend(stream.take(5)[2].tolist())
            label_sequences.append(labels)
        self.assertEqual(label_sequences[0], label_sequences[1])
        self.assertEqual(label_sequences[1], label_sequences[2])
        self.assertEqual(len(label_sequences[0]), 50)

    def test_gap_histogram_matches_explicit_distances(self):
        inputs = torch.zeros((4, 9), dtype=torch.long)
        lengths = [9, 8, 5, 1]
        positions, counts = gap_positions(inputs, lengths, 9, 1, count_distances=True)
        measured = {}
        for row, n in zip(positions.tolist(), lengths, strict=True):
            for i in range(n):
                for j in range(i + 1):
                    delta = row[i] - row[j]
                    measured[delta] = measured.get(delta, 0) + 1
        self.assertEqual({k: v for k, v in counts.items() if v}, measured)
        self.assertGreater(max(measured), 8)

    def test_rotary_variants_and_alibi(self):
        x = torch.randn(2, 8)
        positions = torch.arange(2)
        rotated = rotate_prefix(x, *phases(positions, 4, 10_000, full_width=8))
        torch.testing.assert_close(rotated[..., 4:], x[..., 4:], rtol=0, atol=0)
        cos, sin = yarn_phases(torch.arange(32), 16, 10_000, 256, 2)
        torch.testing.assert_close(cos.square() + sin.square(),
                                   torch.full_like(cos, (1 + 0.1 * math.log(2)) ** 2))
        self.assertEqual(alibi_slopes(6), [1/4, 1/16, 1/64, 1/256, 1/2, 1/8])
        tokens = torch.tensor([[1, 2, 3, 4], [3, 5, 7, 9]])
        for method in ("rope", "alibi", "nope"):
            model = Decoder(ModelConfig(method, vocab_size=16, layers=1, width=32,
                                         heads=2, train_context=64), 17).eval()
            with torch.inference_mode():
                native = model(tokens, final_only=True)
                torch.testing.assert_close(native, model(tokens, offset=256, final_only=True))
                if method == "rope":
                    ids = torch.arange(4).expand_as(tokens)
                    torch.testing.assert_close(native, model(tokens, position_ids=ids, final_only=True))
                    for policy in ("rope_ntk", "rope_yarn"):
                        torch.testing.assert_close(native, model(
                            tokens, policy=PositionPolicy(policy), final_only=True), rtol=0, atol=0)

    def test_diagnostic_holdouts_have_correct_geometry(self):
        model = Decoder(ModelConfig("rope", vocab_size=64, layers=1, width=16,
                                     heads=2, train_context=16), 17).eval()
        docs = [torch.arange(40), torch.arange(20, 60)]
        report = diagnose_model(model, docs, [(0, 36), (1, 36)], 36, 2, PositionPolicy())
        self.assertLess(report["offsets"][32]["max_logit_drift"], 2e-5)
        self.assertEqual(report["attention_capture_max_logit_drift"], 0)
        self.assertEqual(report["first_unseen_query_nll_change"]["articles"], 2)
        self.assertEqual(report["first_unseen_id_only_nll_change"]["articles"], 2)
        self.assertEqual(report["score_component_rms"][36]["unrotated"], [[0.0, 0.0]])
        for head in report["attention_heads"][36]:
            self.assertAlmostEqual(sum(bin["mass"] for bin in head["bins"]), 1.0, places=6)
            self.assertEqual(sum(bin["eligible_keys"] for bin in head["bins"]), 36)

    def test_recall_controls_and_crossed_grid(self):
        rng = Random(17)
        seen = set()
        train = draw_mapping(rng, "train", seen)
        test = draw_mapping(rng, "test", seen)
        self.assertLess(mapping_partition(train), 8)
        self.assertEqual(mapping_partition(test), 9)
        for lag in (2, 32, 62):
            tokens = episode(train, 3, 64, lag, rng)
            self.assertEqual(tokens[-1 - lag], train[3])
            self.assertEqual(oracle(tokens), train[3])
        small = list(evaluation_rows("test", 8, 128, 32))
        large = list(evaluation_rows("test", 8, 256, 32))
        for (a, ans, swapped, new), (b, b_ans, b_swap, b_new) in zip(small, large, strict=True):
            self.assertTrue(all(token in FILLERS for token in b[:128]))
            self.assertEqual((a, ans, swapped, new), (b[128:], b_ans, b_swap[128:], b_new))
            self.assertIn(ans, VALUES)
            self.assertEqual(sorted(a), sorted(swapped))
            self.assertEqual(oracle(swapped), new)

    def test_paired_bootstrap_clusters_by_article_and_seed(self):
        effect = paired_interval([1, 1, 5], [0, 0, 1], samples=500)
        self.assertEqual(effect["articles"], 2)
        self.assertEqual(effect["article_ci95"], [1.0, 5.0])
        contrast = paired_contrast({17: [3, 4], 29: [2, 3]}, {17: [1, 1], 29: [2, 2]},
                                   [0, 1], samples=500)
        self.assertTrue(math.isclose(contrast["mean"], 1.5))
        self.assertEqual(contrast["seed_means"], {17: 2.5, 29: 0.5})
