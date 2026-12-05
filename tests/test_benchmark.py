"""Check the anchor/bonus alignment and denominators independently of model quality."""
import unittest

import torch

from src.eval.benchmark import evaluate_prompt, summarize


class CounterTarget:
    def __call__(self, ids):
        expected = (ids + 1) % 8
        logits = torch.full((*ids.shape, 8), -torch.inf).scatter_(-1, expected[..., None], 0.)
        return ids[..., None], logits, None


class CounterDraft:
    def __init__(self, miss_second=False):
        self.miss_second = miss_second

    def propose(self, features, anchor, length, sample):
        assert torch.equal((features[:, -1, 0] + 1) % 8, anchor)
        offsets = torch.arange(1, length + 1)
        if self.miss_second and length == 2:
            offsets[1] += 1
        ids = (anchor[:, None] + offsets) % 8
        logits = torch.full((*ids.shape, 8), -torch.inf).scatter_(-1, ids[..., None], 0.)
        return ids, logits


class BenchmarkTests(unittest.TestCase):
    def measure(self, limit, temp, miss_second):
        counts = dict(rounds=0, offered=[0, 0], accepted=[0, 0])
        evaluate_prompt(CounterTarget(), CounterDraft(miss_second), [0],
                        dict(max_new_tokens=limit, temperature=temp, top_p=1.0),
                        torch.device("cpu"), set(), counts)
        return summarize("counter", counts)

    def test_full_blocks_with_target_bonus(self):
        result = self.measure(6, 0, False)
        self.assertEqual(result["rounds"], 2)
        self.assertEqual(result["average_accept_length"], 2)
        self.assertEqual(result["position_accept_rates"], [1, 1])

    def test_second_position_rejected_and_corrected(self):
        for temperature in (0, 0.8):
            with self.subTest(temperature=temperature):
                result = self.measure(5, temperature, True)
                self.assertEqual(result["rounds"], 2)
                self.assertEqual(result["accept_rate"], 0.5)
                self.assertEqual(result["position_accept_rates"], [1, 0])
