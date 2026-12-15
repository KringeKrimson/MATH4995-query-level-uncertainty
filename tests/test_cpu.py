"""Checkout-only checks for the relocated scientific modules."""
import unittest

import torch

from ic_research.normalization import phi, qwen
from ic_research.retrospective.core import localization_fixture
from ic_research.retrospective.label_sensitivity import synthetic_label_checks
from ic_research.retrospective.statistics import synthetic_checks
from ic_research.retrospective.thresholds import threshold_fixtures


class TestCpu(unittest.TestCase):
    def test_existing_retrospective_fixtures(self):
        for check in (synthetic_checks, localization_fixture, synthetic_label_checks, threshold_fixtures):
            with self.subTest(check=check.__name__):
                check()

    def test_relocated_readouts_preserve_final_row(self):
        previous_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, previous_threads)
        torch.set_num_threads(1)

        def fixture(entries, tokens, width):
            states = torch.full((entries, 1, tokens, width), 2.0, dtype=torch.float16)
            head = torch.zeros((2, width), dtype=torch.float16)
            head[0, 0] = 1
            gamma = torch.ones(width, dtype=torch.float16)
            return states, head, gamma

        phi_scores = phi.scientific_readouts(*fixture(33, 3, 8))
        _, qwen_tensors = qwen.readouts(*fixture(37, 6, 2048))
        for raw, normalized in (
            (phi_scores["R0"]["p_yes"], phi_scores["R2"]["p_yes"]),
            (qwen_tensors["R0_p_yes"], qwen_tensors["R2_p_yes"]),
        ):
            self.assertTrue(torch.equal(raw[-1], normalized[-1]))
            self.assertFalse(torch.equal(raw[:-1], normalized[:-1]))

    def test_qwen_uses_the_relocated_frozen_protocol(self):
        self.assertEqual(qwen.config()["model"]["model_revision"], "aa8e72537993ba99e69dfaafa59ed015b17504d1")
        self.assertEqual(qwen.generation().max_new_tokens, 128)


if __name__ == "__main__":
    unittest.main()
