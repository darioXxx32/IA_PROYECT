import unittest

import torch

from federated.experiments.gossip_ring import edge_rms_disagreement, mix_ring_states, state_payload_bytes


class GossipRingTests(unittest.TestCase):
    def test_directed_ring_mixes_with_predecessor_synchronously_and_preserves_sum(self):
        states = [{"w": torch.tensor([0.0])},
                  {"w": torch.tensor([2.0])},
                  {"w": torch.tensor([4.0])}]
        mixed = mix_ring_states(states)
        self.assertEqual([float(row["w"].item()) for row in mixed], [2.0, 1.0, 3.0])
        self.assertAlmostEqual(sum(float(row["w"].item()) for row in mixed), 6.0)

    def test_integer_state_buffers_are_copied_not_averaged(self):
        states = [
            {"weight": torch.tensor([1.0]), "counter": torch.tensor(7)},
            {"weight": torch.tensor([3.0]), "counter": torch.tensor(9)},
        ]
        mixed = mix_ring_states(states)
        self.assertEqual(float(mixed[0]["weight"].item()), 2.0)
        self.assertEqual(int(mixed[0]["counter"].item()), 7)
        self.assertEqual(int(mixed[1]["counter"].item()), 9)

    def test_ring_rejects_invalid_rosters_and_incompatible_shapes(self):
        with self.assertRaises(ValueError):
            mix_ring_states([{"w": torch.tensor([1.0])}])
        with self.assertRaises(ValueError):
            mix_ring_states([{"w": torch.tensor([1.0])}, {"other": torch.tensor([2.0])}])
        with self.assertRaises(ValueError):
            mix_ring_states([{"w": torch.tensor([1.0])}, {"w": torch.tensor([1.0, 2.0])}])

    def test_disagreement_and_payload_accounting(self):
        states = [{"w": torch.tensor([0.0, 2.0])},
                  {"w": torch.tensor([2.0, 4.0])}]
        self.assertGreater(edge_rms_disagreement(states), 0.0)
        self.assertEqual(state_payload_bytes(states[0]), 2 * torch.tensor(0.0).element_size())


if __name__ == "__main__":
    unittest.main()
