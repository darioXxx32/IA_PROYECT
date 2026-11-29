import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch


@unittest.skipUnless(find_spec("torchvision"), "transfer study requires torchvision")
class TransferStudyTests(unittest.TestCase):
    def test_full_leafcnn_resume_retains_client_optimizer_state(self):
        from federated.experiments import run_leafcnn_extension as experiment

        settings = {"seed": 22, "max_steps": 4, "patience": 6, "min_delta": 0.0005,
                    "learning_rate": 0.003, "validate_every": 2, "batch_size": 4, "mu": 0.01}
        rng = torch.Generator().manual_seed(32)
        images = torch.rand(14, 3, 12, 12, generator=rng).mul_(2).sub_(1)
        labels = torch.arange(14) % 3
        train = (images[:10], labels[:10])
        validation = (images[10:], labels[10:])
        clients = [torch.arange(0, 4), torch.arange(4, 10)]
        save = experiment.save_tensors

        def interrupt_after_checkpoint(path, value):
            save(path, value)
            if path.name == "resume.pt" and value["completed"] == 2:
                raise InterruptedError("simulated interruption")

        with tempfile.TemporaryDirectory() as folder:
            full = Path(folder) / "full"
            resumed = Path(folder) / "resumed"
            original = experiment.fit(full, settings, train, validation, clients, 3)
            with patch.object(experiment, "save_tensors", side_effect=interrupt_after_checkpoint):
                with self.assertRaises(InterruptedError):
                    experiment.fit(resumed, settings, train, validation, clients, 3)
            replay = experiment.fit(resumed, settings, train, validation, clients, 3)
            self.assertEqual(original["history"], replay["history"])
            self.assertEqual(original["best_validation"], replay["best_validation"])
            a = torch.load(full / "best.pt", weights_only=True)["state"]
            b = torch.load(resumed / "best.pt", weights_only=True)["state"]
            self.assertTrue(all(torch.equal(a[key], b[key]) for key in a))

    def test_cache_rejects_changed_image_at_same_path(self):
        from federated.learning.transfer import ENCODER, encode

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            path = root / "leaf.png"
            path.write_bytes(b"original image bytes")
            rows = [{"path": "leaf.png", "label": 0}]
            cache = root / "features.pt"
            torch.save({
                "key": {"encoder": ENCODER, "image_size": 160, "dataset": str(root.resolve()),
                        "rows_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()},
                "image_sha256": [hashlib.sha256(path.read_bytes()).hexdigest()],
                "weights_sha256": "recorded weights",
            }, cache)
            with patch("torch.hub.get_dir", return_value=str(root)):
                self.assertEqual(len(encode(root, rows, cache, 160, 1)["image_sha256"]), 1)
                path.write_bytes(b"changed image bytes")
                with self.assertRaisesRegex(ValueError, "Image contents changed"):
                    encode(root, rows, cache, 160, 1)

    def test_round_starts_at_global_head_then_combines_disjoint_local_updates(self):
        from federated.experiments.run_transfer_study import fit
        from federated.learning.transfer import build_head

        generator = torch.Generator().manual_seed(725)
        features = torch.randn(16, 5, generator=generator)
        labels = torch.randint(0, 3, (16,), generator=generator)
        groups = [(features[:5], labels[:5]), (features[5:12], labels[5:12])]
        train, validation = (features[:12], labels[:12]), (features[12:], labels[12:])
        settings = {"head": {"hidden": 0, "dropout": 0.0, "lr": 0.02, "decay": 0.001},
                    "seed": 123, "max_steps": 1, "local_epochs": 2, "batch_size": 3,
                    "weighting": "sample", "min_delta": 0.0005, "patience": 14}
        torch.manual_seed(settings["seed"])
        starting = build_head(5, 3, 0, 0.0).state_dict()
        actual = {}
        with tempfile.TemporaryDirectory() as folder:
            for method, mu in (("fedavg", 0.0), ("fedprox", 1.2)):
                work = Path(folder) / method
                fit(work, {**settings, "method": method, "mu": mu}, train, validation, groups, 3)
                actual[method] = torch.load(work / "best.pt", weights_only=True)["state"]
                expected = {}
                for farm, (x, y) in enumerate(groups):
                    local = build_head(5, 3, 0, 0.0)
                    local.load_state_dict(starting)
                    optimizer = torch.optim.AdamW(local.parameters(), lr=0.02, weight_decay=0.001)
                    order = torch.Generator().manual_seed(133 + farm)
                    for _ in range(2):
                        batches = torch.randperm(len(y), generator=order).split(3)
                        for batch in batches:
                            optimizer.zero_grad()
                            loss = torch.nn.functional.cross_entropy(local(x[batch]), y[batch])
                            penalty = sum((value - starting[name]).square().sum()
                                          for name, value in local.named_parameters())
                            (loss + mu * penalty / 2).backward()
                            optimizer.step()
                    for name, tensor in local.state_dict().items():
                        expected[name] = expected.get(name, 0) + tensor * (len(y) / 12)
                for name, tensor in expected.items():
                    torch.testing.assert_close(actual[method][name], tensor, rtol=0, atol=0)
        self.assertFalse(torch.equal(actual["fedavg"]["1.weight"], actual["fedprox"]["1.weight"]))
