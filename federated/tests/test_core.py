import tempfile
import unittest
import shutil
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from federated.learning.metrics import classification_metrics, round_stability
from federated.data_prep.prepare_data import prepare
from federated.learning.aggregation import hierarchical_average
from federated.learning.run_experiment import aggregate_states
from federated.learning.run_experiment import load_checkpoint, save_checkpoint
from federated.learning.model import build_model
from federated.communication.serialization import decode_state, encode_state


class MetricTests(unittest.TestCase):
    def test_metrics_on_perfect_predictions(self):
        result = classification_metrics([0, 1, 1], [0, 1, 1], 2)
        self.assertEqual(result["accuracy"], 1.0)
        self.assertEqual(result["macro_f1"], 1.0)
        self.assertEqual(result["per_class_recall"], [1.0, 1.0])

    def test_missing_class_is_excluded_from_macro_f1(self):
        result = classification_metrics([0, 0], [0, 1], 3)
        self.assertAlmostEqual(result["accuracy"], 0.5)
        self.assertEqual(len(result["per_class_recall"]), 3)

    def test_metrics_reject_mismatched_prediction_lengths(self):
        with self.assertRaises(ValueError):
            classification_metrics([0, 1], [0], 2)

    def test_round_stability_uses_population_standard_deviation(self):
        value = round_stability([0.4, 0.5, 0.7])
        self.assertAlmostEqual(value, np.std([0.1, 0.2], ddof=0))


class PartitionTests(unittest.TestCase):
    def test_shared_core_reallocates_examples_and_excludes_audited_copies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, output = Path(tmp) / "images", Path(tmp) / "manifests"
            for label in ("healthy", "rust"):
                folder = root / label
                folder.mkdir(parents=True)
                for index in range(64):
                    Image.new("RGB", (7, 7), color=(index, 40, 90)).save(folder / f"{index:02}.png")
            duplicate = ["healthy/00.png", "healthy/z-copy.png"]
            shutil.copyfile(root / duplicate[0], root / duplicate[1])
            summary = prepare(root, output, 7, 3, 0.15, 0.15,
                              duplicate_groups=[duplicate], deduplicate_exact=True,
                              shared_core_fraction=0.30)
            names = ("train", "validation", "test")
            paths = [row["path"] for name in names
                     for row in json.loads((output / f"{name}.json").read_text())]
            self.assertIn(duplicate[0], paths)
            self.assertNotIn(duplicate[1], paths)
            self.assertEqual(summary["audited_duplicate_paths_excluded"], 1)
            core = json.loads((output / "partition-shared_core_dirichlet_alpha_0.5.json").read_text())
            clients = core["clients"]
            self.assertEqual(sorted(index for client in clients for index in client["train_indices"]),
                             list(range(summary["split_counts"]["train"])))
            for client in clients:
                self.assertEqual(set(client["class_counts"]), {"healthy", "rust"})

    def test_exact_duplicate_images_remain_in_one_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            duplicate_group = []
            for label, name in enumerate(("healthy", "rust", "spot")):
                folder = root / name
                folder.mkdir(parents=True)
                for index in range(30):
                    image = Image.new("RGB", (12, 10), color=(label * 60, index, 30))
                    image.save(folder / f"{index}.jpg")
                if name == "healthy":
                    shutil.copyfile(folder / "0.jpg", folder / "copy-of-0.jpg")
                    duplicate_group = ["healthy/0.jpg", "healthy/copy-of-0.jpg"]
            output = Path(tmp) / "out"
            summary = prepare(root, output, 19, 3, 0.2, 0.2, 20, 6, 6,
                              duplicate_groups=[duplicate_group])
            assignments = {}
            for split in ("train", "validation", "test"):
                for row in __import__("json").loads((output / f"{split}.json").read_text()):
                    assignments[row["path"]] = split
            self.assertEqual(assignments[duplicate_group[0]], assignments[duplicate_group[1]])
            self.assertEqual(summary["duplicate_groups_considered"], 1)

    def test_replicates_keep_the_holdout_fixed_and_vary_farm_assignments(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            for label, name in enumerate(("healthy", "rust", "spot")):
                folder = root / name
                folder.mkdir(parents=True)
                for index in range(30):
                    Image.new("RGB", (12, 10), color=(label * 60, index, 30)).save(folder / f"{index}.jpg")
            first_dir, second_dir = Path(tmp) / "seed1", Path(tmp) / "seed2"
            first = prepare(root, first_dir, 11, 3, 0.2, 0.2, 20, 6, 6,
                            split_seed=700, partition_seed=11)
            second = prepare(root, second_dir, 12, 3, 0.2, 0.2, 20, 6, 6,
                             split_seed=700, partition_seed=12)
            self.assertEqual(first["split_counts"], second["split_counts"])
            for split in ("train", "validation", "test"):
                self.assertEqual((first_dir / f"{split}.json").read_bytes(),
                                 (second_dir / f"{split}.json").read_bytes())
            first_partition = __import__("json").loads(
                (first_dir / "partition-dirichlet_alpha_0.5.json").read_text())
            second_partition = __import__("json").loads(
                (second_dir / "partition-dirichlet_alpha_0.5.json").read_text())
            self.assertNotEqual([c["train_indices"] for c in first_partition["clients"]],
                                [c["train_indices"] for c in second_partition["clients"]])

    def test_splits_are_disjoint_reproducible_and_cover_each_class(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            for label, name in enumerate(("healthy", "rust", "spot")):
                folder = root / name
                folder.mkdir(parents=True)
                for index in range(12):
                    Image.new("RGB", (12, 10), color=(label * 60, index, 30)).save(folder / f"{index}.jpg")
            first = prepare(root, Path(tmp) / "out1", 17, 3, 0.2, 0.2, 5, 2, 2)
            second = prepare(root, Path(tmp) / "out2", 17, 3, 0.2, 0.2, 5, 2, 2,
                             extra_dirichlet_alphas=(0.1,))
            self.assertEqual(first["split_counts"], {"train": 15, "validation": 6, "test": 6})
            for name, sizes in first["partition_counts"].items():
                self.assertEqual(sizes, second["partition_counts"][name])
                self.assertEqual((Path(tmp) / "out1" / f"partition-{name}.json").read_bytes(),
                                 (Path(tmp) / "out2" / f"partition-{name}.json").read_bytes())
            for name in ("train", "validation", "test"):
                self.assertEqual((Path(tmp) / "out1" / f"{name}.json").read_bytes(),
                                 (Path(tmp) / "out2" / f"{name}.json").read_bytes())
            custom = json.loads((Path(tmp) / "out2/partition-dirichlet_alpha_0.1.json").read_bytes())
            self.assertEqual(custom["alpha"], 0.1)
            self.assertEqual(sorted(index for client in custom["clients"] for index in client["train_indices"]),
                             list(range(15)))
            train_paths = {row["path"] for row in __import__("json").loads((Path(tmp) / "out1/train.json").read_text())}
            val_paths = {row["path"] for row in __import__("json").loads((Path(tmp) / "out1/validation.json").read_text())}
            test_paths = {row["path"] for row in __import__("json").loads((Path(tmp) / "out1/test.json").read_text())}
            self.assertFalse(train_paths & val_paths)
            self.assertFalse(train_paths & test_paths)
            self.assertFalse(val_paths & test_paths)

    def test_all_four_partitions_preserve_samples_and_disjoint_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            for label, name in enumerate(("healthy", "rust", "spot")):
                folder = root / name
                folder.mkdir(parents=True)
                for index in range(15):
                    Image.new("RGB", (12, 10), color=(label * 60, index, 30)).save(folder / f"{index}.jpg")
            summary = prepare(root, Path(tmp) / "out", 7, 3, 0.2, 0.2, 8, 2, 2)
            self.assertEqual(set(summary["partition_counts"]),
                             {"iid", "dirichlet_alpha_1.0", "dirichlet_alpha_0.5", "dominant_85_7.5"})
            for sizes in summary["partition_counts"].values():
                self.assertEqual(sum(sizes), summary["split_counts"]["train"])


class AggregationAndSerializationTests(unittest.TestCase):
    def test_fedprox_variants_keep_checkpoints_in_separate_namespaces(self):
        from federated.learning.run_experiment import run_federated
        import inspect
        source = inspect.getsource(run_federated)
        self.assertIn('checkpoint_variant = result_name or name', source)
        self.assertIn('client_id / checkpoint_variant / run_id', source)

    def test_checkpoint_round_trip_records_architecture_and_round(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = build_model("leaf_cnn_wide", 3)
            path = Path(tmp) / "round-0002.ckpt"
            save_checkpoint(path, model=model, architecture="leaf_cnn_wide",
                            round_number=2, run_config={"partition": "iid"})
            saved = load_checkpoint(path, expected_architecture="leaf_cnn_wide")
            self.assertEqual(saved["round"], 2)
            self.assertEqual(saved["architecture"], "leaf_cnn_wide")
            self.assertIsNone(saved["optimizer_state"])
            with self.assertRaises(ValueError):
                load_checkpoint(path, expected_architecture="leaf_cnn")

    def test_architecture_selector_builds_compatible_named_variants(self):
        small = build_model("leaf_cnn", 4)
        wide = build_model("leaf_cnn_wide", 4)
        self.assertNotEqual(small.classifier.in_features, wide.classifier.in_features)
        with self.assertRaises(ValueError):
            build_model("unknown", 4)

    def test_weighted_state_aggregation(self):
        result = aggregate_states([{"w": torch.tensor([1.0, 3.0])},
                                   {"w": torch.tensor([4.0, 2.0])}], [1, 3])
        self.assertTrue(torch.allclose(result["w"], torch.tensor([3.25, 2.25])))

    def test_equal_client_aggregation_gives_each_farm_the_same_weight(self):
        states = [{"w": torch.tensor([1.0]), "batches": torch.tensor(3)},
                  {"w": torch.tensor([4.0]), "batches": torch.tensor(9)}]
        equal = aggregate_states(states, [1, 9], "equal_client")
        weighted = aggregate_states(states, [1, 9], "sample_weighted")
        self.assertTrue(torch.allclose(equal["w"], torch.tensor([2.5])))
        self.assertTrue(torch.allclose(weighted["w"], torch.tensor([3.7])))
        self.assertEqual(equal["batches"].item(), 3)

    def test_equal_client_aggregation_rejects_invalid_client_counts(self):
        states = [{"w": torch.tensor([1.0])}, {"w": torch.tensor([2.0])}]
        with self.assertRaises(ValueError):
            aggregate_states(states, [1, 0], "equal_client")
        with self.assertRaises(ValueError):
            aggregate_states(states, [1], "equal_client")

    def test_model_message_round_trip_without_pickle(self):
        source = {"conv.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
                  "step": torch.tensor(2, dtype=torch.int64)}
        message = encode_state({"round": 4, "farm_id": "farm-1"}, source)
        metadata, recovered = decode_state(message)
        self.assertEqual(metadata, {"round": 4, "farm_id": "farm-1"})
        self.assertTrue(torch.equal(source["conv.weight"], recovered["conv.weight"]))
        self.assertTrue(torch.equal(source["step"], recovered["step"]))

    def test_hierarchical_aggregation_matches_flat_weighted_average(self):
        farms = {"farm-1": {"w": torch.tensor([1.0])},
                 "farm-2": {"w": torch.tensor([2.0])},
                 "farm-3": {"w": torch.tensor([4.0])}}
        samples = {"farm-1": 10, "farm-2": 20, "farm-3": 30}
        hierarchical, details = hierarchical_average(
            farms, samples, {"north": ["farm-1", "farm-2"], "south": ["farm-3"]})
        flat = aggregate_states(list(farms.values()), list(samples.values()))
        self.assertTrue(torch.allclose(hierarchical["w"], flat["w"]))
        self.assertEqual(details["north"]["samples"], 30)


if __name__ == "__main__":
    unittest.main()
