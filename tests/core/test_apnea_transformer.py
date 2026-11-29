"""CPU tests for the pediatric sleep apnea transformer."""

import itertools
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from pyhealth.datasets import SampleDataset, create_sample_dataset, get_dataloader
from pyhealth.models import ApneaTransformer
from pyhealth.models.apnea_transformer import (
    ApneaClassificationHead,
    ApneaTransformer as DirectApneaTransformer,
    ApneaTransformerEncoder,
    PatchEmbedding,
)
from pyhealth.tasks.sleep_apnea_detection import SleepApneaDetection


def setUpModule():
    previous_threads = torch.get_num_threads()
    unittest.addModuleCleanup(torch.set_num_threads, previous_threads)
    torch.set_num_threads(1)


class _SeededTestCase(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.manual_seed(42)

    def assert_gradients(self, module):
        gradients = [parameter.grad for parameter in module.parameters()]
        for gradient in gradients:
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
        self.assertTrue(any(torch.count_nonzero(grad) for grad in gradients))

    def assert_invalid_settings(self, model, cases):
        for kwargs, message in cases:
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, message):
                    model(**kwargs)


class TestPatchEmbedding(_SeededTestCase):
    def test_shapes_and_explicit_patch_reference(self):
        for channels in (7, 3):
            with self.subTest(channels=channels):
                model = PatchEmbedding() if channels == 7 else PatchEmbedding(3)
                signal = torch.randn(4, 1920, channels).transpose(1, 2)
                actual = model(signal)
                self.assertEqual(actual.shape, (4, 30, 32))
                expected = torch.stack(
                    [
                        model.projection(signal[:, :, start : start + 64].flatten(1))
                        for start in range(0, 1920, 64)
                    ],
                    dim=1,
                )
                torch.testing.assert_close(actual, expected)

    def test_invalid_constructor_parameters(self):
        self.assert_invalid_settings(
            PatchEmbedding,
            [
                ({"num_channels": 0}, "num_channels"),
                ({"signal_length": -1}, "signal_length"),
                ({"num_patches": True}, "num_patches"),
                ({"embedding_dim": 2.5}, "embedding_dim"),
                ({"num_patches": 31}, "divisible"),
            ],
        )

    def test_invalid_input_shapes(self):
        model = PatchEmbedding()
        for shape in ((7, 1920), (4, 3, 1920), (4, 7, 1919)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "Expected signal shape"):
                    model(torch.empty(shape))

    def test_gradients(self):
        model = PatchEmbedding()
        model(torch.randn(2, 7, 1920)).square().mean().backward()
        self.assert_gradients(model.projection)


class TestApneaTransformerEncoder(_SeededTestCase):
    def test_default_shape_and_disabled_positions(self):
        model = ApneaTransformerEncoder()
        self.assertEqual(model(torch.randn(4, 30, 32)).shape, (4, 30, 32))
        self.assertNotIn("positional_embedding", model.state_dict())

    def test_custom_configuration_and_learned_positions(self):
        model = ApneaTransformerEncoder(
            embedding_dim=12,
            num_heads=3,
            num_layers=2,
            feedforward_dim=20,
            dropout=0.1,
            num_patches=6,
            use_positional_embedding=True,
        )
        self.assertIn("positional_embedding", dict(model.named_parameters()))
        self.assertEqual(model.positional_embedding.shape, (1, 6, 12))
        self.assertEqual(len(model.encoder.layers), 2)
        layer = model.encoder.layers[0]
        self.assertEqual(layer.self_attn.num_heads, 3)
        self.assertEqual(layer.linear1.out_features, 20)
        self.assertEqual(layer.dropout.p, 0.1)
        self.assertEqual(model(torch.randn(4, 6, 12)).shape, (4, 6, 12))

    def test_independent_initialization_and_seed_reproducibility(self):
        models = []
        for _ in range(2):
            torch.manual_seed(91)
            models.append(ApneaTransformerEncoder(use_positional_embedding=True))
        first, second = models
        for key, value in first.state_dict().items():
            torch.testing.assert_close(value, second.state_dict()[key], rtol=0, atol=0)
        weights = (
            "self_attn.in_proj_weight",
            "self_attn.out_proj.weight",
            "linear1.weight",
            "linear2.weight",
        )
        for key in weights:
            with self.subTest(weight=key):
                tensors = [layer.state_dict()[key] for layer in first.encoder.layers]
                for left, right in itertools.combinations(tensors, 2):
                    self.assertFalse(torch.equal(left, right))

    def test_deterministic_eval(self):
        model = ApneaTransformerEncoder(use_positional_embedding=True).eval()
        patches = torch.randn(4, 30, 32)
        with torch.inference_mode():
            torch.testing.assert_close(model(patches), model(patches), rtol=0, atol=0)

    def test_invalid_constructor_parameters(self):
        self.assert_invalid_settings(
            ApneaTransformerEncoder,
            [
                ({"embedding_dim": 31}, "divisible"),
                ({"num_heads": 0}, "num_heads"),
                ({"num_layers": -1}, "num_layers"),
                ({"feedforward_dim": False}, "feedforward_dim"),
                ({"num_patches": 0}, "num_patches"),
                ({"dropout": float("nan")}, "dropout"),
                ({"use_positional_embedding": 1}, "boolean"),
            ],
        )

    def test_invalid_input_shapes(self):
        model = ApneaTransformerEncoder()
        for shape in ((30, 32), (4, 29, 32), (4, 30, 31)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "Expected patches shape"):
                    model(torch.empty(shape))

    def test_gradients(self):
        model = ApneaTransformerEncoder(use_positional_embedding=True)
        output = model(torch.randn(2, 30, 32))
        (output * torch.randn_like(output)).mean().backward()
        for layer in model.encoder.layers:
            self.assert_gradients(layer)
        gradient = model.positional_embedding.grad
        self.assertIsNotNone(gradient)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(torch.count_nonzero(gradient).item(), 0)


class TestApneaClassificationHead(_SeededTestCase):
    def test_output_shape_and_raw_logits(self):
        model = ApneaClassificationHead().eval()
        with torch.no_grad():
            model.classifier[-1].weight.zero_()
            model.classifier[-1].bias.fill_(-2)
            logits = model(torch.randn(4, 30, 32))
        torch.testing.assert_close(logits, torch.full((4, 1), -2.0))

    def test_custom_hidden_dimension(self):
        model = ApneaClassificationHead(
            num_patches=6, embedding_dim=12, hidden_dim=11, dropout=0.1
        )
        self.assertEqual(model.classifier[1].weight.shape, (11, 72))
        self.assertEqual(model.classifier[-1].weight.shape, (1, 11))
        self.assertEqual(model(torch.randn(4, 6, 12)).shape, (4, 1))

    def test_invalid_constructor_parameters(self):
        self.assert_invalid_settings(
            ApneaClassificationHead,
            [
                ({"num_patches": 0}, "num_patches"),
                ({"embedding_dim": -1}, "embedding_dim"),
                ({"hidden_dim": True}, "hidden_dim"),
                ({"dropout": 1.1}, "dropout"),
            ],
        )

    def test_invalid_input_shapes(self):
        model = ApneaClassificationHead()
        for shape in ((30, 32), (4, 29, 32), (4, 30, 31)):
            with self.subTest(shape=shape):
                with self.assertRaisesRegex(ValueError, "Expected patches shape"):
                    model(torch.empty(shape))

    def test_gradients(self):
        model = ApneaClassificationHead()
        model(torch.randn(4, 30, 32)).square().mean().backward()
        self.assert_gradients(model)


class TestApneaTransformer(_SeededTestCase):
    def _dataset(
        self, channels=7, length=1920, *, input_schema=None, output_schema=None
    ):
        if input_schema is None:
            input_schema = SleepApneaDetection.input_schema
        if output_schema is None:
            output_schema = SleepApneaDetection.output_schema
        samples = [
            {
                "patient_id": f"p{i}",
                "record_id": f"r{i}",
                "signal": torch.randn(channels, length),
                "label": i % 2,
            }
            for i in range(4)
        ]
        return create_sample_dataset(
            samples=samples,
            input_schema=input_schema,
            output_schema=output_schema,
            in_memory=False,
        )

    def _check_disk_backed_pipeline(self, channels, pos_weight=None):
        output_schema = None
        if pos_weight is not None:
            output_schema = {"label": ("binary", {"pos_weight": pos_weight})}
        with self._dataset(channels, output_schema=output_schema) as dataset:
            self.assertIs(type(dataset), SampleDataset)
            batch = next(iter(get_dataloader(dataset, batch_size=4, num_workers=0)))
            self.assertEqual(batch["signal"].shape, (4, channels, 1920))
            self.assertEqual(batch["label"].shape, (4, 1))
            self.assertIn("patient_id", batch)
            model = ApneaTransformer(dataset, num_channels=channels)
            output = model(**batch)
            self.assertEqual(set(output), {"logit", "y_prob", "y_true", "loss"})
            self.assertEqual(output["logit"].shape, (4, 1))
            self.assertEqual(output["y_prob"].shape, (4, 1))
            self.assertEqual(output["y_true"].shape, (4, 1))
            self.assertEqual(output["loss"].ndim, 0)
            self.assertTrue(torch.isfinite(output["loss"]))
            torch.testing.assert_close(
                output["y_true"], torch.tensor([[0.0], [1.0], [0.0], [1.0]])
            )
            torch.testing.assert_close(output["y_prob"], output["logit"].sigmoid())
            self.assertTrue(((output["y_prob"] >= 0) & (output["y_prob"] <= 1)).all())
            expected_loss = nn.functional.binary_cross_entropy_with_logits(
                output["logit"],
                batch["label"],
                pos_weight=None if pos_weight is None else torch.tensor([pos_weight]),
            )
            torch.testing.assert_close(output["loss"], expected_loss)
            output["loss"].backward()
            for component in (
                model.patch_embedding,
                model.encoder,
                model.classification_head,
            ):
                self.assert_gradients(component)

            model.eval()
            inference_batch = {
                key: value for key, value in batch.items() if key != "label"
            }
            with torch.inference_mode():
                first = model(**inference_batch)
                second = model(**inference_batch)
                labeled = model(**batch)
            self.assertEqual(set(first), {"logit", "y_prob"})
            for key in first:
                torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)
                torch.testing.assert_close(first[key], labeled[key], rtol=0, atol=0)

    def test_public_import(self):
        self.assertIs(ApneaTransformer, DirectApneaTransformer)

    def test_seven_channel_disk_backed_pipeline(self):
        self._check_disk_backed_pipeline(7)

    def test_three_channel_disk_backed_pipeline_with_weighted_loss(self):
        self._check_disk_backed_pipeline(3, pos_weight=3.0)

    def test_invalid_signal_and_labels(self):
        with self._dataset() as dataset:
            model = ApneaTransformer(dataset).eval()
            signal = torch.zeros(4, 7, 1920)
            cases = (
                ({"signal": []}, TypeError, "signal must be a torch.Tensor"),
                ({"signal": signal[..., :-1]}, ValueError, "Expected signal shape"),
                ({"label": [0, 1]}, TypeError, "label must be a torch.Tensor"),
                ({"label": torch.zeros(4)}, ValueError, "Expected label shape"),
                ({"label": torch.zeros(3, 1)}, ValueError, "Expected label shape"),
                ({"label": torch.zeros(4, 2)}, ValueError, "Expected label shape"),
                (
                    {"label": torch.zeros(4, 1, dtype=torch.long)},
                    TypeError,
                    "floating-point",
                ),
            )
            with torch.inference_mode():
                for overrides, error, message in cases:
                    with self.subTest(field=next(iter(overrides)), error=message):
                        with self.assertRaisesRegex(error, message):
                            model(**({"signal": signal} | overrides))

    def test_incompatible_dataset_schemas(self):
        cases = (
            ({"signal": "raw"}, {"label": "binary"}, "tensor input"),
            ({"signal": "tensor"}, {"label": "multiclass"}, "binary output"),
            ({"signal": "tensor"}, {}, "binary output"),
        )
        for inputs, outputs, message in cases:
            with self.subTest(inputs=inputs, outputs=outputs):
                with self._dataset(
                    input_schema=inputs, output_schema=outputs
                ) as dataset:
                    with self.assertRaisesRegex(ValueError, message):
                        ApneaTransformer(dataset)

    def test_custom_architecture_and_state_dict_round_trip(self):
        config = {
            "num_channels": 3,
            "signal_length": 48,
            "num_patches": 6,
            "embedding_dim": 12,
            "num_heads": 3,
            "num_layers": 2,
            "feedforward_dim": 24,
            "classifier_hidden_dim": 10,
            "dropout": 0.1,
            "use_positional_embedding": True,
        }
        with (
            self._dataset(3, 48) as dataset,
            tempfile.TemporaryDirectory() as directory,
        ):
            batch = next(iter(get_dataloader(dataset, batch_size=4, num_workers=0)))
            model = ApneaTransformer(dataset, **config).eval()
            self.assertEqual(model.patch_embedding.projection.weight.shape, (12, 24))
            self.assertEqual(model.encoder.positional_embedding.shape, (1, 6, 12))
            self.assertEqual(len(model.encoder.encoder.layers), 2)
            self.assertEqual(
                model.classification_head.classifier[1].weight.shape, (10, 72)
            )

            checkpoint = Path(directory) / "apnea-transformer.pt"
            torch.save(model.state_dict(), checkpoint)
            restored = ApneaTransformer(dataset, **config).eval()
            restored.load_state_dict(
                torch.load(checkpoint, weights_only=True), strict=True
            )
            with torch.inference_mode():
                expected = model(signal=batch["signal"])
                actual = restored(signal=batch["signal"])
            self.assertEqual(actual["logit"].shape, (4, 1))
            for key in ("logit", "y_prob"):
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
