"""Small CPU checks for the imported SiT training dependencies and pair format."""
import ast
import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sit_models import SiT
from meanflow import MeanFlow


class SiTWorkflowTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.model = SiT(input_size=4, patch_size=2, in_channels=4,
                         hidden_size=32, depth=1, num_heads=4,
                         num_classes=1000, learn_sigma=False,
                         use_r=True, delta_t=True, flip=True)
        # Exercise the JVP through a nonzero prediction, rather than only the
        # zero-initialized final layer.
        torch.nn.init.normal_(self.model.final_layer.linear.weight, std=0.01)
        self.flow = MeanFlow(self.model, image_size=4, in_channel=4,
                             t_r_schedule="logit_normal", p=1, pc=0.01)
        self.x = torch.randn(2, 4, 4, 4)
        self.y = torch.tensor([3, 9])

    def test_random_and_paired_noise_jvp_backward(self):
        losses = []
        for noise in (None, torch.zeros_like(self.x)):
            self.model.zero_grad(set_to_none=True)
            with torch.backends.cuda.sdp_kernel(enable_flash=False,
                                                enable_math=True,
                                                enable_mem_efficient=False):
                result = self.flow.loss(self.x, self.y, noise=noise)
            loss = result["loss"]
            self.assertTrue(torch.isfinite(loss).item())
            loss.backward()
            gradients = [p.grad for p in self.model.parameters() if p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(g).all().item() for g in gradients))
            self.assertTrue(any(g.abs().sum().item() > 0 for g in gradients))
            losses.append(loss.item())
        self.assertNotEqual(losses[0], losses[1])

    def test_existing_sampling_paths(self):
        for sample in (self.flow.sample_one_step, self.flow.sample_one_step_re_sit):
            with torch.no_grad():
                result = sample(self.model, class_idx=self.y, n=self.x, device="cpu")
            self.assertEqual(result.shape, self.x.shape)
            self.assertTrue(torch.isfinite(result).all().item())

    def test_both_trainers_read_existing_pairs_and_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            latent = np.arange(64, dtype=np.float32).reshape(1, 4, 4, 4)
            noise = -latent
            np.save(root / "latent.npy", latent)
            np.save(root / "noise.npy", noise)
            manifest = {"root": tmp, "latent_path": ["latent.npy"] * 3,
                        "noise_path": ["noise.npy"] * 3,
                        "label": [1, 2, 3], "type": [0, 1, 2]}
            path = root / "dataset.json"
            path.write_text(json.dumps(manifest))
            for module in ("train_rectified", "train_rectified_ablation_re"):
                dataset = importlib.import_module(module).ImageNetDataset_new
                for mode, labels in ((0, [1, 2, 3]), (1, [1, 2]), (2, [3])):
                    pairs = dataset(str(path), mode=mode)
                    self.assertEqual(len(pairs), len(labels))
                    for index, label in enumerate(labels):
                        x, n, y = pairs[index]
                        np.testing.assert_array_equal(x.numpy(), latent[0])
                        np.testing.assert_array_equal(n.numpy(), noise[0])
                        self.assertEqual(y, label)

    def test_entrypoint_help_without_gpu_or_downloads(self):
        names = ("train_rectified", "train_rectified_ablation_re", "train_xinxi",
                 "train_fm", "rectified_flow", "rectified_flow_noise",
                 "eval_fid", "eval_sit_single", "tools.extract_vae_latent")
        for name in names:
            module = importlib.import_module(name)
            tree = ast.parse(Path(module.__file__).read_text())
            entry = tree.body[-1]
            self.assertIsInstance(entry, ast.If)
            code = compile(ast.Module(body=entry.body, type_ignores=[]), module.__file__, "exec")
            old = sys.argv
            try:
                sys.argv = [module.__file__, "--help"]
                output = io.StringIO()
                with contextlib.redirect_stdout(output), self.assertRaises(SystemExit) as raised:
                    exec(code, dict(vars(module)))
                self.assertEqual(raised.exception.code, 0)
                self.assertIn("usage:", output.getvalue())
            finally:
                sys.argv = old
