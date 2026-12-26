"""Exact-prefix inputs and CUDA checkpoint state for the frozen training loop."""
from __future__ import annotations

import copy
import os
import random
from pathlib import Path

import numpy as np
import torch

from worldline_final import fit, training
from worldline_final.common import PROJECT, RUN, SOURCE, read, sha
from worldline_final.data import Dataset, Source
from information_expansion.panel import segments


class PrefixSource(Source):
    """Reuse the original history method on byte-equivalent, earlier slices."""

    def __init__(self):
        self.meta = read(SOURCE / "manifest.json")
        self.sessions = np.asarray(self.meta["sessions"])
        self.days = self.sessions.astype("datetime64[D]")
        self.parts = segments(self.sessions)
        self.segment = np.zeros(len(self.sessions), np.int16)
        for i, ids in enumerate(self.parts):
            self.segment[ids] = i
        self.ciks = np.asarray(self.meta["ciks"])
        self.roles = np.asarray(self.meta["issuer_split"])
        _, first = np.unique(self.ciks, return_index=True)
        self.canonical = np.zeros(len(self.ciks), bool)
        self.canonical[first] = True
        transport = read(PROJECT / "transport_manifest.json")
        self.arrays = {
            name: np.load(RUN / "transport/source" / (name + ".npy"), mmap_mode="r")
            for name in transport["source_arrays"]
        }
        self.normal = read(RUN / "normalization.json")
        self.cache = {
            name: np.load(RUN / "normalized" / (name + ".npy"), mmap_mode="r")
            for name in ("stock", "context", "facts", "prior")
        }
        self.prefix_length = transport["prefix_sessions"]

    def history(self, issues, assets, view="R", length=252):
        if np.any(np.asarray(issues) >= self.prefix_length):
            raise ValueError("Cloud payload cannot read later numerical observations")
        return super().history(issues, assets, view, length)


def fit_dataset(view, history=252):
    data = Dataset("fit", view, history, source=PrefixSource())
    return data, np.flatnonzero(data.data["role"] == "fit")


_original_save = training.save_checkpoint
_original_restore = training.restore_checkpoint


def save_cuda_checkpoint(path, *args, **kwargs):
    """Publish one atomic checkpoint including every device's RNG state."""
    path = Path(path)
    torch.cuda.synchronize()
    staged = path.with_name(f".cuda-stage-{os.getpid()}.pt")
    _original_save(staged, *args, **kwargs)
    value = torch.load(staged, map_location="cpu", weights_only=False)
    value["cuda_rng_states"] = [v.cpu() for v in torch.cuda.get_rng_state_all()]
    value["python_rng"] = random.getstate()
    value["numpy_legacy_rng"] = np.random.get_state()
    value["cloud_adapter_sha256"] = sha(Path(__file__))
    temporary = path.with_name(f".cuda-ready-{os.getpid()}.pt")
    torch.save(value, temporary)
    temporary.replace(path)
    staged.unlink()


def restore_cuda_checkpoint(path, model, optimizer, rng, device):
    value = _original_restore(path, model, optimizer, rng, device)
    if "cuda_rng_states" not in value:
        raise ValueError("CUDA continuation requires a complete cloud checkpoint")
    torch.cuda.set_rng_state_all([v.cpu() for v in value["cuda_rng_states"]])
    random.setstate(value["python_rng"])
    np.random.set_state(value["numpy_legacy_rng"])
    return value


def configure_cuda():
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    fit.fit_dataset = fit_dataset
    fit.save_checkpoint = save_cuda_checkpoint
    fit.restore_checkpoint = restore_cuda_checkpoint


def verify_payload():
    manifest = read(PROJECT / "transport_manifest.json")
    for name, value in manifest["files"].items():
        if sha(PROJECT / name) != value["sha256"]:
            raise ValueError(f"Cloud file hash mismatch: {name}")
    assert manifest["numerical_source_end"] == "2019-12-31"
    assert manifest["financial_account_or_credential_data"] is False
    examples = torch.load(PROJECT / "transport_reference.pt", map_location="cpu", weights_only=False)

    def compare(actual, expected, path=()):
        if isinstance(expected, dict):
            assert actual.keys() == expected.keys(), path
            for key in expected:
                compare(actual[key], expected[key], path + (key,))
        else:
            # Apple and Linux log1p kernels differed by one float32 ULP in
            # facts_age (1.1920928955078125e-7). These derived time encodings
            # alone permit a sub-millionth absolute rounding difference.
            # Raw publication ages, prices, labels, masks and all other
            # transported inputs still require exact equality.
            ages = {("history", name) for name in ("facts_age", "facts_period_age",
                    "filing_age", "filing_period_age")}
            torch.testing.assert_close(actual, expected, rtol=0,
                                       atol=3e-7 if path in ages else 0,
                                       equal_nan=True, msg=lambda msg: str(path) + ": " + msg)

    for example in examples:
        data = Dataset(example["fold"], "R", source=PrefixSource())
        compare(data.batch(example["rows"]), example["batch"])
        compare(data.future(example["rows"]), example["future"])
    return manifest


def equal_state(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_state(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal_state(x, y) for x, y in zip(a, b))
    return a == b
