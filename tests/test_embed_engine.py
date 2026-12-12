"""The search model can run on torch (sentence-transformers) or ONNX Runtime (used by the API on a
small free host). Both must give the vectors the stored complaint embeddings were made with."""
from __future__ import annotations

import builtins
import importlib.util

import numpy as np
import pytest

from vroomcheck.detection import embed


@pytest.mark.parametrize("setting", ["torch", "onnx"])
def test_a_named_engine_is_used(monkeypatch, setting):
    monkeypatch.setattr(embed.config, "EMBED_ENGINE", setting)
    assert embed.engine() == setting


def test_auto_falls_back_to_onnx_without_torch(monkeypatch):
    monkeypatch.setattr(embed.config, "EMBED_ENGINE", "auto")
    real_import = builtins.__import__

    def no_sentence_transformers(name, *a, **kw):
        if name == "sentence_transformers":
            raise ImportError(name)
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", no_sentence_transformers)
    assert embed.engine() == "onnx"


@pytest.mark.skipif(not (importlib.util.find_spec("onnxruntime") and importlib.util.find_spec("sentence_transformers")),
                    reason="needs both onnxruntime and sentence-transformers (and downloads the model)")
def test_onnx_and_torch_give_the_same_vectors(monkeypatch):
    texts = ["car suddenly lost power on the highway and the screen went black", "brakes fail at low speed"]
    out = {}
    for setting in ("torch", "onnx"):
        monkeypatch.setattr(embed.config, "EMBED_ENGINE", setting)
        embed.get_model.cache_clear()
        out[setting] = embed.embed_texts(texts)
    embed.get_model.cache_clear()
    assert out["onnx"].shape == (2, 384) and out["onnx"].dtype == np.float32
    assert np.allclose(np.linalg.norm(out["onnx"], axis=1), 1, atol=1e-5)
    assert np.abs(out["onnx"] - out["torch"]).max() < 1e-4
