"""Checks that need neither weights nor data."""
import json

import numpy as np
import pytest

from minoru import beta, features, lexical, word_model


def test_word_net_head_width():
    batch_dims = {"local": word_model.LOCAL_DIM, "ctx": word_model.CTX_DIM}
    b, s, length = 2, 2, 3
    torch = word_model.torch
    batch = {k: torch.zeros((b, length, v) if k == "local" else (b, v)) for k, v in batch_dims.items()}
    batch["word_hash"] = torch.zeros((b, length), dtype=torch.long)
    batch["a1"] = batch["v2"] = torch.zeros((b, length, s, 1280))
    batch["g_a1"] = batch["g_v2"] = torch.zeros((b, s, 1280))
    for name, dim, vocal in features.EXTRA_BLOCKS:
        batch[f"{name}_a1"] = batch[f"{name}_v"] = torch.zeros((b, length, s, dim))
        batch[f"flags_{name}"] = torch.zeros((b, length, 4 if vocal else 2))
    for k in ("a1", "v", "t"):
        batch[f"gem_{k}"] = torch.zeros((b, word_model.GEMINI_DIM))
    batch["gem_sc"], batch["gem_flags"] = torch.zeros((b, 4)), torch.zeros((b, 3))
    for slot in word_model.HEARTCODEC_SLOTS:
        batch[f"hc_{slot}"] = torch.zeros((b, 2, word_model.HEARTCODEC_DIM))
    batch["hc_flags"], batch["hc_sc"] = torch.zeros((b, 4)), torch.zeros((b, word_model.HEARTCODEC_SCALARS))
    assert word_model.WordNet()(batch).shape == (b, length)


def test_beta_features_shape():
    real = np.array([[True, True, False]])
    P = np.where(real, 0.5, np.nan)[None].repeat(3, axis=0)
    X = beta.feature_matrix(P, real, np.array(["Mild"]))
    assert X.shape == (1, len(beta.FEATURES)) and np.isfinite(X).all()
    assert X[0, beta.FEATURES.index("sev_Mild")] == 1.0


def test_lexical_unknown_words(tmp_path):
    (tmp_path / "lex.json").write_text(json.dumps({"love": [5.0, 30.0]}))
    (tmp_path / "w.json").write_text(json.dumps({"mu": 0.0, "sd": 1.0, "coef": [1.0, 0.0, 0.0, 0.0], "intercept": 2.0}))
    got = lexical.correction(tmp_path / "w.json", tmp_path / "lex.json", ["love zzz", "zzz"], ["No Loss", "Mild"])
    assert np.allclose(got, [2.0 + 0.05, 2.0])


def test_partial_gemini_is_an_error(tmp_path):
    (tmp_path / "meta.json").write_text(json.dumps([{"signal_id": "a", "prompt": "x", "hearing_loss": "Mild", "audio1": "a.flac"}]))
    for group, names in (("word", features.WORD_ARRAYS), ("heartcodec", features.HEARTCODEC_ARRAYS), ("gemini", features.GEMINI_ARRAYS[:2])):
        (tmp_path / group).mkdir()
        for n in names:
            np.save(tmp_path / group / f"{n}.npy", np.zeros((1, 1)))
    with pytest.raises(features.FeatureError):
        features.load_bundle(tmp_path)


def _bundle(root, gemini):
    (root / "meta.json").write_text(json.dumps([{"signal_id": "a", "prompt": "x", "hearing_loss": "Mild", "audio1": "a.flac"}]))
    groups = [("word", features.WORD_ARRAYS), ("heartcodec", features.HEARTCODEC_ARRAYS), ("clip", ["X"])]
    for group, names in groups + ([("gemini", features.GEMINI_ARRAYS)] if gemini else []):
        (root / group).mkdir()
        for n in names:
            np.save(root / group / f"{n}.npy", np.ones((1, 1)))
    (root / "clip" / "columns.txt").write_text("c\n")
    return root


@pytest.mark.parametrize("mode, used", [("auto", True), ("on", True), ("off", False)])
def test_gemini_switch_with_gemini_features(tmp_path, mode, used):
    assert (features.load_bundle(_bundle(tmp_path, True), mode).gemini is not None) == used


def test_gemini_switch_without_gemini_features(tmp_path):
    root = _bundle(tmp_path, False)
    assert features.load_bundle(root, "auto").gemini is None and features.load_bundle(root, "off").gemini is None
    with pytest.raises(features.FeatureError):
        features.load_bundle(root, "on")
    with pytest.raises(ValueError):
        features.load_bundle(root, "yes")
