"""Checks of the extraction package that need neither models, a GPU nor audio."""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "extraction"))

import extract  # noqa: E402
import gemini_embeddings as gemini  # noqa: E402
from pipeline import GEMINI_STEP, STEPS, steps  # noqa: E402
from shared.workdir import RESOURCES, save_array  # noqa: E402


def test_every_module_with_a_main_is_a_step():
    modules = [module for module, _ in STEPS]
    runnable = {".".join(p.relative_to(ROOT / "extraction").with_suffix("").parts)
                for p in (ROOT / "extraction").rglob("*.py") if "__main__" in p.read_text(encoding="utf-8")}
    assert len(modules) == len(set(modules)) and set(modules) | {GEMINI_STEP[0]} == runnable - {"extract"}


def test_environments_have_a_package_list():
    assert {venv for _, venv in STEPS} == {p.stem for p in (ROOT / "envs").glob("*.txt")}


def test_clip_columns_are_unique():
    columns = (RESOURCES / "clip_columns.txt").read_text(encoding="utf-8").split()
    assert len(columns) == len(set(columns)) == 18370


def test_paths_json_has_every_key_the_steps_read():
    read = {key for p in (ROOT / "extraction").rglob("*.py") for key in re.findall(r'third_party\("(\w+)"\)', p.read_text(encoding="utf-8"))}
    written = set(re.findall(r'^        "(\w+)": ', (ROOT / "scripts/fetch_third_party.py").read_text(encoding="utf-8"), re.M))
    assert read and read <= written


def test_missing_files_are_reported_before_the_run(tmp_path):
    paths = {"venvs": {}, "hf_hub": str(tmp_path / "hub"), "nisqa": str(tmp_path / "nisqa")}
    with pytest.raises(SystemExit) as error:
        extract.check(paths)
    for text in ("environment main", "model openai/whisper-large-v3", "nisqa", "quantizer"):
        assert text in str(error.value)


def test_metadata_is_validated(tmp_path, monkeypatch):
    monkeypatch.setattr(extract, "check", lambda paths: None)
    (tmp_path / "paths.json").write_text("{}")
    (tmp_path / "meta.json").write_text(json.dumps([{"signal": "a", "prompt": " ", "hearing_loss": "Mild"}]))
    args = extract.argparse.Namespace(paths=tmp_path / "paths.json", metadata=tmp_path / "meta.json", signals=tmp_path,
                                      unprocessed=tmp_path, work=tmp_path / "work")
    with pytest.raises(SystemExit):
        extract.prepare(args)


def test_interrupted_save_leaves_no_finished_file(tmp_path, monkeypatch):
    def fail(handle, values):
        handle.write(b"partial")
        raise KeyboardInterrupt

    save_array(tmp_path / "good.npy", np.arange(3))
    assert np.load(tmp_path / "good.npy").tolist() == [0, 1, 2]
    monkeypatch.setattr(np, "save", fail)
    with pytest.raises(KeyboardInterrupt):
        save_array(tmp_path / "bad.npy", np.arange(3))
    assert not (tmp_path / "bad.npy").exists()


def test_gemini_step_is_optional_and_follows_the_separation():
    assert GEMINI_STEP not in steps(False) and steps(False) == STEPS
    assert [module for module, _ in steps(True)[:2]] == ["separation.vocals", "gemini_embeddings"] and len(steps(True)) == len(STEPS) + 1


def test_only_the_gemini_step_sees_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    paths = {"venvs": {"main": str(tmp_path)}, "hf_hub": str(tmp_path)}
    assert "GEMINI_API_KEY" not in extract.environment(paths, tmp_path, "main")
    assert extract.environment(paths, tmp_path, "main", gemini=True)["GEMINI_API_KEY"] == "secret"


def _gemini_work(tmp_path, monkeypatch, n=3):
    """Signals with the same lyrics, and a fake API."""
    rows = []
    for i in range(n):
        audio, stem = tmp_path / f"s{i}.flac", tmp_path / f"work/stems/audio2/s{i}/vocals.flac"
        stem.parent.mkdir(parents=True)
        for path in (audio, stem):
            gemini.sf.write(path, np.full((441, 2), 0.1 * i), 44100)
        rows.append({"signal_id": f"s{i}", "prompt": "la la", "hearing_loss": "Mild", "audio1": str(audio), "audio2": str(audio)})
    (tmp_path / "work/inputs.json").write_text(json.dumps(rows))
    sent = []

    def fake(body, key):
        sent.append(body)
        return {"embedding": {"values": np.random.default_rng(len(sent)).normal(size=gemini.DIM).tolist()}}

    monkeypatch.setattr(gemini, "post", fake)
    monkeypatch.setattr(sys, "argv", ["gemini_embeddings", "--work", str(tmp_path / "work")])
    monkeypatch.setenv("GEMINI_API_KEY", "secret")
    return tmp_path / "work/gemini", sent


def test_gemini_requests_hold_only_content_and_are_not_repeated(tmp_path, monkeypatch):
    out, sent = _gemini_work(tmp_path, monkeypatch)
    gemini.main()
    assert len(sent) == 3 + 3 + 1                            # the lyrics are shared
    assert all(set(b) == {"model", "content", "output_dimensionality"} and len(b["content"]["parts"]) == 1 for b in sent)
    assert not any("s0" in json.dumps({k: v for k, v in b.items() if k != "content"}) for b in sent)
    assert np.load(out / "a1.npy").shape == (3, 768) and np.allclose(np.linalg.norm(np.load(out / "a1.npy"), axis=1), 1)
    monkeypatch.delenv("GEMINI_API_KEY")
    gemini.main()                                            # complete: no key and no request needed
    assert len(sent) == 7


def test_failed_gemini_run_keeps_finished_requests(tmp_path, monkeypatch):
    out, sent = _gemini_work(tmp_path, monkeypatch)
    working = gemini.post

    def failing(body, key):
        if len(sent) == 2:
            raise gemini.GeminiError("HTTP 403")
        return working(body, key)

    monkeypatch.setattr(gemini, "WORKERS", 1)
    monkeypatch.setattr(gemini, "post", failing)
    with pytest.raises(SystemExit):
        gemini.main()
    assert len(list((out / "cache").rglob("*.npy"))) == 2 and not (out / "avail.npy").exists()
    monkeypatch.setattr(gemini, "post", working)
    gemini.main()
    assert len(sent) == 7 and (out / "avail.npy").is_file()


def test_gemini_errors_are_retried_only_if_temporary_and_hide_the_key(monkeypatch):
    def server(*codes):
        codes = list(codes)

        def urlopen(request, timeout):
            code = codes.pop(0)
            if code == 200:
                return gemini.io.BytesIO(b'{"ok": 1}')
            raise gemini.urllib.error.HTTPError(gemini.URL, code, "", {}, gemini.io.BytesIO(b"bad key secret"))
        monkeypatch.setattr(gemini.urllib.request, "urlopen", urlopen)
        return codes

    monkeypatch.setattr(gemini.time, "sleep", lambda seconds: None)
    server(429, 503, 200)
    assert gemini.post({}, "secret") == {"ok": 1}
    left = server(403, 200)
    with pytest.raises(gemini.GeminiError) as error:
        gemini.post({}, "secret")
    assert left == [200] and "secret" not in str(error.value)
