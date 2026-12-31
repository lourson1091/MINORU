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
from pipeline import STEPS  # noqa: E402
from shared.workdir import RESOURCES, save_array  # noqa: E402


def test_every_module_with_a_main_is_a_step():
    modules = [module for module, _ in STEPS]
    runnable = {".".join(p.relative_to(ROOT / "extraction").with_suffix("").parts)
                for p in (ROOT / "extraction").rglob("*.py") if "__main__" in p.read_text(encoding="utf-8")}
    assert len(modules) == len(set(modules)) and set(modules) == runnable - {"extract"}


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
