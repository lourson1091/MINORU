#!/usr/bin/env python
"""Audio + lyrics -> MINORU feature bundle.

    python extraction/extract.py --metadata META.json --signals DIR --unprocessed DIR --work WORK --paths paths.json [--gemini on]
    python -m minoru.predict --features WORK/bundle --weights weights --out scores.csv --device cuda

META.json: list of {"signal", "prompt", "hearing_loss" ("No Loss" / "Mild" / "Moderate")}. DIR/<signal>.flac = hearing-loss simulated signal,
UNPROCESSED/<signal>_unproc.flac = unprocessed signal (the CLIP2 naming). Every step runs in its own environment; finished outputs are skipped, so
the same command resumes an interrupted run. Use a new --work directory for different inputs.

--gemini on adds the Gemini Embedding 2 features of the submitted system and needs GEMINI_API_KEY.
It can be added to a finished run with the same --work.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pipeline import GEMINI_STEP, STEPS, steps  # noqa: E402
from shared.workdir import SEVERITIES, pretrained  # noqa: E402

GEMINI_KEY = "GEMINI_API_KEY"
CMUDICT = "/usr/share/pocketsphinx/model/en-us/cmudict-en-us.dict"


def check(paths: dict) -> None:
    """Stop before the first step if an environment, a model or a third-party file is missing."""
    hub = Path(paths["hf_hub"])
    needed = {f"environment {name}": Path(paths["venvs"].get(name, "")) / "bin/python" for name in sorted({venv for _, venv in STEPS})}
    needed.update({f"model {repo}": hub / f"models--{repo.replace('/', '--')}" / "snapshots" / revision for repo, revision in pretrained().items()})
    needed.update({key: Path(value) for key, value in paths.items() if key not in ("venvs", "hf_hub")})
    needed["cmudict"] = Path(paths.get("cmudict", CMUDICT))
    missing = [f"  {name}: {path}" for name, path in needed.items() if not path.exists()]
    if not list(hub.glob("models--HeartMuLa--HeartCodec-oss-20260123__rvq_slice/snapshots/*/rvq.safetensors")):
        missing.append("  HeartCodec quantizer: see --fetch-quantizer in extraction/README.md")
    if missing:
        raise SystemExit("missing:\n" + "\n".join(missing))


def prepare(a: argparse.Namespace) -> dict:
    paths = json.loads(a.paths.read_text(encoding="utf-8"))
    check(paths)
    rows = []
    for r in json.loads(a.metadata.read_text(encoding="utf-8")):
        sid, prompt, severity = str(r.get("signal") or r["signal_id"]), r["prompt"], r["hearing_loss"]
        if severity not in SEVERITIES or not prompt.split():
            raise SystemExit(f"{sid}: needs a non-empty prompt and hearing_loss in {SEVERITIES}")
        audio1, audio2 = (a.signals / f"{sid}.flac").resolve(), (a.unprocessed / f"{sid}_unproc.flac").resolve()
        for p in (audio1, audio2):
            if not p.is_file():
                raise SystemExit(f"missing audio: {p}")
        rows.append({"signal_id": sid, "prompt": prompt, "hearing_loss": severity, "n_words": len(prompt.split()), "audio1": str(audio1), "audio2": str(audio2)})
    if len({r["signal_id"] for r in rows}) != len(rows):
        raise SystemExit("duplicated signal in the metadata")
    a.work.mkdir(parents=True, exist_ok=True)
    inputs, text = a.work / "inputs.json", json.dumps(rows, indent=1) + "\n"
    if inputs.is_file() and inputs.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{a.work} holds a run for different inputs; use a new --work directory")
    inputs.write_text(text, encoding="utf-8")
    (a.work / "paths.json").write_text(json.dumps(paths, indent=1) + "\n", encoding="utf-8")
    return paths


def environment(paths: dict, work: Path, venv: str, gemini: bool = False) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
    if not gemini:                                          # only the Gemini step sees the key
        env.pop(GEMINI_KEY, None)
    pythonpath = [str(HERE)]
    if venv == "ssl":                                       # the MuQ environment holds only muq itself; everything else comes from the main one
        main = Path(paths["venvs"]["main"])
        pythonpath += [str(p) for p in sorted(main.glob("lib/python3*/site-packages"))]
    env.update({"PYTHONPATH": os.pathsep.join(pythonpath), "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "HF_HOME": str(work / "hf_home"),
                "HF_HUB_CACHE": paths["hf_hub"], "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
                # fixed, because the last bits of the mel spectrograms (and so the encoder states) depend on the number of threads
                "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8"})
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", type=Path, required=True)
    ap.add_argument("--signals", type=Path, required=True)
    ap.add_argument("--unprocessed", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--paths", type=Path, required=True, help="see scripts/fetch_third_party.py")
    ap.add_argument("--gemini", choices=("on", "off"), default="off", help="on: also compute the Gemini features (default: off)")
    a = ap.parse_args()
    a.work = a.work.resolve()
    todo = steps(a.gemini == "on")
    if a.gemini == "on" and not os.environ.get(GEMINI_KEY, "").strip():
        raise SystemExit(f"--gemini on needs the environment variable {GEMINI_KEY}")
    paths = prepare(a)
    for number, (module, venv) in enumerate(todo, 1):
        start = time.time()
        print(f"[{number}/{len(todo)}] {module} ({venv})", flush=True)
        command = [str(Path(paths["venvs"][venv]) / "bin/python"), "-u", "-m", module, "--work", str(a.work)]
        if subprocess.run(command, env=environment(paths, a.work, venv, module == GEMINI_STEP[0]), cwd=HERE).returncode:
            print(f"{module} failed; fix the cause and run the same command again", file=sys.stderr)
            return 1
        print(f"[{number}/{len(todo)}] {module} done in {time.time() - start:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
