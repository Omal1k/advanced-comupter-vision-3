"""Build notebooks from percent-format sources and run them on Kaggle through the Kaggle CLI.

    python tools/kaggle_nb.py build  notebooks/src/01_metrics_and_baselines.py
    python tools/kaggle_nb.py push   notebooks/src/01_metrics_and_baselines.py --slug acv3-part1 --internet \
                                     --datasets shtvkumar/karpathy-splits [--gpu]
    python tools/kaggle_nb.py status --slug acv3-part1
    python tools/kaggle_nb.py pull   --slug acv3-part1 --notebook notebooks/01_metrics_and_baselines.ipynb

The Kaggle kernel is a two-cell runner: cell 1 unpacks src/, configs/, tests/ and the built notebook (embedded as a
base64 zip) into /kaggle/working/acv3, so the run uses exactly the code of this commit; cell 2 executes the real
notebook with nbclient and saves the executed copy to /kaggle/working/executed/ (the Kaggle API does not return the
executed notebook of a kernel). `pull` downloads the outputs, copies results/ into the repo and stores the executed
notebook in notebooks/.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build" / "kaggle"
USER = "omalik26"
KAGGLE = shutil.which("kaggle") or "/Users/alexeyomelchenko/projects/lab1-cv-acv-soil-grain-size/.venv/bin/kaggle"
SETUP_TAG = "# [kaggle-setup]"


def parse_percent(path: Path) -> nbformat.NotebookNode:
    cells, kind, buf = [], None, []

    def flush():
        if kind is None:
            return
        text = "\n".join(buf).strip("\n")
        if kind == "markdown":
            text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.splitlines())
            cells.append(nbformat.v4.new_markdown_cell(text))
        elif text.strip():
            cells.append(nbformat.v4.new_code_cell(text))

    for line in path.read_text().splitlines():
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    return nb


def bundle(notebook: nbformat.NotebookNode, name: str) -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("src", "configs", "tests"):
            for p in sorted((ROOT / sub).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    z.write(p, p.relative_to(ROOT))
        z.writestr(f"notebooks/{name}.ipynb", nbformat.writes(notebook))
    return base64.b64encode(buf.getvalue()).decode()


def runner_cells(notebook: nbformat.NotebookNode, name: str, pip: list[str], uninstall: list[str]) -> list:
    pip_line = f"subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', {', '.join(map(repr, pip))}])\n" \
        if pip else ""
    if uninstall:  # e.g. torchao 0.10 in the Kaggle image breaks peft's LoRA injection
        pip_line += (f"subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', "
                     f"{', '.join(map(repr, uninstall))}])\n")
    setup = (f"{SETUP_TAG} unpack the project code of this commit into /kaggle/working/acv3\n"
             "import base64, io, zipfile, subprocess, sys\n"
             f"_BUNDLE = '{bundle(notebook, name)}'\n"
             "zipfile.ZipFile(io.BytesIO(base64.b64decode(_BUNDLE))).extractall('/kaggle/working/acv3')\n"
             + pip_line)
    run = (f"# execute notebooks/{name}.ipynb and keep the executed copy\n"
           "import time, nbformat\n"
           "from pathlib import Path\n"
           "from nbclient import NotebookClient\n"
           f"nb = nbformat.read('/kaggle/working/acv3/notebooks/{name}.ipynb', as_version=4)\n"
           "Path('/kaggle/working/executed').mkdir(exist_ok=True)\n"
           "t0 = time.time()\n"
           "client = NotebookClient(nb, timeout=None, kernel_name='python3', allow_errors=False,\n"
           "                        resources={'metadata': {'path': '/kaggle/working/acv3/notebooks'}})\n"
           "client.on_cell_executed = lambda cell, cell_index, execute_reply: print(\n"
           "    f'cell {cell_index} done at {(time.time() - t0) / 60:.1f} min', flush=True)\n"
           "try:\n"
           "    client.execute()\n"
           "finally:\n"
           f"    nbformat.write(nb, '/kaggle/working/executed/{name}.ipynb')\n")
    return [nbformat.v4.new_code_cell(setup), nbformat.v4.new_code_cell(run)]


def cmd_build(args):
    src = Path(args.source)
    out = ROOT / "notebooks" / (src.stem + ".ipynb")
    nbformat.write(parse_percent(src), out)
    print("wrote", out)


def cmd_push(args):
    src = Path(args.source)
    kdir = BUILD / args.slug
    kdir.mkdir(parents=True, exist_ok=True)
    nb = parse_percent(src)
    runner = nbformat.v4.new_notebook(cells=runner_cells(nb, src.stem, args.pip, args.uninstall))
    runner.metadata["kernelspec"] = nb.metadata["kernelspec"]
    nbformat.write(runner, kdir / "notebook.ipynb")
    meta = {"id": f"{USER}/{args.slug}", "title": args.slug, "code_file": "notebook.ipynb", "language": "python",
            "kernel_type": "notebook", "is_private": True, "enable_gpu": args.gpu, "enable_tpu": False,
            "enable_internet": args.internet, "dataset_sources": args.datasets,
            "kernel_sources": args.kernels, "competition_sources": [], "model_sources": []}
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    cmd = [KAGGLE, "kernels", "push", "-p", str(kdir)]
    if args.gpu:
        cmd += ["--accelerator", args.accelerator]
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def cmd_status(args):
    subprocess.run([KAGGLE, "kernels", "status", f"{USER}/{args.slug}"], check=True)


def cmd_pull(args):
    out = BUILD / args.slug / "output"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    subprocess.run([KAGGLE, "kernels", "output", f"{USER}/{args.slug}", "-p", str(out)], check=True)
    res = out / "results"
    if res.exists():
        for p in res.rglob("*"):
            if p.is_file() and p.suffix not in (".pt", ".bin", ".safetensors"):
                dst = ROOT / "results" / p.relative_to(res)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
        print("copied results ->", ROOT / "results")
    nbs = sorted((out / "executed").glob("*.ipynb")) if (out / "executed").exists() else []
    if args.notebook and nbs:
        shutil.copy2(nbs[0], ROOT / args.notebook)
        print("executed notebook ->", args.notebook)
    elif args.notebook:
        print("no executed .ipynb in the output; files:", [str(p.relative_to(out)) for p in out.rglob("*")][:30])


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("source")
    p = sp.add_parser("push")
    p.add_argument("source")
    p.add_argument("--slug", required=True)
    p.add_argument("--gpu", action="store_true")
    p.add_argument("--accelerator", default="NvidiaTeslaT4")
    p.add_argument("--internet", action="store_true")
    p.add_argument("--datasets", nargs="*", default=[])
    p.add_argument("--kernels", nargs="*", default=[])
    p.add_argument("--pip", nargs="*", default=[])
    p.add_argument("--uninstall", nargs="*", default=[])
    s = sp.add_parser("status")
    s.add_argument("--slug", required=True)
    q = sp.add_parser("pull")
    q.add_argument("--slug", required=True)
    q.add_argument("--notebook", default=None)
    args = ap.parse_args()
    {"build": cmd_build, "push": cmd_push, "status": cmd_status, "pull": cmd_pull}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
