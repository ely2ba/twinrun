"""`twinrun`: which known silent bugs are in the versions installed here? Each one is run, not looked up."""
from __future__ import annotations

import ast
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from importlib import metadata
from pathlib import Path

BUGS = Path(__file__).parent / "bugs"
RUN = "import sys, importlib; bug = importlib.import_module(sys.argv[1]); shown = bug.check()[bug.SHOWS]; " \
      "'stops with an error' in shown.text or print('TWINRUN', 'affected' if shown.status in ('FAIL', 'note') else 'fine')"
PACKAGES = {"lion": "timm", "ignite": "pytorch-ignite"}      # a file is named after its library, except for these


def main():
    if any(a.startswith("-") for a in sys.argv[1:]):
        return print("twinrun              runs every known silent bug whose library is installed here\n"
                     "twinrun lion keras   only those with one of these words in their name\n"
                     "To check a training of your own, call twinrun.check() in Python: https://github.com/ely2ba/twinrun")
    names = sorted(p.stem for p in BUGS.glob("[a-z]*.py") if not sys.argv[1:] or any(a in p.stem for a in sys.argv[1:]))
    libraries: dict[str, list[str]] = {}
    for name in names:
        libraries.setdefault(library_of(name), []).append(name)
    missing = [library for library in libraries if not version(library)]
    names = [name for library in libraries if library not in missing for name in libraries[library]]
    if not libraries:
        sys.exit(f"No known bug has {' or '.join(sys.argv[1:])} in its name. See {BUGS}")
    if not names:
        sys.exit(f"None of these libraries is installed here: {', '.join(missing)}")
    print(f"Training {len(names)} small model{'s' * (len(names) > 1)} with the versions installed here ...", flush=True)
    found = []
    with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
        runs = {name: pool.submit(run, name) for name in names}
        for library in (x for x in libraries if x not in missing):
            print(f"\n{library} {version(library)}")
            for name in libraries[library]:
                (text, link), result = about(name), runs[name].result()
                found.append(result)
                print(f"  {result:<9} {text}\n            {link or 'no earlier report found'}   python -m twinrun.bugs.{name}",
                      flush=True)
    bad, cannot = found.count("affected"), found.count("can't run")
    print(f"\n{bad or 'None'} of the {len(names)} known silent bugs {'is' if bad < 2 else 'are'} in the versions installed here."
          + f" {cannot} can't run, probably because the version is too old or too new." * (cannot > 0)
          + (f" Not installed: {', '.join(missing)}." if missing else ""))


def library_of(name):
    return PACKAGES.get(name.split("_")[0], name.split("_")[0])


def about(name):
    """What a bug's file says about it: its first line, and where it was reported."""
    tree = ast.parse((BUGS / f"{name}.py").read_text(encoding="utf-8"))
    link = next(n.value.value for n in tree.body if isinstance(n, ast.Assign) and n.targets[0].id == "LINK")
    return ast.get_docstring(tree).split("\n\n")[0].replace("\n", " "), link


def run(name):
    with tempfile.TemporaryDirectory(prefix="twinrun-", ignore_cleanup_errors=True) as tmp:      # for all it leaves behind
        env = {**os.environ, "TMPDIR": tmp, "OMP_NUM_THREADS": "1", "TF_CPP_MIN_LOG_LEVEL": "3", "PYTHONWARNINGS": "ignore"}
        out = subprocess.run([sys.executable, "-c", RUN, f"twinrun.bugs.{name}"], capture_output=True, text=True, env=env)
    return next((line.split()[1] for line in out.stdout.splitlines() if line.startswith("TWINRUN")), "can't run")


def version(package):
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return None


if __name__ == "__main__":
    main()
