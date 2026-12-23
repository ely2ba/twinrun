"""Known silent bugs, each as a small ordinary training. `twinrun` runs them all on the versions installed here;
`python -m twinrun.bugs.lion_one_bad_batch` runs one of them and prints the full report."""
import atexit
import shutil
import tempfile


def folder() -> str:
    """A new folder for what a training writes. It is gone when the script ends."""
    path = tempfile.mkdtemp(prefix="twinrun-")
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path
