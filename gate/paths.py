from dataclasses import dataclass
from pathlib import Path
import os
import subprocess
import sys

REVISION = "ea1696bdceb6362d0d29d23f38516c7971f934d8"
PATCH = Path(__file__).resolve().with_name("diffur3.patch")


@dataclass
class Split:
    wet: Path
    gt: Path


@dataclass
class Paths:
    source: Path
    patched: Path
    weights: Path
    data: Path
    baseline: Path
    output: Path

    def split(self, name):
        root = self.data / f"RDRF-{name}"
        if not root.is_dir():
            raise FileNotFoundError(f"Missing {root}. See SETUP.md.")
        def locate(names):
            found = [p for p in root.iterdir() if p.is_dir() and p.name.lower() in names]
            if len(found) != 1:
                raise ValueError(f"Expected one {names} folder under {root}.")
            return found[0]
        return Split(locate({"lq", "input"}), locate({"gt"}))


def git(repo, *arguments):
    return subprocess.check_output(["git", "-C", str(repo), *arguments], text=True).strip()


def create_patched_copy(paths):
    source, target = paths.source, paths.patched
    if source == target or source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("Choose separate, non-nested directories for the original and patched model.")
    if git(source, "rev-parse", "HEAD") != REVISION:
        raise ValueError(f"Expected DiffUR3 at {REVISION}. See SETUP.md.")
    if target.exists():
        if git(target, "rev-parse", "HEAD") != REVISION:
            raise ValueError(f"Existing checkout has a different revision: {target}")
        git(target, "apply", "--reverse", "--check", str(PATCH))
        print(f"Reusing patched checkout at {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--quiet", "--no-hardlinks", "--no-checkout", str(source), str(target)], check=True)
    git(target, "checkout", "--quiet", "--detach", REVISION)
    git(target, "apply", "--check", str(PATCH))
    git(target, "apply", str(PATCH))
    print(f"Patched checkout ready at {target}")


def activate(repo, *, guided):
    if not (repo / "inference.py").is_file():
        raise FileNotFoundError(f"Missing model source in {repo}. See SETUP.md and python -m gate setup --help.")
    if git(repo, "rev-parse", "HEAD") != REVISION:
        raise ValueError(f"Expected the released model at {REVISION}.")
    if guided:
        git(repo, "apply", "--reverse", "--check", str(PATCH))
    elif git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("The matched baseline needs an unmodified upstream checkout.")
    os.environ["ATTN_MODE"] = "sdp"
    sys.path.insert(0, str(repo))
