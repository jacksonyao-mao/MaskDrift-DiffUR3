"""Run Hanyang Wang's internal reliability-mask experiment."""
import argparse
from pathlib import Path
import subprocess
import sys
import unittest

from .paths import Paths, activate, create_patched_copy


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["figures"]:
        from .figures import main as draw
        return draw(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    def command(name, help, fields):
        p = commands.add_parser(name, help=help, description=help)
        for key in fields:
            p.add_argument("--" + key, type=Path, default=defaults[key], help=f"Default: {defaults[key]}")
        return p
    defaults = dict(source=Path("external/DiffUR3"), patched=Path("external/DiffUR3-mask"),
                    weights=Path("weights"), data=Path("data"), baseline=Path("runs/gate-baseline"), output=Path("runs/gate"))
    command("setup", "Create a separate patched copy of the pinned official checkout.", ("source", "patched"))
    command("test", "Run the original gate, tiled alignment and mask I/O tests on CPU.", ("patched",))
    command("baseline", "Generate 50-step matched baseline and Stage I predictions.", ("source", "weights", "data", "baseline")).add_argument("--limit", type=int)
    command("experiment", "Calibrate masks, validate seven settings, and test the locked candidate.",
            ("patched", "weights", "data", "baseline", "output")).add_argument("--phase", choices=("prepare", "validate", "test", "all"), default="all")
    command("reproduce", "Prepare the model, run the baseline and complete the full mask experiment.", defaults)
    commands.add_parser("figures", help="Recreate the slide 5 and 6 comparisons from inference outputs.")
    args = parser.parse_args(argv)
    paths = Paths(**{k: getattr(args, k, v).resolve() for k,v in defaults.items()})
    if args.command == "setup":
        create_patched_copy(paths)
    elif args.command == "baseline":
        activate(paths.source, guided=False)
        from .baseline import run
        run(paths, args.limit)
    elif args.command == "experiment":
        activate(paths.patched, guided=True)
        from .experiment import run
        run(paths, args.phase)
    elif args.command == "test":
        activate(paths.patched, guided=True)
        tests = unittest.defaultTestLoader.discover(str(Path(__file__).parent / "tests"))
        if not unittest.TextTestRunner(verbosity=2).run(tests).wasSuccessful():
            raise SystemExit(1)
    elif args.command == "reproduce":
        create_patched_copy(paths)
        for name, keys in (("baseline", ("source","weights","data","baseline")),
                           ("experiment", ("patched","weights","data","baseline","output"))):
            options = [x for k in keys for x in ("--" + k, str(getattr(paths, k)))]
            subprocess.run([sys.executable, "-m", "gate", name, *options], check=True)


if __name__ == "__main__":
    main()
