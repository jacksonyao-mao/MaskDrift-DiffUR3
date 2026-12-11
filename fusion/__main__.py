"""Run a single fusion experiment or the full slide-9 protocol."""
import argparse
from importlib import import_module
import sys


COMMANDS = {
    'prepare': 'build a local manifest using the archived split IDs',
    'cache': 'run Stage I and official diffusion on a manifest',
    'blend': 'blend two aligned RGB files without a learned model',
    'train': 'fit a learned map or a one-pass student',
    'predict': 'restore an image or an evaluation partition',
    'evaluate': 'score aligned predictions with the slide-9 metrics',
    'reproduce': 'run the matched fusion/student panel',
}


def main():
    p = argparse.ArgumentParser(description=__doc__, epilog='Use python -m fusion COMMAND --help for its options.')
    p.add_argument('command', choices=COMMANDS, help=' / '.join(f"{k}: {v}" for k,v in COMMANDS.items()))
    args = p.parse_args(sys.argv[1:2])
    if args.command == 'blend':
        from .predict import blend_cli
        return blend_cli(sys.argv[2:])
    return import_module('.' + args.command, __package__).main(sys.argv[2:])


if __name__ == '__main__':
    main()
