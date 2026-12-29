"""Run the frozen set with existing local models and package outputs for review."""
import argparse
import platform
from datetime import datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from bench import HERE, ROOT, check, require, run, save
from score import process


def package(out):
    # No .env, local server logs, model files, caches, or previous review labels.
    path = out.parent / (out.name + '.zip')
    with ZipFile(path, 'x', compression=ZIP_DEFLATED) as archive:
        for name in ('retrieval.json', 'generation.json', 'answers.jsonl', 'review.json', 'host.json'):
            archive.write(out / name, name)
        archive.write(HERE / 'lock.json', 'lock.json')
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--home', type=Path, default=ROOT / 'models')
    parser.add_argument('--out', type=Path,
                        default=ROOT / datetime.now().strftime('run-independent60-%Y%m%d-%H%M%S'))
    args = parser.parse_args()
    out = args.out.resolve()
    require(not out.exists() and not (out.parent / (out.name + '.zip')).exists(),
            'Choose a new output name')
    check()
    run(args.home.resolve(), out)
    save(out / 'host.json', dict(system=platform.system(), release=platform.release(),
                                processor=platform.processor(), python=platform.python_version()))
    process(out, form=True)
    print('Unscored run for independent review:', package(out))
