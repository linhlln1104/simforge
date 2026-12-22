"""Start a project with the same folder and output conventions as the examples."""

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def scaffold(root: Path, name: str, *, dry_run=False):
    if not re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", name):
        raise ValueError("Use a lowercase project slug such as parcel-routing")
    target = root / "projects" / name
    if target.exists():
        raise FileExistsError(f"Project {name} already exists")
    files = {
        "README.md": f"# {name}\n\nDescribe observations, actions, competing rules and limits.\n",
        "config.yaml": f"case: 42\nseed: 11\npolicy: ../../assets/{name}/policy.zip\n"
        f"output_dir: ../../outputs/{name}\n",
        "env.py": '"""Define reset and step for a complete simulation episode."""\n',
        "baselines.py": '"""Calibrate reference controllers on development schedules."""\n',
        "train.py": '"""Fit on training cases, select checkpoints on validation cases."""\n',
        "evaluate.py": '"""Use core.evaluate.compare with disjoint evaluation cases."""\n',
        "run.py": (
            '"""Smoke-test project settings before implementing the simulator."""\n'
            "from pathlib import Path\n\n"
            "from core.config import RunConfig, load_config\n\n\n"
            'if __name__ == "__main__":\n'
            '    cfg = load_config(Path(__file__).with_name("config.yaml"), RunConfig)\n'
            '    print(f"Configuration ready for case {cfg.case}, seed {cfg.seed}")\n'
        ),
    }
    if not dry_run:
        target.mkdir(parents=True)
        for file, body in files.items():
            (target / file).write_text(body, encoding="utf-8", newline="\n")
    return [target / file for file in files]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        for path in scaffold(ROOT, args.name, dry_run=args.dry_run):
            print(path.relative_to(ROOT))
    except (ValueError, FileExistsError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
