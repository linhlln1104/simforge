"""Command line flags shared by simulation replays."""

import argparse
from pathlib import Path


def replay_parser(title: str, config: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--config", type=Path, default=config, help="Project YAML file")
    parser.add_argument("--case", type=int, help="Scenario ID, independent of the training seed")
    parser.add_argument("--seed", type=int, help="Training seed of the saved agent")
    parser.add_argument("--policy", type=Path, help="Path to a local policy bundle")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--fps", type=int, help="Playback rate in frames per second")
    return parser
