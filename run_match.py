"""Start an RLBot v5 match from a match config (requires the ``rlbot`` package)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Sequence


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Start an RLBot v5 match")
    parser.add_argument(
        "--config",
        default="rlbot.toml",
        help="Match config TOML (default: rlbot.toml in this repository)",
    )
    args = parser.parse_args(argv)

    try:
        from rlbot import flat
        from rlbot.managers import MatchManager
    except Exception as exc:  # noqa: BLE001
        print(
            "error: the 'rlbot' package is required to launch matches.\n"
            'Install RLBot v5 Python bindings with: pip install "rlbot>=2.0.0b58"\n'
            f"(import error: {exc})",
            file=sys.stderr,
        )
        return 2

    config_path = Path(args.config)
    if not config_path.is_absolute():
        candidate = Path(__file__).resolve().parent / config_path
        if candidate.exists():
            config_path = candidate
    if not config_path.is_file():
        print(f"error: match config not found: {config_path}", file=sys.stderr)
        return 2

    match_manager = MatchManager()
    try:
        match_manager.start_match(config_path)
        time.sleep(2.0)
        while True:
            packet = getattr(match_manager, "packet", None)
            if packet is not None and packet.match_info.match_phase == flat.MatchPhase.Ended:
                break
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        match_manager.shut_down()
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
