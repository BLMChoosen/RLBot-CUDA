"""RLBot v5 bot entrypoint backed by a GigaLearn-CUDA policy.

Run via ``python bot.py [options]`` (RLBot v5 ``Bot`` socket protocol) or as a
library.  The ``rlbot`` package (v2 beta API) and NumPy are required at runtime;
this module itself imports cleanly without ``rlbot`` so tests and CLI parsing
still work, and prints installation instructions if ``rlbot`` is missing.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
from typing import Any, Optional, Sequence

from .bridge import BridgeConfig, BridgeCore
from .policy import Policy
from .rlbot_adapter import (
    build_pad_index_map,
    controls_to_controller_state,
    packet_to_snapshot,
)

__all__ = [
    "DEFAULT_AGENT_ID",
    "DEFAULT_CHECKPOINT",
    "GigaLearnBot",
    "build_arg_parser",
    "main",
]

DEFAULT_AGENT_ID = "gigalearn-cuda/ppo_bot"
# Relative to the RLBot-CUDA repo root (bot.toml root_dir), matching the default
# GigaLearn-CUDA build output layout.  Override with --checkpoint or GIGALEARN_CKPT.
DEFAULT_CHECKPOINT = "../GigaLearn-CUDA/build/run4/ckpt"

try:  # RLBot v5 beta Python bindings (rlbot>=2.0.0b58)
    from rlbot import flat as _flat
    from rlbot.managers import Bot as _BotBase
    _RLBOT_IMPORT_ERROR: Optional[BaseException] = None
except Exception as _exc:  # pragma: no cover - exercised only without rlbot
    _flat = None  # type: ignore[assignment]
    _BotBase = object  # type: ignore[assignment,misc]
    _RLBOT_IMPORT_ERROR = _exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="bot.py",
        description="Run a GigaLearn-CUDA checkpoint as an RLBot v5 bot",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help=(
            "GigaLearn-CUDA checkpoint directory or exported .npz "
            "(default: $GIGALEARN_CKPT or ../GigaLearn-CUDA/build/run4/ckpt)"
        ),
    )
    parser.add_argument(
        "--repeat",
        "--action-repeat",
        dest="repeat",
        type=int,
        default=None,
        help=(
            "Physics frames to hold each discrete action; should match training "
            "--tick-skip (default: $GIGALEARN_ACTION_REPEAT or 8)"
        ),
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions instead of deterministic argmax (default: deterministic)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Logit temperature for sampling (default: $GIGALEARN_TEMPERATURE or 1.0)",
    )
    parser.add_argument(
        "--no-mask",
        action="store_true",
        help="Disable RocketSim action masking (not recommended)",
    )
    parser.add_argument(
        "--agent-id",
        default=None,
        help=f"RLBot agent id (default: $RLBOT_AGENT_ID or {DEFAULT_AGENT_ID!r})",
    )
    parser.add_argument(
        "--log-level",
        default=os.environ.get("GIGALEARN_LOG_LEVEL", "INFO"),
        help="Logging level (default: INFO)",
    )
    return parser


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"environment variable {name} must be an integer, got {raw!r}") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(
            f"environment variable {name} must be a number, got {raw!r}"
        ) from exc


if _RLBOT_IMPORT_ERROR is None:

    class GigaLearnBot(_BotBase):  # type: ignore[misc,valid-type]
        """RLBot v5 ``Bot`` that plays using a GigaLearn-CUDA checkpoint."""

        def __init__(
            self,
            *,
            checkpoint: str | Path,
            action_repeat: int = 8,
            deterministic: bool = True,
            temperature: float = 1.0,
            mask_actions: bool = True,
            default_agent_id: str = DEFAULT_AGENT_ID,
        ) -> None:
            # Fail fast on a missing/bad checkpoint before joining RLBotServer.
            self._policy = Policy.load(checkpoint)
            config = BridgeConfig(
                action_repeat=int(action_repeat),
                deterministic=bool(deterministic),
                temperature=float(temperature),
                mask_actions=bool(mask_actions),
            )
            self._bridge = BridgeCore(self._policy, config)
            self._pad_map = None
            self._error_log_count = 0
            super().__init__(default_agent_id)

        def initialize(self) -> None:
            self._pad_map = build_pad_index_map(self.field_info)
            self.logger.info("%s", self._policy.describe())
            self.logger.info(
                "RLBot bridge ready | team=%s index=%s repeat=%d deterministic=%s "
                "mask=%s pad_map=%s",
                "Blue" if self.team == 0 else "Orange" if self.team == 1 else self.team,
                self.index,
                self._bridge.config.action_repeat,
                self._bridge.config.deterministic,
                self._bridge.config.mask_actions,
                "field-info(location-matched)" if self._pad_map is not None else "packet-order",
            )

        def get_output(self, packet: Any) -> Any:
            try:
                players = getattr(packet, "players", None) or []
                if self.index < 0 or self.index >= len(players):
                    return _flat.ControllerState()
                snapshot = packet_to_snapshot(packet, self.index, self._pad_map)
                result = self._bridge.step(snapshot)
                return controls_to_controller_state(result.controls, _flat.ControllerState)
            except Exception as exc:  # noqa: BLE001 - never crash the bot process
                self._error_log_count += 1
                if self._error_log_count <= 5 or self._error_log_count % 240 == 0:
                    self.logger.error(
                        "get_output fallback #%d: %s", self._error_log_count, exc
                    )
                return _flat.ControllerState()

else:

    class GigaLearnBot:  # type: ignore[no-redef]
        """Placeholder used when the optional ``rlbot`` package is unavailable."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "The 'rlbot' package is required to run the bot. Install it with: "
                'pip install "rlbot>=2.0.0b58"'
            ) from _RLBOT_IMPORT_ERROR

        def initialize(self) -> None:  # pragma: no cover
            raise RuntimeError("rlbot is not installed")

        def get_output(self, packet: Any) -> Any:  # pragma: no cover
            raise RuntimeError("rlbot is not installed")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if _RLBOT_IMPORT_ERROR is not None:
        parser.exit(
            2,
            "error: the 'rlbot' package is not installed.\n"
            'Install RLBot v5 Python bindings with: pip install "rlbot>=2.0.0b58"\n'
            f"(import error: {_RLBOT_IMPORT_ERROR})\n",
        )

    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        checkpoint = (
            args.checkpoint or os.environ.get("GIGALEARN_CKPT") or DEFAULT_CHECKPOINT
        )
        repeat = (
            int(args.repeat)
            if args.repeat is not None
            else _env_int("GIGALEARN_ACTION_REPEAT", 8)
        )
        temperature = (
            float(args.temperature)
            if args.temperature is not None
            else _env_float("GIGALEARN_TEMPERATURE", 1.0)
        )
        agent_id = args.agent_id or DEFAULT_AGENT_ID
        bot = GigaLearnBot(
            checkpoint=checkpoint,
            action_repeat=repeat,
            deterministic=not args.stochastic,
            temperature=temperature,
            mask_actions=not args.no_mask,
            default_agent_id=agent_id,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        parser.exit(1, f"error: {exc}\n")

    try:
        bot.run(wants_match_communications=False, wants_ball_predictions=False)
    except KeyboardInterrupt:  # pragma: no cover
        pass
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
