"""CLI: export a GigaLearn-CUDA checkpoint or ``.npz`` bundle to portable ``.npz``.

Usage::

    python export_checkpoint.py <ckpt_dir_or_npz> <output.npz> [--include-critic]
    python export_checkpoint.py --input <ckpt_dir_or_npz> --output <output.npz>
    python -m rlbot_cuda_bridge.export_checkpoint <ckpt_dir_or_npz> <output.npz>

Accepted inputs:

* Raw GigaLearn-CUDA checkpoint directory: ``TRAIN_STATE.json`` and
  ``POLICY.pt`` (plus ``SHARED_HEAD.pt`` if the checkpoint used
  ``--shared-head`` and ``OBS_STAT.json`` if it used ``--normalize-obs``).
* Portable bridge ``.npz`` (``__meta__`` JSON, format ``gigalearn-cuda-policy``).
* Phase 5B BC policy ``.npz`` (``metadata`` uint8 JSON, format
  ``gigalearn-cuda-policy-npz``, arrays ``policy.*`` / optional
  ``shared_head.*``).

The output is always the portable bridge ``.npz`` with ``__meta__`` metadata
(including ``residual``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .checkpoint import (
    CheckpointFormatError,
    load_npz_bundle,
    load_raw_bundle,
    save_portable_bundle,
)
from .policy import Policy

__all__ = ["build_parser", "export_checkpoint", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rlbot-cuda-export",
        description=(
            "Convert a GigaLearn-CUDA checkpoint directory or .npz bundle "
            "into a portable bridge .npz"
        ),
    )
    parser.add_argument(
        "checkpoint",
        nargs="?",
        default=None,
        help=(
            "GigaLearn-CUDA checkpoint directory (TRAIN_STATE.json + POLICY.pt), "
            "portable bridge .npz, or Phase 5B BC .npz bundle"
        ),
    )
    parser.add_argument("output", nargs="?", default=None, help="Output portable .npz path")
    parser.add_argument(
        "--input",
        dest="input_option",
        default=None,
        metavar="PATH",
        help="Checkpoint directory or .npz bundle (alternative to positional input)",
    )
    parser.add_argument(
        "--output",
        dest="output_option",
        default=None,
        metavar="PATH",
        help="Output portable .npz path (alternative to positional output)",
    )
    parser.add_argument(
        "--include-critic",
        action="store_true",
        help="Also export critic weights (not needed for bot inference)",
    )
    return parser


def _resolve_cli_paths(parser: argparse.ArgumentParser, args: argparse.Namespace) -> tuple[str, str]:
    if args.input_option is not None:
        checkpoint = args.input_option
        if args.output_option is not None:
            if args.checkpoint is not None or args.output is not None:
                parser.error("unexpected positional arguments with --input and --output")
            output = args.output_option
        elif args.output is not None:
            parser.error("unexpected extra positional arguments with --input")
        elif args.checkpoint is not None:
            # ``--input <in> <out.npz>``: the single positional is the output.
            output = args.checkpoint
        else:
            parser.error("output path is required (positional or --output)")
    elif args.output_option is not None:
        if args.checkpoint is None or args.output is not None:
            parser.error("provide exactly one input path with --output")
        checkpoint = args.checkpoint
        output = args.output_option
    else:
        if args.checkpoint is None or args.output is None:
            parser.error("checkpoint and output paths are required")
        checkpoint = args.checkpoint
        output = args.output
    return checkpoint, output


def export_checkpoint(
    checkpoint_dir: str | Path,
    output_path: str | Path,
    *,
    include_critic: bool = False,
) -> dict:
    """Validate and export a raw checkpoint or ``.npz`` bundle; returns metadata."""
    path = Path(checkpoint_dir)
    if path.is_dir():
        bundle = load_raw_bundle(path, include_critic=include_critic)
    elif path.is_file() and path.suffix.lower() == ".npz":
        bundle = load_npz_bundle(path)
        if include_critic:
            if bundle.critic is None:
                raise CheckpointFormatError(
                    f"{path} contains no critic weights to export"
                )
        else:
            bundle.critic = None
    elif not path.exists():
        raise CheckpointFormatError(f"checkpoint path does not exist: {path}")
    else:
        raise CheckpointFormatError(
            f"unsupported checkpoint path {path}: expected a GigaLearn-CUDA checkpoint "
            "directory or a .npz bundle (portable or Phase 5B BC)"
        )
    # Validate topology, activation, LayerNorm, residual, obs stats and weight shapes.
    Policy.from_bundle(bundle)
    return save_portable_bundle(bundle, output_path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    checkpoint, output = _resolve_cli_paths(parser, args)
    try:
        meta = export_checkpoint(
            checkpoint, output, include_critic=args.include_critic
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        parser.error(str(exc))
    print(
        f"Exported {checkpoint} -> {output} | obs_dim={meta['obs_dim']} "
        f"actions={meta['num_actions']} layers={meta['policy_layer_sizes']} "
        f"activation={meta['activation']} layer_norm={meta['add_layer_norm']} "
        f"residual={meta.get('residual', False)} "
        f"shared_head={meta['has_shared_head']} obs_norm={meta['normalize_obs']} "
        f"critic={'yes' if meta.get('has_critic') else 'no'}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
