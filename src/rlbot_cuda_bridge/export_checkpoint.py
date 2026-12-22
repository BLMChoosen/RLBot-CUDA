"""CLI: export a raw GigaLearn-CUDA checkpoint directory to portable ``.npz``.

Usage::

    python export_checkpoint.py <ckpt_dir> <output.npz> [--include-critic]
    python -m rlbot_cuda_bridge.export_checkpoint <ckpt_dir> <output.npz>

The raw directory must contain ``TRAIN_STATE.json`` and ``POLICY.pt`` (plus
``SHARED_HEAD.pt`` if the checkpoint used ``--shared-head`` and
``OBS_STAT.json`` if it used ``--normalize-obs``).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from .checkpoint import load_raw_bundle, save_portable_bundle
from .policy import Policy

__all__ = ["build_parser", "export_checkpoint", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rlbot-cuda-export",
        description="Convert a GigaLearn-CUDA checkpoint directory into a portable .npz",
    )
    parser.add_argument(
        "checkpoint",
        help="GigaLearn-CUDA checkpoint directory (contains TRAIN_STATE.json and POLICY.pt)",
    )
    parser.add_argument("output", help="Output portable .npz path")
    parser.add_argument(
        "--include-critic",
        action="store_true",
        help="Also export CRITIC.pt weights (not needed for bot inference)",
    )
    return parser


def export_checkpoint(
    checkpoint_dir: str | Path,
    output_path: str | Path,
    *,
    include_critic: bool = False,
) -> dict:
    """Validate and export a raw checkpoint; returns the written metadata dict."""
    bundle = load_raw_bundle(checkpoint_dir, include_critic=include_critic)
    # Validate topology, activation, LayerNorm, obs stats and every weight shape.
    Policy.from_bundle(bundle)
    return save_portable_bundle(bundle, output_path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        meta = export_checkpoint(
            args.checkpoint, args.output, include_critic=args.include_critic
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary
        parser.error(str(exc))
    print(
        f"Exported {args.checkpoint} -> {args.output} | obs_dim={meta['obs_dim']} "
        f"actions={meta['num_actions']} layers={meta['policy_layer_sizes']} "
        f"activation={meta['activation']} layer_norm={meta['add_layer_norm']} "
        f"shared_head={meta['has_shared_head']} obs_norm={meta['normalize_obs']} "
        f"critic={'yes' if meta.get('has_critic') else 'no'}"
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
