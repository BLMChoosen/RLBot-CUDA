"""Canonical 90-action lookup table, action masks and controller mapping.

Extracted 1:1 from ``GigaLearn-CUDA/src/action_parser.cu`` and
``GigaLearn-CUDA/include/gigalearn_cuda/common.cuh``.

Action vector column order (identical to RocketSim ``SimContext::Step`` input):
``[throttle, steer, pitch, yaw, roll, jump, boost, handbrake]``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from .constants import (
    ACTION_ELEM_COUNT,
    DOUBLEJUMP_MAX_DELAY,
    NUM_DISCRETE_ACTIONS,
)

__all__ = [
    "ACTIONS",
    "ACTION_MASKS",
    "ActionMaskContext",
    "ActionMasks",
    "Controls",
    "action_index_to_controls",
    "action_row_to_controls",
    "action_to_controls",
    "build_action_table",
    "build_action_masks",
    "compute_action_mask",
    "has_flip_or_jump",
    "select_action",
]

_FLOAT_VALS = (-1.0, 0.0, 1.0)
_BOOL_VALS = (0.0, 1.0)


def build_action_table() -> np.ndarray:
    """Return the canonical ``float32[90, 8]`` discrete action table."""
    rows: list[list[float]] = []

    # Ground actions (indices 0..23, 24 actions)
    for throttle in _FLOAT_VALS:
        for steer in _FLOAT_VALS:
            for boost in _BOOL_VALS:
                for handbrake in _BOOL_VALS:
                    if boost == 1.0 and throttle != 1.0:
                        continue
                    rows.append(
                        [
                            throttle,
                            steer,
                            0.0,
                            steer,
                            0.0,
                            0.0,
                            boost,
                            handbrake,
                        ]
                    )

    # Aerial actions (indices 24..89, 66 actions)
    for pitch in _FLOAT_VALS:
        for yaw in _FLOAT_VALS:
            for roll in _FLOAT_VALS:
                for jump in _BOOL_VALS:
                    for boost in _BOOL_VALS:
                        if jump == 1.0 and yaw != 0.0:
                            continue
                        if pitch == 0.0 and roll == 0.0 and jump == 0.0:
                            continue
                        handbrake = (
                            1.0
                            if (jump == 1.0 and (pitch != 0.0 or yaw != 0.0 or roll != 0.0))
                            else 0.0
                        )
                        rows.append(
                            [
                                boost,
                                yaw,
                                pitch,
                                yaw,
                                roll,
                                jump,
                                boost,
                                handbrake,
                            ]
                        )

    table = np.asarray(rows, dtype=np.float32)
    if table.shape != (NUM_DISCRETE_ACTIONS, ACTION_ELEM_COUNT):
        raise AssertionError(f"unexpected action table shape {table.shape}")
    return table


ACTIONS: np.ndarray = build_action_table()
"""Canonical ``float32[90, 8]`` action table."""


@dataclass(frozen=True)
class ActionMasks:
    """Per-action bitmasks matching ``DefaultActionMasks``."""

    ground: np.ndarray  # bool[90]
    air: np.ndarray  # bool[90]
    jump: np.ndarray  # bool[90]
    boost: np.ndarray  # bool[90]


def build_action_masks(table: np.ndarray = ACTIONS) -> ActionMasks:
    """Build the static ground/air/jump/boost masks from the action table.

    This reproduces the ``build_constant_action_data()`` post-pass in
    ``action_parser.cu`` exactly, including its quirks (for example action 24
    has ``air == 0`` and ``jump == 0`` and is therefore never unmasked).
    """
    num_ground = 24
    ground = np.zeros(NUM_DISCRETE_ACTIONS, dtype=bool)
    air = np.zeros(NUM_DISCRETE_ACTIONS, dtype=bool)
    jump_mask = np.zeros(NUM_DISCRETE_ACTIONS, dtype=bool)
    boost_mask = np.zeros(NUM_DISCRETE_ACTIONS, dtype=bool)

    for i in range(NUM_DISCRETE_ACTIONS):
        throttle = float(table[i, 0])
        yaw = float(table[i, 3])
        jump = float(table[i, 5])
        boost = float(table[i, 6])
        handbrake = float(table[i, 7])

        jump_mask[i] = jump != 0.0
        boost_mask[i] = boost != 0.0
        ground[i] = i < num_ground

        is_air = False
        if i > num_ground and jump == 0.0:
            is_air = True
        if i < num_ground:
            if throttle == boost and ((yaw != 0.0) == (handbrake != 0.0)):
                is_air = True
        air[i] = is_air

    return ActionMasks(ground=ground, air=air, jump=jump_mask, boost=boost_mask)


ACTION_MASKS: ActionMasks = build_action_masks(ACTIONS)


def has_flip_or_jump(
    is_on_ground: bool,
    has_flipped: bool,
    has_double_jumped: bool,
    air_time_since_jump: float,
) -> bool:
    """Exact port of ``has_flip_or_jump`` from ``common.cuh``."""
    return bool(is_on_ground) or (
        (not has_flipped)
        and (not has_double_jumped)
        and (float(air_time_since_jump) < DOUBLEJUMP_MAX_DELAY)
    )


@dataclass(frozen=True)
class ActionMaskContext:
    """RocketSim car-state fields required to build the 90-action mask."""

    is_on_ground: bool
    boost: float
    has_flipped: bool
    has_double_jumped: bool
    air_time_since_jump: float
    is_turtled: bool = False


def compute_action_mask(
    ctx: ActionMaskContext,
    masks: ActionMasks = ACTION_MASKS,
) -> np.ndarray:
    """Return a ``bool[90]`` valid-action mask for one car.

    Port of ``k_build_action_masks`` in ``action_parser.cu``:

    * ground cars use ``ground`` masks, airborne cars use ``air`` masks;
    * zero boost removes every action whose boost bit is set;
    * when ``has_flip_or_jump`` (or the airborne turtle rule) is true, every
      action containing a jump bit is additionally allowed.
    """
    use_ground = bool(ctx.is_on_ground)
    valid = (masks.ground if use_ground else masks.air).copy()
    if float(ctx.boost) <= 0.0:
        valid &= ~masks.boost
    allow_jump = has_flip_or_jump(
        ctx.is_on_ground,
        ctx.has_flipped,
        ctx.has_double_jumped,
        ctx.air_time_since_jump,
    ) or bool(ctx.is_turtled)
    if allow_jump:
        valid |= masks.jump
    return valid


@dataclass(frozen=True)
class Controls:
    """Platform-neutral controller state (matches RLBot v5 ``ControllerState``)."""

    throttle: float = 0.0
    steer: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    jump: bool = False
    boost: bool = False
    handbrake: bool = False


def action_row_to_controls(row: Sequence[float]) -> Controls:
    """Translate one 8-element action row into :class:`Controls`."""
    if len(row) != ACTION_ELEM_COUNT:
        raise ValueError(f"action row must have 8 elements, got {len(row)}")
    return Controls(
        throttle=float(row[0]),
        steer=float(row[1]),
        pitch=float(row[2]),
        yaw=float(row[3]),
        roll=float(row[4]),
        jump=bool(float(row[5]) > 0.5),
        boost=bool(float(row[6]) > 0.5),
        handbrake=bool(float(row[7]) > 0.5),
    )


def action_index_to_controls(action: int) -> Controls:
    """Translate a discrete action index (0..89) into :class:`Controls`."""
    idx = int(action)
    if idx < 0 or idx >= NUM_DISCRETE_ACTIONS:
        raise ValueError(f"action index must be in [0, {NUM_DISCRETE_ACTIONS - 1}], got {action}")
    return action_row_to_controls(ACTIONS[idx])


def action_to_controls(action: int) -> Controls:
    """Alias for :func:`action_index_to_controls`."""
    return action_index_to_controls(action)


def select_action(
    logits: Sequence[float] | np.ndarray,
    action_mask: Optional[Sequence[bool] | np.ndarray] = None,
    *,
    deterministic: bool = True,
    temperature: float = 1.0,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Masked categorical action selection matching ``sample_masked_actions``.

    Mirrors ``masked_log_probs`` / ``sample_masked_actions`` in
    ``GigaLearn-CUDA/src/models.cpp``:

    * logits are divided by ``temperature``;
    * invalid entries are replaced with ``-1e9`` (disabled logit);
    * ``deterministic=True`` returns ``argmax`` (ties -> lowest index);
    * otherwise a sample is drawn from softmax over valid entries.
    """
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    logits_arr = np.asarray(logits, dtype=np.float32).reshape(-1)
    if logits_arr.size == 0:
        raise ValueError("logits must be non-empty")
    scaled = logits_arr / np.float32(temperature)

    if action_mask is not None:
        mask = np.asarray(action_mask, dtype=bool).reshape(-1)
        if mask.shape != scaled.shape:
            raise ValueError(
                f"action_mask shape {mask.shape} does not match logits shape {scaled.shape}"
            )
        masked = np.where(mask, scaled, np.float32(-1e9)).astype(np.float32)
    else:
        masked = scaled.astype(np.float32)

    if deterministic:
        return int(np.argmax(masked))

    # Stable softmax in float64 for the sampling path.
    m = float(np.max(masked.astype(np.float64)))
    exps = np.exp(masked.astype(np.float64) - m)
    probs = exps / exps.sum()
    if rng is None:
        rng = np.random.default_rng()
    # np.Generator.choice is float64-based; sample over full 90-key distribution.
    return int(rng.choice(masked.size, p=probs))
