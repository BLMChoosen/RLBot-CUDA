"""Pure-Python bridge between a live RLBot snapshot and a GigaLearn policy.

This module has no dependency on the ``rlbot`` package so it can be unit-tested
offline.  The RLBot adapter converts packets into :class:`GameSnapshot`; the
bridge owns the training-matching state machine:

* **Reset semantics:** outside of ``active`` / ``kickoff`` phases (countdown,
  goal replay, pause, ...) the previous action is zeroed and controls are
  neutral, exactly like the trainer's reset path which zeroes ``parsed_actions``.
  The first play tick then chooses an action using an all-zero ``prev_action``
  observation (matching the observation built at reset).
* **Action repeat:** the trainer executes one discrete action for
  ``default_tick_skip`` physics ticks (default 8 at 120 Hz).  The bridge repeats
  each selected action for ``action_repeat`` game frames using
  ``packet.match_info.frame_num`` when available (falling back to packet counts
  when ``frame_num`` is 0).
* **Previous action observation:** after selecting action ``a``, the next
  decision's observation carries ``ACTIONS[a]`` in feature slots ``[9:17]``
  (matching the trainer's post-step observation whose ``parsed_actions`` hold
  the action just executed).
* **Masking:** action logits are masked using the same rule as
  ``k_build_action_masks`` in ``action_parser.cu``.
* **Safe fallbacks:** missing ball, missing ego car, or malformed state returns
  neutral :class:`Controls` with a descriptive ``reason`` instead of raising.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from .actions import (
    ACTIONS,
    ActionMaskContext,
    Controls,
    action_index_to_controls,
    compute_action_mask,
)
from .constants import (
    ACTION_ELEM_COUNT,
    MAX_BOOST_PADS,
    NUM_DISCRETE_ACTIONS,
    cars_per_env_from_obs_dim,
)
from .obs import BallState, PlayerState, build_obs

__all__ = [
    "BridgeConfig",
    "BridgeCore",
    "GameSnapshot",
    "PLAY_PHASES",
    "StepResult",
]

logger = logging.getLogger(__name__)

PLAY_PHASES = frozenset({"active", "kickoff"})
_FRAME_MASK = 0xFFFFFFFF


@dataclass
class GameSnapshot:
    """Platform-neutral state for one decision/step tick.

    Attributes
    ----------
    frame_num:
        Monotonic physics frame counter (RLBot ``match_info.frame_num``), or 0
        if unavailable.  Used for duplicate detection and action-repeat timing.
    match_phase:
        Lower-case phase name: ``active``, ``kickoff``, ``countdown``,
        ``goal_scored``, ``replay``, ``paused``, ``ended``, ``inactive``.
    ego_index:
        Index into ``cars`` of the controlled car.
    ball:
        Current ball state, or ``None`` if the packet had no ball.
    cars:
        All cars in the packet, ego included, with ``team`` 0=Blue / 1=Orange.
    pads_active:
        34 booleans in absolute RLGym ``BOOST_LOCATIONS`` order; ``None`` or a
        wrong-length array is treated as all-inactive.
    """

    frame_num: int = 0
    match_phase: str = "active"
    ego_index: int = 0
    ball: Optional[BallState] = None
    cars: list[PlayerState] = field(default_factory=list)
    pads_active: Optional[np.ndarray] = None


@dataclass(frozen=True)
class BridgeConfig:
    action_repeat: int = 8
    deterministic: bool = True
    temperature: float = 1.0
    mask_actions: bool = True

    def validate(self) -> None:
        if int(self.action_repeat) < 1:
            raise ValueError(f"action_repeat must be >= 1, got {self.action_repeat}")
        if not np.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {self.temperature}")


@dataclass
class StepResult:
    action: Optional[int]
    controls: Controls
    decided: bool
    reason: str
    obs: Optional[np.ndarray] = None
    action_mask: Optional[np.ndarray] = None


class BridgeCore:
    """Stateful policy runner for live play (see module docstring)."""

    def __init__(
        self,
        policy: Any,
        config: Optional[BridgeConfig] = None,
        *,
        cars_per_env: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.policy = policy
        self.config = config or BridgeConfig()
        self.config.validate()
        self.obs_dim = int(getattr(policy, "obs_dim"))
        self.num_actions = int(getattr(policy, "num_actions"))
        if self.num_actions != NUM_DISCRETE_ACTIONS:
            raise ValueError(
                f"BridgeCore supports the canonical {NUM_DISCRETE_ACTIONS}-action table, "
                f"policy reports {self.num_actions}"
            )
        derived_cars = cars_per_env_from_obs_dim(self.obs_dim)
        if cars_per_env is not None and int(cars_per_env) != derived_cars:
            raise ValueError(
                f"cars_per_env={cars_per_env} conflicts with obs_dim={self.obs_dim} "
                f"(derived {derived_cars})"
            )
        self.cars_per_env = derived_cars
        self._rng = rng if rng is not None else np.random.default_rng()
        self._last_frame: Optional[int] = None
        self._warned_player_count = False
        self._reset_episode_state()

    # -- lifecycle ----------------------------------------------------------
    def _reset_episode_state(self) -> None:
        self._prev_action = np.zeros(ACTION_ELEM_COUNT, dtype=np.float32)
        self._last_action: Optional[int] = None
        self._last_controls = Controls()
        self._last_obs: Optional[np.ndarray] = None
        self._last_mask: Optional[np.ndarray] = None
        self._last_decision_frame: Optional[int] = None
        self._ticks_until_decision = 0

    def reset(self) -> None:
        """Full reset including frame tracking (e.g. after a new match)."""
        self._last_frame = None
        self._warned_player_count = False
        self._reset_episode_state()

    @property
    def prev_action(self) -> np.ndarray:
        """Copy of the action row currently carried in observation slots [9:17]."""
        return self._prev_action.copy()

    @property
    def last_action(self) -> Optional[int]:
        return self._last_action

    # -- helpers ------------------------------------------------------------
    def _hold_result(self) -> StepResult:
        return StepResult(
            action=self._last_action,
            controls=self._last_controls,
            decided=False,
            reason="hold",
        )

    def _fallback(self, reason: str) -> StepResult:
        # Stay safe: neutral controls and decide immediately once state recovers.
        self._last_action = None
        self._last_controls = Controls()
        self._last_decision_frame = None
        self._ticks_until_decision = 0
        return StepResult(
            action=None,
            controls=Controls(),
            decided=False,
            reason=reason,
        )

    @staticmethod
    def _normalize_pads(pads_active: Optional[Sequence[bool] | np.ndarray]) -> np.ndarray:
        if pads_active is None:
            return np.zeros(MAX_BOOST_PADS, dtype=bool)
        arr = np.asarray(pads_active, dtype=bool).reshape(-1)
        if arr.size != MAX_BOOST_PADS:
            return np.zeros(MAX_BOOST_PADS, dtype=bool)
        return arr

    # -- main step ----------------------------------------------------------
    def step(self, snap: GameSnapshot) -> StepResult:
        frame = int(snap.frame_num or 0)
        if frame < 0:
            frame = 0

        # Ignore duplicate deliveries of the same physics frame.
        if frame > 0 and frame == self._last_frame:
            return StepResult(
                action=self._last_action,
                controls=self._last_controls,
                decided=False,
                reason="duplicate_frame",
            )
        if frame > 0:
            self._last_frame = frame

        phase = (snap.match_phase or "active").strip().lower()
        if phase not in PLAY_PHASES:
            self._reset_episode_state()
            return StepResult(
                action=None,
                controls=Controls(),
                decided=False,
                reason=f"phase_{phase}",
            )

        if snap.ball is None:
            return self._fallback("fallback_no_ball")
        if not snap.cars or snap.ego_index < 0 or snap.ego_index >= len(snap.cars):
            return self._fallback("fallback_no_car")

        # Cadence: decide now, hold previous controls otherwise.
        due = True
        if frame > 0:
            if self._last_decision_frame is not None:
                delta = (frame - self._last_decision_frame) & _FRAME_MASK
                if 0 < delta < self.config.action_repeat:
                    due = False
        else:
            if self._ticks_until_decision > 0:
                self._ticks_until_decision -= 1
                due = False

        if not due:
            return self._hold_result()

        if not self._warned_player_count and len(snap.cars) != self.cars_per_env:
            self._warned_player_count = True
            logger.warning(
                "Live player count (%d) differs from checkpoint DefaultObs capacity (%d); "
                "extra cars are ignored / missing cars zero-padded. Match mode should match "
                "the checkpoint.",
                len(snap.cars),
                self.cars_per_env,
            )

        pads = self._normalize_pads(snap.pads_active)
        try:
            obs = build_obs(
                snap.ball,
                snap.cars,
                snap.ego_index,
                self._prev_action,
                pads,
                cars_per_env=self.cars_per_env,
            )
            ego = snap.cars[snap.ego_index]
            mask = (
                compute_action_mask(
                    ActionMaskContext(
                        is_on_ground=bool(ego.is_on_ground),
                        boost=float(ego.boost),
                        has_flipped=bool(ego.has_flipped),
                        has_double_jumped=bool(ego.has_double_jumped),
                        air_time_since_jump=float(ego.air_time_since_jump),
                        is_turtled=bool(getattr(ego, "is_turtled", False)),
                    )
                )
                if self.config.mask_actions
                else None
            )
        except (ValueError, TypeError, KeyError, IndexError):
            return self._fallback("fallback_invalid_state")

        action = int(
            self.policy.act(
                obs,
                action_mask=mask,
                deterministic=self.config.deterministic,
                temperature=self.config.temperature,
                rng=self._rng,
            )
        )
        if action < 0 or action >= self.num_actions:
            raise ValueError(
                f"policy returned action {action} outside [0, {self.num_actions - 1}]"
            )
        controls = action_index_to_controls(action)
        self._prev_action = ACTIONS[action].astype(np.float32, copy=True)
        self._last_action = action
        self._last_controls = controls
        self._last_obs = obs
        self._last_mask = mask
        if frame > 0:
            self._last_decision_frame = frame
            self._ticks_until_decision = 0
        else:
            self._last_decision_frame = None
            self._ticks_until_decision = self.config.action_repeat - 1
        return StepResult(
            action=action,
            controls=controls,
            decided=True,
            reason="decision",
            obs=obs,
            action_mask=mask,
        )
