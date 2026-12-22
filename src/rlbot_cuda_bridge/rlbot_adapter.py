"""Duck-typed RLBot v5 packet conversion into bridge snapshot/state objects.

Only attribute access is used so this module works with real
``rlbot.flat``/``rlbot_flatbuffers`` objects as well as lightweight fakes in
tests.  No ``rlbot`` import is required here.

RLBot v5 conventions (verified against ``rlbot_flatbuffers==0.19.0`` stubs):

* ``Physics.rotation`` is a ``Rotator`` with **radian** ``pitch``, ``yaw``,
  ``roll`` (pitch +pi/2 = nose up, yaw clockwise seen from above, roll positive
  = tilted right).
* ``PlayerInfo.air_state``: 0 OnGround, 1 Jumping, 2 DoubleJumping,
  3 Dodging, 4 InAir.
* ``PlayerInfo.demolished_timeout`` is ``-1`` while not demolished, otherwise
  seconds until respawn.
* ``PlayerInfo.has_jumped`` / ``has_double_jumped`` / ``has_dodged`` and
  ``dodge_timeout`` describe flip availability.  GigaLearn's ``DefaultObs``
  wants ``has_flipped`` (= ``has_dodged``) and the boolean derived from
  ``has_flip_or_jump``; we encode ``air_time_since_jump`` as 0.0 ("flip window
  open") or 2.0 ("> 1.25", "window closed") so the exact C++ predicate yields
  the live game's flip availability.
* Boost pads in ``packet.boost_pads`` are in ``field_info.boost_pads`` order.
  GigaLearn's observation uses absolute RLGym ``BOOST_LOCATIONS`` order, so we
  compute a nearest-location permutation from ``field_info`` at initialization.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, TypeVar

import numpy as np

from .bridge import GameSnapshot
from .constants import (
    AIR_STATE_ON_GROUND,
    BLUE_TO_RLGYM_PAD_ORDER,
    MAX_BOOST_PADS,
    MATCH_PHASE_NAMES,
    ORANGE_TO_RLGYM_PAD_ORDER,
    RLGYM_BOOST_LOCATIONS,
)
from .obs import BallState, PlayerState, rotator_to_quat

__all__ = [
    "ball_to_state",
    "build_pad_index_map",
    "controls_to_controller_state",
    "extract_pads_active",
    "packet_to_snapshot",
    "phase_to_name",
    "player_to_state",
]

_T = TypeVar("_T")
_PAD_MATCH_TOLERANCE = 50.0  # Unreal units; absorbs RLGym's 2uu pad-27 typo


def _vec3(value: Any) -> tuple[float, float, float]:
    return (float(value.x), float(value.y), float(value.z))


def _phase_int(phase: Any) -> Optional[int]:
    if isinstance(phase, bool):
        return None
    if isinstance(phase, (int, np.integer)):
        return int(phase)
    try:
        return int(phase)
    except (TypeError, ValueError):
        return None


def phase_to_name(phase: Any) -> str:
    """Map an RLBot v5 ``MatchPhase`` (int-like enum) or string to lower-case."""
    if phase is None:
        return "active"
    if isinstance(phase, str):
        text = phase.strip().lower()
        if text.startswith("matchphase."):
            text = text.split(".", 1)[1]
        return text or "active"
    value = _phase_int(phase)
    if value is not None:
        return MATCH_PHASE_NAMES.get(value, f"phase_{value}")
    text = str(phase).strip().lower()
    if text.startswith("matchphase."):
        text = text.split(".", 1)[1]
    return text or "active"


def player_to_state(player: Any) -> PlayerState:
    """Convert an RLBot v5 ``PlayerInfo``-like object into :class:`PlayerState`."""
    physics = getattr(player, "physics", None)
    if physics is None:
        raise ValueError("player has no physics")
    try:
        loc = _vec3(physics.location)
        rot = physics.rotation
        vel = _vec3(physics.velocity)
        ang = _vec3(physics.angular_velocity)
        rotation = (float(rot.pitch), float(rot.yaw), float(rot.roll))
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"player physics is incomplete: {exc}") from exc

    try:
        team = int(getattr(player, "team", 0))
        boost = float(getattr(player, "boost", 0.0))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"player team/boost invalid: {exc}") from exc
    if team not in (0, 1):
        raise ValueError(f"player team must be 0 or 1, got {team}")

    air_state = _phase_int(getattr(player, "air_state", AIR_STATE_ON_GROUND))
    if air_state is None:
        air_state = AIR_STATE_ON_GROUND
    on_ground = air_state == AIR_STATE_ON_GROUND

    has_jumped = bool(getattr(player, "has_jumped", False))
    has_double_jumped = bool(getattr(player, "has_double_jumped", False))
    has_dodged = bool(getattr(player, "has_dodged", False))
    try:
        dodge_timeout = float(getattr(player, "dodge_timeout", -1.0))
    except (TypeError, ValueError):
        dodge_timeout = -1.0
    try:
        demolished_timeout = float(getattr(player, "demolished_timeout", -1.0))
    except (TypeError, ValueError):
        demolished_timeout = -1.0
    is_demoed = demolished_timeout >= 0.0

    # GigaLearn DefaultObs only consumes has_flip_or_jump(on_ground, has_flipped,
    # has_double_jumped, air_time_since_jump) with threshold 1.25 s.  Encode the
    # live dodge window into that representation.
    if on_ground:
        air_time_since_jump = 0.0
    elif has_dodged or has_double_jumped:
        air_time_since_jump = 2.0  # irrelevant: predicate already false
    elif not has_jumped:
        # Fell off a surface / flip reset: flip remains available indefinitely.
        air_time_since_jump = 0.0
    elif dodge_timeout > 0.0:
        air_time_since_jump = 0.0
    else:
        air_time_since_jump = 2.0

    return PlayerState(
        team=team,
        pos=loc,
        quat=rotator_to_quat(rotation[0], rotation[1], rotation[2]),
        vel=vel,
        ang_vel=ang,
        boost=boost,
        is_on_ground=on_ground,
        has_flipped=has_dodged,
        has_double_jumped=has_double_jumped,
        air_time_since_jump=air_time_since_jump,
        is_demoed=is_demoed,
        # RLBot v5 does not expose world-contact normals; turtle allowance is
        # not reproduced.
        is_turtled=False,
    )


def ball_to_state(ball: Any) -> BallState:
    """Convert an RLBot v5 ``BallInfo``-like object into :class:`BallState`."""
    physics = getattr(ball, "physics", None)
    if physics is None:
        raise ValueError("ball has no physics")
    try:
        return BallState(
            pos=_vec3(physics.location),
            vel=_vec3(physics.velocity),
            ang_vel=_vec3(physics.angular_velocity),
        )
    except (AttributeError, TypeError, ValueError) as exc:
        raise ValueError(f"ball physics is incomplete: {exc}") from exc


def build_pad_index_map(field_info: Any) -> Optional[np.ndarray]:
    """Map RLGym absolute pad index -> index in ``field_info.boost_pads``.

    Returns ``None`` when field info is absent/incomplete so callers can fall
    back to using ``packet.boost_pads`` directly (assumed RLGym order).  Works
    for any ordering of ``field_info.boost_pads`` because pads are matched by
    nearest 3D location.
    """
    if field_info is None:
        return None
    try:
        field_pads = list(getattr(field_info, "boost_pads", None) or [])
    except TypeError:
        return None
    if len(field_pads) != MAX_BOOST_PADS:
        return None
    field_locs = np.empty((MAX_BOOST_PADS, 3), dtype=np.float64)
    try:
        for i, pad in enumerate(field_pads):
            loc = pad.location
            field_locs[i] = (float(loc.x), float(loc.y), float(loc.z))
    except (AttributeError, TypeError, ValueError):
        return None
    if not np.all(np.isfinite(field_locs)):
        return None

    rlgym_locs = np.asarray(RLGYM_BOOST_LOCATIONS, dtype=np.float64)
    index_map = np.empty(MAX_BOOST_PADS, dtype=np.int64)
    for i in range(MAX_BOOST_PADS):
        dists = np.linalg.norm(field_locs - rlgym_locs[i], axis=1)
        nearest = int(np.argmin(dists))
        if float(dists[nearest]) > _PAD_MATCH_TOLERANCE:
            return None
        index_map[i] = nearest
    if len(set(int(v) for v in index_map)) != MAX_BOOST_PADS:
        return None
    return index_map


def extract_pads_active(packet: Any, pad_map: Optional[Sequence[int] | np.ndarray]) -> np.ndarray:
    """Return 34 pad-active flags in absolute RLGym pad order."""
    try:
        states = list(getattr(packet, "boost_pads", None) or [])
    except TypeError:
        states = []
    out = np.zeros(MAX_BOOST_PADS, dtype=bool)
    if pad_map is not None and len(pad_map) == MAX_BOOST_PADS:
        for i, field_idx in enumerate(pad_map):
            idx = int(field_idx)
            if 0 <= idx < len(states):
                out[i] = bool(getattr(states[idx], "is_active", False))
        return out
    # Fallback: assume packet.boost_pads is already in RLGym order.
    for i in range(min(MAX_BOOST_PADS, len(states))):
        out[i] = bool(getattr(states[i], "is_active", False))
    return out


def packet_to_snapshot(
    packet: Any,
    ego_index: int,
    pad_map: Optional[Sequence[int] | np.ndarray] = None,
) -> GameSnapshot:
    """Convert an RLBot v5 ``GamePacket``-like object into :class:`GameSnapshot`.

    Raises ``ValueError`` if the ego player is missing/invalid; missing ball
    yields ``ball=None`` (handled as a safe fallback by the bridge); other
    players with incomplete physics are skipped (their obs slots are zeroed).
    """
    players = list(getattr(packet, "players", None) or [])
    if ego_index < 0 or ego_index >= len(players):
        raise ValueError(f"ego_index {ego_index} out of range for {len(players)} players")
    ego_state = player_to_state(players[ego_index])
    others: list[PlayerState] = []
    for i, player in enumerate(players):
        if i == ego_index:
            continue
        try:
            others.append(player_to_state(player))
        except (AttributeError, TypeError, ValueError):
            continue
    cars = [ego_state] + others

    match_info = getattr(packet, "match_info", None)
    frame_num = 0
    phase = "active"
    if match_info is not None:
        try:
            frame_num = int(getattr(match_info, "frame_num", 0) or 0)
        except (TypeError, ValueError):
            frame_num = 0
        phase = phase_to_name(getattr(match_info, "match_phase", None))

    balls = list(getattr(packet, "balls", None) or [])
    ball: Optional[BallState] = None
    if balls:
        try:
            ball = ball_to_state(balls[0])
        except (AttributeError, TypeError, ValueError):
            ball = None

    pads = extract_pads_active(packet, pad_map)
    return GameSnapshot(
        frame_num=frame_num,
        match_phase=phase,
        ego_index=0,
        ball=ball,
        cars=cars,
        pads_active=pads,
    )


def controls_to_controller_state(controls: Any, controller_state_cls: type[_T]) -> _T:
    """Instantiate an RLBot v5 ``ControllerState`` from :class:`Controls`."""
    return controller_state_cls(
        throttle=float(controls.throttle),
        steer=float(controls.steer),
        pitch=float(controls.pitch),
        yaw=float(controls.yaw),
        roll=float(controls.roll),
        jump=bool(controls.jump),
        boost=bool(controls.boost),
        handbrake=bool(controls.handbrake),
    )


def pad_order_self_check() -> None:
    """Assert the documented Blue/Orange pad permutations are mirror images."""
    assert tuple(reversed(BLUE_TO_RLGYM_PAD_ORDER)) == ORANGE_TO_RLGYM_PAD_ORDER
