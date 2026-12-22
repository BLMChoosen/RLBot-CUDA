"""GigaLearn-CUDA ``DefaultObs`` (89-float 1v1 layout) reproduced in Python.

Layout for ``cars_per_env = C`` (``obs_dim = 51 + 19 * C``)::

    [0:3]    ball position             (x, y mirrored for Orange; /4096, /5120, /2044)
    [3:6]    ball velocity             (x, y mirrored; /2300)
    [6:9]    ball angular velocity     (x, y mirrored; /5.5  <-- CAR_MAX_ANG_VEL)
    [9:17]   previous action row       (raw 8 floats, NOT mirrored/scaled)
    [17:51]  boost pads, 34 booleans   (reordered per team; 1 = active)
    [51:70]  self car block            (19 floats)
    [70:...] teammate blocks           (19 floats each; allies first)
    [...:]   opponent blocks           (19 floats each; opponents last)

Per-player 19-float block (all positions/vectors are multiplied by the ego
team's ``s_xy``: ``+1`` for Blue, ``-1`` for Orange; Z is never mirrored)::

    [0:3]    position        (x/4096, y/5120, z/2044)
    [3:6]    forward vector  (quaternion-rotated +X axis)
    [6:9]    up vector       (quaternion-rotated +Z axis)
    [9:12]   linear velocity (x, y, z) / 2300
    [12:15]  angular velocity (x, y, z) / 5.5
    [15]     boost / 100
    [16]     1.0 if is_on_ground else 0.0
    [17]     1.0 if has_flip_or_jump else 0.0
    [18]     1.0 if is_demoed else 0.0

Boost pad slots ``p = 0..33`` follow RLGym's absolute ``BOOST_LOCATIONS`` order.
For Blue, ``obs[17 + p] = active[p]``.  For Orange the order is mirrored:
``obs[17 + p] = active[33 - p]`` (because
``ORANGE_TO_RLGYM_PAD_ORDER[p] == BLUE_TO_RLGYM_PAD_ORDER[33 - p]`` and
``arena.pad_is_active[ORANGE[p]] == abs_active[33 - p]``).

Source of truth:
``GigaLearn-CUDA/src/obs_builder.cu`` (``write_player_obs``, ``k_build_obs``)
and ``GigaLearn-CUDA/include/gigalearn_cuda/common.cuh``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np

from .constants import (
    ACTION_ELEM_COUNT,
    ANG_VEL_COEF,
    BOOST_COEF,
    MAX_BOOST_PADS,
    OBS_HEADER_DIM,
    PLAYER_OBS_DIM,
    POS_COEF_X,
    POS_COEF_Y,
    POS_COEF_Z,
    VEL_COEF,
    cars_per_env_from_obs_dim,
    obs_dim_for_cars,
)

Vec3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]

__all__ = [
    "BallState",
    "PlayerState",
    "build_obs",
    "obs_dim_for_cars",
    "cars_per_env_from_obs_dim",
    "quat_to_forward_up",
    "rotator_to_quat",
]


def _quat_mul(a: Quat, b: Quat) -> Quat:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


def rotator_to_quat(pitch: float, yaw: float, roll: float) -> Quat:
    """Convert an RLBot v5 ``Rotator`` (radians) to RocketSim ``(w, x, y, z)``.

    RLBot v5 ``Physics.rotation`` reports Euler angles in *radians* (see
    ``rlbot_flatbuffers`` ``Rotator`` docs): pitch in ``(-pi/2, pi/2)`` with
    +pi/2 nose up, yaw in ``[-pi, pi)`` clockwise seen from above (+X -> +Y),
    roll in ``(-pi, pi)`` with positive = tilted right.

    The rotation is applied in Rocket League rotator order (YPR): roll around
    local X first, then pitch around Y, then yaw around Z, i.e.
    ``q = q_yaw * q_pitch * q_roll``.  The result matches
    ``quat_to_forward_up`` and the Unreal ``FRotationMatrix`` axes.
    """
    p = float(pitch)
    y = float(yaw)
    r = float(roll)
    cy, sy = math.cos(y * 0.5), math.sin(y * 0.5)
    cp, sp = math.cos(-p * 0.5), math.sin(-p * 0.5)
    cr, sr = math.cos(-r * 0.5), math.sin(-r * 0.5)
    q_yaw = (cy, 0.0, 0.0, sy)
    q_pitch = (cp, 0.0, sp, 0.0)
    q_roll = (cr, sr, 0.0, 0.0)
    q = _quat_mul(_quat_mul(q_yaw, q_pitch), q_roll)
    # Normalize against accumulated floating-point error.
    norm = math.sqrt(sum(c * c for c in q))
    if norm <= 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    return (q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm)


def quat_to_forward_up(quat: Sequence[float]) -> tuple[Vec3, Vec3]:
    """RocketSim quaternion -> ``(forward, up)`` world vectors.

    Exact formula from ``GigaLearn-CUDA/src/obs_builder.cu`` lines 46-52 and
    ``RocketSim/include/rocketsim_cuda/math/quat.cuh``.
    """
    if len(quat) != 4:
        raise ValueError(f"quaternion must have 4 components (w,x,y,z), got {len(quat)}")
    w, x, y, z = (float(v) for v in quat)
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z
    fwd = (
        1.0 - 2.0 * (yy + zz),
        2.0 * (xy + wz),
        2.0 * (xz - wy),
    )
    up = (
        2.0 * (xz + wy),
        2.0 * (yz - wx),
        1.0 - 2.0 * (xx + yy),
    )
    return fwd, up


@dataclass
class BallState:
    """Minimal ball physics needed by GigaLearn ``DefaultObs``."""

    pos: Vec3
    vel: Vec3
    ang_vel: Vec3


@dataclass
class PlayerState:
    """Minimal car physics/flags needed by GigaLearn ``DefaultObs`` and masks."""

    team: int  # 0 = Blue, 1 = Orange
    pos: Vec3
    quat: Quat  # RocketSim (w, x, y, z)
    vel: Vec3
    ang_vel: Vec3
    boost: float
    is_on_ground: bool = True
    has_flipped: bool = False
    has_double_jumped: bool = False
    air_time_since_jump: float = 0.0
    is_demoed: bool = False
    is_turtled: bool = False  # RLBot v5 has no direct world-contact normal

    @classmethod
    def from_rotator(
        cls,
        *,
        team: int,
        pos: Vec3,
        rotation: Vec3,
        vel: Vec3,
        ang_vel: Vec3,
        boost: float,
        is_on_ground: bool = True,
        has_flipped: bool = False,
        has_double_jumped: bool = False,
        air_time_since_jump: float = 0.0,
        is_demoed: bool = False,
        is_turtled: bool = False,
    ) -> "PlayerState":
        """Build from an RLBot v5 ``Rotator`` tuple ``(pitch, yaw, roll)`` in radians."""
        quat = rotator_to_quat(rotation[0], rotation[1], rotation[2])
        return cls(
            team=int(team),
            pos=tuple(float(v) for v in pos),  # type: ignore[arg-type]
            quat=quat,
            vel=tuple(float(v) for v in vel),  # type: ignore[arg-type]
            ang_vel=tuple(float(v) for v in ang_vel),  # type: ignore[arg-type]
            boost=float(boost),
            is_on_ground=bool(is_on_ground),
            has_flipped=bool(has_flipped),
            has_double_jumped=bool(has_double_jumped),
            air_time_since_jump=float(air_time_since_jump),
            is_demoed=bool(is_demoed),
            is_turtled=bool(is_turtled),
        )


def _write_player_obs(car: Optional[PlayerState], s_xy: float) -> np.ndarray:
    out = np.zeros(PLAYER_OBS_DIM, dtype=np.float32)
    if car is None:
        return out

    px = float(car.pos[0]) * s_xy * POS_COEF_X
    py = float(car.pos[1]) * s_xy * POS_COEF_Y
    pz = float(car.pos[2]) * POS_COEF_Z

    fwd, up = quat_to_forward_up(car.quat)
    fwd_x = fwd[0] * s_xy
    fwd_y = fwd[1] * s_xy
    fwd_z = fwd[2]
    up_x = up[0] * s_xy
    up_y = up[1] * s_xy
    up_z = up[2]

    vx = float(car.vel[0]) * s_xy * VEL_COEF
    vy = float(car.vel[1]) * s_xy * VEL_COEF
    vz = float(car.vel[2]) * VEL_COEF

    wx = float(car.ang_vel[0]) * s_xy * ANG_VEL_COEF
    wy = float(car.ang_vel[1]) * s_xy * ANG_VEL_COEF
    wz = float(car.ang_vel[2]) * ANG_VEL_COEF

    boost_norm = float(car.boost) * BOOST_COEF

    # Matches has_flip_or_jump() from common.cuh.
    flip_or_jump = bool(car.is_on_ground) or (
        (not car.has_flipped)
        and (not car.has_double_jumped)
        and (float(car.air_time_since_jump) < 1.25)
    )

    out[0] = px
    out[1] = py
    out[2] = pz
    out[3] = fwd_x
    out[4] = fwd_y
    out[5] = fwd_z
    out[6] = up_x
    out[7] = up_y
    out[8] = up_z
    out[9] = vx
    out[10] = vy
    out[11] = vz
    out[12] = wx
    out[13] = wy
    out[14] = wz
    out[15] = boost_norm
    out[16] = 1.0 if car.is_on_ground else 0.0
    out[17] = 1.0 if flip_or_jump else 0.0
    out[18] = 1.0 if car.is_demoed else 0.0
    return out


def build_obs(
    ball: BallState,
    cars: Sequence[PlayerState],
    ego_index: int,
    prev_action: Optional[Sequence[float]] = None,
    pads_active: Optional[Sequence[bool]] = None,
    *,
    cars_per_env: Optional[int] = None,
) -> np.ndarray:
    """Build GigaLearn-CUDA ``DefaultObs`` for one ego car.

    Parameters
    ----------
    ball:
        Current ball state in world coordinates.
    cars:
        All cars in the environment.  Each carries its own ``team`` (0 Blue,
        1 Orange); this list must include the ego car.
    ego_index:
        Index into ``cars`` of the car whose observation is built.
    prev_action:
        The 8-float action row applied since the previous observation.  Pass
        zeros (or ``None``) on reset / first tick, matching the trainer's
        zeroed ``parsed_actions`` after reset.  Not mirrored/scaled.
    pads_active:
        34 booleans in absolute RLGym ``BOOST_LOCATIONS`` order (``True`` =
        pad available).  ``None`` is treated as all-inactive.
    cars_per_env:
        Optional expected car capacity (1, 2, 4 or 6 for 1v0/1v1/2v2/3v3).
        When provided, missing cars are zero-padded and extra cars are
        truncated to the canonical ally/opponent slot counts
        ``ally_slots=(C-1)//2``, ``opp_slots=C//2``.  When ``None`` all
        supplied non-ego cars are included (allies first, then opponents),
        matching the C++ loop for a well-formed environment.

    Returns
    -------
    np.ndarray
        ``float32`` vector of length ``51 + 19 * C``.
    """
    if not cars:
        raise ValueError("cars must contain at least the ego car")
    if ego_index < 0 or ego_index >= len(cars):
        raise ValueError(f"ego_index {ego_index} out of range for {len(cars)} cars")
    if cars_per_env is not None and cars_per_env < 1:
        raise ValueError(f"cars_per_env must be >= 1, got {cars_per_env}")
    ego = cars[ego_index]
    team = int(ego.team)
    if team not in (0, 1):
        raise ValueError(f"team must be 0 (Blue) or 1 (Orange), got {team}")
    inv = team == 1
    s_xy = -1.0 if inv else 1.0

    # Ball header [0..2] pos, [3..5] vel, [6..8] ang_vel
    bp = ball.pos
    bv = ball.vel
    ba = ball.ang_vel
    obs = np.zeros(
        obs_dim_for_cars(cars_per_env if cars_per_env is not None else len(cars)),
        dtype=np.float32,
    )
    obs[0] = float(bp[0]) * s_xy * POS_COEF_X
    obs[1] = float(bp[1]) * s_xy * POS_COEF_Y
    obs[2] = float(bp[2]) * POS_COEF_Z
    obs[3] = float(bv[0]) * s_xy * VEL_COEF
    obs[4] = float(bv[1]) * s_xy * VEL_COEF
    obs[5] = float(bv[2]) * VEL_COEF
    obs[6] = float(ba[0]) * s_xy * ANG_VEL_COEF
    obs[7] = float(ba[1]) * s_xy * ANG_VEL_COEF
    obs[8] = float(ba[2]) * ANG_VEL_COEF

    # Previous action [9..16] (raw table values, no team inversion)
    if prev_action is not None:
        pa = np.asarray(prev_action, dtype=np.float32).reshape(-1)
        if pa.size != ACTION_ELEM_COUNT:
            raise ValueError(
                f"prev_action must have {ACTION_ELEM_COUNT} elements, got {pa.size}"
            )
        obs[9:17] = pa
    # else zeros already

    # Boost pads [17..50]: 34 bools in RLGym order; Orange mirrors the slots.
    pads = np.zeros(MAX_BOOST_PADS, dtype=bool)
    if pads_active is not None:
        pa_in = np.asarray(pads_active, dtype=bool).reshape(-1)
        if pa_in.size != MAX_BOOST_PADS:
            raise ValueError(
                f"pads_active must have {MAX_BOOST_PADS} elements, got {pa_in.size}"
            )
        pads = pa_in
    pad_slots = pads[::-1] if inv else pads
    obs[17:51] = pad_slots.astype(np.float32)

    # Self block [51..69]
    obs[OBS_HEADER_DIM : OBS_HEADER_DIM + PLAYER_OBS_DIM] = _write_player_obs(ego, s_xy)

    # Other cars (allies first, then opponents), matching k_build_obs loops.
    allies = [
        c for i, c in enumerate(cars) if i != ego_index and int(c.team) == team
    ]
    opponents = [
        c for i, c in enumerate(cars) if i != ego_index and int(c.team) != team
    ]

    if cars_per_env is None:
        emit_allies = allies
        emit_opponents = opponents
        total_others = len(allies) + len(opponents)
    else:
        ally_slots = (cars_per_env - 1) // 2
        opp_slots = cars_per_env // 2
        emit_allies = list(allies[:ally_slots]) + [None] * max(0, ally_slots - len(allies))
        emit_opponents = list(opponents[:opp_slots]) + [None] * max(
            0, opp_slots - len(opponents)
        )
        total_others = ally_slots + opp_slots

    offset = OBS_HEADER_DIM + PLAYER_OBS_DIM
    for other in list(emit_allies) + list(emit_opponents):
        obs[offset : offset + PLAYER_OBS_DIM] = _write_player_obs(other, s_xy)
        offset += PLAYER_OBS_DIM

    expected_len = OBS_HEADER_DIM + PLAYER_OBS_DIM * (1 + total_others)
    if obs.size != expected_len or offset != expected_len:
        raise AssertionError(
            f"internal obs length mismatch: built {obs.size}, expected {expected_len}"
        )
    return obs
