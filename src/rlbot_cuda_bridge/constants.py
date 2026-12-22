"""Canonical constants copied from GigaLearn-CUDA / RocketSim-CUDA / RLGym.

Every value here is traced to a concrete source file in the read-only sibling
repositories:

* ``GigaLearn-CUDA/include/gigalearn_cuda/common.cuh`` (constants, pad permutations,
  ``has_flip_or_jump``).
* ``GigaLearn-CUDA/src/obs_builder.cu`` (observation feature scaling).
* ``GigaLearn-CUDA/src/action_parser.cu`` (90-action table and masks).
* ``RocketSim/include/rocketsim_cuda/types/arena_state.cuh`` (Soccar boost pads).
* ``RLGym-CUDA/src/rlgym_cuda/common_values.py`` (RLGym BOOST_LOCATIONS order).

Coordinate system (Rocket League / Unreal): +X forward, +Y right, +Z up, units
are Unreal Units (cm).  Blue defends the -Y goal and Orange defends the +Y goal.
Blue = team 0, Orange = team 1.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Physics / field constants (GigaLearn-CUDA/include/gigalearn_cuda/common.cuh)
# ---------------------------------------------------------------------------
TICK_RATE = 120.0
SIDE_WALL_X = 4096.0
BACK_WALL_Y = 5120.0
CEILING_Z = 2044.0
BACK_NET_Y = 6000.0
GOAL_HEIGHT = 642.775

CAR_MAX_SPEED = 2300.0
BALL_MAX_SPEED = 6000.0
CAR_MAX_ANG_VEL = 5.5
BALL_MAX_ANG_VEL = 6.0
BOOST_MAX = 100.0
DOUBLEJUMP_MAX_DELAY = 1.25

MAX_CARS_PER_ENV = 8
NUM_DISCRETE_ACTIONS = 90
ACTION_ELEM_COUNT = 8
MAX_BOOST_PADS = 34

# Observation feature scaling (ObsConfig defaults in obs_builder.cuh).
POS_COEF_X = 1.0 / SIDE_WALL_X
POS_COEF_Y = 1.0 / BACK_WALL_Y
POS_COEF_Z = 1.0 / CEILING_Z
VEL_COEF = 1.0 / CAR_MAX_SPEED
ANG_VEL_COEF = 1.0 / CAR_MAX_ANG_VEL
BOOST_COEF = 1.0 / BOOST_MAX

OBS_HEADER_DIM = 51  # 9 ball + 8 previous action + 34 boost pads
PLAYER_OBS_DIM = 19  # 3 pos + 3 fwd + 3 up + 3 vel + 3 ang_vel + 1 boost + 3 flags

# Current supported training modes (--mode 1v0|1v1|2v2|3v3).
MODE_TO_CARS_PER_ENV = {
    "1v0": 1,
    "1v1": 2,
    "2v2": 4,
    "3v3": 6,
}


def obs_dim_for_cars(cars_per_env: int) -> int:
    """DefaultObs observation size for ``cars_per_env`` total cars."""
    if cars_per_env < 1 or cars_per_env > MAX_CARS_PER_ENV:
        raise ValueError(f"cars_per_env must be in [1, {MAX_CARS_PER_ENV}], got {cars_per_env}")
    return OBS_HEADER_DIM + PLAYER_OBS_DIM * cars_per_env


def cars_per_env_from_obs_dim(obs_dim: int) -> int:
    """Invert :func:`obs_dim_for_cars` for the GigaLearn-CUDA training modes."""
    if obs_dim < OBS_HEADER_DIM + PLAYER_OBS_DIM:
        raise ValueError(f"Unsupported obs_dim {obs_dim}: smaller than 1v0 DefaultObs (70)")
    rem = obs_dim - OBS_HEADER_DIM
    if rem % PLAYER_OBS_DIM != 0:
        raise ValueError(
            f"Unsupported obs_dim {obs_dim}: expected 51 + 19 * cars_per_env "
            f"(obs_dim in {{70, 89, 127, 165}} for 1v0/1v1/2v2/3v3 DefaultObs)"
        )
    cars_per_env = rem // PLAYER_OBS_DIM
    if cars_per_env not in (1, 2, 4, 6):
        raise ValueError(
            f"Unsupported default-obs cars_per_env={cars_per_env} from obs_dim={obs_dim}; "
            "expected 1 (1v0), 2 (1v1), 4 (2v2) or 6 (3v3). "
            "DefaultObsPadded checkpoints are not supported by this bridge."
        )
    return cars_per_env


# ---------------------------------------------------------------------------
# Boost pad permutations (GigaLearn-CUDA/include/gigalearn_cuda/common.cuh)
# ---------------------------------------------------------------------------
# maps RLGym BOOST_LOCATIONS index p -> RocketSim SOCCAR_BOOST_PADS index for Blue
BLUE_TO_RLGYM_PAD_ORDER = (
    6, 7, 8, 4, 5, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 0, 19,
    20, 1, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 2, 3, 31, 32, 33,
)
# maps RLGym BOOST_LOCATIONS index p -> RocketSim SOCCAR_BOOST_PADS index for Orange
ORANGE_TO_RLGYM_PAD_ORDER = (
    33, 32, 31, 3, 2, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 1, 20,
    19, 0, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 5, 4, 8, 7, 6,
)

# RLGym-Original BOOST_LOCATIONS order (RLGym-CUDA/src/rlgym_cuda/common_values.py).
# This is the absolute pad order consumed by our observation builder.  Note pad 27
# is listed as (-940, 3310) in RLGym while RocketSim uses (-940, 3308); pad matching
# by nearest location (tolerance < 50 uu) handles both.
RLGYM_BOOST_LOCATIONS = (
    (0.0, -4240.0, 70.0),
    (-1792.0, -4184.0, 70.0),
    (1792.0, -4184.0, 70.0),
    (-3072.0, -4096.0, 73.0),
    (3072.0, -4096.0, 73.0),
    (-940.0, -3308.0, 70.0),
    (940.0, -3308.0, 70.0),
    (0.0, -2816.0, 70.0),
    (-3584.0, -2484.0, 70.0),
    (3584.0, -2484.0, 70.0),
    (-1788.0, -2300.0, 70.0),
    (1788.0, -2300.0, 70.0),
    (-2048.0, -1036.0, 70.0),
    (0.0, -1024.0, 70.0),
    (2048.0, -1036.0, 70.0),
    (-3584.0, 0.0, 73.0),
    (-1024.0, 0.0, 70.0),
    (1024.0, 0.0, 70.0),
    (3584.0, 0.0, 73.0),
    (-2048.0, 1036.0, 70.0),
    (0.0, 1024.0, 70.0),
    (2048.0, 1036.0, 70.0),
    (-1788.0, 2300.0, 70.0),
    (1788.0, 2300.0, 70.0),
    (-3584.0, 2484.0, 70.0),
    (3584.0, 2484.0, 70.0),
    (0.0, 2816.0, 70.0),
    (-940.0, 3310.0, 70.0),
    (940.0, 3308.0, 70.0),
    (-3072.0, 4096.0, 73.0),
    (3072.0, 4096.0, 73.0),
    (-1792.0, 4184.0, 70.0),
    (1792.0, 4184.0, 70.0),
    (0.0, 4240.0, 70.0),
)

# RocketSim SOCCAR_BOOST_PADS order (RocketSim/include/rocketsim_cuda/types/arena_state.cuh).
# Six big pads first (indices 0..5), then 28 small pads.  Kept as a reference table for
# tests and documentation; the live bot does not rely on RocketSim pad ordering.
ROCKETSIM_BOOST_PAD_LOCATIONS = (
    (-3584.0, 0.0, 73.0),
    (3584.0, 0.0, 73.0),
    (-3072.0, 4096.0, 73.0),
    (3072.0, 4096.0, 73.0),
    (-3072.0, -4096.0, 73.0),
    (3072.0, -4096.0, 73.0),
    (0.0, -4240.0, 70.0),
    (-1792.0, -4184.0, 70.0),
    (1792.0, -4184.0, 70.0),
    (-940.0, -3308.0, 70.0),
    (940.0, -3308.0, 70.0),
    (0.0, -2816.0, 70.0),
    (-3584.0, -2484.0, 70.0),
    (3584.0, -2484.0, 70.0),
    (-1788.0, -2300.0, 70.0),
    (1788.0, -2300.0, 70.0),
    (-2048.0, -1036.0, 70.0),
    (0.0, -1024.0, 70.0),
    (2048.0, -1036.0, 70.0),
    (-1024.0, 0.0, 70.0),
    (1024.0, 0.0, 70.0),
    (-2048.0, 1036.0, 70.0),
    (0.0, 1024.0, 70.0),
    (2048.0, 1036.0, 70.0),
    (-1788.0, 2300.0, 70.0),
    (1788.0, 2300.0, 70.0),
    (-3584.0, 2484.0, 70.0),
    (3584.0, 2484.0, 70.0),
    (0.0, 2816.0, 70.0),
    (-940.0, 3308.0, 70.0),
    (940.0, 3308.0, 70.0),
    (-1792.0, 4184.0, 70.0),
    (1792.0, 4184.0, 70.0),
    (0.0, 4240.0, 70.0),
)

# RLBot v5 MatchPhase integer values (rlbot_flatbuffers.MatchPhase).
MATCH_PHASE_NAMES = {
    0: "inactive",
    1: "countdown",
    2: "kickoff",
    3: "active",
    4: "goal_scored",
    5: "replay",
    6: "paused",
    7: "ended",
}

# RLBot v5 AirState integer value for wheels-on-ground.
AIR_STATE_ON_GROUND = 0

__all__ = [
    "ACTION_ELEM_COUNT",
    "AIR_STATE_ON_GROUND",
    "ANG_VEL_COEF",
    "BACK_NET_Y",
    "BACK_WALL_Y",
    "BALL_MAX_ANG_VEL",
    "BALL_MAX_SPEED",
    "BLUE_TO_RLGYM_PAD_ORDER",
    "BOOST_COEF",
    "BOOST_MAX",
    "CAR_MAX_ANG_VEL",
    "CAR_MAX_SPEED",
    "CEILING_Z",
    "DOUBLEJUMP_MAX_DELAY",
    "GOAL_HEIGHT",
    "MATCH_PHASE_NAMES",
    "MAX_BOOST_PADS",
    "MAX_CARS_PER_ENV",
    "MODE_TO_CARS_PER_ENV",
    "NUM_DISCRETE_ACTIONS",
    "OBS_HEADER_DIM",
    "ORANGE_TO_RLGYM_PAD_ORDER",
    "PLAYER_OBS_DIM",
    "POS_COEF_X",
    "POS_COEF_Y",
    "POS_COEF_Z",
    "RLGYM_BOOST_LOCATIONS",
    "ROCKETSIM_BOOST_PAD_LOCATIONS",
    "SIDE_WALL_X",
    "TICK_RATE",
    "VEL_COEF",
    "cars_per_env_from_obs_dim",
    "obs_dim_for_cars",
]
