from __future__ import annotations

import math

import numpy as np
import pytest

from rlbot_cuda_bridge.constants import (
    BLUE_TO_RLGYM_PAD_ORDER,
    ORANGE_TO_RLGYM_PAD_ORDER,
    cars_per_env_from_obs_dim,
    obs_dim_for_cars,
)
from rlbot_cuda_bridge.obs import (
    BallState,
    PlayerState,
    build_obs,
    quat_to_forward_up,
    rotator_to_quat,
)

K_INV_SQRT2 = 0.70710678118654752440


def make_state_a() -> tuple[BallState, list[PlayerState], np.ndarray]:
    """State A from GigaLearn-CUDA/tests/test_parity.cu lines 333-391."""
    ball = BallState(
        pos=(1024.0, -2560.0, 511.0),
        vel=(1150.0, 575.0, -230.0),
        ang_vel=(1.1, -2.2, 3.3),
    )
    blue = PlayerState(
        team=0,
        pos=(0.0, -2560.0, 17.0),
        quat=(K_INV_SQRT2, 0.0, 0.0, K_INV_SQRT2),
        vel=(0.0, 1150.0, 0.0),
        ang_vel=(0.0, 0.0, 0.0),
        boost=50.0,
        is_on_ground=True,
        has_flipped=False,
        has_double_jumped=False,
        air_time_since_jump=0.0,
        is_demoed=False,
    )
    orange = PlayerState(
        team=1,
        pos=(0.0, 2560.0, 17.0),
        quat=(K_INV_SQRT2, 0.0, 0.0, -K_INV_SQRT2),
        vel=(0.0, -1150.0, 0.0),
        ang_vel=(0.0, 0.0, 0.0),
        boost=50.0,
        is_on_ground=True,
        has_flipped=False,
        has_double_jumped=False,
        air_time_since_jump=0.0,
        is_demoed=False,
    )
    # Absolute RLGym BOOST_LOCATIONS order: pad index 3 corresponds to RocketSim
    # pad 4 (inactive in State A); every other pad is active.
    pads = np.ones(34, dtype=bool)
    pads[3] = False
    return ball, [blue, orange], pads


def expected_state_a_blue() -> np.ndarray:
    """Expected 89-float Blue observation from test_parity.cu lines 413-436."""
    exp = np.zeros(89, dtype=np.float64)
    exp[0:9] = [0.25, -0.5, 0.25, 0.5, 0.25, -0.1, 0.2, -0.4, 0.6]
    exp[9:17] = 0.0
    exp[17:51] = 1.0
    exp[17 + 3] = 0.0
    # Self [51..69]
    exp[51:70] = [
        0.0,
        -0.5,
        17.0 / 2044.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.5,
        1.0,
        1.0,
        0.0,
    ]
    # Opponent [70..88]
    exp[70:89] = [
        0.0,
        0.5,
        17.0 / 2044.0,
        0.0,
        -1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        -0.5,
        0.0,
        0.0,
        0.0,
        0.0,
        0.5,
        1.0,
        1.0,
        0.0,
    ]
    return exp.astype(np.float32)


def test_state_a_golden_parity() -> None:
    ball, cars, pads = make_state_a()
    obs = build_obs(ball, cars, 0, np.zeros(8, dtype=np.float32), pads)
    assert obs.dtype == np.float32
    assert obs.shape == (89,)
    np.testing.assert_allclose(obs, expected_state_a_blue(), atol=1e-5, rtol=0)

    # Orange ego in State A: pad slot 30 maps to the same inactive absolute pad 3.
    obs_orange = build_obs(ball, cars, 1, np.zeros(8, dtype=np.float32), pads)
    assert obs_orange.shape == (89,)
    assert obs_orange[17:51].sum() == 33.0
    assert obs_orange[17 + 30] == 0.0
    # Orange self block in State A: car at (0, 2560), heading -Y; after Orange's
    # -X/-Y mirroring it matches Blue's self block exactly.
    np.testing.assert_allclose(obs_orange[51:70], obs[51:70], atol=1e-5)
    # Orange sees the ball mirrored in X/Y relative to Blue.
    np.testing.assert_allclose(obs_orange[0:3], [-0.25, 0.5, 0.25], atol=1e-6)
    np.testing.assert_allclose(obs_orange[3:6], [-0.5, -0.25, -0.1], atol=1e-6)
    np.testing.assert_allclose(obs_orange[6:9], [-0.2, 0.4, 0.6], atol=1e-6)
    # Orange's opponent block is Blue's car in the Orange frame: same as Blue's
    # self block (they are exact mirrors in State A).
    np.testing.assert_allclose(obs_orange[70:89], obs[70:89], atol=1e-5)


def test_prev_action_is_raw_and_not_mirrored() -> None:
    ball, cars, pads = make_state_a()
    prev = np.array([-1.0, 0.0, 1.0, 0.5, -0.25, 1.0, 0.0, 0.75], dtype=np.float32)
    obs_blue = build_obs(ball, cars, 0, prev, pads)
    obs_orange = build_obs(ball, cars, 1, prev, pads)
    np.testing.assert_array_equal(obs_blue[9:17], prev)
    np.testing.assert_array_equal(obs_orange[9:17], prev)
    # Default prev_action is zeros.
    obs_default = build_obs(ball, cars, 0, None, pads)
    np.testing.assert_array_equal(obs_default[9:17], 0.0)


def test_ball_angular_velocity_uses_car_max_ang_vel_scale() -> None:
    ball = BallState(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), ang_vel=(5.5, -5.5, 2.75))
    car = PlayerState(
        team=0,
        pos=(0.0, 0.0, 0.0),
        quat=(1.0, 0.0, 0.0, 0.0),
        vel=(0.0, 0.0, 0.0),
        ang_vel=(0.0, 0.0, 0.0),
        boost=0.0,
    )
    obs = build_obs(ball, [car], 0, None, np.zeros(34, dtype=bool))
    # 5.5 is CAR_MAX_ANG_VEL, not BALL_MAX_ANG_VEL (6.0).
    np.testing.assert_allclose(obs[6:9], [1.0, -1.0, 0.5], atol=1e-6)


def test_has_flip_or_jump_polarity_in_obs() -> None:
    """Airborne flip-availability combinations from test_parity.cu lines 501-525."""
    ball = BallState(pos=(0.0, 0.0, 93.15), vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0))
    dummy = PlayerState(
        team=1,
        pos=(0.0, 1000.0, 17.0),
        quat=(1.0, 0.0, 0.0, 0.0),
        vel=(0.0, 0.0, 0.0),
        ang_vel=(0.0, 0.0, 0.0),
        boost=0.0,
    )
    combos = [
        # (on_ground, has_flipped, has_double_jumped, air_time_since_jump, expected)
        (False, False, False, 0.50, 1.0),
        (False, True, False, 0.50, 0.0),
        (False, False, True, 0.50, 0.0),
        (False, False, False, 1.30, 0.0),
        (True, True, True, 5.0, 1.0),
    ]
    for on_ground, flipped, dbl, air, expected in combos:
        ego = PlayerState(
            team=0,
            pos=(0.0, 0.0, 17.0),
            quat=(1.0, 0.0, 0.0, 0.0),
            vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
            boost=0.0,
            is_on_ground=on_ground,
            has_flipped=flipped,
            has_double_jumped=dbl,
            air_time_since_jump=air,
        )
        obs = build_obs(ball, [ego, dummy], 0, None, np.zeros(34, dtype=bool))
        assert float(obs[51 + 17]) == expected, (on_ground, flipped, dbl, air)


def test_mirror_invariance_symmetric_state() -> None:
    """Symmetric arena state from test_parity.cu lines 458-499."""
    ball = BallState(
        pos=(0.0, 0.0, 511.0),
        vel=(0.0, 0.0, -230.0),
        ang_vel=(0.0, 0.0, 1.1),
    )
    blue = PlayerState(
        team=0,
        pos=(512.0, -1280.0, 17.0),
        quat=(K_INV_SQRT2, 0.0, 0.0, K_INV_SQRT2),
        vel=(230.0, 1150.0, 0.0),
        ang_vel=(0.5, -1.0, 2.0),
        boost=75.0,
        is_on_ground=True,
    )
    orange = PlayerState(
        team=1,
        pos=(-512.0, 1280.0, 17.0),
        quat=(K_INV_SQRT2, 0.0, 0.0, -K_INV_SQRT2),
        vel=(-230.0, -1150.0, 0.0),
        ang_vel=(-0.5, 1.0, 2.0),
        boost=75.0,
        is_on_ground=True,
    )
    pads = np.ones(34, dtype=bool)
    # RocketSim pads 3 and 4 are mirror pads; abs RLGym indices are 30 and 3.
    pads[3] = False
    pads[30] = False
    obs_blue = build_obs(ball, [blue, orange], 0, None, pads)
    obs_orange = build_obs(ball, [blue, orange], 1, None, pads)
    np.testing.assert_allclose(obs_blue, obs_orange, atol=1e-5, rtol=0)


def test_pad_permutation_relationships() -> None:
    assert len(BLUE_TO_RLGYM_PAD_ORDER) == 34
    assert len(ORANGE_TO_RLGYM_PAD_ORDER) == 34
    assert tuple(reversed(BLUE_TO_RLGYM_PAD_ORDER)) == ORANGE_TO_RLGYM_PAD_ORDER
    assert sorted(BLUE_TO_RLGYM_PAD_ORDER) == list(range(34))


def test_obs_dim_helpers_and_padding_slots() -> None:
    assert [obs_dim_for_cars(c) for c in (1, 2, 4, 6)] == [70, 89, 127, 165]
    for c in (1, 2, 4, 6):
        assert cars_per_env_from_obs_dim(obs_dim_for_cars(c)) == c
    for bad in (0, 51, 69, 70 + 1, 90, 108, 146, 166, 200):
        with pytest.raises(ValueError):
            cars_per_env_from_obs_dim(bad)

    ball = BallState(pos=(0.0, 0.0, 93.15), vel=(0.0, 0.0, 0.0), ang_vel=(0.0, 0.0, 0.0))

    def player(team: int, y: float, boost: float = 33.0) -> PlayerState:
        return PlayerState(
            team=team,
            pos=(0.0, y, 17.0),
            quat=(1.0, 0.0, 0.0, 0.0),
            vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
            boost=boost,
            is_on_ground=True,
        )

    pads = np.ones(34, dtype=bool)
    b0 = player(0, -100.0, 10.0)
    b_ally = player(0, -200.0, 20.0)
    o0 = player(1, 100.0, 30.0)
    o1 = player(1, 200.0, 40.0)

    # Full 2v2 layout: self, ally, opp0, opp1 -> obs_dim 127.
    full = build_obs(ball, [b0, b_ally, o0, o1], 0, None, pads)
    assert full.shape == (127,)
    explicit = build_obs(ball, [b0, b_ally, o0, o1], 0, None, pads, cars_per_env=4)
    np.testing.assert_array_equal(full, explicit)
    block_self = full[51:70]
    block_ally = full[70:89]
    block_o0 = full[89:108]
    block_o1 = full[108:127]
    assert block_self[15] == pytest.approx(0.10)
    assert block_ally[15] == pytest.approx(0.20)
    assert block_o0[15] == pytest.approx(0.30)
    assert block_o1[15] == pytest.approx(0.40)

    # Sparse packet with only ego+one opponent observed by a 2v2 checkpoint:
    # missing ally slot and missing second opponent slot are zero-padded.
    sparse = build_obs(ball, [b0, o0], 0, None, pads, cars_per_env=4)
    assert sparse.shape == (127,)
    np.testing.assert_array_equal(sparse[51:70], block_self)
    np.testing.assert_array_equal(sparse[70:89], 0.0)
    np.testing.assert_array_equal(sparse[89:108], block_o0)
    np.testing.assert_array_equal(sparse[108:127], 0.0)

    # 1v0 checkpoint ignores all opponents and produces obs_dim 70.
    solo = build_obs(ball, [b0, o0], 0, None, pads, cars_per_env=1)
    assert solo.shape == (70,)
    np.testing.assert_array_equal(solo[51:70], block_self)

    # A 1v1 checkpoint in a 2v2 packet takes one opponent and no ally slots.
    one_v_one_slots = build_obs(ball, [b0, b_ally, o0, o1], 0, None, pads, cars_per_env=2)
    assert one_v_one_slots.shape == (89,)
    np.testing.assert_array_equal(one_v_one_slots[51:70], block_self)
    np.testing.assert_array_equal(one_v_one_slots[70:89], block_o0)

    with pytest.raises(ValueError):
        build_obs(ball, [], 0)
    with pytest.raises(ValueError):
        build_obs(ball, [b0, o0], 2)
    with pytest.raises(ValueError):
        build_obs(ball, [b0, o0], 0, prev_action=np.zeros(7))
    with pytest.raises(ValueError):
        build_obs(ball, [b0, o0], 0, pads_active=np.ones(33, dtype=bool))


def test_rotator_to_quat_and_forward_up() -> None:
    def fwd_up_for_rotator(pitch: float, yaw: float, roll: float) -> tuple[tuple, tuple]:
        q = rotator_to_quat(pitch, yaw, roll)
        assert math.isclose(sum(c * c for c in q), 1.0, abs_tol=1e-12)
        return quat_to_forward_up(q)

    fwd, up = fwd_up_for_rotator(0.0, 0.0, 0.0)
    np.testing.assert_allclose(fwd, (1.0, 0.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(up, (0.0, 0.0, 1.0), atol=1e-12)

    # +90 deg yaw rotates +X to +Y (clockwise seen from above).
    fwd, up = fwd_up_for_rotator(0.0, math.pi / 2, 0.0)
    np.testing.assert_allclose(fwd, (0.0, 1.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(up, (0.0, 0.0, 1.0), atol=1e-12)

    # +90 deg pitch noses up and tilts the roof backwards (-X).
    fwd, up = fwd_up_for_rotator(math.pi / 2, 0.0, 0.0)
    np.testing.assert_allclose(fwd, (0.0, 0.0, 1.0), atol=1e-12)
    np.testing.assert_allclose(up, (-1.0, 0.0, 0.0), atol=1e-12)

    # +90 deg roll tilts the roof toward +Y (right).
    fwd, up = fwd_up_for_rotator(0.0, 0.0, math.pi / 2)
    np.testing.assert_allclose(fwd, (1.0, 0.0, 0.0), atol=1e-12)
    np.testing.assert_allclose(up, (0.0, 1.0, 0.0), atol=1e-12)

    # Compare with Unreal FRotationMatrix formula over a grid of angles.
    rng = np.random.default_rng(7)
    for _ in range(100):
        p = float(rng.uniform(-math.pi / 2 + 1e-3, math.pi / 2 - 1e-3))
        y = float(rng.uniform(-math.pi, math.pi))
        r = float(rng.uniform(-math.pi, math.pi))
        fwd, up = fwd_up_for_rotator(p, y, r)
        sp, cp = math.sin(p), math.cos(p)
        sy, cy = math.sin(y), math.cos(y)
        sr, cr = math.sin(r), math.cos(r)
        exp_fwd = (cp * cy, cp * sy, sp)
        exp_up = (
            -(cr * sp * cy + sr * sy),
            cy * sr - cr * sp * sy,
            cr * cp,
        )
        np.testing.assert_allclose(fwd, exp_fwd, atol=1e-10)
        np.testing.assert_allclose(up, exp_up, atol=1e-10)
