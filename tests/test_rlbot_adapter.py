from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from rlbot_cuda_bridge.actions import Controls
from rlbot_cuda_bridge.constants import (
    BLUE_TO_RLGYM_PAD_ORDER,
    RLGYM_BOOST_LOCATIONS,
    ROCKETSIM_BOOST_PAD_LOCATIONS,
)
from rlbot_cuda_bridge.rlbot_adapter import (
    ball_to_state,
    build_pad_index_map,
    controls_to_controller_state,
    extract_pads_active,
    packet_to_snapshot,
    phase_to_name,
    player_to_state,
)


def vec(x: float, y: float, z: float) -> SimpleNamespace:
    return SimpleNamespace(x=x, y=y, z=z)


def rot(pitch: float = 0.0, yaw: float = 0.0, roll: float = 0.0) -> SimpleNamespace:
    return SimpleNamespace(pitch=pitch, yaw=yaw, roll=roll)


def phys(
    loc=(0.0, 0.0, 17.0),
    rotation=None,
    vel=(0.0, 0.0, 0.0),
    ang=(0.0, 0.0, 0.0),
) -> SimpleNamespace:
    return SimpleNamespace(
        location=vec(*loc),
        rotation=rotation or rot(),
        velocity=vec(*vel),
        angular_velocity=vec(*ang),
    )


def player(
    *,
    team: int = 0,
    physics=None,
    boost: float = 33.0,
    air_state: int = 0,
    has_jumped: bool = False,
    has_double_jumped: bool = False,
    has_dodged: bool = False,
    dodge_timeout: float = -1.0,
    demolished_timeout: float = -1.0,
) -> SimpleNamespace:
    return SimpleNamespace(
        physics=physics if physics is not None else phys(),
        team=team,
        boost=boost,
        air_state=air_state,
        has_jumped=has_jumped,
        has_double_jumped=has_double_jumped,
        has_dodged=has_dodged,
        dodge_timeout=dodge_timeout,
        demolished_timeout=demolished_timeout,
    )


def test_phase_to_name() -> None:
    expected = {
        0: "inactive",
        1: "countdown",
        2: "kickoff",
        3: "active",
        4: "goal_scored",
        5: "replay",
        6: "paused",
        7: "ended",
    }
    for value, name in expected.items():
        assert phase_to_name(value) == name
        assert phase_to_name(np.int64(value)) == name
    assert phase_to_name("MatchPhase.Kickoff") == "kickoff"
    assert phase_to_name("Active") == "active"
    assert phase_to_name(None) == "active"
    assert phase_to_name("") == "active"


def test_player_to_state_maps_radian_rotator_and_flags() -> None:
    p = player(
        team=1,
        physics=phys(
            loc=(100.0, -200.0, 17.0),
            rotation=rot(0.0, math.pi / 2, 0.0),
            vel=(0.0, 1150.0, 0.0),
            ang=(0.5, -1.0, 2.0),
        ),
        boost=42.0,
        air_state=0,
        has_jumped=False,
    )
    st = player_to_state(p)
    assert st.team == 1
    assert st.pos == (100.0, -200.0, 17.0)
    assert st.vel == (0.0, 1150.0, 0.0)
    assert st.ang_vel == (0.5, -1.0, 2.0)
    assert st.boost == 42.0
    assert st.is_on_ground is True
    # yaw=+pi/2 maps +X forward to +Y.
    w, x, y, z = st.quat
    np.testing.assert_allclose((y, z), (0.0, math.sin(math.pi / 4)), atol=1e-12)
    np.testing.assert_allclose(w, math.cos(math.pi / 4), atol=1e-12)
    assert st.is_demoed is False

    # Demo flag: demolished_timeout >= 0.
    demoed = player_to_state(player(demolished_timeout=0.0))
    assert demoed.is_demoed is True
    respawning = player_to_state(player(demolished_timeout=2.5))
    assert respawning.is_demoed is True
    not_demoed = player_to_state(player(demolished_timeout=-1.0))
    assert not_demoed.is_demoed is False


def test_player_to_state_flip_window_encoding() -> None:
    # Airborne car in the air (jumped, dodge window open): flip available.
    st = player_to_state(
        player(air_state=4, has_jumped=True, dodge_timeout=0.8)
    )
    assert st.is_on_ground is False
    assert st.has_flipped is False
    assert st.has_double_jumped is False
    assert st.air_time_since_jump < 1.25

    # Jumped but dodge window expired: flip unavailable.
    st = player_to_state(
        player(air_state=4, has_jumped=True, dodge_timeout=-1.0)
    )
    assert st.is_on_ground is False
    assert st.air_time_since_jump >= 1.25

    # Fell off surface without jumping: flip available indefinitely (flip reset).
    st = player_to_state(
        player(air_state=4, has_jumped=False, dodge_timeout=-1.0)
    )
    assert st.air_time_since_jump < 1.25

    # Dodged: has_flipped mirrors has_dodged.
    st = player_to_state(
        player(air_state=4, has_jumped=True, has_dodged=True, dodge_timeout=-1.0)
    )
    assert st.has_flipped is True

    # Double jumped.
    st = player_to_state(
        player(air_state=4, has_jumped=True, has_double_jumped=True, dodge_timeout=-1.0)
    )
    assert st.has_double_jumped is True

    with pytest.raises(ValueError):
        player_to_state(player(team=5))
    with pytest.raises(ValueError):
        player_to_state(SimpleNamespace(physics=None))


def test_ball_to_state() -> None:
    b = SimpleNamespace(
        physics=phys(
            loc=(1.0, 2.0, 3.0),
            vel=(4.0, 5.0, 6.0),
            ang=(7.0, 8.0, 9.0),
        )
    )
    state = ball_to_state(b)
    assert state.pos == (1.0, 2.0, 3.0)
    assert state.vel == (4.0, 5.0, 6.0)
    assert state.ang_vel == (7.0, 8.0, 9.0)
    with pytest.raises(ValueError):
        ball_to_state(SimpleNamespace(physics=None))


def make_field_pads(locations):
    return SimpleNamespace(
        boost_pads=[
            SimpleNamespace(location=vec(*loc), is_full_boost=False) for loc in locations
        ]
    )


def test_build_pad_index_map_handles_any_field_order() -> None:
    # Field info in RocketSim order -> RLGym index i lives at BLUE_TO_RLGYM_PAD_ORDER[i].
    rs_map = build_pad_index_map(make_field_pads(ROCKETSIM_BOOST_PAD_LOCATIONS))
    assert rs_map is not None
    np.testing.assert_array_equal(rs_map, np.asarray(BLUE_TO_RLGYM_PAD_ORDER))

    # Field info already in RLGym order -> identity.
    rl_map = build_pad_index_map(make_field_pads(RLGYM_BOOST_LOCATIONS))
    assert rl_map is not None
    np.testing.assert_array_equal(rl_map, np.arange(34))

    # Reversed (Orange-mirrored) order -> RLGym pad i lives at field index 33 - i.
    rev_map = build_pad_index_map(make_field_pads(tuple(reversed(RLGYM_BOOST_LOCATIONS))))
    assert rev_map is not None
    np.testing.assert_array_equal(rev_map, 33 - np.arange(34, dtype=np.int64))

    # Missing / incomplete / bogus field info -> None (caller falls back).
    assert build_pad_index_map(None) is None
    assert build_pad_index_map(SimpleNamespace(boost_pads=[])) is None
    assert build_pad_index_map(make_field_pads(RLGYM_BOOST_LOCATIONS[:10])) is None
    far_pads = make_field_pads([(1000.0 * i, 0.0, 0.0) for i in range(34)])
    assert build_pad_index_map(far_pads) is None


def test_extract_pads_active_with_mapping_and_fallback() -> None:
    # Packet boost_pads in RocketSim order; deactivate RocketSim pad 4.
    states = [
        SimpleNamespace(is_active=(i != 4), timer=0.0 if i != 4 else 5.0)
        for i in range(34)
    ]
    packet = SimpleNamespace(boost_pads=states)
    pad_map = np.asarray(BLUE_TO_RLGYM_PAD_ORDER)
    active = extract_pads_active(packet, pad_map)
    assert active.shape == (34,) and active.dtype == bool
    assert np.count_nonzero(~active) == 1
    # RLGym index 3 maps to RocketSim pad 4 (BLUE_TO_RLGYM_PAD_ORDER[3] == 4).
    assert bool(active[3]) is False

    # No map: packet order assumed RLGym order.
    active2 = extract_pads_active(packet, None)
    assert bool(active2[4]) is False
    assert bool(active2[3]) is True

    # Partial pad list: missing entries are False, no crash.
    short = extract_pads_active(SimpleNamespace(boost_pads=states[:2]), None)
    assert short.sum() == 2
    assert extract_pads_active(SimpleNamespace(boost_pads=None), pad_map).sum() == 0


def test_packet_to_snapshot_orders_ego_first_and_tolerates_partial_data() -> None:
    opp = player(
        team=1,
        physics=phys(loc=(0.0, 2560.0, 17.0), rotation=rot(0.0, math.pi, 0.0)),
        boost=12.0,
    )
    ego = player(
        team=0,
        physics=phys(loc=(0.0, -2560.0, 17.0), rotation=rot(0.0, 0.0, 0.0)),
        boost=88.0,
    )
    pads = [SimpleNamespace(is_active=True, timer=0.0) for _ in range(34)]
    pads[7] = SimpleNamespace(is_active=False, timer=2.0)
    ball = SimpleNamespace(
        physics=phys(loc=(0.0, 0.0, 93.15), vel=(0.0, 100.0, 0.0), ang=(0.0, 0.0, 1.0))
    )
    packet = SimpleNamespace(
        players=[opp, ego],
        balls=[ball],
        boost_pads=pads,
        match_info=SimpleNamespace(frame_num=42, match_phase=3),
    )
    pad_map = np.asarray(BLUE_TO_RLGYM_PAD_ORDER)
    snap = packet_to_snapshot(packet, ego_index=1, pad_map=pad_map)
    assert snap.frame_num == 42
    assert snap.match_phase == "active"
    assert snap.ego_index == 0
    assert len(snap.cars) == 2
    assert snap.cars[0].team == 0 and snap.cars[0].boost == 88.0
    assert snap.cars[1].team == 1 and snap.cars[1].boost == 12.0
    assert snap.ball is not None and snap.ball.pos == (0.0, 0.0, 93.15)
    # RLGym index i reads field pad BLUE_MAP[i]; field pad 7 is inactive and
    # BLUE_MAP[1] == 7, so only RLGym index 1 is inactive.
    assert snap.pads_active is not None
    assert np.count_nonzero(~snap.pads_active) == 1
    assert bool(snap.pads_active[1]) is False

    # No ball -> ball=None, rest still converted.
    packet_no_ball = SimpleNamespace(
        players=[opp, ego],
        balls=[],
        boost_pads=pads,
        match_info=SimpleNamespace(frame_num=43, match_phase="Kickoff"),
    )
    snap2 = packet_to_snapshot(packet_no_ball, 1, pad_map)
    assert snap2.ball is None
    assert snap2.match_phase == "kickoff"

    # Other player with broken physics is skipped; ego must be valid.
    broken_other = SimpleNamespace(physics=None, team=1, boost=0.0)
    packet_broken = SimpleNamespace(
        players=[broken_other, ego],
        balls=[ball],
        boost_pads=pads,
        match_info=SimpleNamespace(frame_num=44, match_phase=3),
    )
    snap3 = packet_to_snapshot(packet_broken, 1, pad_map)
    assert len(snap3.cars) == 1 and snap3.cars[0].team == 0

    broken_ego = SimpleNamespace(physics=None, team=0, boost=0.0)
    with pytest.raises(ValueError):
        packet_to_snapshot(SimpleNamespace(players=[broken_ego]), 0)

    # Missing match_info defaults to active with frame 0.
    packet_min = SimpleNamespace(players=[ego], balls=[ball], boost_pads=pads)
    snap4 = packet_to_snapshot(packet_min, 0)
    assert snap4.frame_num == 0 and snap4.match_phase == "active"


def test_controls_to_controller_state() -> None:
    class FakeControllerState:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    controls = Controls(
        throttle=1.0,
        steer=-0.5,
        pitch=0.25,
        yaw=-1.0,
        roll=0.75,
        jump=True,
        boost=True,
        handbrake=False,
    )
    cs = controls_to_controller_state(controls, FakeControllerState)
    assert cs.kwargs == {
        "throttle": 1.0,
        "steer": -0.5,
        "pitch": 0.25,
        "yaw": -1.0,
        "roll": 0.75,
        "jump": True,
        "boost": True,
        "handbrake": False,
    }
    # Neutral controls.
    c0 = controls_to_controller_state(Controls(), FakeControllerState)
    assert c0.kwargs["throttle"] == 0.0 and c0.kwargs["jump"] is False
