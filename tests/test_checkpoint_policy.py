from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pytest

from _fixtures import (
    base_train_state,
    make_sequential_state_dict,
    reference_sequential_forward,
    write_raw_checkpoint,
)
from rlbot_cuda_bridge.checkpoint import (
    CheckpointBundle,
    CheckpointFormatError,
    ObsStat,
    TrainState,
    extract_libtorch_state_dict,
    load_obs_stat,
    load_portable_bundle,
    load_raw_bundle,
    load_train_state,
    save_portable_bundle,
)
from rlbot_cuda_bridge.export_checkpoint import export_checkpoint, main as export_main
from rlbot_cuda_bridge.policy import Policy, PolicyLoadError

REAL_CKPT = (
    Path(__file__).resolve().parents[2]
    / "GigaLearn-CUDA"
    / "build"
    / "run4"
    / "ckpt"
)


# ---------------------------------------------------------------------------
# ObsStat / Welford normalization
# ---------------------------------------------------------------------------
def test_obs_stat_normalize_matches_cpp_formula() -> None:
    means = np.array([0.2, 5.0, -4.0, 1.0], dtype=np.float64)
    # ``vars`` stores raw M2; divisor is count - 1 = 10.
    m2 = np.array([0.0, 0.04, 1e-13, 100.0], dtype=np.float64)
    stat = ObsStat(means=means, m2=m2, count=11)
    obs = np.array([0.4, 4.0, -2.0, 4.0], dtype=np.float32)
    out = stat.normalize(obs)

    clamped_mean = np.array([0.2, 3.0, -3.0, 1.0], dtype=np.float32)
    var = m2 / 10.0  # [0, 0.004, 1e-14, 10]
    raw_std = np.sqrt(var).astype(np.float32)  # [0, 0.06324555, 1e-7, 3.1622777]
    std = np.array(
        [
            1.0,  # var <= 1e-12 -> std 1
            max(float(raw_std[1]), 0.1),  # clamped to min_std
            1.0,
            float(raw_std[3]),
        ],
        dtype=np.float32,
    )
    expected = ((obs - clamped_mean) / std).astype(np.float32)
    np.testing.assert_allclose(out, expected, atol=1e-7, rtol=0)
    assert out[1] == pytest.approx(10.0, abs=1e-5)  # (4 - 3) / 0.1
    assert out[2] == pytest.approx(1.0, abs=1e-6)  # (-2 + 3) / 1

    # count < 2 returns the input unchanged.
    early = ObsStat(means=means, m2=m2, count=1)
    np.testing.assert_array_equal(early.normalize(obs), obs)
    zero = ObsStat(means=means, m2=m2, count=0)
    np.testing.assert_array_equal(zero.normalize(obs), obs)

    # 2D batch normalization applies along the last axis.
    batch = np.stack([obs, obs + 1.0]).astype(np.float32)
    out_batch = stat.normalize(batch)
    np.testing.assert_allclose(out_batch[0], out, atol=1e-6)

    # Custom bounds.
    out_custom = stat.normalize(
        obs, min_std=0.5, max_mean_range=2.0
    )
    cm2 = np.array([0.2, 2.0, -2.0, 1.0], dtype=np.float32)
    std2 = np.array([1.0, 0.5, 1.0, float(raw_std[3])], dtype=np.float32)
    np.testing.assert_allclose(out_custom, (obs - cm2) / std2, atol=1e-6)

    # Dimension check.
    with pytest.raises(ValueError):
        stat.normalize(np.zeros(3, dtype=np.float32))
    with pytest.raises(ValueError):
        ObsStat(means=[1.0, 2.0], m2=[1.0], count=3)
    with pytest.raises(CheckpointFormatError):
        ObsStat(means=[1.0], m2=[1.0], count=-1)


def test_obs_stat_json_roundtrip_and_aliases(tmp_path: Path) -> None:
    stat = ObsStat(means=[0.1, -0.2], m2=[0.3, 0.4], count=5)
    payload = stat.to_json_dict()
    assert payload["count"] == 5 and len(payload["means"]) == 2 and len(payload["vars"]) == 2
    p = tmp_path / "OBS_STAT.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_obs_stat(p)
    np.testing.assert_array_equal(loaded.means, stat.means)
    np.testing.assert_array_equal(loaded.m2, stat.m2)
    assert loaded.count == 5

    alias = ObsStat.from_dict({"mean": [1.0, 2.0], "m2": [3.0, 4.0], "count": 2})
    np.testing.assert_array_equal(alias.means, [1.0, 2.0])
    np.testing.assert_array_equal(alias.m2, [3.0, 4.0])

    with pytest.raises(CheckpointFormatError):
        ObsStat.from_dict({"means": [1.0]})
    with pytest.raises(CheckpointFormatError):
        load_obs_stat(tmp_path / "missing.json")


# ---------------------------------------------------------------------------
# Synthetic raw checkpoints (LibTorch-like archive read by our parser)
# ---------------------------------------------------------------------------
def _make_policy_ckpt(
    root: Path,
    rng: np.random.Generator,
    *,
    obs_dim: int = 89,
    layer_sizes: list[int] | None = None,
    activation: str = "tanh",
    add_layer_norm: bool = True,
    include_critic: bool = False,
) -> tuple[Path, dict[str, np.ndarray], dict]:
    layers = layer_sizes or [8, 8]
    state = base_train_state(
        obs_dim=obs_dim,
        num_actions=90,
        layer_sizes=layers,
        activation=activation,
        add_layer_norm=add_layer_norm,
    )
    policy_sd = make_sequential_state_dict(
        rng,
        input_dim=obs_dim,
        layer_sizes=layers,
        output_dim=90,
        add_layer_norm=add_layer_norm,
    )
    critic_sd = None
    if include_critic:
        critic_sd = make_sequential_state_dict(
            rng,
            input_dim=obs_dim,
            layer_sizes=list(state["critic_layer_sizes"]),
            output_dim=1,
            add_layer_norm=add_layer_norm,
        )
    write_raw_checkpoint(
        root,
        train_state=state,
        policy_sd=policy_sd,
        critic_sd=critic_sd,
    )
    return root, policy_sd, state


@pytest.mark.parametrize(
    "layer_sizes,activation,add_layer_norm",
    [
        ([8, 8], "tanh", True),
        ([12, 7, 5], "relu", False),
        ([6], "leaky_relu", True),
        ([4, 4], "sigmoid", False),
    ],
)
def test_synthetic_raw_checkpoint_roundtrip(
    tmp_path: Path,
    layer_sizes: list[int],
    activation: str,
    add_layer_norm: bool,
) -> None:
    rng = np.random.default_rng(1000 + len(layer_sizes) + int(add_layer_norm))
    ckpt_dir = tmp_path / "ckpt"
    _, policy_sd, _ = _make_policy_ckpt(
        ckpt_dir,
        rng,
        layer_sizes=layer_sizes,
        activation=activation,
        add_layer_norm=add_layer_norm,
    )

    # Raw archive extraction returns exact float32 arrays and matching keys.
    extracted = extract_libtorch_state_dict(ckpt_dir / "POLICY.pt")
    assert set(extracted) == set(policy_sd)
    for key, value in policy_sd.items():
        np.testing.assert_array_equal(extracted[key], value)

    policy = Policy.from_raw_checkpoint(ckpt_dir)
    assert policy.obs_dim == 89
    assert policy.num_actions == 90
    assert policy.cars_per_env == 2
    assert policy.uses_obs_normalization is False
    assert policy.shared_head is None
    assert policy.policy_mlp.layer_sizes == layer_sizes
    assert policy.policy_mlp.activation == activation
    assert policy.policy_mlp.add_layer_norm == add_layer_norm

    x = rng.standard_normal((5, 89)).astype(np.float32)
    logits = policy.logits(x)
    assert logits.shape == (5, 90) and logits.dtype == np.float32
    reference = reference_sequential_forward(
        policy_sd,
        x,
        layer_sizes=layer_sizes,
        activation=activation,
        add_layer_norm=add_layer_norm,
    )
    np.testing.assert_allclose(logits, reference, atol=1e-5, rtol=1e-5)

    # Single-observation act equals masked argmax of reference logits.
    x1 = x[0]
    ref_z = reference_sequential_forward(
        policy_sd,
        x1,
        layer_sizes=layer_sizes,
        activation=activation,
        add_layer_norm=add_layer_norm,
    )
    mask = np.zeros(90, dtype=bool)
    mask[[0, 5, 90 - 1]] = True
    assert policy.act(x1) == int(np.argmax(ref_z))
    assert policy.act(x1, mask) == int(np.argmax(np.where(mask, ref_z, -1e9)))

    # Portable .npz export/reload preserves exact weights and logits.
    portable = tmp_path / "policy.npz"
    meta = policy.save_portable(portable)
    assert portable.is_file()
    assert meta["format"] == "gigalearn-cuda-policy"
    assert meta["obs_dim"] == 89 and meta["has_shared_head"] is False
    exported = Policy.from_portable(portable)
    assert exported.obs_dim == 89 and exported.num_actions == 90
    np.testing.assert_allclose(exported.logits(x), logits, atol=0, rtol=0)
    np.testing.assert_allclose(
        exported.logits(x1), policy.logits(x1), atol=0, rtol=0
    )
    # 1D vs 2D matmul paths differ by at most float32 rounding.
    np.testing.assert_allclose(exported.logits(x1), logits[0], atol=1e-6, rtol=1e-5)

    # Policy.load auto-detects raw dir vs portable .npz.
    p_dir = Policy.load(ckpt_dir)
    p_npz = Policy.load(portable)
    np.testing.assert_allclose(p_dir.logits(x), logits, atol=0, rtol=0)
    np.testing.assert_allclose(p_npz.logits(x), logits, atol=0, rtol=0)


def test_export_checkpoint_cli_and_include_critic(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(77)
    ckpt_dir, policy_sd, state = _make_policy_ckpt(
        tmp_path / "raw", rng, layer_sizes=[6, 6], include_critic=True
    )
    out = tmp_path / "exported.npz"
    meta = export_checkpoint(ckpt_dir, out, include_critic=True)
    assert out.is_file()
    assert meta["has_critic"] is True
    assert meta["policy_layer_sizes"] == [6, 6]

    bundle = load_portable_bundle(out)
    assert bundle.critic is not None
    assert bundle.policy.keys() == policy_sd.keys()

    rc = export_main([str(ckpt_dir), str(tmp_path / "cli.npz")])
    assert rc == 0
    text = capsys.readouterr().out
    assert "obs_dim=89" in text and "actions=90" in text

    # Critic loaded from raw checkpoint and evaluated through its own MLP.
    policy_with_critic = Policy.from_raw_checkpoint(ckpt_dir, include_critic=True)
    assert policy_with_critic.critic_mlp is not None
    assert policy_with_critic.critic_mlp.output_dim == 1
    x = rng.standard_normal((3, 89)).astype(np.float32)
    out_critic = policy_with_critic.critic_mlp.forward(x)
    assert out_critic.shape == (3, 1)

    # Export without critic: critic weights absent from portable file.
    out2 = tmp_path / "exported_no_critic.npz"
    meta2 = export_checkpoint(ckpt_dir, out2, include_critic=False)
    assert meta2["has_critic"] is False
    assert load_portable_bundle(out2).critic is None


# ---------------------------------------------------------------------------
# Shared head + observation normalization
# ---------------------------------------------------------------------------
def test_shared_head_and_normalization_checkpoint(tmp_path: Path) -> None:
    rng = np.random.default_rng(2026)
    obs_dim = 70  # 1v0 DefaultObs: 51 + 19
    shared_layers = [6, 5]
    policy_layers = [4, 4]
    critic_layers = [4, 4]
    head_out = shared_layers[-1]
    state = base_train_state(
        obs_dim=obs_dim,
        layer_sizes=policy_layers,
        activation="tanh",
        add_layer_norm=True,
        has_shared_head=True,
        shared_head_layers=shared_layers,
        normalize_obs=True,
    )
    state["critic_layer_sizes"] = critic_layers
    state["mode"] = "1v0"

    shared_sd = make_sequential_state_dict(
        rng,
        input_dim=obs_dim,
        layer_sizes=shared_layers,
        output_dim=None,
        add_layer_norm=True,
        add_output_layer=False,
    )
    policy_sd = make_sequential_state_dict(
        rng, input_dim=head_out, layer_sizes=policy_layers, output_dim=90, add_layer_norm=True
    )
    critic_sd = make_sequential_state_dict(
        rng, input_dim=head_out, layer_sizes=critic_layers, output_dim=1, add_layer_norm=True
    )
    obs_stat_dict = {
        "means": rng.uniform(-1.0, 1.0, size=obs_dim).tolist(),
        "vars": rng.uniform(0.5, 2.0, size=obs_dim).tolist(),
        "count": 4096,
    }
    ckpt_dir = write_raw_checkpoint(
        tmp_path / "shared_ckpt",
        train_state=state,
        policy_sd=policy_sd,
        shared_head_sd=shared_sd,
        critic_sd=critic_sd,
        obs_stat=obs_stat_dict,
    )

    policy = Policy.from_raw_checkpoint(ckpt_dir, include_critic=True)
    assert policy.shared_head is not None
    assert policy.shared_head.layer_sizes == shared_layers
    assert policy.shared_head.add_output_layer is False
    assert policy.shared_head.output_dim == head_out
    assert policy.policy_mlp.input_dim == head_out
    assert policy.uses_obs_normalization is True
    assert policy.obs_stat is not None and policy.obs_stat.count == 4096
    assert policy.critic_mlp is not None

    # Independent reference: Welford normalize -> shared head -> policy head.
    obs = rng.standard_normal((4, obs_dim)).astype(np.float32) * 2.0 + 0.5
    stat = ObsStat.from_dict(obs_stat_dict)
    norm_obs = stat.normalize(obs)
    # Manual C++ formula.
    cm = np.clip(obs_stat_dict["means"], -3.0, 3.0).astype(np.float32)
    var = np.asarray(obs_stat_dict["vars"]) / (4096 - 1)
    std = np.where(var <= 1e-12, 1.0, np.maximum(np.sqrt(var), 0.1)).astype(np.float32)
    manual_norm = ((obs - cm) / std).astype(np.float32)
    np.testing.assert_allclose(norm_obs, manual_norm, atol=1e-6)

    features = reference_sequential_forward(
        shared_sd,
        manual_norm,
        layer_sizes=shared_layers,
        activation="tanh",
        add_layer_norm=True,
        add_output_layer=False,
    )
    expected_logits = reference_sequential_forward(
        policy_sd,
        features,
        layer_sizes=policy_layers,
        activation="tanh",
        add_layer_norm=True,
        add_output_layer=True,
    )
    np.testing.assert_allclose(policy.logits(obs), expected_logits, atol=1e-5, rtol=1e-5)

    # normalize=False bypasses the Welford statistics.
    raw_features = reference_sequential_forward(
        shared_sd,
        obs,
        layer_sizes=shared_layers,
        activation="tanh",
        add_layer_norm=True,
        add_output_layer=False,
    )
    raw_logits = reference_sequential_forward(
        policy_sd,
        raw_features,
        layer_sizes=policy_layers,
        activation="tanh",
        add_layer_norm=True,
        add_output_layer=True,
    )
    np.testing.assert_allclose(
        policy.logits(obs, normalize=False), raw_logits, atol=1e-5, rtol=1e-5
    )

    # Critic forward on shared features.
    expected_critic = reference_sequential_forward(
        critic_sd,
        features,
        layer_sizes=critic_layers,
        activation="tanh",
        add_layer_norm=True,
        add_output_layer=True,
    )
    np.testing.assert_allclose(policy.critic_mlp.forward(features), expected_critic, atol=1e-5)

    # Deterministic argmax honours normalization.
    expected_action = int(np.argmax(expected_logits[0]))
    assert policy.act(obs[0]) == expected_action

    # Portable roundtrip preserves shared head, critic and normalization stats.
    portable = tmp_path / "shared.npz"
    meta = policy.save_portable(portable)
    assert meta["has_shared_head"] is True and meta["normalize_obs"] is True
    loaded = Policy.from_portable(portable)
    np.testing.assert_allclose(loaded.logits(obs), policy.logits(obs), atol=0, rtol=0)
    np.testing.assert_allclose(loaded.logits(obs), expected_logits, atol=1e-5, rtol=1e-5)
    assert loaded.obs_stat is not None and loaded.obs_stat.count == 4096
    assert loaded.shared_head is not None and loaded.critic_mlp is not None
    assert loaded.act(obs[0]) == expected_action

    # Missing OBS_STAT.json when normalize_obs=true must fail loudly.
    (ckpt_dir / "OBS_STAT.json").unlink()
    with pytest.raises(CheckpointFormatError, match="OBS_STAT"):
        load_raw_bundle(ckpt_dir)

    # Missing SHARED_HEAD.pt when has_shared_head=true must fail loudly.
    no_obs_dir = write_raw_checkpoint(
        tmp_path / "shared_no_obs",
        train_state={**state, "normalize_obs": False},
        policy_sd=policy_sd,
        shared_head_sd=shared_sd,
    )
    (no_obs_dir / "SHARED_HEAD.pt").unlink()
    with pytest.raises(CheckpointFormatError, match="SHARED_HEAD"):
        load_raw_bundle(no_obs_dir)


# ---------------------------------------------------------------------------
# Real GigaLearn-CUDA checkpoint (skipped if sibling repo artifact is absent)
# ---------------------------------------------------------------------------
real_ckpt_available = (REAL_CKPT / "TRAIN_STATE.json").is_file() and (
    REAL_CKPT / "POLICY.pt"
).is_file()


@pytest.mark.skipif(not real_ckpt_available, reason=f"real checkpoint not present at {REAL_CKPT}")
def test_real_gigalearn_checkpoint_loads_and_exports(tmp_path: Path) -> None:
    bundle = load_raw_bundle(REAL_CKPT)
    st = bundle.state
    # Metadata from GigaLearn-CUDA/build/run4/ckpt/TRAIN_STATE.json.
    assert st.mode == "1v1"
    assert st.obs_dim == 89
    assert st.num_actions == 90
    assert st.hidden_dim == 512
    assert st.layers == 2
    assert st.policy_layer_sizes == [512, 512]
    assert st.activation == "tanh"
    assert st.add_layer_norm is True
    assert st.has_shared_head is False
    assert st.normalize_obs is False
    assert bundle.obs_stat is None
    assert set(bundle.policy) == {
        "0.weight",
        "0.bias",
        "1.weight",
        "1.bias",
        "3.weight",
        "3.bias",
        "4.weight",
        "4.bias",
        "6.weight",
        "6.bias",
    }
    assert bundle.policy["0.weight"].shape == (512, 89)
    assert bundle.policy["6.weight"].shape == (90, 512)

    policy = Policy.from_bundle(bundle)
    assert policy.cars_per_env == 2
    assert policy.policy_mlp.input_dim == 89
    assert policy.policy_mlp.output_dim == 90
    assert policy.policy_mlp.add_layer_norm is True
    assert policy.policy_mlp.activation == "tanh"

    rng = np.random.default_rng(1234)
    x = rng.standard_normal((7, 89)).astype(np.float32)
    logits = policy.logits(x)
    assert logits.shape == (7, 90)
    assert np.all(np.isfinite(logits))
    assert policy.act(x[0]) == int(np.argmax(logits[0]))

    # Export to portable .npz and reload.
    portable = tmp_path / "run4_policy.npz"
    meta = export_checkpoint(REAL_CKPT, portable)
    assert meta["obs_dim"] == 89 and meta["policy_layer_sizes"] == [512, 512]
    portable_policy = Policy.load(portable)
    np.testing.assert_array_equal(portable_policy.logits(x), logits)
    np.testing.assert_array_equal(
        [portable_policy.act(x[i]) for i in range(7)],
        [policy.act(x[i]) for i in range(7)],
    )
    # Argmax on State-A-like observation is deterministic across raw/portable loads.
    from test_obs import expected_state_a_blue

    state_a_obs = expected_state_a_blue()
    assert policy.act(state_a_obs) == portable_policy.act(state_a_obs)


@pytest.mark.skipif(not real_ckpt_available, reason=f"real checkpoint not present at {REAL_CKPT}")
def test_real_checkpoint_matches_torch_reference() -> None:
    torch = pytest.importorskip("torch")
    bundle = load_raw_bundle(REAL_CKPT)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module = torch.jit.load(str(REAL_CKPT / "POLICY.pt"), map_location="cpu")
        torch_sd = module.state_dict()
    assert set(torch_sd) == set(bundle.policy)
    for key, value in bundle.policy.items():
        np.testing.assert_array_equal(value, torch_sd[key].detach().cpu().numpy())

    policy = Policy.from_bundle(bundle)
    rng = np.random.default_rng(99)
    x = rng.standard_normal((16, 89)).astype(np.float32)
    xt = torch.from_numpy(x)
    t = {k: torch.from_numpy(v) for k, v in bundle.policy.items()}
    y = torch.nn.functional.linear(xt, t["0.weight"], t["0.bias"])
    y = torch.nn.functional.layer_norm(y, (512,), t["1.weight"], t["1.bias"], 1e-5)
    y = torch.tanh(y)
    y = torch.nn.functional.linear(y, t["3.weight"], t["3.bias"])
    y = torch.nn.functional.layer_norm(y, (512,), t["4.weight"], t["4.bias"], 1e-5)
    y = torch.tanh(y)
    y = torch.nn.functional.linear(y, t["6.weight"], t["6.bias"])
    torch_logits = y.detach().cpu().numpy()
    np_logits = policy.logits(x)
    assert np.max(np.abs(np_logits - torch_logits)) < 1e-5
    np.testing.assert_array_equal(np_logits.argmax(axis=1), torch_logits.argmax(axis=1))


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------
def test_error_handling(tmp_path: Path) -> None:
    with pytest.raises(PolicyLoadError):
        Policy.load(tmp_path / "does_not_exist")

    # Invalid zip for raw parser.
    bogus = tmp_path / "bogus.pt"
    bogus.write_bytes(b"not a zip")
    with pytest.raises(CheckpointFormatError):
        extract_libtorch_state_dict(bogus, allow_torch_fallback=False)

    # Missing TRAIN_STATE.json.
    raw_dir = tmp_path / "empty_dir"
    raw_dir.mkdir()
    with pytest.raises(CheckpointFormatError):
        load_raw_bundle(raw_dir)

    # Metadata validation errors.
    good = base_train_state()
    assert TrainState.from_dict(good, raw=True).obs_dim == 89
    for key in ("obs_dim", "activation", "add_layer_norm", "shared_head_layers", "update"):
        bad = dict(good)
        bad.pop(key)
        with pytest.raises(CheckpointFormatError):
            TrainState.from_dict(bad, raw=True)
    with pytest.raises(CheckpointFormatError):
        TrainState.from_dict({**good, "activation": "swish"}, raw=True)
    with pytest.raises(CheckpointFormatError):
        TrainState.from_dict({**good, "obs_dim": 108}, raw=True)
    with pytest.raises(CheckpointFormatError):
        TrainState.from_dict({**good, "has_shared_head": True}, raw=True)
    with pytest.raises(CheckpointFormatError):
        TrainState.from_dict(
            {**good, "has_shared_head": False, "shared_head_layers": [8]}, raw=True
        )
    with pytest.raises(CheckpointFormatError):
        TrainState.from_dict({**good, "layers": 3}, raw=True)

    # Wrong weight shapes vs metadata.
    rng = np.random.default_rng(42)
    state = base_train_state(layer_sizes=[8, 8])
    wrong_policy = make_sequential_state_dict(
        rng, input_dim=89, layer_sizes=[16, 16], output_dim=90, add_layer_norm=True
    )
    bad_dir = write_raw_checkpoint(tmp_path / "bad_shapes", train_state=state, policy_sd=wrong_policy)
    with pytest.raises(PolicyLoadError):
        Policy.from_raw_checkpoint(bad_dir)

    # Wrong number of actions (not 90) rejected by Policy.
    state80 = base_train_state(num_actions=80)
    policy80 = make_sequential_state_dict(
        rng, input_dim=89, layer_sizes=[8, 8], output_dim=80, add_layer_norm=True
    )
    dir80 = write_raw_checkpoint(tmp_path / "num80", train_state=state80, policy_sd=policy80)
    with pytest.raises(PolicyLoadError, match="90-action"):
        Policy.from_raw_checkpoint(dir80)

    # Unexpected extra parameter in archive.
    extra_sd = make_sequential_state_dict(
        rng, input_dim=89, layer_sizes=[8, 8], output_dim=90, add_layer_norm=True
    )
    extra_sd["9.weight"] = np.zeros((2, 2), dtype=np.float32)
    dir_extra = write_raw_checkpoint(tmp_path / "extra", train_state=state, policy_sd=extra_sd)
    with pytest.raises(PolicyLoadError):
        Policy.from_raw_checkpoint(dir_extra)

    # Bad portable files.
    no_meta = tmp_path / "no_meta.npz"
    np.savez(no_meta, **{"policy.0.weight": np.zeros((1, 1), dtype=np.float32)})
    with pytest.raises(CheckpointFormatError):
        load_portable_bundle(no_meta)
    wrong_fmt = tmp_path / "wrong_fmt.npz"
    np.savez(wrong_fmt, __meta__=np.array(json.dumps({"format": "other"})))
    with pytest.raises(CheckpointFormatError):
        load_portable_bundle(wrong_fmt)
    with pytest.raises(PolicyLoadError):
        Policy.load(tmp_path / "unsupported_checkpoint.bin")

    # load_train_state missing / malformed.
    with pytest.raises(CheckpointFormatError):
        load_train_state(tmp_path / "nope.json")
    malformed = tmp_path / "TRAIN_STATE.json"
    malformed.write_text("{not json", encoding="utf-8")
    with pytest.raises(CheckpointFormatError):
        load_train_state(malformed)

    # save/load bundle API direct on portable file.
    ok_dir = write_raw_checkpoint(
        tmp_path / "ok_dir",
        train_state=state,
        policy_sd=make_sequential_state_dict(
            rng, input_dim=89, layer_sizes=[8, 8], output_dim=90, add_layer_norm=True
        ),
    )
    policy = Policy.from_raw_checkpoint(ok_dir)
    out = tmp_path / "direct.npz"
    save_portable_bundle(policy._bundle, out)
    b2 = load_portable_bundle(out)
    assert isinstance(b2, CheckpointBundle)
    np.testing.assert_allclose(
        Policy.from_bundle(b2).logits(np.zeros(89, np.float32)),
        policy.logits(np.zeros(89, np.float32)),
    )
