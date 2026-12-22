"""Tests for Phase 5A architectures (SiLU/GELU, residual blocks, variable dims)
and Phase 5B BC ``gigalearn-cuda-policy-npz`` bundles.

The synthetic state dicts mirror the exact ``torch::nn::Sequential`` key layout
built by ``Model::Model`` in GigaLearn-CUDA/src/models.cpp and are cross-checked
against an identically constructed PyTorch model when ``torch`` is available.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from _fixtures import (
    base_train_state,
    make_sequential_state_dict,
    write_raw_checkpoint,
)
from rlbot_cuda_bridge.checkpoint import (
    BC_POLICY_NPZ_FORMAT,
    BC_POLICY_NPZ_VERSION,
    CheckpointFormatError,
    TrainState,
    load_npz_bundle,
    load_policy_npz_bundle,
    load_portable_bundle,
    load_raw_bundle,
)
from rlbot_cuda_bridge.export_checkpoint import export_checkpoint, main as export_main
from rlbot_cuda_bridge.policy import (
    MLP,
    Policy,
    PolicyLoadError,
    _apply_activation,
)

# (layer_sizes, activation, add_layer_norm, residual)
PHASE5A_CASES = [
    ([8, 8, 16], "silu", True, True),
    ([8, 8, 8], "gelu", False, True),
    ([6, 10, 4], "gelu", True, False),
    ([5, 5, 9], "silu", False, False),
]

PHASE5A_EXTRAS = {
    "lr_schedule": "cosine",
    "lr_final": 1e-5,
    "policy_lr": 3e-4,
    "critic_lr": 3e-4,
    "shared_head_lr": 3e-4,
    "freeze_policy_updates": 0,
    "policy_frozen_remaining": 0,
    "guard_updates_since_eval": 0,
    "guard_last_eval_update": -1,
}


# ---------------------------------------------------------------------------
# Helpers: Phase 5A state dicts, NumPy and PyTorch references
# ---------------------------------------------------------------------------
def make_phase5a_state_dict(
    rng: np.random.Generator,
    *,
    input_dim: int,
    layer_sizes: list[int],
    output_dim: int | None,
    add_layer_norm: bool,
    residual: bool,
    add_output_layer: bool = True,
) -> dict[str, np.ndarray]:
    """Generate keys matching ``Model::Model`` incl. ``ResidualBlock`` layout."""
    sd: dict[str, np.ndarray] = {}
    idx = 0
    prev = input_dim
    for layer_idx, width in enumerate(layer_sizes):
        use_skip = residual and layer_idx > 0 and prev == width
        if use_skip:
            sd[f"{idx}.linear.weight"] = (
                rng.standard_normal((width, prev)).astype(np.float32) * 0.2
            )
            sd[f"{idx}.linear.bias"] = (
                rng.standard_normal((width,)).astype(np.float32) * 0.1
            )
            if add_layer_norm:
                sd[f"{idx}.layer_norm.weight"] = (
                    1.0 + rng.standard_normal((width,)).astype(np.float32) * 0.05
                )
                sd[f"{idx}.layer_norm.bias"] = (
                    rng.standard_normal((width,)).astype(np.float32) * 0.05
                )
            idx += 1
        else:
            sd[f"{idx}.weight"] = (
                rng.standard_normal((width, prev)).astype(np.float32) * 0.2
            )
            sd[f"{idx}.bias"] = rng.standard_normal((width,)).astype(np.float32) * 0.1
            idx += 1
            if add_layer_norm:
                sd[f"{idx}.weight"] = (
                    1.0 + rng.standard_normal((width,)).astype(np.float32) * 0.05
                )
                sd[f"{idx}.bias"] = (
                    rng.standard_normal((width,)).astype(np.float32) * 0.05
                )
                idx += 1
            idx += 1  # activation module (no parameters)
        prev = width
    if add_output_layer:
        assert output_dim is not None
        sd[f"{idx}.weight"] = (
            rng.standard_normal((output_dim, prev)).astype(np.float32) * 0.2
        )
        sd[f"{idx}.bias"] = rng.standard_normal((output_dim,)).astype(np.float32) * 0.1
    return sd


def _ref_layernorm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    centered = x - mean
    var = (centered * centered).mean(axis=-1, keepdims=True)
    return centered / np.sqrt(var + 1e-5) * weight + bias


def _ref_activation(v: np.ndarray, activation: str) -> np.ndarray:
    if activation == "tanh":
        return np.tanh(v)
    if activation == "relu":
        return np.maximum(v, 0.0)
    if activation == "leaky_relu":
        return np.where(v > 0.0, v, 0.01 * v)
    if activation == "sigmoid":
        return 1.0 / (1.0 + np.exp(-v))
    if activation == "silu":
        return v / (1.0 + np.exp(-v))
    if activation == "gelu":
        erf = np.vectorize(math.erf)(v / math.sqrt(2.0))
        return 0.5 * v * (1.0 + erf)
    raise AssertionError(activation)


def reference_phase5a_forward(
    sd: dict[str, np.ndarray],
    x: np.ndarray,
    *,
    input_dim: int,
    layer_sizes: list[int],
    output_dim: int | None,
    activation: str,
    add_layer_norm: bool,
    residual: bool,
    add_output_layer: bool = True,
) -> np.ndarray:
    """Independent float64 NumPy reference matching ``Model::forward``."""
    y = np.asarray(x, dtype=np.float64)
    idx = 0
    prev = input_dim
    for layer_idx, width in enumerate(layer_sizes):
        use_skip = residual and layer_idx > 0 and prev == width
        if use_skip:
            w = sd[f"{idx}.linear.weight"].astype(np.float64)
            b = sd[f"{idx}.linear.bias"].astype(np.float64)
            out = y @ w.T + b
            if add_layer_norm:
                lw = sd[f"{idx}.layer_norm.weight"].astype(np.float64)
                lb = sd[f"{idx}.layer_norm.bias"].astype(np.float64)
                out = _ref_layernorm(out, lw, lb)
            y = y + _ref_activation(out, activation)
            idx += 1
        else:
            w = sd[f"{idx}.weight"].astype(np.float64)
            b = sd[f"{idx}.bias"].astype(np.float64)
            out = y @ w.T + b
            idx += 1
            if add_layer_norm:
                lw = sd[f"{idx}.weight"].astype(np.float64)
                lb = sd[f"{idx}.bias"].astype(np.float64)
                out = _ref_layernorm(out, lw, lb)
                idx += 1
            y = _ref_activation(out, activation)
            idx += 1
        prev = width
    if add_output_layer:
        w = sd[f"{idx}.weight"].astype(np.float64)
        b = sd[f"{idx}.bias"].astype(np.float64)
        y = y @ w.T + b
    return y.astype(np.float32)


def build_torch_reference_model(
    state_dict: dict[str, np.ndarray],
    *,
    input_dim: int,
    layer_sizes: list[int],
    output_dim: int | None,
    activation: str,
    add_layer_norm: bool,
    residual: bool,
    add_output_layer: bool = True,
) -> Any:
    torch = pytest.importorskip("torch")

    class ResidualBlock(torch.nn.Module):
        def __init__(self, width: int, use_ln: bool, act: Any) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(width, width)
            if use_ln:
                self.layer_norm = torch.nn.LayerNorm(width)
            else:
                self.layer_norm = None
            self.activation = act

        def forward(self, x: Any) -> Any:
            out = self.linear(x)
            if self.layer_norm is not None:
                out = self.layer_norm(out)
            out = self.activation(out)
            return x + out

    act_cls = {
        "tanh": torch.nn.Tanh,
        "relu": torch.nn.ReLU,
        "leaky_relu": torch.nn.LeakyReLU,
        "sigmoid": torch.nn.Sigmoid,
        "silu": torch.nn.SiLU,
        "gelu": torch.nn.GELU,
    }[activation]
    seq = torch.nn.Sequential()
    prev = input_dim
    for layer_idx, width in enumerate(layer_sizes):
        use_skip = residual and layer_idx > 0 and prev == width
        if use_skip:
            seq.add_module(str(len(seq)), ResidualBlock(width, add_layer_norm, act_cls()))
        else:
            seq.add_module(str(len(seq)), torch.nn.Linear(prev, width))
            if add_layer_norm:
                seq.add_module(str(len(seq)), torch.nn.LayerNorm(width))
            seq.add_module(str(len(seq)), act_cls())
        prev = width
    if add_output_layer:
        assert output_dim is not None
        seq.add_module(str(len(seq)), torch.nn.Linear(prev, output_dim))

    torch_sd = seq.state_dict()
    numpy_sd = {
        key: torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32))
        for key, value in state_dict.items()
    }
    assert set(torch_sd) == set(numpy_sd), (
        f"key layout mismatch: torch={sorted(torch_sd)} vs fixture={sorted(numpy_sd)}"
    )
    seq.load_state_dict(numpy_sd)
    seq.eval()
    return seq


def write_bc_policy_npz(
    path: Path,
    state_dict: dict[str, np.ndarray],
    metadata: dict[str, Any],
) -> Path:
    """Write a Phase 5B ``gigalearn-cuda-policy-npz`` bundle without torch."""
    meta_full = dict(metadata)
    meta_full.setdefault("format", BC_POLICY_NPZ_FORMAT)
    meta_full.setdefault("version", BC_POLICY_NPZ_VERSION)
    meta_bytes = json.dumps(meta_full, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    arrays: dict[str, np.ndarray] = {}
    for name, arr in sorted(state_dict.items()):
        arrays[name] = np.ascontiguousarray(arr, dtype="<f4")
    arrays["metadata"] = np.frombuffer(meta_bytes, dtype=np.uint8).copy()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        np.savez(fh, **arrays)
    return path


def bc_metadata(**overrides: Any) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "format": BC_POLICY_NPZ_FORMAT,
        "version": BC_POLICY_NPZ_VERSION,
        "obs_dim": 89,
        "num_actions": 90,
        "policy_layer_sizes": [8, 8, 16],
        "activation": "silu",
        "layer_norm": True,
        "residual": True,
        "shared_head": False,
        "shared_head_layers": [],
        "add_output_layer": True,
        "mode": "1v1",
        "normalize_obs": False,
    }
    meta.update(overrides)
    return meta


# ---------------------------------------------------------------------------
# TrainState metadata
# ---------------------------------------------------------------------------
def test_train_state_phase5a_fields() -> None:
    legacy = base_train_state()
    legacy.pop("residual", None)
    st = TrainState.from_dict(legacy, raw=True)
    assert st.residual is False
    assert st.to_dict()["residual"] is False

    for activation in ("silu", "gelu"):
        data = {**base_train_state(layer_sizes=[12, 7, 5]), "activation": activation}
        data["residual"] = True
        data.update(PHASE5A_EXTRAS)
        parsed = TrainState.from_dict(data, raw=True)
        assert parsed.activation == activation
        assert parsed.residual is True
        assert parsed.policy_layer_sizes == [12, 7, 5]
        assert parsed.critic_layer_sizes == [12, 7, 5]
        assert parsed.to_dict()["residual"] is True

    # String booleans are coerced (tolerant of JSON-ish metadata).
    assert TrainState.from_dict({**base_train_state(), "residual": "true"}, raw=True).residual

    # Portable-style round trip preserves residual=false and true.
    for residual in (False, True):
        data = {**base_train_state(layer_sizes=[8, 8, 16]), "residual": residual}
        parsed = TrainState.from_dict(data, raw=False)
        rt = TrainState.from_dict(parsed.to_dict(), raw=False)
        assert rt == parsed
        assert rt.residual is residual

    # Invalid values still fail loudly.
    with pytest.raises(CheckpointFormatError):
        TrainState.from_dict({**base_train_state(), "activation": "swish"}, raw=True)
    with pytest.raises(CheckpointFormatError):
        TrainState.from_dict({**base_train_state(), "residual": "maybe"}, raw=True)
    with pytest.raises(CheckpointFormatError):
        TrainState.from_dict(
            {**base_train_state(layer_sizes=[8, 8]), "hidden_dim": 16}, raw=True
        )
    with pytest.raises(CheckpointFormatError):
        TrainState.from_dict({**base_train_state(), "layers": 3}, raw=True)


# ---------------------------------------------------------------------------
# Phase 5A raw checkpoints: pure NumPy reference + portable round trip
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("layer_sizes,activation,add_layer_norm,residual", PHASE5A_CASES)
def test_phase5a_raw_checkpoint_reference_and_portable_roundtrip(
    tmp_path: Path,
    layer_sizes: list[int],
    activation: str,
    add_layer_norm: bool,
    residual: bool,
) -> None:
    rng = np.random.default_rng(500 + len(layer_sizes) + (100 if residual else 0))
    state = {
        **base_train_state(
            layer_sizes=layer_sizes,
            activation=activation,
            add_layer_norm=add_layer_norm,
        ),
        "residual": residual,
        **PHASE5A_EXTRAS,
    }
    policy_sd = make_phase5a_state_dict(
        rng,
        input_dim=89,
        layer_sizes=layer_sizes,
        output_dim=90,
        add_layer_norm=add_layer_norm,
        residual=residual,
    )
    ckpt = write_raw_checkpoint(
        tmp_path / "raw", train_state=state, policy_sd=policy_sd
    )

    bundle = load_raw_bundle(ckpt)
    assert bundle.state.activation == activation
    assert bundle.state.residual is residual
    policy = Policy.from_bundle(bundle)
    assert policy.residual is residual
    assert policy.metadata["residual"] is residual
    assert policy.policy_mlp.residual is residual
    assert policy.policy_mlp.add_layer_norm is add_layer_norm
    assert policy.policy_mlp.activation == activation
    assert policy.policy_mlp.layer_sizes == layer_sizes
    assert "residual=True" in repr(policy.policy_mlp) or "residual=False" in repr(
        policy.policy_mlp
    )
    assert f"residual={residual}" in policy.describe()

    x = rng.standard_normal((9, 89)).astype(np.float32)
    logits = policy.logits(x)
    expected = reference_phase5a_forward(
        policy_sd,
        x,
        input_dim=89,
        layer_sizes=layer_sizes,
        output_dim=90,
        activation=activation,
        add_layer_norm=add_layer_norm,
        residual=residual,
    )
    np.testing.assert_allclose(logits, expected, atol=1e-5, rtol=1e-5)
    torch = pytest.importorskip("torch")
    model = build_torch_reference_model(
        policy_sd,
        input_dim=89,
        layer_sizes=layer_sizes,
        output_dim=90,
        activation=activation,
        add_layer_norm=add_layer_norm,
        residual=residual,
    )
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(x)).numpy()
    assert float(np.max(np.abs(logits - torch_logits))) < 1e-5
    np.testing.assert_array_equal(logits.argmax(axis=1), torch_logits.argmax(axis=1))

    portable = tmp_path / "portable.npz"
    meta = policy.save_portable(portable)
    assert meta["residual"] is residual
    reloaded_bundle = load_portable_bundle(portable)
    assert reloaded_bundle.state.residual is residual
    reloaded = Policy.from_portable(portable)
    assert reloaded.policy_mlp.residual is residual
    np.testing.assert_allclose(reloaded.logits(x), logits, atol=0, rtol=0)


def test_legacy_portable_bundle_without_residual_loads(tmp_path: Path) -> None:
    rng = np.random.default_rng(31415)
    state = base_train_state(layer_sizes=[6, 6], activation="tanh", add_layer_norm=True)
    state.pop("residual", None)
    sd = make_sequential_state_dict(
        rng,
        input_dim=89,
        layer_sizes=[6, 6],
        output_dim=90,
        add_layer_norm=True,
    )
    ckpt = write_raw_checkpoint(tmp_path / "legacy_raw", train_state=state, policy_sd=sd)
    policy = Policy.from_raw_checkpoint(ckpt)
    assert policy.residual is False
    portable = tmp_path / "legacy_portable.npz"
    policy.save_portable(portable)

    with np.load(portable, allow_pickle=False) as z:
        arrays = {k: np.array(z[k], copy=True) for k in z.files}
    meta = json.loads(arrays["__meta__"].item())
    assert meta["residual"] is False
    meta.pop("residual")
    arrays["__meta__"] = np.array(json.dumps(meta))
    legacy = tmp_path / "legacy_no_residual.npz"
    np.savez(legacy, **arrays)

    bundle = load_portable_bundle(legacy)
    assert bundle.state.residual is False
    loaded = Policy.from_portable(legacy)
    assert loaded.policy_mlp.residual is False
    x = rng.standard_normal((4, 89)).astype(np.float32)
    np.testing.assert_allclose(loaded.logits(x), policy.logits(x), atol=0, rtol=0)


def test_phase5a_shared_head_and_critic_residual(tmp_path: Path) -> None:
    rng = np.random.default_rng(27182)
    shared_layers = [8, 8, 12]
    head_out = 12
    policy_layers = [12, 12, 10]
    critic_layers = [12, 12, 12]
    state = {
        **base_train_state(
            obs_dim=89,
            layer_sizes=policy_layers,
            activation="gelu",
            add_layer_norm=True,
            has_shared_head=True,
            shared_head_layers=shared_layers,
        ),
        "critic_layer_sizes": critic_layers,
        "residual": True,
        **PHASE5A_EXTRAS,
    }
    shared_sd = make_phase5a_state_dict(
        rng,
        input_dim=89,
        layer_sizes=shared_layers,
        output_dim=None,
        add_layer_norm=True,
        residual=True,
        add_output_layer=False,
    )
    policy_sd = make_phase5a_state_dict(
        rng,
        input_dim=head_out,
        layer_sizes=policy_layers,
        output_dim=90,
        add_layer_norm=True,
        residual=True,
    )
    critic_sd = make_phase5a_state_dict(
        rng,
        input_dim=head_out,
        layer_sizes=critic_layers,
        output_dim=1,
        add_layer_norm=True,
        residual=True,
    )
    ckpt = write_raw_checkpoint(
        tmp_path / "shared_raw",
        train_state=state,
        policy_sd=policy_sd,
        shared_head_sd=shared_sd,
        critic_sd=critic_sd,
    )
    policy = Policy.from_raw_checkpoint(ckpt, include_critic=True)
    assert policy.shared_head is not None and policy.shared_head.residual is True
    assert policy.policy_mlp.residual is True
    assert policy.critic_mlp is not None and policy.critic_mlp.residual is True
    assert policy.shared_head.layer_sizes == shared_layers
    assert policy.policy_mlp.input_dim == head_out
    assert policy.critic_mlp.input_dim == head_out

    x = rng.standard_normal((6, 89)).astype(np.float32)
    torch = pytest.importorskip("torch")
    shared_t = build_torch_reference_model(
        shared_sd,
        input_dim=89,
        layer_sizes=shared_layers,
        output_dim=None,
        activation="gelu",
        add_layer_norm=True,
        residual=True,
        add_output_layer=False,
    )
    policy_t = build_torch_reference_model(
        policy_sd,
        input_dim=head_out,
        layer_sizes=policy_layers,
        output_dim=90,
        activation="gelu",
        add_layer_norm=True,
        residual=True,
    )
    critic_t = build_torch_reference_model(
        critic_sd,
        input_dim=head_out,
        layer_sizes=critic_layers,
        output_dim=1,
        activation="gelu",
        add_layer_norm=True,
        residual=True,
    )
    with torch.no_grad():
        xt = torch.from_numpy(x)
        features = shared_t(xt)
        torch_logits = policy_t(features).numpy()
        torch_values = critic_t(features).numpy()
    logits = policy.logits(x)
    values = policy.critic_mlp.forward(policy.shared_head.forward(x))
    assert float(np.max(np.abs(logits - torch_logits))) < 1e-5
    assert float(np.max(np.abs(values - torch_values))) < 1e-5

    portable = tmp_path / "shared_portable.npz"
    meta = policy.save_portable(portable)
    assert meta["residual"] is True and meta["has_shared_head"] is True
    assert meta["has_critic"] is True
    loaded = Policy.from_portable(portable)
    assert loaded.shared_head is not None and loaded.shared_head.residual is True
    assert loaded.policy_mlp.residual is True
    assert loaded.critic_mlp is not None and loaded.critic_mlp.residual is True
    np.testing.assert_allclose(loaded.logits(x), logits, atol=0, rtol=0)


# ---------------------------------------------------------------------------
# Activation accuracy
# ---------------------------------------------------------------------------
def test_silu_and_gelu_activation_accuracy() -> None:
    x = np.linspace(-8.0, 8.0, 2001).astype(np.float32)
    x64 = x.astype(np.float64)
    ref_silu = (x64 / (1.0 + np.exp(-x64))).astype(np.float32)
    ref_gelu = (
        0.5 * x64 * (1.0 + np.vectorize(math.erf)(x64 / math.sqrt(2.0)))
    ).astype(np.float32)
    silu = _apply_activation(x, "silu")
    gelu = _apply_activation(x, "gelu")
    assert float(np.max(np.abs(silu - ref_silu))) < 1e-5
    assert float(np.max(np.abs(gelu - ref_gelu))) < 1e-5
    np.testing.assert_allclose(_apply_activation(np.zeros(3, np.float32), "silu"), 0.0)
    np.testing.assert_allclose(_apply_activation(np.zeros(3, np.float32), "gelu"), 0.0, atol=1e-7)
    with pytest.raises(PolicyLoadError):
        _apply_activation(x, "swish")


# ---------------------------------------------------------------------------
# Phase 5B BC .npz bundles
# ---------------------------------------------------------------------------
def test_phase5b_bc_npz_bundle_load_and_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(4242)
    layers = [8, 8, 16]
    policy_sd = make_phase5a_state_dict(
        rng,
        input_dim=89,
        layer_sizes=layers,
        output_dim=90,
        add_layer_norm=True,
        residual=True,
    )
    prefixed = {f"policy.{k}": v for k, v in policy_sd.items()}
    path = write_bc_policy_npz(
        tmp_path / "bc_policy.npz", prefixed, bc_metadata(policy_layer_sizes=layers)
    )

    bundle = load_policy_npz_bundle(path)
    st = bundle.state
    assert st.obs_dim == 89 and st.num_actions == 90
    assert st.policy_layer_sizes == layers
    assert st.hidden_dim == layers[0] and st.layers == len(layers)
    assert st.activation == "silu"
    assert st.add_layer_norm is True
    assert st.residual is True
    assert st.has_shared_head is False
    assert st.shared_head_layers == []
    assert st.mode == "1v1"
    assert st.normalize_obs is False
    assert st.critic_layer_sizes == layers
    assert set(bundle.policy) == set(policy_sd)
    for key, value in policy_sd.items():
        np.testing.assert_array_equal(bundle.policy[key], value)
    assert bundle.shared_head is None
    assert bundle.critic is None

    policy = Policy.from_bundle(bundle)
    assert policy.residual is True
    assert policy.policy_mlp.residual is True
    x = rng.standard_normal((5, 89)).astype(np.float32)
    logits = policy.logits(x)
    expected = reference_phase5a_forward(
        policy_sd,
        x,
        input_dim=89,
        layer_sizes=layers,
        output_dim=90,
        activation="silu",
        add_layer_norm=True,
        residual=True,
    )
    np.testing.assert_allclose(logits, expected, atol=1e-5, rtol=1e-5)

    torch = pytest.importorskip("torch")
    model = build_torch_reference_model(
        policy_sd,
        input_dim=89,
        layer_sizes=layers,
        output_dim=90,
        activation="silu",
        add_layer_norm=True,
        residual=True,
    )
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(x)).numpy()
    assert float(np.max(np.abs(logits - torch_logits))) < 1e-5

    # Policy.load auto-detects the BC npz; explicit constructors agree.
    p_load = Policy.load(path)
    p_npz = Policy.from_policy_npz(path)
    p_portable = Policy.from_portable(path)
    for loaded in (p_load, p_npz, p_portable):
        assert loaded.residual is True
        np.testing.assert_allclose(loaded.logits(x), logits, atol=0, rtol=0)

    # Re-export BC npz -> portable bridge .npz via Python API and CLI.
    portable = tmp_path / "reexported.npz"
    meta = export_checkpoint(path, portable)
    assert meta["format"] == "gigalearn-cuda-policy"
    assert meta["residual"] is True
    assert meta["policy_layer_sizes"] == layers
    reloaded = Policy.from_portable(portable)
    np.testing.assert_allclose(reloaded.logits(x), logits, atol=0, rtol=0)

    cli_out = tmp_path / "cli_reexported.npz"
    rc = export_main([str(path), str(cli_out)])
    assert rc == 0
    cli_policy = Policy.from_portable(cli_out)
    np.testing.assert_allclose(cli_policy.logits(x), logits, atol=0, rtol=0)


def test_phase5b_bc_npz_shared_head_and_critic(tmp_path: Path) -> None:
    rng = np.random.default_rng(9090)
    shared_layers = [8, 8]
    policy_layers = [8, 8]
    critic_layers = [8, 8]
    shared_sd = make_phase5a_state_dict(
        rng,
        input_dim=89,
        layer_sizes=shared_layers,
        output_dim=None,
        add_layer_norm=False,
        residual=True,
        add_output_layer=False,
    )
    policy_sd = make_phase5a_state_dict(
        rng,
        input_dim=8,
        layer_sizes=policy_layers,
        output_dim=90,
        add_layer_norm=False,
        residual=True,
    )
    critic_sd = make_phase5a_state_dict(
        rng,
        input_dim=8,
        layer_sizes=critic_layers,
        output_dim=1,
        add_layer_norm=False,
        residual=True,
    )
    state_dict = {
        **{f"shared_head.{k}": v for k, v in shared_sd.items()},
        **{f"policy.{k}": v for k, v in policy_sd.items()},
        **{f"critic.{k}": v for k, v in critic_sd.items()},
    }
    # Canonical TRAIN_STATE-style spellings are accepted as well.
    metadata = bc_metadata(
        policy_layer_sizes=policy_layers,
        critic_layer_sizes=critic_layers,
        activation="gelu",
        layer_norm=False,
        residual=True,
        shared_head=True,
        shared_head_layers=shared_layers,
    )
    metadata.pop("layer_norm")
    metadata["add_layer_norm"] = False
    metadata.pop("shared_head")
    metadata["has_shared_head"] = True
    path = write_bc_policy_npz(tmp_path / "bc_shared.npz", state_dict, metadata)

    bundle = load_npz_bundle(path)
    assert bundle.state.has_shared_head is True
    assert bundle.state.shared_head_layers == shared_layers
    assert bundle.state.critic_layer_sizes == critic_layers
    assert bundle.state.residual is True
    assert bundle.shared_head is not None and bundle.critic is not None
    policy = Policy.from_bundle(bundle)
    assert policy.shared_head is not None and policy.shared_head.residual is True
    assert policy.policy_mlp.residual is True
    assert policy.critic_mlp is not None and policy.critic_mlp.residual is True

    x = rng.standard_normal((4, 89)).astype(np.float32)
    logits = policy.logits(x)
    torch = pytest.importorskip("torch")
    shared_t = build_torch_reference_model(
        shared_sd,
        input_dim=89,
        layer_sizes=shared_layers,
        output_dim=None,
        activation="gelu",
        add_layer_norm=False,
        residual=True,
        add_output_layer=False,
    )
    policy_t = build_torch_reference_model(
        policy_sd,
        input_dim=8,
        layer_sizes=policy_layers,
        output_dim=90,
        activation="gelu",
        add_layer_norm=False,
        residual=True,
    )
    critic_t = build_torch_reference_model(
        critic_sd,
        input_dim=8,
        layer_sizes=critic_layers,
        output_dim=1,
        activation="gelu",
        add_layer_norm=False,
        residual=True,
    )
    with torch.no_grad():
        features = shared_t(torch.from_numpy(x))
        torch_logits = policy_t(features).numpy()
        torch_values = critic_t(features).numpy()
    assert float(np.max(np.abs(logits - torch_logits))) < 1e-5
    values = policy.critic_mlp.forward(policy.shared_head.forward(x))
    assert float(np.max(np.abs(values - torch_values))) < 1e-5


def test_phase5b_bc_npz_error_cases(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    layers = [8, 8, 16]
    policy_sd = make_phase5a_state_dict(
        rng,
        input_dim=89,
        layer_sizes=layers,
        output_dim=90,
        add_layer_norm=True,
        residual=True,
    )
    good = {f"policy.{k}": v for k, v in policy_sd.items()}

    def write(name: str, sd: dict[str, np.ndarray], meta: dict[str, Any]) -> Path:
        return write_bc_policy_npz(tmp_path / name, sd, meta)

    # Wrong obs_dim metadata.
    bad_obs = write("bad_obs.npz", good, bc_metadata(obs_dim=108))
    with pytest.raises(CheckpointFormatError, match="obs_dim"):
        load_policy_npz_bundle(bad_obs)

    # Unknown activation.
    bad_act = write("bad_act.npz", good, bc_metadata(activation="swish"))
    with pytest.raises(CheckpointFormatError, match="activation"):
        load_policy_npz_bundle(bad_act)

    # Weight shape mismatch is caught by Policy.from_bundle.
    wrong_shape = dict(good)
    wrong_shape["policy.0.weight"] = np.zeros((7, 89), dtype=np.float32)
    bad_shape = write("bad_shape.npz", wrong_shape, bc_metadata())
    bundle = load_policy_npz_bundle(bad_shape)
    with pytest.raises(PolicyLoadError, match="shape"):
        Policy.from_bundle(bundle)

    # Missing metadata entry.
    no_meta = tmp_path / "no_metadata.npz"
    np.savez(no_meta, **good)
    with pytest.raises(CheckpointFormatError):
        load_policy_npz_bundle(no_meta)
    with pytest.raises(CheckpointFormatError):
        load_npz_bundle(no_meta)
    with pytest.raises(CheckpointFormatError):
        load_npz_bundle(tmp_path / "missing.npz")

    # Wrong format / version / add_output_layer flag.
    bad_fmt = write("bad_fmt.npz", good, bc_metadata(format="something-else"))
    with pytest.raises(CheckpointFormatError, match="format"):
        load_policy_npz_bundle(bad_fmt)
    with pytest.raises(CheckpointFormatError, match="format"):
        load_npz_bundle(bad_fmt)
    bad_ver = write("bad_ver.npz", good, bc_metadata(version=2))
    with pytest.raises(CheckpointFormatError, match="version"):
        load_policy_npz_bundle(bad_ver)
    no_out = write("no_out.npz", good, bc_metadata(add_output_layer=False))
    with pytest.raises(CheckpointFormatError, match="add_output_layer"):
        load_policy_npz_bundle(no_out)

    # Shared-head metadata/arrays consistency.
    no_shared = write(
        "no_shared.npz",
        good,
        bc_metadata(shared_head=True, shared_head_layers=[8, 8]),
    )
    with pytest.raises(CheckpointFormatError, match="shared_head"):
        load_policy_npz_bundle(no_shared)
    unexpected_shared = dict(good)
    unexpected_shared.update(
        {f"shared_head.{k}": v for k, v in make_phase5a_state_dict(
            rng,
            input_dim=89,
            layer_sizes=[8, 8],
            output_dim=None,
            add_layer_norm=True,
            residual=True,
            add_output_layer=False,
        ).items()}
    )
    wrong_shared = write("wrong_shared.npz", unexpected_shared, bc_metadata())
    with pytest.raises(CheckpointFormatError, match="shared_head"):
        load_policy_npz_bundle(wrong_shared)

    # Missing required metadata fields / unknown array entry / no policy weights.
    missing_sizes = bc_metadata()
    missing_sizes.pop("policy_layer_sizes")
    with pytest.raises(CheckpointFormatError, match="policy_layer_sizes"):
        load_policy_npz_bundle(write("missing_sizes.npz", good, missing_sizes))
    extra = dict(good)
    extra["unexpected.array"] = np.zeros((1,), dtype=np.float32)
    with pytest.raises(CheckpointFormatError, match="unexpected array"):
        load_policy_npz_bundle(write("extra.npz", extra, bc_metadata()))
    with pytest.raises(CheckpointFormatError, match="no policy"):
        load_policy_npz_bundle(write("empty.npz", {}, bc_metadata()))

    # Residual layout strictness: missing/renamed/extra keys fail.
    residual_sd = make_phase5a_state_dict(
        rng,
        input_dim=89,
        layer_sizes=layers,
        output_dim=90,
        add_layer_norm=True,
        residual=True,
    )
    # layers [8, 8, 16]: layer 0 is plain (indices 0 linear, 1 LN, 2 act),
    # layer 1 is the residual block at Sequential index 3.
    missing_key = dict(residual_sd)
    missing_key.pop("3.linear.bias")
    with pytest.raises(PolicyLoadError, match="missing parameter"):
        MLP.from_state_dict(
            missing_key,
            input_dim=89,
            layer_sizes=layers,
            output_dim=90,
            activation="silu",
            add_layer_norm=True,
            residual=True,
        )
    extra_key = dict(residual_sd)
    extra_key["3.weight"] = np.zeros((8, 8), dtype=np.float32)
    with pytest.raises(PolicyLoadError, match="unexpected extra"):
        MLP.from_state_dict(
            extra_key,
            input_dim=89,
            layer_sizes=layers,
            output_dim=90,
            activation="silu",
            add_layer_norm=True,
            residual=True,
        )
    wrong_key_shape = dict(residual_sd)
    wrong_key_shape["3.linear.weight"] = np.zeros((8, 9), dtype=np.float32)
    with pytest.raises(PolicyLoadError, match="shape"):
        MLP.from_state_dict(
            wrong_key_shape,
            input_dim=89,
            layer_sizes=layers,
            output_dim=90,
            activation="silu",
            add_layer_norm=True,
            residual=True,
        )
    # Non-residual loader rejects residual-block keys.
    with pytest.raises(PolicyLoadError):
        MLP.from_state_dict(
            residual_sd,
            input_dim=89,
            layer_sizes=layers,
            output_dim=90,
            activation="silu",
            add_layer_norm=True,
            residual=False,
        )


# ---------------------------------------------------------------------------
# Export CLI
# ---------------------------------------------------------------------------
def test_export_cli_accepts_raw_portable_and_bc_npz(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(777)
    layers = [6, 6, 10]
    state = {
        **base_train_state(
            layer_sizes=layers, activation="silu", add_layer_norm=True
        ),
        "residual": True,
    }
    policy_sd = make_phase5a_state_dict(
        rng,
        input_dim=89,
        layer_sizes=layers,
        output_dim=90,
        add_layer_norm=True,
        residual=True,
    )
    raw_dir = write_raw_checkpoint(tmp_path / "raw", train_state=state, policy_sd=policy_sd)
    x = rng.standard_normal((3, 89)).astype(np.float32)
    raw_policy = Policy.from_raw_checkpoint(raw_dir)
    expected = raw_policy.logits(x)

    raw_out = tmp_path / "from_raw.npz"
    assert export_main([str(raw_dir), str(raw_out)]) == 0
    assert "residual=True" in capsys.readouterr().out
    np.testing.assert_allclose(Policy.load(raw_out).logits(x), expected, atol=0, rtol=0)

    # Portable input can be re-exported too.
    portable_out = tmp_path / "from_portable.npz"
    assert export_main([str(raw_out), str(portable_out)]) == 0
    np.testing.assert_allclose(
        Policy.load(portable_out).logits(x), expected, atol=0, rtol=0
    )

    # BC npz input.
    bc_path = write_bc_policy_npz(
        tmp_path / "bc.npz",
        {f"policy.{k}": v for k, v in policy_sd.items()},
        bc_metadata(
            policy_layer_sizes=layers,
            activation="silu",
            layer_norm=True,
            residual=True,
        ),
    )
    bc_out = tmp_path / "from_bc.npz"
    assert export_main([str(bc_path), str(bc_out)]) == 0
    np.testing.assert_allclose(Policy.load(bc_out).logits(x), expected, atol=0, rtol=0)

    # --input/--output option spellings.
    opt_out = tmp_path / "from_bc_opt.npz"
    assert export_main(["--input", str(bc_path), "--output", str(opt_out)]) == 0
    np.testing.assert_allclose(Policy.load(opt_out).logits(x), expected, atol=0, rtol=0)
    opt_out2 = tmp_path / "from_bc_opt2.npz"
    assert export_main(["--input", str(bc_path), str(opt_out2)]) == 0
    np.testing.assert_allclose(Policy.load(opt_out2).logits(x), expected, atol=0, rtol=0)
    opt_out3 = tmp_path / "from_raw_opt.npz"
    assert export_main([str(raw_dir), "--output", str(opt_out3)]) == 0
    np.testing.assert_allclose(Policy.load(opt_out3).logits(x), expected, atol=0, rtol=0)

    # Existing error handling for unsupported paths.
    bogus = tmp_path / "not_a_checkpoint.txt"
    bogus.write_text("hello", encoding="utf-8")
    with pytest.raises(CheckpointFormatError):
        export_checkpoint(bogus, tmp_path / "out.npz")
