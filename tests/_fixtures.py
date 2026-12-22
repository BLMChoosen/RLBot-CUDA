"""Test helpers: synthetic LibTorch archives and tiny GigaLearn checkpoints."""

from __future__ import annotations

import collections
import io
import json
import pickle
import sys
import types
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np


class _PickleStorageRef:
    def __init__(self, key: str, shape: tuple[int, ...]) -> None:
        self.key = key
        self.shape = tuple(shape)


class _PickleTensor:
    def __init__(self, storage: _PickleStorageRef, shape: tuple[int, ...]) -> None:
        self.storage = storage
        self.shape = tuple(int(v) for v in shape)
        strides = []
        acc = 1
        for dim in reversed(self.shape):
            strides.append(acc)
            acc *= dim
        self.strides = tuple(reversed(strides))

    def __reduce__(self) -> Any:
        return (
            _STATE["rebuild"],
            (
                self.storage,
                0,
                self.shape,
                self.strides,
                False,
                collections.OrderedDict(),
            ),
        )


_STATE: dict[str, Any] = {"rebuild": None, "storage_type": None, "module_cls": None}


class _FixturePickler(pickle.Pickler):
    def persistent_id(self, obj: Any) -> Any:
        if isinstance(obj, _PickleStorageRef):
            numel = int(np.prod(obj.shape)) if obj.shape else 1
            return ("storage", _STATE["storage_type"], obj.key, "cpu", numel)
        return None


@contextmanager
def _fake_pickle_globals() -> Iterator[None]:
    """Provide ``torch.FloatStorage``, ``torch._utils._rebuild_tensor_v2`` and
    ``__torch__.Module`` globals for pickling without importing torch."""
    created: list[str] = []
    saved: dict[str, Any] = {}

    def ensure_module(name: str) -> types.ModuleType:
        if name in sys.modules:
            saved[name] = sys.modules[name]
            return sys.modules[name]
        mod = types.ModuleType(name)
        sys.modules[name] = mod
        created.append(name)
        return mod

    torch_mod = types.ModuleType("torch")
    utils_mod = types.ModuleType("torch._utils")

    class FloatStorage:
        pass

    FloatStorage.__module__ = "torch"
    FloatStorage.__qualname__ = "FloatStorage"

    def _rebuild_tensor_v2(
        storage: Any, offset: Any, size: Any, stride: Any, requires_grad: Any, hooks: Any
    ) -> Any:
        return None

    _rebuild_tensor_v2.__module__ = "torch._utils"
    _rebuild_tensor_v2.__qualname__ = "_rebuild_tensor_v2"

    torch_mod.FloatStorage = FloatStorage
    utils_mod._rebuild_tensor_v2 = _rebuild_tensor_v2
    torch_mod._utils = utils_mod

    ts_mod = types.ModuleType("__torch__")

    class Module:
        pass

    Module.__module__ = "__torch__"
    Module.__qualname__ = "Module"

    ts_mod.Module = Module

    saved["torch"] = sys.modules.get("torch")
    saved["torch._utils"] = sys.modules.get("torch._utils")
    saved["__torch__"] = sys.modules.get("__torch__")
    for name in ("torch", "torch._utils", "__torch__"):
        if name in sys.modules:
            created.append(name)
    sys.modules["torch"] = torch_mod
    sys.modules["torch._utils"] = utils_mod
    sys.modules["__torch__"] = ts_mod
    _STATE["rebuild"] = _rebuild_tensor_v2
    _STATE["storage_type"] = FloatStorage
    _STATE["module_cls"] = Module
    try:
        yield
    finally:
        for name in ("torch", "torch._utils", "__torch__"):
            prev = saved.get(name)
            if prev is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev
        _STATE["rebuild"] = None
        _STATE["storage_type"] = None
        _STATE["module_cls"] = None


def _state_dict_to_tree(state_dict: dict[str, np.ndarray]) -> dict[str, Any]:
    root: dict[str, Any] = {"params": {}, "children": {}}
    for key, array in state_dict.items():
        module_path, _, param = key.rpartition(".")
        node = root
        for part in module_path.split("."):
            node = node["children"].setdefault(part, {"params": {}, "children": {}})
        node["params"][param] = np.ascontiguousarray(array, dtype=np.float32)
    return root


def write_libtorch_archive(
    path: str | Path, state_dict: dict[str, np.ndarray], *, prefix: str = "POLICY"
) -> None:
    """Write a minimal LibTorch-``torch::save(seq_)``-like zip archive."""
    with _fake_pickle_globals():
        module_cls = _STATE["module_cls"]
        storages: list[tuple[str, np.ndarray]] = []

        def make_module(spec: dict[str, Any]) -> Any:
            module = module_cls()
            for param_name, array in spec["params"].items():
                array = np.ascontiguousarray(array, dtype=np.float32)
                key = str(len(storages))
                storages.append((key, array))
                ref = _PickleStorageRef(key, array.shape)
                setattr(module, param_name, _PickleTensor(ref, array.shape))
            for child_name, child_spec in spec["children"].items():
                setattr(module, child_name, make_module(child_spec))
            return module

        root = make_module(_state_dict_to_tree(state_dict))
        buf = io.BytesIO()
        _FixturePickler(buf, protocol=2).dump(root)
        payload = buf.getvalue()

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        zf.writestr(f"{prefix}/data.pkl", payload)
        for key, array in storages:
            zf.writestr(f"{prefix}/data/{key}", array.tobytes())
        zf.writestr(f"{prefix}/version", "3\n")
        zf.writestr(f"{prefix}/byteorder", "little")


def make_sequential_state_dict(
    rng: np.random.Generator,
    *,
    input_dim: int,
    layer_sizes: list[int],
    output_dim: int | None,
    add_layer_norm: bool,
    add_output_layer: bool = True,
) -> dict[str, np.ndarray]:
    """Generate a state dict with exact GigaLearn ``Sequential`` key indices."""
    sd: dict[str, np.ndarray] = {}
    idx = 0
    prev = input_dim
    for width in layer_sizes:
        sd[f"{idx}.weight"] = rng.standard_normal((width, prev)).astype(np.float32) * 0.2
        sd[f"{idx}.bias"] = rng.standard_normal((width,)).astype(np.float32) * 0.1
        idx += 1
        if add_layer_norm:
            sd[f"{idx}.weight"] = (1.0 + rng.standard_normal((width,)) * 0.05).astype(np.float32)
            sd[f"{idx}.bias"] = (rng.standard_normal((width,)) * 0.05).astype(np.float32)
            idx += 1
        idx += 1  # activation module (no parameters)
        prev = width
    if add_output_layer:
        assert output_dim is not None
        sd[f"{idx}.weight"] = rng.standard_normal((output_dim, prev)).astype(np.float32) * 0.2
        sd[f"{idx}.bias"] = rng.standard_normal((output_dim,)).astype(np.float32) * 0.1
    return sd


def write_raw_checkpoint(
    folder: str | Path,
    *,
    train_state: dict[str, Any],
    policy_sd: dict[str, np.ndarray],
    shared_head_sd: dict[str, np.ndarray] | None = None,
    critic_sd: dict[str, np.ndarray] | None = None,
    obs_stat: dict[str, Any] | None = None,
) -> Path:
    root = Path(folder)
    root.mkdir(parents=True, exist_ok=True)
    (root / "TRAIN_STATE.json").write_text(json.dumps(train_state, indent=2), encoding="utf-8")
    write_libtorch_archive(root / "POLICY.pt", policy_sd, prefix="POLICY")
    if shared_head_sd is not None:
        write_libtorch_archive(root / "SHARED_HEAD.pt", shared_head_sd, prefix="SHARED_HEAD")
    if critic_sd is not None:
        write_libtorch_archive(root / "CRITIC.pt", critic_sd, prefix="CRITIC")
    if obs_stat is not None:
        (root / "OBS_STAT.json").write_text(json.dumps(obs_stat), encoding="utf-8")
    return root


def base_train_state(
    *,
    obs_dim: int = 89,
    num_actions: int = 90,
    layer_sizes: list[int] | None = None,
    activation: str = "tanh",
    add_layer_norm: bool = True,
    has_shared_head: bool = False,
    shared_head_layers: list[int] | None = None,
    normalize_obs: bool = False,
) -> dict[str, Any]:
    layers = layer_sizes or [16, 16]
    shared = shared_head_layers or []
    return {
        "update": 7,
        "global_steps": 1234,
        "env_steps": 1000,
        "total_touches": 10,
        "total_goals": 2,
        "mode": "1v1" if obs_dim == 89 else "custom",
        "obs_dim": obs_dim,
        "num_actions": num_actions,
        "hidden_dim": layers[0],
        "layers": len(layers),
        "policy_layer_sizes": list(layers),
        "critic_layer_sizes": list(layers),
        "activation": activation,
        "optim": "adam",
        "add_layer_norm": add_layer_norm,
        "has_shared_head": has_shared_head,
        "shared_head_layers": list(shared),
        "normalize_obs": normalize_obs,
        "normalize_rewards": False,
    }


def reference_sequential_forward(
    sd: dict[str, np.ndarray],
    x: np.ndarray,
    *,
    layer_sizes: list[int],
    activation: str,
    add_layer_norm: bool,
    add_output_layer: bool = True,
) -> np.ndarray:
    """Independent straightforward reference forward for test verification."""

    def act(v: np.ndarray) -> np.ndarray:
        if activation == "tanh":
            return np.tanh(v).astype(np.float32)
        if activation == "relu":
            return np.maximum(v, 0.0).astype(np.float32)
        if activation == "leaky_relu":
            return np.where(v > 0, v, 0.01 * v).astype(np.float32)
        if activation == "sigmoid":
            return (1.0 / (1.0 + np.exp(-v.astype(np.float64)))).astype(np.float32)
        raise AssertionError(activation)

    idx = 0
    y = np.asarray(x, dtype=np.float32)
    for _width in layer_sizes:
        w = sd[f"{idx}.weight"].astype(np.float64)
        b = sd[f"{idx}.bias"].astype(np.float64)
        y = (y.astype(np.float64) @ w.T + b).astype(np.float32)
        idx += 1
        if add_layer_norm:
            lw = sd[f"{idx}.weight"].astype(np.float64)
            lb = sd[f"{idx}.bias"].astype(np.float64)
            y64 = y.astype(np.float64)
            mu = y64.mean(axis=-1, keepdims=True)
            var = ((y64 - mu) ** 2).mean(axis=-1, keepdims=True)
            y = ((y64 - mu) / np.sqrt(var + 1e-5) * lw + lb).astype(np.float32)
            idx += 1
        y = act(y)
        idx += 1
    if add_output_layer:
        w = sd[f"{idx}.weight"].astype(np.float64)
        b = sd[f"{idx}.bias"].astype(np.float64)
        y = (y.astype(np.float64) @ w.T + b).astype(np.float32)
    return y
