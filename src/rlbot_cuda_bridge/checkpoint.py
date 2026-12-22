"""Checkpoint IO for GigaLearn-CUDA policy/critic checkpoints.

Three formats are supported:

1. **Raw GigaLearn-CUDA checkpoint directory** (``--save <dir>``): contains
   ``TRAIN_STATE.json``, ``POLICY.pt`` (LibTorch TorchScript archive written by
   ``torch::save(seq_, ...)``), optional ``SHARED_HEAD.pt`` / ``CRITIC.pt`` and
   optional ``OBS_STAT.json`` when trained with ``--normalize-obs``.

2. **Portable single-file ``.npz``** produced by
   :func:`save_portable_bundle` / ``export_checkpoint.py``.  It embeds a JSON
   metadata record under ``__meta__`` plus plain ``float32`` parameter arrays
   (``policy.<idx>.weight`` etc.) and optional observation statistics.  This is
   the recommended format for running the bot because it does not need
   ``torch`` and is not affected by LibTorch/PyTorch version differences.

3. **Phase 5B BC policy ``.npz``** (``gigalearn-cuda-policy-npz``) written by
   ``GigaLearn-CUDA/tools/imit/contracts.py:write_policy_npz``: uncompressed
   ``.npz`` with ``policy.<seq_key>`` / optional ``shared_head.<seq_key>``
   arrays and a ``metadata`` uint8 JSON blob.  :func:`load_policy_npz_bundle`
   maps this metadata into :class:`TrainState` and strips the prefixes so the
   same :class:`~rlbot_cuda_bridge.policy.Policy` loader handles it.

The raw LibTorch archive is read directly from its zip container: the
``<name>/data.pkl`` pickle is decoded with a small allow-listed unpickler and
raw float storages are loaded from ``<name>/data/<storage_key>``.  This was
verified to reproduce ``torch.jit.load(...).state_dict()`` bit-for-bit on real
GigaLearn-CUDA checkpoints.  If the fast parser fails (e.g. a future LibTorch
archive layout), an optional ``torch`` fallback is attempted.
"""

from __future__ import annotations

import collections
import io
import json
import os
import pickle
import tempfile
import warnings
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

from .constants import cars_per_env_from_obs_dim

__all__ = [
    "BC_POLICY_NPZ_FORMAT",
    "BC_POLICY_NPZ_VERSION",
    "CheckpointBundle",
    "CheckpointFormatError",
    "ObsStat",
    "PORTABLE_FORMAT",
    "PORTABLE_FORMAT_VERSION",
    "TrainState",
    "VALID_ACTIVATIONS",
    "extract_libtorch_state_dict",
    "load_npz_bundle",
    "load_obs_stat",
    "load_policy_npz_bundle",
    "load_portable_bundle",
    "load_raw_bundle",
    "load_train_state",
    "parse_obs_stat_dict",
    "save_portable_bundle",
]

PORTABLE_FORMAT = "gigalearn-cuda-policy"
PORTABLE_FORMAT_VERSION = 1
BC_POLICY_NPZ_FORMAT = "gigalearn-cuda-policy-npz"
BC_POLICY_NPZ_VERSION = 1

VALID_ACTIVATIONS = ("relu", "leaky_relu", "sigmoid", "tanh", "silu", "gelu")
_VALID_ACTIVATIONS = VALID_ACTIVATIONS


class CheckpointFormatError(ValueError):
    """Raised when a checkpoint is unreadable or inconsistent."""


def _coerce_bool(value: Any, field: str) -> bool:
    """Coerce JSON/npz boolean metadata strictly (true/false, 0/1)."""
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, float, np.integer, np.floating)):
        if float(value) in (0.0, 1.0):
            return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes"):
            return True
        if text in ("false", "0", "no"):
            return False
    raise CheckpointFormatError(f"invalid boolean metadata field '{field}': {value!r}")


# ---------------------------------------------------------------------------
# Metadata
# ---------------------------------------------------------------------------
@dataclass
class TrainState:
    """Contents of ``TRAIN_STATE.json`` (``GigaLearn-CUDA/src/learner.cpp``)."""

    update: int = 0
    global_steps: int = 0
    env_steps: int = 0
    total_touches: int = 0
    total_goals: int = 0
    mode: str = "unknown"
    obs_dim: int = 0
    num_actions: int = 90
    hidden_dim: int = 0
    layers: int = 0
    policy_layer_sizes: list[int] = field(default_factory=list)
    critic_layer_sizes: list[int] = field(default_factory=list)
    activation: str = "tanh"
    optim: str = "adam"
    add_layer_norm: bool = False
    residual: bool = False
    has_shared_head: bool = False
    shared_head_layers: list[int] = field(default_factory=list)
    normalize_obs: bool = False
    normalize_rewards: bool = False

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, raw: bool) -> "TrainState":
        if not isinstance(data, Mapping):
            raise CheckpointFormatError("TRAIN_STATE metadata must be a JSON object")

        def require(key: str) -> Any:
            if key not in data:
                raise CheckpointFormatError(f"missing required metadata field '{key}'")
            return data[key]

        try:
            obs_dim = int(require("obs_dim"))
            num_actions = int(require("num_actions"))
            hidden_dim = int(require("hidden_dim"))
            layers = int(require("layers"))
            activation = str(require("activation")).lower()
            add_layer_norm = _coerce_bool(require("add_layer_norm"), "add_layer_norm")
            residual = _coerce_bool(data.get("residual", False), "residual")
            has_shared_head = _coerce_bool(require("has_shared_head"), "has_shared_head")
            shared_head_layers = [int(v) for v in require("shared_head_layers")]
        except CheckpointFormatError:
            raise
        except Exception as exc:  # noqa: BLE001 - normalize malformed JSON types
            raise CheckpointFormatError(f"invalid TRAIN_STATE metadata: {exc}") from exc

        if raw:
            for key in (
                "update",
                "global_steps",
                "env_steps",
                "mode",
            ):
                if key not in data:
                    raise CheckpointFormatError(f"missing required TRAIN_STATE field '{key}'")

        update = int(data.get("update", 0))
        global_steps = int(data.get("global_steps", 0))
        env_steps = int(data.get("env_steps", 0))
        total_touches = int(data.get("total_touches", 0))
        total_goals = int(data.get("total_goals", 0))
        mode = str(data.get("mode", "unknown"))
        optim = str(data.get("optim", "unknown"))
        normalize_obs = _coerce_bool(data.get("normalize_obs", False), "normalize_obs")
        normalize_rewards = _coerce_bool(
            data.get("normalize_rewards", False), "normalize_rewards"
        )

        raw_policy_sizes = data.get("policy_layer_sizes")
        if raw_policy_sizes:
            policy_layer_sizes = [int(v) for v in raw_policy_sizes]
        else:
            policy_layer_sizes = [hidden_dim] * layers
        raw_critic_sizes = data.get("critic_layer_sizes")
        if raw_critic_sizes:
            critic_layer_sizes = [int(v) for v in raw_critic_sizes]
        else:
            critic_layer_sizes = [hidden_dim] * layers

        state = cls(
            update=update,
            global_steps=global_steps,
            env_steps=env_steps,
            total_touches=total_touches,
            total_goals=total_goals,
            mode=mode,
            obs_dim=obs_dim,
            num_actions=num_actions,
            hidden_dim=hidden_dim,
            layers=layers,
            policy_layer_sizes=policy_layer_sizes,
            critic_layer_sizes=critic_layer_sizes,
            activation=activation,
            optim=optim,
            add_layer_norm=add_layer_norm,
            residual=residual,
            has_shared_head=has_shared_head,
            shared_head_layers=shared_head_layers,
            normalize_obs=normalize_obs,
            normalize_rewards=normalize_rewards,
        )
        state.validate()
        return state

    def validate(self) -> None:
        if self.obs_dim <= 0:
            raise CheckpointFormatError(f"obs_dim must be > 0, got {self.obs_dim}")
        try:
            cars_per_env_from_obs_dim(self.obs_dim)  # raises for unsupported layouts
        except ValueError as exc:
            raise CheckpointFormatError(str(exc)) from exc
        if self.num_actions <= 0:
            raise CheckpointFormatError(f"num_actions must be > 0, got {self.num_actions}")
        if self.layers <= 0:
            raise CheckpointFormatError(f"layers must be > 0, got {self.layers}")
        if self.hidden_dim <= 0:
            raise CheckpointFormatError(f"hidden_dim must be > 0, got {self.hidden_dim}")
        if not self.policy_layer_sizes or any(w <= 0 for w in self.policy_layer_sizes):
            raise CheckpointFormatError(
                f"invalid policy_layer_sizes: {self.policy_layer_sizes}"
            )
        if len(self.policy_layer_sizes) != self.layers:
            raise CheckpointFormatError(
                f"layers={self.layers} does not match policy_layer_sizes={self.policy_layer_sizes}"
            )
        if self.policy_layer_sizes[0] != self.hidden_dim:
            raise CheckpointFormatError(
                f"hidden_dim={self.hidden_dim} does not match "
                f"policy_layer_sizes[0]={self.policy_layer_sizes[0]}"
            )
        if self.critic_layer_sizes and any(w <= 0 for w in self.critic_layer_sizes):
            raise CheckpointFormatError(
                f"invalid critic_layer_sizes: {self.critic_layer_sizes}"
            )
        if not isinstance(self.residual, bool):
            raise CheckpointFormatError(
                f"residual must be a boolean, got {self.residual!r}"
            )
        if self.activation not in _VALID_ACTIVATIONS:
            raise CheckpointFormatError(
                f"unsupported activation '{self.activation}' "
                f"(expected one of {_VALID_ACTIVATIONS})"
            )
        if self.has_shared_head:
            if not self.shared_head_layers or any(w <= 0 for w in self.shared_head_layers):
                raise CheckpointFormatError(
                    f"has_shared_head is true but shared_head_layers={self.shared_head_layers}"
                )
        elif self.shared_head_layers:
            raise CheckpointFormatError(
                "has_shared_head is false but shared_head_layers is non-empty: "
                f"{self.shared_head_layers}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "update": self.update,
            "global_steps": self.global_steps,
            "env_steps": self.env_steps,
            "total_touches": self.total_touches,
            "total_goals": self.total_goals,
            "mode": self.mode,
            "obs_dim": self.obs_dim,
            "num_actions": self.num_actions,
            "hidden_dim": self.hidden_dim,
            "layers": self.layers,
            "policy_layer_sizes": list(self.policy_layer_sizes),
            "critic_layer_sizes": list(self.critic_layer_sizes),
            "activation": self.activation,
            "optim": self.optim,
            "add_layer_norm": self.add_layer_norm,
            "residual": self.residual,
            "has_shared_head": self.has_shared_head,
            "shared_head_layers": list(self.shared_head_layers),
            "normalize_obs": self.normalize_obs,
            "normalize_rewards": self.normalize_rewards,
        }


def load_train_state(path: str | Path) -> TrainState:
    """Read and validate a ``TRAIN_STATE.json`` file."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise CheckpointFormatError(f"cannot read TRAIN_STATE.json at {p}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CheckpointFormatError(f"invalid TRAIN_STATE.json at {p}: {exc}") from exc
    return TrainState.from_dict(data, raw=True)


# ---------------------------------------------------------------------------
# Observation normalization statistics (OBS_STAT.json)
# ---------------------------------------------------------------------------
_DEFAULT_MIN_OBS_STD = 0.1
_DEFAULT_MAX_OBS_MEAN_RANGE = 3.0
_DEFAULT_MAX_MEAN_RANGE = _DEFAULT_MAX_OBS_MEAN_RANGE


@dataclass
class ObsStat:
    """Batched Welford observation statistics from ``OBS_STAT.json``.

    ``OBS_STAT.json`` is written by ``BatchedWelfordStat::to_json`` as::

        {"means": [...], "vars": [...], "count": N}

    Note that the field named ``"vars"`` actually stores the raw sum of squared
    deviations ``M2`` (not variance).  Normalization in ``welford_kernel.cu``
    divides it by ``count - 1`` itself.

    Exact normalization (``launch_batched_welford_normalize``)::

        if count < 2: out = in
        clamped_mean = clamp(float32(mean), -max_mean_range, +max_mean_range)
        var = m2 / (count - 1)
        std = 1 if var <= 1e-12 else max(float32(sqrt(var)), min_std)
        out = (in - clamped_mean) / std

    Defaults in ``LearnerConfig``: ``min_obs_std = 0.1``,
    ``max_obs_mean_range = 3.0``.
    """

    means: np.ndarray
    m2: np.ndarray
    count: int

    def __post_init__(self) -> None:
        means = np.asarray(self.means, dtype=np.float64).reshape(-1)
        m2 = np.asarray(self.m2, dtype=np.float64).reshape(-1)
        if means.shape != m2.shape:
            raise CheckpointFormatError(
                f"obs stat means length {means.size} != vars length {m2.size}"
            )
        if not np.all(np.isfinite(means)) or not np.all(np.isfinite(m2)):
            raise CheckpointFormatError("obs stat contains non-finite values")
        count = int(self.count)
        if count < 0:
            raise CheckpointFormatError(f"obs stat count must be >= 0, got {count}")
        self.means = means
        self.m2 = m2
        self.count = count

    @property
    def dim(self) -> int:
        return int(self.means.size)

    def normalize(
        self,
        obs: Any,
        *,
        min_std: float = _DEFAULT_MIN_OBS_STD,
        max_mean_range: float = _DEFAULT_MAX_MEAN_RANGE,
    ) -> np.ndarray:
        """Apply GigaLearn-CUDA Welford normalization to ``obs`` (last axis)."""
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim == 0 or arr.shape[-1] != self.dim:
            raise ValueError(
                f"obs last dimension {arr.shape[-1] if arr.ndim else 'scalar'} "
                f"does not match obs stat dim {self.dim}"
            )
        if min_std <= 0.0 or max_mean_range < 0.0:
            raise ValueError("require min_std > 0 and max_mean_range >= 0")
        if self.count < 2:
            return arr.copy()

        mean_f = self.means.astype(np.float32)
        clamped_mean = np.minimum(
            np.maximum(mean_f, np.float32(-max_mean_range)),
            np.float32(max_mean_range),
        ).astype(np.float32)
        var = self.m2 / float(self.count - 1)
        raw_std = np.sqrt(np.maximum(var, 0.0)).astype(np.float32)
        std = np.where(var <= 1e-12, np.float32(1.0), np.maximum(raw_std, np.float32(min_std)))
        std = std.astype(np.float32)
        out = (arr - clamped_mean) / std
        return out.astype(np.float32, copy=False)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "means": [float(v) for v in self.means],
            "vars": [float(v) for v in self.m2],
            "count": int(self.count),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ObsStat":
        if not isinstance(data, Mapping):
            raise CheckpointFormatError("OBS_STAT.json must contain a JSON object")
        means = data.get("means", data.get("mean"))
        m2 = data.get("vars", data.get("var", data.get("m2")))
        if means is None or m2 is None or "count" not in data:
            raise CheckpointFormatError(
                "OBS_STAT.json must contain 'means', 'vars' (or 'm2') and 'count'"
            )
        try:
            return cls(
                means=np.asarray(means, dtype=np.float64),
                m2=np.asarray(m2, dtype=np.float64),
                count=int(data["count"]),
            )
        except CheckpointFormatError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CheckpointFormatError(f"invalid OBS_STAT.json: {exc}") from exc


def parse_obs_stat_dict(data: Mapping[str, Any]) -> ObsStat:
    return ObsStat.from_dict(data)


def load_obs_stat(path: str | Path) -> ObsStat:
    """Read ``OBS_STAT.json``."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as exc:
        raise CheckpointFormatError(f"cannot read OBS_STAT.json at {p}: {exc}") from exc
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CheckpointFormatError(f"invalid OBS_STAT.json at {p}: {exc}") from exc
    return ObsStat.from_dict(data)


# ---------------------------------------------------------------------------
# Raw LibTorch TorchScript archive parser
# ---------------------------------------------------------------------------
class _StorageRef:
    __slots__ = ("storage_type", "key", "location", "numel")

    def __init__(self, storage_type: str, key: str, location: str, numel: int) -> None:
        self.storage_type = storage_type
        self.key = key
        self.location = location
        self.numel = numel


class _TensorRef:
    __slots__ = ("storage", "offset", "size", "stride", "requires_grad")

    def __init__(
        self,
        storage: _StorageRef,
        offset: int,
        size: tuple[int, ...],
        stride: tuple[int, ...],
        requires_grad: bool,
    ) -> None:
        self.storage = storage
        self.offset = int(offset)
        self.size = tuple(int(v) for v in size)
        self.stride = tuple(int(v) for v in stride)
        self.requires_grad = bool(requires_grad)


class _TorchModuleStub:
    """Plain attribute container replacing ``__torch__.*`` module classes."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        pass


_STORAGE_DTYPES = {
    "FloatStorage": np.dtype("<f4"),
    "DoubleStorage": np.dtype("<f8"),
    "HalfStorage": np.dtype("<f2"),
}


def _make_tensor_ref(
    storage: _StorageRef,
    offset: int,
    size: Any,
    stride: Any,
    requires_grad: bool = False,
    backward_hooks: Any = None,
) -> _TensorRef:
    del backward_hooks
    return _TensorRef(storage, offset, tuple(size), tuple(stride), requires_grad)


class _TorchScriptUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:  # noqa: D401
        if module == "collections" and name == "OrderedDict":
            return collections.OrderedDict
        if module == "torch._utils" and name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _make_tensor_ref
        if module == "torch" and name in _STORAGE_DTYPES:
            return name
        if module == "__torch__" or module.startswith("__torch__."):
            return _TorchModuleStub
        raise pickle.UnpicklingError(f"unsupported global in LibTorch archive: {module}.{name}")

    def persistent_load(self, pid: Any) -> Any:
        # torch::save emits ('storage', StorageClass, key, location, numel).
        if isinstance(pid, tuple) and len(pid) == 5 and pid[0] == "storage":
            _, storage_type, key, location, numel = pid
        elif isinstance(pid, tuple) and len(pid) == 4:
            storage_type, key, location, numel = pid
        else:
            raise pickle.UnpicklingError(f"unsupported persistent id in archive: {pid!r}")
        if isinstance(storage_type, str):
            storage_name = storage_type
        else:
            storage_name = getattr(storage_type, "__name__", str(storage_type))
        if storage_name not in _STORAGE_DTYPES:
            raise pickle.UnpicklingError(
                f"unsupported tensor storage type in archive: {storage_name}"
            )
        return _StorageRef(storage_name, str(key), str(location), int(numel))


def _extract_libtorch_state_dict_zip(path: Path) -> dict[str, np.ndarray]:
    try:
        zf = zipfile.ZipFile(path)
    except (OSError, zipfile.BadZipFile) as exc:
        raise CheckpointFormatError(f"not a LibTorch zip archive: {path} ({exc})") from exc

    with zf:
        names = zf.namelist()
        candidates = [
            n for n in names if n.endswith("/data.pkl") and n.count("/") == 1
        ]
        if not candidates:
            candidates = [n for n in names if n.endswith("data.pkl")]
        if not candidates:
            raise CheckpointFormatError(
                f"LibTorch archive {path} has no <module>/data.pkl entry"
            )
        pkl_name = candidates[0]
        prefix = pkl_name[: -len("data.pkl")]

        try:
            root = _TorchScriptUnpickler(io.BytesIO(zf.read(pkl_name))).load()
        except Exception as exc:  # noqa: BLE001
            raise CheckpointFormatError(
                f"failed to decode pickle in LibTorch archive {path}: {exc}"
            ) from exc
        if not isinstance(root, _TorchModuleStub):
            raise CheckpointFormatError(
                f"unexpected root object {type(root).__name__} in LibTorch archive {path}"
            )

        storage_cache: dict[str, np.ndarray] = {}

        def raw_storage(storage: _StorageRef) -> np.ndarray:
            key = storage.key
            cached = storage_cache.get(key)
            if cached is not None:
                return cached
            entry = f"{prefix}data/{key}"
            try:
                raw = zf.read(entry)
            except KeyError as exc:
                raise CheckpointFormatError(
                    f"LibTorch archive {path} is missing storage entry {entry}"
                ) from exc
            dtype = _STORAGE_DTYPES[storage.storage_type]
            needed = storage.numel * dtype.itemsize
            if len(raw) < needed:
                raise CheckpointFormatError(
                    f"storage {entry} is truncated: {len(raw)} bytes < {needed} needed"
                )
            arr = np.frombuffer(raw, dtype=dtype, count=storage.numel).copy()
            storage_cache[key] = arr
            return arr

        def materialize(ref: _TensorRef) -> np.ndarray:
            arr = raw_storage(ref.storage)
            if ref.offset < 0 or ref.offset > arr.size:
                raise CheckpointFormatError(
                    f"tensor offset {ref.offset} out of range for storage of {arr.size} elems"
                )
            if any(s <= 0 for s in ref.size) or any(s < 0 for s in ref.stride):
                raise CheckpointFormatError(
                    f"invalid tensor geometry size={ref.size} stride={ref.stride}"
                )
            if not ref.size:
                return np.asarray(arr[ref.offset]).copy()
            # Bounds check for the strided view.
            last_index = ref.offset + sum(
                (dim - 1) * stride for dim, stride in zip(ref.size, ref.stride)
            )
            if last_index >= arr.size:
                raise CheckpointFormatError(
                    f"tensor view exceeds storage: last index {last_index} >= {arr.size}"
                )
            view = np.lib.stride_tricks.as_strided(
                arr[ref.offset :],
                shape=ref.size,
                strides=tuple(s * arr.itemsize for s in ref.stride),
                writeable=False,
            )
            return np.array(view, copy=True)

        def walk(module: _TorchModuleStub, key_prefix: str = "") -> dict[str, np.ndarray]:
            out: dict[str, np.ndarray] = {}
            for attr, value in vars(module).items():
                if isinstance(value, _TorchModuleStub):
                    out.update(walk(value, f"{key_prefix}{attr}."))
                elif isinstance(value, _TensorRef):
                    out[f"{key_prefix}{attr}"] = materialize(value)
                elif isinstance(value, (bool, int, float, str, bytes, type(None), dict, list)):
                    # Non-parameter metadata; torch::save(seq_) normally has none.
                    continue
                else:
                    raise CheckpointFormatError(
                        f"unsupported attribute '{key_prefix}{attr}' of type "
                        f"{type(value).__name__} in LibTorch archive {path}"
                    )
            return out

        state = walk(root)
        if not state:
            raise CheckpointFormatError(f"no parameters found in LibTorch archive {path}")
        return state


def _extract_libtorch_state_dict_torch(path: Path) -> dict[str, np.ndarray]:
    import torch  # imported lazily; optional fallback only

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            module = torch.jit.load(str(path), map_location="cpu")
            state = module.state_dict()
        except Exception:
            loaded = torch.load(str(path), map_location="cpu", weights_only=False)
            state = loaded.state_dict() if hasattr(loaded, "state_dict") else loaded
    if not isinstance(state, Mapping):
        raise CheckpointFormatError(f"torch loader returned non-mapping for {path}")
    out: dict[str, np.ndarray] = {}
    for key, value in state.items():
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        out[str(key)] = np.asarray(value)
    return out


def extract_libtorch_state_dict(
    path: str | Path, *, allow_torch_fallback: bool = True
) -> dict[str, np.ndarray]:
    """Extract ``{parameter_name: ndarray}`` from a LibTorch TorchScript archive.

    Parameters are keyed as in LibTorch's ``Sequential`` state dict
    (``"0.weight"``, ``"0.bias"``, ``"1.weight"`` for LayerNorm, ...).
    """
    p = Path(path)
    if not p.is_file():
        raise CheckpointFormatError(f"checkpoint archive not found: {p}")
    try:
        return _extract_libtorch_state_dict_zip(p)
    except CheckpointFormatError as raw_exc:
        if not allow_torch_fallback:
            raise
        try:
            return _extract_libtorch_state_dict_torch(p)
        except Exception as torch_exc:  # noqa: BLE001
            raise CheckpointFormatError(
                f"failed to parse LibTorch archive {p}: {raw_exc}; "
                f"torch fallback also failed: {torch_exc}"
            ) from raw_exc


# ---------------------------------------------------------------------------
# Bundle container: raw checkpoint directory <-> portable .npz
# ---------------------------------------------------------------------------
@dataclass
class CheckpointBundle:
    """All data required to instantiate a policy and optional critic."""

    state: TrainState
    policy: dict[str, np.ndarray]
    shared_head: Optional[dict[str, np.ndarray]] = None
    critic: Optional[dict[str, np.ndarray]] = None
    obs_stat: Optional[ObsStat] = None
    source: str = ""


def load_raw_bundle(ckpt_dir: str | Path, *, include_critic: bool = False) -> CheckpointBundle:
    """Load a GigaLearn-CUDA checkpoint directory."""
    root = Path(ckpt_dir)
    if not root.is_dir():
        raise CheckpointFormatError(f"checkpoint directory does not exist: {root}")
    state = load_train_state(root / "TRAIN_STATE.json")

    policy = extract_libtorch_state_dict(root / "POLICY.pt")
    shared_head: Optional[dict[str, np.ndarray]] = None
    if state.has_shared_head:
        sh_path = root / "SHARED_HEAD.pt"
        if not sh_path.is_file():
            raise CheckpointFormatError(
                f"TRAIN_STATE.json declares a shared head but {sh_path} is missing"
            )
        shared_head = extract_libtorch_state_dict(sh_path)

    critic: Optional[dict[str, np.ndarray]] = None
    if include_critic:
        critic_path = root / "CRITIC.pt"
        if not critic_path.is_file():
            raise CheckpointFormatError(f"CRITIC.pt is missing in {root}")
        critic = extract_libtorch_state_dict(critic_path)

    obs_stat: Optional[ObsStat] = None
    obs_stat_path = root / "OBS_STAT.json"
    if obs_stat_path.is_file():
        obs_stat = load_obs_stat(obs_stat_path)
        if obs_stat.dim != state.obs_dim:
            raise CheckpointFormatError(
                f"OBS_STAT.json dim {obs_stat.dim} != obs_dim {state.obs_dim}"
            )
    elif state.normalize_obs:
        raise CheckpointFormatError(
            f"checkpoint was trained with --normalize-obs but {obs_stat_path} is missing"
        )

    return CheckpointBundle(
        state=state,
        policy=policy,
        shared_head=shared_head,
        critic=critic,
        obs_stat=obs_stat,
        source=str(root.resolve()),
    )


def save_portable_bundle(bundle: CheckpointBundle, out_path: str | Path) -> dict[str, Any]:
    """Write ``bundle`` as a portable ``.npz`` file; returns the metadata dict.

    The exact ``out_path`` is written (no suffix is appended automatically; use
    ``.npz`` by convention so :meth:`Policy.load` auto-detects it).
    """
    bundle.state.validate()
    out = Path(out_path)
    meta: dict[str, Any] = {
        "format": PORTABLE_FORMAT,
        "format_version": PORTABLE_FORMAT_VERSION,
        "source": bundle.source,
        **bundle.state.to_dict(),
        "has_critic": bundle.critic is not None,
        "has_obs_stat": bundle.obs_stat is not None,
    }
    arrays: dict[str, np.ndarray] = {
        "__meta__": np.array(json.dumps(meta, separators=(",", ":"))),
    }
    for key, value in bundle.policy.items():
        arrays[f"policy.{key}"] = np.ascontiguousarray(value, dtype=np.float32)
    if bundle.shared_head is not None:
        for key, value in bundle.shared_head.items():
            arrays[f"shared_head.{key}"] = np.ascontiguousarray(value, dtype=np.float32)
    if bundle.critic is not None:
        for key, value in bundle.critic.items():
            arrays[f"critic.{key}"] = np.ascontiguousarray(value, dtype=np.float32)
    if bundle.obs_stat is not None:
        arrays["obs_stat.means"] = np.asarray(bundle.obs_stat.means, dtype=np.float64)
        arrays["obs_stat.m2"] = np.asarray(bundle.obs_stat.m2, dtype=np.float64)
        arrays["obs_stat.count"] = np.asarray(bundle.obs_stat.count, dtype=np.int64)

    out.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(out.parent), prefix=out.name + ".", suffix=".tmp")
    os.close(fd)
    try:
        with open(tmp_name, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp_name, out)
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
    return meta


def load_portable_bundle(path: str | Path) -> CheckpointBundle:
    """Read a portable ``.npz`` checkpoint produced by :func:`save_portable_bundle`."""
    p = Path(path)
    if not p.is_file():
        raise CheckpointFormatError(f"portable checkpoint not found: {p}")
    try:
        with np.load(p, allow_pickle=False) as npz:
            keys = list(npz.files)
            if "__meta__" not in keys:
                raise CheckpointFormatError(f"portable checkpoint {p} has no __meta__ entry")
            meta_raw = npz["__meta__"]
            if meta_raw.ndim != 0:
                raise CheckpointFormatError("__meta__ must be a 0-d JSON string")
            meta_text = meta_raw.item()
            if isinstance(meta_text, bytes):
                meta_text = meta_text.decode("utf-8")
            meta = json.loads(str(meta_text))
            if not isinstance(meta, dict):
                raise CheckpointFormatError("__meta__ must decode to a JSON object")
            if meta.get("format") != PORTABLE_FORMAT:
                raise CheckpointFormatError(
                    f"unsupported portable checkpoint format: {meta.get('format')!r}"
                )
            if int(meta.get("format_version", -1)) != PORTABLE_FORMAT_VERSION:
                raise CheckpointFormatError(
                    f"unsupported portable format version: {meta.get('format_version')!r}"
                )
            state = TrainState.from_dict(meta, raw=False)

            policy: dict[str, np.ndarray] = {}
            shared_head: dict[str, np.ndarray] = {}
            critic: dict[str, np.ndarray] = {}
            for key in keys:
                if key.startswith("policy."):
                    policy[key[len("policy.") :]] = np.asarray(npz[key])
                elif key.startswith("shared_head."):
                    shared_head[key[len("shared_head.") :]] = np.asarray(npz[key])
                elif key.startswith("critic."):
                    critic[key[len("critic.") :]] = np.asarray(npz[key])

            obs_keys = ("obs_stat.means", "obs_stat.m2", "obs_stat.count")
            present_obs = [k for k in obs_keys if k in keys]
            obs_stat: Optional[ObsStat] = None
            if present_obs:
                if len(present_obs) != 3:
                    raise CheckpointFormatError(
                        f"incomplete obs_stat arrays in portable checkpoint: {present_obs}"
                    )
                obs_stat = ObsStat(
                    means=np.asarray(npz["obs_stat.means"], dtype=np.float64),
                    m2=np.asarray(npz["obs_stat.m2"], dtype=np.float64),
                    count=int(np.asarray(npz["obs_stat.count"]).item()),
                )
    except CheckpointFormatError:
        raise
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise CheckpointFormatError(f"failed to read portable checkpoint {p}: {exc}") from exc

    if not policy:
        raise CheckpointFormatError(f"portable checkpoint {p} contains no policy weights")
    if state.normalize_obs and obs_stat is None:
        raise CheckpointFormatError(
            f"portable checkpoint {p} is marked normalize_obs but has no obs_stat arrays"
        )
    if obs_stat is not None and obs_stat.dim != state.obs_dim:
        raise CheckpointFormatError(
            f"portable obs_stat dim {obs_stat.dim} != obs_dim {state.obs_dim}"
        )
    if not state.has_shared_head:
        shared_head = None
    elif not shared_head:
        raise CheckpointFormatError(
            f"portable checkpoint {p} declares a shared head but has no shared_head.* arrays"
        )
    return CheckpointBundle(
        state=state,
        policy=policy,
        shared_head=shared_head,
        critic=critic or None,
        obs_stat=obs_stat,
        source=str(meta.get("source", "")),
    )


# ---------------------------------------------------------------------------
# Phase 5B BC policy .npz (gigalearn-cuda-policy-npz)
# ---------------------------------------------------------------------------
def _decode_metadata_array(arr: Any, *, path: Path) -> Any:
    array = np.asarray(arr)
    if array.ndim == 0 and array.dtype.kind in ("S", "U"):
        raw = array.item()
        text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    elif array.dtype.kind in ("S", "U"):
        parts = array.reshape(-1).tolist()
        text = "".join(
            part.decode("utf-8") if isinstance(part, bytes) else str(part)
            for part in parts
        )
    else:
        flat = array.reshape(-1)
        if flat.size == 0:
            raise CheckpointFormatError(f"policy bundle {path} has empty metadata")
        if not np.issubdtype(flat.dtype, np.integer):
            raise CheckpointFormatError(
                f"policy bundle {path} metadata must be a uint8 JSON array"
            )
        if int(flat.min()) < 0 or int(flat.max()) > 255:
            raise CheckpointFormatError(
                f"policy bundle {path} metadata contains values outside uint8"
            )
        text = bytes(flat.astype(np.uint8).tolist()).decode("utf-8")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise CheckpointFormatError(
            f"policy bundle {path} metadata is not valid JSON: {exc}"
        ) from exc


def _normalize_bc_policy_metadata(
    meta: Mapping[str, Any], *, path: Path
) -> dict[str, Any]:
    """Map Phase 5B BC metadata keys (``layer_norm``/``shared_head``) to TrainState."""
    if not isinstance(meta, Mapping):
        raise CheckpointFormatError(f"policy bundle {path} metadata must be a JSON object")
    fmt = meta.get("format")
    if fmt != BC_POLICY_NPZ_FORMAT:
        raise CheckpointFormatError(
            f"unsupported policy npz format {fmt!r} in {path} "
            f"(expected {BC_POLICY_NPZ_FORMAT!r})"
        )
    if "version" in meta:
        version = meta["version"]
    elif "format_version" in meta:
        version = meta["format_version"]
    else:
        raise CheckpointFormatError(f"policy bundle {path} metadata is missing 'version'")
    try:
        version_int = int(version)
    except (TypeError, ValueError) as exc:
        raise CheckpointFormatError(
            f"invalid policy bundle version {version!r} in {path}"
        ) from exc
    if version_int != BC_POLICY_NPZ_VERSION:
        raise CheckpointFormatError(
            f"unsupported policy bundle version {version_int} in {path} "
            f"(expected {BC_POLICY_NPZ_VERSION})"
        )
    if "add_output_layer" in meta:
        add_output_layer = _coerce_bool(meta["add_output_layer"], "add_output_layer")
        if not add_output_layer:
            raise CheckpointFormatError(
                f"policy bundle {path} has add_output_layer=false; "
                "a runnable policy needs an output layer"
            )

    normalized: dict[str, Any] = dict(meta)
    for key in ("obs_dim", "num_actions", "activation", "policy_layer_sizes"):
        if key not in normalized:
            raise CheckpointFormatError(
                f"policy bundle {path} metadata is missing required field '{key}'"
            )
    raw_sizes = normalized["policy_layer_sizes"]
    if not isinstance(raw_sizes, (list, tuple)) or not raw_sizes:
        raise CheckpointFormatError(
            f"policy bundle {path} has invalid policy_layer_sizes: {raw_sizes!r}"
        )
    try:
        sizes = [int(v) for v in raw_sizes]
    except (TypeError, ValueError) as exc:
        raise CheckpointFormatError(
            f"policy bundle {path} has invalid policy_layer_sizes: {raw_sizes!r}"
        ) from exc
    if any(w <= 0 for w in sizes):
        raise CheckpointFormatError(
            f"policy bundle {path} has invalid policy_layer_sizes: {sizes!r}"
        )
    normalized["policy_layer_sizes"] = sizes
    if "hidden_dim" not in normalized:
        normalized["hidden_dim"] = sizes[0]
    if "layers" not in normalized:
        normalized["layers"] = len(sizes)

    def aliased_bool(canonical: str, alias: str) -> Optional[bool]:
        has_canonical = canonical in normalized
        has_alias = alias in normalized
        if has_canonical and has_alias:
            c_val = _coerce_bool(normalized[canonical], canonical)
            a_val = _coerce_bool(normalized[alias], alias)
            if c_val != a_val:
                raise CheckpointFormatError(
                    f"policy bundle {path} has conflicting '{canonical}'={c_val} "
                    f"and '{alias}'={a_val}"
                )
            return c_val
        if has_canonical:
            return _coerce_bool(normalized[canonical], canonical)
        if has_alias:
            return _coerce_bool(normalized[alias], alias)
        return None

    layer_norm = aliased_bool("add_layer_norm", "layer_norm")
    normalized["add_layer_norm"] = False if layer_norm is None else layer_norm
    if "layer_norm" in normalized:
        normalized["layer_norm"] = normalized["add_layer_norm"]

    shared = aliased_bool("has_shared_head", "shared_head")
    normalized["has_shared_head"] = False if shared is None else shared
    if "shared_head" in normalized:
        normalized["shared_head"] = normalized["has_shared_head"]

    if "shared_head_layers" not in normalized or normalized["shared_head_layers"] is None:
        normalized["shared_head_layers"] = []
    if "residual" not in normalized:
        normalized["residual"] = False
    normalized.setdefault("mode", "unknown")
    normalized.setdefault("normalize_obs", False)
    normalized.setdefault("normalize_rewards", False)
    if not normalized.get("critic_layer_sizes"):
        normalized["critic_layer_sizes"] = list(sizes)
    return normalized


def load_policy_npz_bundle(path: str | Path) -> CheckpointBundle:
    """Read a Phase 5B BC ``gigalearn-cuda-policy-npz`` bundle.

    Arrays ``policy.<key>`` / optional ``shared_head.<key>`` / optional
    ``critic.<key>`` mirror the LibTorch ``Sequential`` state-dict keys; the
    ``metadata`` uint8 JSON array is validated and mapped into a
    :class:`TrainState`.
    """
    p = Path(path)
    if not p.is_file():
        raise CheckpointFormatError(f"policy npz bundle not found: {p}")
    try:
        with np.load(p, allow_pickle=False) as npz:
            keys = list(npz.files)
            if "metadata" not in keys:
                raise CheckpointFormatError(f"policy bundle {p} has no 'metadata' entry")
            meta_obj = _decode_metadata_array(npz["metadata"], path=p)
            meta = _normalize_bc_policy_metadata(meta_obj, path=p)
            state = TrainState.from_dict(meta, raw=False)

            policy: dict[str, np.ndarray] = {}
            shared_head: dict[str, np.ndarray] = {}
            critic: dict[str, np.ndarray] = {}
            obs_values: dict[str, np.ndarray] = {}
            known_obs = ("obs_stat.means", "obs_stat.m2", "obs_stat.count")
            for key in keys:
                if key == "metadata":
                    continue
                if key in known_obs:
                    obs_values[key] = np.array(npz[key], copy=True)
                    continue
                value = np.array(npz[key], copy=True)
                if key.startswith("policy."):
                    target = policy
                    name = key[len("policy.") :]
                elif key.startswith("shared_head."):
                    target = shared_head
                    name = key[len("shared_head.") :]
                elif key.startswith("critic."):
                    target = critic
                    name = key[len("critic.") :]
                else:
                    raise CheckpointFormatError(
                        f"policy bundle {p} contains unexpected array entry '{key}'"
                    )
                if not name:
                    raise CheckpointFormatError(
                        f"policy bundle {p} has invalid array key '{key}'"
                    )
                try:
                    arr = value.astype(np.float32, copy=False)
                except (TypeError, ValueError) as exc:
                    raise CheckpointFormatError(
                        f"policy bundle {p}: array '{key}' is not numeric: {exc}"
                    ) from exc
                if not np.all(np.isfinite(arr)):
                    raise CheckpointFormatError(
                        f"policy bundle {p}: weight '{key}' contains non-finite values"
                    )
                target[name] = np.ascontiguousarray(arr, dtype=np.float32)
    except CheckpointFormatError:
        raise
    except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise CheckpointFormatError(f"failed to read policy npz bundle {p}: {exc}") from exc

    if not policy:
        raise CheckpointFormatError(f"policy npz bundle {p} contains no policy.* weights")
    if not state.has_shared_head:
        if shared_head:
            raise CheckpointFormatError(
                f"policy bundle {p} contains shared_head.* arrays but metadata "
                "shared_head=false"
            )
        shared_head_out: Optional[dict[str, np.ndarray]] = None
    else:
        if not shared_head:
            raise CheckpointFormatError(
                f"policy bundle {p} declares shared_head=true but has no "
                "shared_head.* arrays"
            )
        shared_head_out = shared_head

    obs_stat: Optional[ObsStat] = None
    if obs_values:
        if len(obs_values) != 3:
            raise CheckpointFormatError(
                f"incomplete obs_stat arrays in policy bundle {p}: {sorted(obs_values)}"
            )
        try:
            obs_stat = ObsStat(
                means=np.asarray(obs_values["obs_stat.means"], dtype=np.float64),
                m2=np.asarray(obs_values["obs_stat.m2"], dtype=np.float64),
                count=int(np.asarray(obs_values["obs_stat.count"]).item()),
            )
        except (TypeError, ValueError) as exc:
            raise CheckpointFormatError(
                f"invalid obs_stat arrays in policy bundle {p}: {exc}"
            ) from exc
    if state.normalize_obs and obs_stat is None:
        raise CheckpointFormatError(
            f"policy bundle {p} is marked normalize_obs but has no obs_stat.* arrays"
        )
    if obs_stat is not None and obs_stat.dim != state.obs_dim:
        raise CheckpointFormatError(
            f"policy bundle {p} obs_stat dim {obs_stat.dim} != obs_dim {state.obs_dim}"
        )

    return CheckpointBundle(
        state=state,
        policy=policy,
        shared_head=shared_head_out,
        critic=critic or None,
        obs_stat=obs_stat,
        source=str(p.resolve()),
    )


def load_npz_bundle(path: str | Path) -> CheckpointBundle:
    """Auto-detect a portable bridge bundle or a Phase 5B BC policy ``.npz``."""
    p = Path(path)
    if not p.is_file():
        raise CheckpointFormatError(f"checkpoint file not found: {p}")
    try:
        with np.load(p, allow_pickle=False) as npz:
            keys = set(npz.files)
    except (OSError, ValueError) as exc:
        raise CheckpointFormatError(f"not a readable .npz checkpoint: {p} ({exc})") from exc
    if "__meta__" in keys:
        return load_portable_bundle(p)
    if "metadata" in keys:
        return load_policy_npz_bundle(p)
    raise CheckpointFormatError(
        f"unrecognized .npz checkpoint {p}: expected '__meta__' (portable bridge bundle) "
        "or 'metadata' (Phase 5B BC policy bundle)"
    )
