"""GigaLearn-CUDA MLP policy loader and NumPy inference.

Architecture matches ``Model`` in ``GigaLearn-CUDA/src/models.cpp``:

``Sequential(Linear(in, h0) -> [LayerNorm(h0)] -> activation -> ... -> Linear(last, out))``

with ``LayerNorm`` eps ``1e-5`` (PyTorch default), ``LeakyReLU`` negative
slope ``0.01`` (PyTorch default), activations ``tanh``, ``relu``,
``leaky_relu``, ``sigmoid``, ``silu`` and ``gelu`` (exact erf formulation), and
the TorchScript ``Sequential`` module indices stored in state-dict keys (for a
2-layer LayerNorm checkpoint: ``0.*`` Linear, ``1.*`` LayerNorm, ``3.*`` Linear,
``4.*`` LayerNorm, ``6.*`` output Linear; activations occupy the skipped
indices).

With ``residual=true`` (Phase 5A ``--residual``), any hidden layer after the
first whose input width equals its output width is a ``ResidualBlock``:
``y = x + Act(LayerNorm?(Linear(x)))``.  Its state-dict keys are
``<idx>.linear.weight/bias`` and optional ``<idx>.layer_norm.weight/bias``; it
consumes a single ``Sequential`` index.  Layers with different input/output
width stay plain ``Linear -> [LayerNorm] -> activation`` modules.

Optional ``shared_head`` (``has_shared_head`` in ``TRAIN_STATE.json``) is a
backbone MLP without output layer placed before the policy and critic heads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .actions import ACTIONS, select_action
from .checkpoint import (
    VALID_ACTIVATIONS,
    CheckpointBundle,
    CheckpointFormatError,
    ObsStat,
    load_npz_bundle,
    load_policy_npz_bundle,
    load_raw_bundle,
    save_portable_bundle,
)
from .constants import NUM_DISCRETE_ACTIONS, cars_per_env_from_obs_dim

__all__ = ["MLP", "Policy", "PolicyLoadError"]

_LAYERNORM_EPS = 1e-5
_LEAKY_RELU_SLOPE = 0.01
_INV_SQRT2 = 0.70710678118654752440
# Abramowitz & Stegun 7.1.26 erf approximation (max abs error <= 1.5e-7).
_ERF_P = 0.3275911
_ERF_COEFFS = (
    0.254829592,
    -0.284496736,
    1.421413741,
    -1.453152027,
    1.061405429,
)


class PolicyLoadError(CheckpointFormatError):
    """Raised when a checkpoint cannot be turned into a runnable policy."""


def _sigmoid64(x64: np.ndarray) -> np.ndarray:
    # Numerically stable sigmoid in float64.
    out = np.empty_like(x64)
    pos = x64 >= 0.0
    out[pos] = 1.0 / (1.0 + np.exp(-x64[pos]))
    exp_x = np.exp(x64[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def _erf64(x64: np.ndarray) -> np.ndarray:
    """Vectorized erf matching ``torch.erf`` / ``math.erf`` to <= 1.5e-7."""
    z = np.abs(x64)
    t = 1.0 / (1.0 + _ERF_P * z)
    poly = _ERF_COEFFS[4]
    for coeff in (_ERF_COEFFS[3], _ERF_COEFFS[2], _ERF_COEFFS[1], _ERF_COEFFS[0]):
        poly = poly * t + coeff
    erf_abs = 1.0 - poly * t * np.exp(-(z * z))
    return np.copysign(erf_abs, x64)


def _apply_activation(x: np.ndarray, activation: str) -> np.ndarray:
    if activation == "tanh":
        return np.tanh(x).astype(np.float32, copy=False)
    if activation == "relu":
        return np.maximum(x, np.float32(0.0)).astype(np.float32, copy=False)
    if activation == "leaky_relu":
        return np.where(x > 0.0, x, x * np.float32(_LEAKY_RELU_SLOPE)).astype(
            np.float32, copy=False
        )
    if activation == "sigmoid":
        return _sigmoid64(x.astype(np.float64)).astype(np.float32)
    if activation == "silu":
        x64 = x.astype(np.float64)
        return (x64 * _sigmoid64(x64)).astype(np.float32)
    if activation == "gelu":
        # GigaLearn uses torch::nn::GELU() default (exact erf formulation).
        x64 = x.astype(np.float64)
        out = 0.5 * x64 * (1.0 + _erf64(x64 * _INV_SQRT2))
        return out.astype(np.float32)
    raise PolicyLoadError(f"unsupported activation '{activation}'")


class _Linear:
    __slots__ = ("weight_t", "bias", "in_features", "out_features")

    def __init__(self, weight: np.ndarray, bias: np.ndarray) -> None:
        self.weight_t = np.ascontiguousarray(weight.T, dtype=np.float32)
        self.bias = np.ascontiguousarray(bias, dtype=np.float32)
        self.out_features = int(weight.shape[0])
        self.in_features = int(weight.shape[1])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x @ self.weight_t + self.bias).astype(np.float32, copy=False)


class _LayerNorm:
    __slots__ = ("weight", "bias")

    def __init__(self, weight: np.ndarray, bias: np.ndarray) -> None:
        self.weight = np.ascontiguousarray(weight, dtype=np.float32)
        self.bias = np.ascontiguousarray(bias, dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        x64 = x.astype(np.float64)
        mean = x64.mean(axis=-1, keepdims=True)
        centered = x64 - mean
        var = (centered * centered).mean(axis=-1, keepdims=True)
        normed = (centered / np.sqrt(var + _LAYERNORM_EPS)).astype(np.float32)
        return (normed * self.weight + self.bias).astype(np.float32, copy=False)


class _ResidualBlock:
    """``y = x + Act(LayerNorm?(Linear(x)))`` (``ResidualBlockImpl`` parity)."""

    __slots__ = ("linear", "layer_norm", "activation")

    def __init__(
        self, linear: _Linear, layer_norm: Optional[_LayerNorm], activation: str
    ) -> None:
        self.linear = linear
        self.layer_norm = layer_norm
        self.activation = activation

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = self.linear(x)
        if self.layer_norm is not None:
            out = self.layer_norm(out)
        out = _apply_activation(out, self.activation)
        return (x + out).astype(np.float32, copy=False)


class MLP:
    """Sequential MLP matching a GigaLearn-CUDA ``Model::seq_``."""

    def __init__(
        self,
        ops: Sequence[Callable[[np.ndarray], np.ndarray]],
        *,
        input_dim: int,
        output_dim: int,
        layer_sizes: Sequence[int],
        activation: str,
        add_layer_norm: bool,
        add_output_layer: bool,
        state_dict: dict[str, np.ndarray],
        residual: bool = False,
    ) -> None:
        self._ops = list(ops)
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.layer_sizes = list(layer_sizes)
        self.activation = activation
        self.add_layer_norm = bool(add_layer_norm)
        self.add_output_layer = bool(add_output_layer)
        self.residual = bool(residual)
        self.state_dict = state_dict

    def forward(self, x: Any) -> np.ndarray:
        arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 0 or arr.shape[-1] != self.input_dim:
            raise ValueError(
                f"MLP expected last dimension {self.input_dim}, got array shape {arr.shape}"
            )
        y = arr
        for op in self._ops:
            y = op(y)
        return y.astype(np.float32, copy=False)

    __call__ = forward

    def __repr__(self) -> str:
        return (
            f"MLP(input={self.input_dim}, output={self.output_dim}, "
            f"layers={self.layer_sizes}, activation={self.activation!r}, "
            f"layer_norm={self.add_layer_norm}, residual={self.residual})"
        )

    @classmethod
    def from_state_dict(
        cls,
        state_dict: dict[str, np.ndarray],
        *,
        input_dim: int,
        layer_sizes: Sequence[int],
        output_dim: Optional[int] = None,
        activation: str,
        add_layer_norm: bool,
        add_output_layer: bool = True,
        residual: bool = False,
        name: str = "model",
    ) -> "MLP":
        if input_dim <= 0:
            raise PolicyLoadError(f"{name}: input_dim must be > 0, got {input_dim}")
        if activation not in VALID_ACTIVATIONS:
            raise PolicyLoadError(
                f"{name}: unsupported activation '{activation}' "
                f"(expected one of {VALID_ACTIVATIONS})"
            )
        widths = [int(w) for w in layer_sizes]
        if not widths or any(w <= 0 for w in widths):
            raise PolicyLoadError(f"{name}: invalid layer_sizes {widths!r}")
        if add_output_layer:
            if output_dim is None or int(output_dim) <= 0:
                raise PolicyLoadError(f"{name}: output_dim must be > 0, got {output_dim!r}")
            final_out = int(output_dim)
        else:
            final_out = widths[-1]

        used: set[str] = set()
        ops: list[Callable[[np.ndarray], np.ndarray]] = []
        saved: dict[str, np.ndarray] = {}

        def take_param(module_idx: int, attr: str, expected_shape: tuple[int, ...]) -> np.ndarray:
            key = f"{module_idx}.{attr}"
            if key not in state_dict:
                raise PolicyLoadError(
                    f"{name}: missing parameter '{key}' (available: {sorted(state_dict)})"
                )
            arr = np.asarray(state_dict[key], dtype=np.float32)
            if arr.shape != expected_shape:
                raise PolicyLoadError(
                    f"{name}: parameter '{key}' has shape {arr.shape}, "
                    f"expected {expected_shape} from TRAIN_STATE metadata"
                )
            used.add(key)
            saved[key] = arr
            return np.ascontiguousarray(arr)

        def add_linear(module_idx: int, out_features: int, in_features: int) -> None:
            weight = take_param(module_idx, "weight", (out_features, in_features))
            bias = take_param(module_idx, "bias", (out_features,))
            ops.append(_Linear(weight, bias))

        idx = 0
        prev_width = input_dim
        for layer_idx, width in enumerate(widths):
            use_skip = bool(residual) and layer_idx > 0 and prev_width == width
            if use_skip:
                weight = take_param(idx, "linear.weight", (width, prev_width))
                bias = take_param(idx, "linear.bias", (width,))
                layer_norm: Optional[_LayerNorm] = None
                if add_layer_norm:
                    ln_weight = take_param(idx, "layer_norm.weight", (width,))
                    ln_bias = take_param(idx, "layer_norm.bias", (width,))
                    layer_norm = _LayerNorm(ln_weight, ln_bias)
                ops.append(_ResidualBlock(_Linear(weight, bias), layer_norm, activation))
                idx += 1
            else:
                add_linear(idx, width, prev_width)
                idx += 1
                if add_layer_norm:
                    ln_weight = take_param(idx, "weight", (width,))
                    ln_bias = take_param(idx, "bias", (width,))
                    ops.append(_LayerNorm(ln_weight, ln_bias))
                    idx += 1
                ops.append(lambda arr, _act=activation: _apply_activation(arr, _act))
                idx += 1
            prev_width = width
        if add_output_layer:
            add_linear(idx, final_out, prev_width)
            idx += 1

        extra = sorted(set(state_dict) - used)
        if extra:
            raise PolicyLoadError(
                f"{name}: unexpected extra parameters in checkpoint for "
                f"layer_sizes={widths}, add_layer_norm={add_layer_norm}, "
                f"residual={bool(residual)}, add_output_layer={add_output_layer}: {extra}"
            )
        return cls(
            ops,
            input_dim=input_dim,
            output_dim=final_out,
            layer_sizes=widths,
            activation=activation,
            add_layer_norm=add_layer_norm,
            add_output_layer=add_output_layer,
            state_dict=saved,
            residual=residual,
        )


class Policy:
    """Loaded GigaLearn-CUDA discrete policy (optionally with shared head/critic)."""

    def __init__(
        self,
        *,
        state: Any,
        policy_mlp: MLP,
        shared_head: Optional[MLP],
        critic_mlp: Optional[MLP],
        obs_stat: Optional[ObsStat],
        source: str,
        bundle: CheckpointBundle,
    ) -> None:
        self.state = state
        self.policy_mlp = policy_mlp
        self.shared_head = shared_head
        self.critic_mlp = critic_mlp
        self.obs_stat = obs_stat
        self.source = source
        self._bundle = bundle

    # -- metadata -----------------------------------------------------------
    @property
    def obs_dim(self) -> int:
        return int(self.state.obs_dim)

    @property
    def num_actions(self) -> int:
        return int(self.state.num_actions)

    @property
    def cars_per_env(self) -> int:
        return cars_per_env_from_obs_dim(self.obs_dim)

    @property
    def uses_obs_normalization(self) -> bool:
        return bool(self.state.normalize_obs)

    @property
    def residual(self) -> bool:
        return bool(self.state.residual)

    @property
    def metadata(self) -> dict[str, Any]:
        """Device-independent metadata (``TrainState.to_dict()``)."""
        return self.state.to_dict()

    def describe(self) -> str:
        st = self.state
        norm = "on" if st.normalize_obs else "off"
        head = f" shared={st.shared_head_layers}" if st.has_shared_head else ""
        return (
            f"Policy(obs_dim={st.obs_dim}, actions={st.num_actions}, mode={st.mode}, "
            f"layers={st.policy_layer_sizes}, activation={st.activation}, "
            f"layer_norm={st.add_layer_norm}, residual={st.residual}{head}, obs_norm={norm}, "
            f"update={st.update}, steps={st.global_steps}, source={self.source!r})"
        )

    # -- inference ----------------------------------------------------------
    def apply_obs_normalization(self, obs: Any) -> np.ndarray:
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim == 0 or arr.shape[-1] != self.obs_dim:
            raise ValueError(
                f"observation last dimension {arr.shape[-1] if arr.ndim else 'scalar'} "
                f"!= policy obs_dim {self.obs_dim}"
            )
        if self.state.normalize_obs:
            if self.obs_stat is None:
                raise PolicyLoadError(
                    "checkpoint requires --normalize-obs statistics but OBS_STAT is missing"
                )
            return self.obs_stat.normalize(arr)
        return arr

    def logits(self, obs: Any, *, normalize: bool = True) -> np.ndarray:
        """Compute raw policy logits for ``obs`` of shape ``[obs_dim]`` or ``[B, obs_dim]``."""
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim == 0 or arr.shape[-1] != self.obs_dim:
            raise ValueError(
                f"observation last dimension {arr.shape[-1] if arr.ndim else 'scalar'} "
                f"!= policy obs_dim {self.obs_dim}"
            )
        x = self.apply_obs_normalization(arr) if normalize else arr
        if self.shared_head is not None:
            x = self.shared_head.forward(x)
        return self.policy_mlp.forward(x)

    def act(
        self,
        obs: Any,
        action_mask: Optional[Sequence[bool] | np.ndarray] = None,
        *,
        deterministic: bool = True,
        temperature: float = 1.0,
        rng: Optional[np.random.Generator] = None,
        normalize: bool = True,
    ) -> int:
        """Select a discrete action (0..89) for a single observation."""
        z = self.logits(obs, normalize=normalize)
        if z.ndim != 1:
            raise ValueError(f"act() expects a single observation, got logits shape {z.shape}")
        return select_action(
            z,
            action_mask,
            deterministic=deterministic,
            temperature=temperature,
            rng=rng,
        )

    def action_probabilities(
        self,
        obs: Any,
        action_mask: Optional[Sequence[bool] | np.ndarray] = None,
        *,
        temperature: float = 1.0,
        normalize: bool = True,
    ) -> np.ndarray:
        """Masked softmax probabilities for one observation (float64)."""
        z = self.logits(obs, normalize=normalize)
        if z.ndim != 1:
            raise ValueError("action_probabilities() expects a single observation")
        if not np.isfinite(temperature) or temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0, got {temperature}")
        scaled = z.astype(np.float64) / float(temperature)
        if action_mask is not None:
            mask = np.asarray(action_mask, dtype=bool).reshape(-1)
            if mask.shape != scaled.shape:
                raise ValueError(
                    f"action_mask shape {mask.shape} != logits shape {scaled.shape}"
                )
            scaled = np.where(mask, scaled, -1e9)
        shifted = scaled - float(np.max(scaled))
        exps = np.exp(shifted)
        return exps / exps.sum()

    # -- constructors -------------------------------------------------------
    @classmethod
    def from_bundle(cls, bundle: CheckpointBundle) -> "Policy":
        state = bundle.state
        state.validate()
        if int(state.num_actions) != NUM_DISCRETE_ACTIONS:
            raise PolicyLoadError(
                f"only the canonical {NUM_DISCRETE_ACTIONS}-action table is supported, "
                f"checkpoint has num_actions={state.num_actions}"
            )
        # Validates obs_dim against supported DefaultObs modes.
        cars_per_env_from_obs_dim(state.obs_dim)

        head_dim = int(state.obs_dim)
        shared_mlp: Optional[MLP] = None
        if state.has_shared_head:
            if bundle.shared_head is None:
                raise PolicyLoadError(
                    "checkpoint declares a shared head but shared head weights are missing"
                )
            shared_mlp = MLP.from_state_dict(
                bundle.shared_head,
                input_dim=int(state.obs_dim),
                layer_sizes=state.shared_head_layers,
                output_dim=None,
                activation=state.activation,
                add_layer_norm=state.add_layer_norm,
                add_output_layer=False,
                residual=state.residual,
                name="shared_head",
            )
            head_dim = int(state.shared_head_layers[-1])
        elif bundle.shared_head is not None:
            raise PolicyLoadError(
                "shared head weights were provided but metadata has_shared_head is false"
            )

        policy_mlp = MLP.from_state_dict(
            bundle.policy,
            input_dim=head_dim,
            layer_sizes=state.policy_layer_sizes,
            output_dim=int(state.num_actions),
            activation=state.activation,
            add_layer_norm=state.add_layer_norm,
            add_output_layer=True,
            residual=state.residual,
            name="policy",
        )

        critic_mlp: Optional[MLP] = None
        if bundle.critic is not None:
            critic_layers = state.critic_layer_sizes or list(state.policy_layer_sizes)
            critic_mlp = MLP.from_state_dict(
                bundle.critic,
                input_dim=head_dim,
                layer_sizes=critic_layers,
                output_dim=1,
                activation=state.activation,
                add_layer_norm=state.add_layer_norm,
                add_output_layer=True,
                residual=state.residual,
                name="critic",
            )

        obs_stat: Optional[ObsStat] = None
        if state.normalize_obs:
            if bundle.obs_stat is None:
                raise PolicyLoadError(
                    "checkpoint was trained with --normalize-obs but OBS_STAT is missing"
                )
            if bundle.obs_stat.dim != int(state.obs_dim):
                raise PolicyLoadError(
                    f"OBS_STAT dim {bundle.obs_stat.dim} != obs_dim {state.obs_dim}"
                )
            obs_stat = bundle.obs_stat
        elif bundle.obs_stat is not None and bundle.obs_stat.dim != int(state.obs_dim):
            raise PolicyLoadError(
                f"OBS_STAT dim {bundle.obs_stat.dim} != obs_dim {state.obs_dim}"
            )

        return cls(
            state=state,
            policy_mlp=policy_mlp,
            shared_head=shared_mlp,
            critic_mlp=critic_mlp,
            obs_stat=obs_stat,
            source=bundle.source,
            bundle=bundle,
        )

    @classmethod
    def from_raw_checkpoint(
        cls, ckpt_dir: str | Path, *, include_critic: bool = False
    ) -> "Policy":
        """Load directly from a GigaLearn-CUDA checkpoint directory."""
        return cls.from_bundle(load_raw_bundle(ckpt_dir, include_critic=include_critic))

    @classmethod
    def from_portable(cls, npz_path: str | Path) -> "Policy":
        """Load from a portable bridge ``.npz`` or a Phase 5B BC policy ``.npz``."""
        return cls.from_bundle(load_npz_bundle(npz_path))

    @classmethod
    def from_policy_npz(cls, npz_path: str | Path) -> "Policy":
        """Load from a Phase 5B BC ``gigalearn-cuda-policy-npz`` bundle."""
        return cls.from_bundle(load_policy_npz_bundle(npz_path))

    @classmethod
    def load(cls, path: str | Path) -> "Policy":
        """Auto-detect raw checkpoint dir, portable ``.npz`` or BC policy ``.npz``."""
        p = Path(path)
        if p.is_dir():
            return cls.from_raw_checkpoint(p)
        if p.is_file() and p.suffix.lower() == ".npz":
            return cls.from_portable(p)
        if p.is_file():
            raise PolicyLoadError(
                f"unsupported checkpoint path {p}: expected a GigaLearn-CUDA checkpoint "
                "directory or an exported .npz file"
            )
        raise PolicyLoadError(f"checkpoint path does not exist: {p}")

    def save_portable(self, out_path: str | Path) -> dict[str, Any]:
        """Write the currently loaded bundle to a portable ``.npz``."""
        return save_portable_bundle(self._bundle, out_path)
