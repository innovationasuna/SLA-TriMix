from collections.abc import Sequence
import logging
import pathlib
import time
from typing import Any, TypeAlias

import flax
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from openpi_client import base_policy as _base_policy
import torch
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.models import model as _model
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

BasePolicy: TypeAlias = _base_policy.BasePolicy


class Policy(BasePolicy):
    def __init__(
        self,
        model: _model.BaseModel,
        *,
        rng: at.KeyArrayLike | None = None,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        pytorch_device: str = "cpu",
        is_pytorch: bool = False,
    ):
        """Initialize the Policy.

        Args:
            model: The model to use for action sampling.
            rng: Random number generator key for JAX models. Ignored for PyTorch models.
            transforms: Input data transformations to apply before inference.
            output_transforms: Output data transformations to apply after inference.
            sample_kwargs: Additional keyword arguments to pass to model.sample_actions.
            metadata: Additional metadata to store with the policy.
            pytorch_device: Device to use for PyTorch models (e.g., "cpu", "cuda:0").
                          Only relevant when is_pytorch=True.
            is_pytorch: Whether the model is a PyTorch model. If False, assumes JAX model.
        """
        self._model = model
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}
        self._is_pytorch_model = is_pytorch
        self._pytorch_device = pytorch_device
        # RTC: per-dimension range of the action normalization. Dimensions whose range is ~0 (e.g. an arm that is
        # constant in the training data) explode when normalized (x / (range + 1e-6)), so they are not guided.
        self._rtc_action_range = None
        for t in transforms:
            if isinstance(t, _transforms.Normalize) and t.norm_stats and "actions" in t.norm_stats:
                st = t.norm_stats["actions"]
                span = (st.q99 - st.q01) if (t.use_quantiles and st.q01 is not None) else st.std
                self._rtc_action_range = np.asarray(span, dtype=np.float64)

        if self._is_pytorch_model:
            self._model = self._model.to(pytorch_device)
            self._model.eval()
            self._sample_actions = model.sample_actions
        else:
            # JAX model setup
            self._sample_actions = nnx_utils.module_jit(model.sample_actions)
            self._rng = rng or jax.random.key(0)

    @override
    def infer(self, obs: dict, *, noise: np.ndarray | None = None, rtc: dict | None = None) -> dict:  # type: ignore[misc]
        """rtc: optional real-time chunking request from `openpi.policies.rtc.RTCChunker.request`
        ({"prev_actions": (H, A) absolute actions in the policy's output units, "time_weights": (H,),
        "max_guidance_weight": float}), or a SimpleRTC request from `openpi.policies.rtc.simple_rtc_request`
        ({"mode": "simple", "prev_actions": ..., "time_weights": ...}). JAX models only; None means plain sampling
        (original behaviour)."""
        # Make a copy since transformations may modify the inputs in place.
        inputs = jax.tree.map(lambda x: x, obs)
        if rtc is not None:
            if self._is_pytorch_model:
                raise NotImplementedError("RTC is only implemented for the JAX model")
            # Put the previous chunk through the same input transforms as training targets (delta w.r.t. the
            # current state, normalization, padding), so it lands in the model's action space.
            inputs["actions"] = np.asarray(rtc["prev_actions"], dtype=np.float32)
        inputs = self._input_transform(inputs)
        rtc_prev_model = inputs.pop("actions", None) if rtc is not None else None
        if not self._is_pytorch_model:
            # Make a batch and convert to jax.Array.
            inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
            self._rng, sample_rng_or_pytorch_device = jax.random.split(self._rng)
        else:
            # Convert inputs to PyTorch tensors and move to correct device
            inputs = jax.tree.map(lambda x: torch.from_numpy(np.array(x)).to(self._pytorch_device)[None, ...], inputs)
            sample_rng_or_pytorch_device = self._pytorch_device

        # Prepare kwargs for sample_actions
        sample_kwargs = dict(self._sample_kwargs)
        if noise is not None:
            noise = torch.from_numpy(noise).to(self._pytorch_device) if self._is_pytorch_model else jnp.asarray(noise)

            if noise.ndim == 2:  # If noise is (action_horizon, action_dim), add batch dimension
                noise = noise[None, ...]  # Make it (1, action_horizon, action_dim)
            sample_kwargs["noise"] = noise

        if rtc_prev_model is not None:
            prev = np.asarray(rtc_prev_model, dtype=np.float32)  # (H, model_action_dim)
            simple = rtc.get("mode", "guided") == "simple"
            n_real = np.asarray(rtc["prev_actions"]).shape[-1]
            weights = np.zeros_like(prev)
            # time weights on the real action dims only; padded dims and degenerate dims are not guided
            dim_ok = np.ones(n_real, dtype=np.float32)
            if self._rtc_action_range is not None:
                r = self._rtc_action_range[:n_real]
                dim_ok[: len(r)] = (r > 1e-4).astype(np.float32)
            weights[:, :n_real] = np.asarray(rtc["time_weights"], dtype=np.float32)[:, None] * dim_ok[None, :]
            if simple:
                # SimpleRTC: mix the clean-chunk estimate with the previous chunk (see `Pi0.sample_actions`)
                sample_kwargs["simple_prev_actions"] = jnp.asarray(prev)[np.newaxis, ...]
                sample_kwargs["simple_weights"] = jnp.asarray(weights)[np.newaxis, ...]
            else:
                sample_kwargs["rtc_prev_actions"] = jnp.asarray(prev)[np.newaxis, ...]
                sample_kwargs["rtc_weights"] = jnp.asarray(weights)[np.newaxis, ...]
                sample_kwargs["rtc_max_guidance_weight"] = jnp.float32(rtc.get("max_guidance_weight", 5.0))

        observation = _model.Observation.from_dict(inputs)
        start_time = time.monotonic()
        outputs = {
            "state": inputs["state"],
            "actions": self._sample_actions(sample_rng_or_pytorch_device, observation, **sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        if self._is_pytorch_model:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...].detach().cpu()), outputs)
        else:
            outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)

        outputs = self._output_transform(outputs)
        outputs["policy_timing"] = {
            "infer_ms": model_time * 1000,
        }
        return outputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata


class PolicyRecorder(_base_policy.BasePolicy):
    """Records the policy's behavior to disk."""

    def __init__(self, policy: _base_policy.BasePolicy, record_dir: str):
        self._policy = policy

        logging.info(f"Dumping policy records to: {record_dir}")
        self._record_dir = pathlib.Path(record_dir)
        self._record_dir.mkdir(parents=True, exist_ok=True)
        self._record_step = 0

    @override
    def infer(self, obs: dict) -> dict:  # type: ignore[misc]
        results = self._policy.infer(obs)

        data = {"inputs": obs, "outputs": results}
        data = flax.traverse_util.flatten_dict(data, sep="/")

        output_path = self._record_dir / f"step_{self._record_step}"
        self._record_step += 1

        np.save(output_path, np.asarray(data))
        return results
