"""SimpleRTC for SLA inference (runs in the SLA venv; HoloBrain-0, section 3.4).

Each new chunk is blended with what is left of the previous chunk during denoising: at every flow step the clean-action
estimate a_hat = x_t - t * v is mixed with the previous chunk, a_mix = w * prev + (1 - w) * a_hat, and the velocity is
recomputed from it, v' = (x_t - a_mix) / t, so the last step returns a_mix. The weight w is 1 for the first `delay`
steps and then falls to 0 over `window` steps, so the new chunk starts where the previous one
was heading and the joint commands do not jump at chunk boundaries.

Everything runs inside one inference call: no thread, nothing overlaps with execution.

The SLA source in src/ is not modified: install() wraps openpi.models.pi0.Pi0.sample_actions before the policy is
built. Without a previous chunk (first chunk of an episode) it calls the original sample_actions,
so the output is unchanged. The previous chunk goes through the policy's own input transforms (joint deltas,
normalization, padding) like a training label, so it is blended in the model's action space.

Ported unchanged in behaviour from the real-robot deployment, where it was used with the same SLA source.
"""

from typing import Literal

import numpy as np

SimpleDecay = Literal["linear", "quadratic", "exp"]


def simple_rtc_weights(delay, window, total, valid, decay="linear"):
    """Per-step weight of the previous chunk: 1 for t <= delay, then down to 0 over `window` steps; 0 past `valid`."""
    t = np.arange(1, total + 1, dtype=np.float64)
    d, length = int(delay), max(int(window), 1)
    rho = np.where(t <= d, 1.0, np.clip(1.0 - (t - d) / length, 0.0, 1.0))
    if decay == "linear":
        w = rho
    elif decay == "quadratic":
        w = rho**2
    elif decay == "exp":
        w = rho * np.expm1(rho) / (np.e - 1)
    else:
        raise ValueError(f"Invalid decay: {decay}")
    return np.where(t <= valid, w, 0.0)


def simple_rtc_request(prev_rest, horizon, delay, window, decay="linear"):
    """prev_rest: the unexecuted rest of the previous chunk (row 0 = same time as the new chunk's first action), in the
    policy's output units. Returns the request for infer(), or None when there is nothing to blend with."""
    prev_rest = np.asarray(prev_rest, dtype=np.float64)
    valid = min(len(prev_rest), int(horizon))
    if valid <= 0:
        return None
    prev = np.concatenate(
        [prev_rest[:valid], np.repeat(prev_rest[valid - 1 : valid], int(horizon) - valid, axis=0)], axis=0
    )
    return {
        "prev_actions": prev.astype(np.float32),
        "time_weights": simple_rtc_weights(delay, window, horizon, valid, decay).astype(np.float32),
    }


def _sample_actions(self, rng, observation, *, num_steps=10, noise=None, simple_prev_actions=None, simple_weights=None):
    """Pi0.sample_actions with SimpleRTC; without simple_prev_actions it is the original method."""
    if simple_prev_actions is None:
        return self._sla_orig_sample_actions(rng, observation, num_steps=num_steps, noise=noise)
    import einops
    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model
    from openpi.models.pi0 import make_attn_mask

    observation = _model.preprocess_observation(None, observation, train=False)
    # openpi convention: t = 1 is noise, t = 0 the target distribution.
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    def velocity(x_t, time):
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        prefix_attn = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        full_attn_mask = jnp.concatenate([prefix_attn, suffix_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1
        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        assert prefix_out is None
        return self.action_out_proj(suffix_out[:, -self.action_horizon :])

    def step(carry):
        x_t, time = carry
        v = velocity(x_t, time)
        a_hat = x_t - time * v
        a_mix = simple_weights * simple_prev_actions + (1.0 - simple_weights) * a_hat
        v_t = (x_t - a_mix) / time
        return x_t + dt * v_t, time + dt

    def cond(carry):
        _, time = carry
        return time >= -dt / 2

    x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
    return x_0


def install():
    """Call before the policy is built: wrap Pi0.sample_actions with the SimpleRTC version."""
    from openpi.models import pi0

    if getattr(pi0.Pi0, "_sla_simple_rtc_installed", False):
        return
    pi0.Pi0._sla_orig_sample_actions = pi0.Pi0.sample_actions
    pi0.Pi0.sample_actions = _sample_actions
    pi0.Pi0._sla_simple_rtc_installed = True


def _action_span(policy):
    """Normalization span of each action dimension; dimensions that never move in training (span ~ 0) are not blended,
    their normalized values would blow up."""
    from openpi import transforms as _transforms

    span = None
    for t in getattr(policy._input_transform, "transforms", ()):
        if isinstance(t, _transforms.Normalize) and t.norm_stats and "actions" in t.norm_stats:
            st = t.norm_stats["actions"]
            s = (st.q99 - st.q01) if (t.use_quantiles and st.q01 is not None) else st.std
            s = np.asarray(s, dtype=np.float64)
            span = s.min(axis=0) if s.ndim == 2 else s
    return span


def infer(policy, obs, simple=None, action_key="joint_actions"):
    """policy.infer(obs), blended with the previous chunk when `simple` (from simple_rtc_request) is given."""
    if simple is None:
        return policy.infer(obs)
    import time

    import jax
    import jax.numpy as jnp
    from openpi.models import model as _model

    inputs = jax.tree.map(lambda x: x, obs)
    # The previous chunk goes through the same input transforms as a training label.
    inputs[action_key] = np.asarray(simple["prev_actions"], dtype=np.float32)
    inputs = policy._input_transform(inputs)
    prev_model = inputs.pop("actions", None)
    if prev_model is None:
        raise RuntimeError(f"input transforms did not turn '{action_key}' into 'actions'")
    inputs = jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
    policy._rng, sample_rng = jax.random.split(policy._rng)

    prev = np.asarray(prev_model, dtype=np.float32)
    n_real = np.asarray(simple["prev_actions"]).shape[-1]
    dim_ok = np.ones(n_real, dtype=np.float32)
    if not hasattr(policy, "_simple_rtc_span"):
        policy._simple_rtc_span = _action_span(policy)
    if policy._simple_rtc_span is not None:
        span = policy._simple_rtc_span[:n_real]
        dim_ok[: len(span)] = (span > 1e-4).astype(np.float32)
    weights = np.zeros_like(prev)
    weights[:, :n_real] = np.asarray(simple["time_weights"], dtype=np.float32)[:, None] * dim_ok[None, :]

    sample_kwargs = dict(policy._sample_kwargs)
    sample_kwargs["simple_prev_actions"] = jnp.asarray(prev)[np.newaxis, ...]
    sample_kwargs["simple_weights"] = jnp.asarray(weights)[np.newaxis, ...]
    observation = _model.Observation.from_dict(inputs)
    start_time = time.monotonic()
    outputs = {"state": inputs["state"], "actions": policy._sample_actions(sample_rng, observation, **sample_kwargs)}
    model_time = time.monotonic() - start_time
    outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)
    outputs = policy._output_transform(outputs)
    outputs["policy_timing"] = {"infer_ms": model_time * 1000}
    return outputs
