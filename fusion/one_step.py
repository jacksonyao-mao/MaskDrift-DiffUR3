"""An isolated, explicit one-step extension of DiffUR3's released sampler.

This is a terminal-timestep epsilon extrapolation with the *existing* weights,
not a distilled or retrained one-step diffusion model.  The released rescheduler
selects t=0 for one step and indexes posterior_variance[1], so simply requesting
steps=1 is neither supported nor the intended high-noise-to-clean experiment.

Only ``make_schedule(1)`` changes.  Native conditioning, epsilon prediction,
tiling, sampling, and VAE/fidelity decoding remain in the upstream pipeline.
The patched schedule uses the original terminal marginal alpha_bar[T-1] and
returns predicted x0 in one update.  There is no final added noise.  The native
sampler may still draw an unused noise tensor, which does not change the result.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
from pathlib import Path


ADAPTER_VERSION = "terminal-eps-one-step-v1"


def schedule_arrays(betas):
    """Return the one-step coefficients, independently of Torch/device state."""
    import numpy as np

    betas = np.asarray(betas, dtype=np.float64)
    if betas.ndim != 1 or len(betas) < 2:
        raise ValueError("Expected an original diffusion beta schedule with at least two steps")
    if not np.isfinite(betas).all() or not ((betas > 0) & (betas < 1)).all():
        raise ValueError("Original betas must all be finite and strictly between zero and one")
    alpha_bar = float(np.prod(1.0 - betas))
    if not 0 < alpha_bar < 1:
        raise ValueError("Terminal alpha_bar must be finite and strictly between zero and one")
    return {
        "sqrt_recip_alphas_cumprod": np.array([alpha_bar ** -0.5]),
        "sqrt_recipm1_alphas_cumprod": np.array([(1.0 / alpha_bar - 1.0) ** 0.5]),
        "posterior_variance": np.array([0.0]),
        # Native p_sample ignores log variance; a finite sentinel avoids log(0).
        "posterior_log_variance_clipped": np.array([np.log(1e-20)]),
        "posterior_mean_coef1": np.array([1.0]),
        "posterior_mean_coef2": np.array([0.0]),
    }


def sampler_provenance(sampler_class, repo=None):
    """Check the expected sampler surface and identify the actual loaded code.

    Pass ``repo`` on the server to reject accidental imports of another package's
    ``utils.sampler``.  This records source hashes; it does not modify that code.
    """
    for name in ("make_schedule", "register", "sample", "p_sample", "_predict_xstart_from_eps"):
        if not callable(getattr(sampler_class, name, None)):
            raise TypeError(f"Incompatible sampler: missing callable {name}")
    if "num_steps" not in inspect.signature(sampler_class.make_schedule).parameters:
        raise TypeError("Incompatible sampler.make_schedule: expected num_steps argument")
    source = inspect.getsourcefile(sampler_class)
    if not source:
        raise ValueError("Cannot identify the loaded sampler's source file")
    source_path = Path(source).resolve()
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    if repo is not None:
        expected = (Path(repo).resolve() / "utils" / "sampler.py").resolve()
        if source_path != expected:
            raise ValueError(f"Wrong sampler import: expected {expected}, loaded {source_path}")
    return {
        "adapter_version": ADAPTER_VERSION,
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sampler_class": f"{sampler_class.__module__}.{sampler_class.__qualname__}",
        "sampler_source": str(source_path),
        "sampler_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "method": "terminal-timestep epsilon extrapolation with released weights",
        "one_step_distilled_or_retrained": False,
        "initial_noise": "unchanged upstream Gaussian latent; matched diffusion seed",
        "final_update": "x0 = xT/sqrt(alpha_bar_T) - sqrt(1/alpha_bar_T - 1)*epsilon_theta",
        "denoising_updates": 1,
        "network_evaluations": "one per spatial tile, when uncond=None as in DiffUR3 Pipeline",
        "condition_encoding_and_decoding": "unchanged upstream pipeline",
    }


@contextmanager
def single_step_schedule(sampler_class, *, repo=None, parameterization="eps"):
    """Temporarily enable steps=1; leave every multi-step request untouched.

    ``with single_step_schedule(SpacedSampler, repo=repo,
    parameterization=pipeline.diffusion.parameterization) as metadata: ...``

    The yielded dict gains ``schedule`` and ``one_step_schedule_calls`` as the
    pipeline runs.  Serialize it after the calls for a durable run record.  This
    context patches a class and is for a single-threaded inference worker; nested
    or simultaneous installation on the same class is rejected.
    """
    if parameterization != "eps":
        raise ValueError("One-step adapter supports epsilon-prediction checkpoints only")
    original = sampler_class.make_schedule
    if getattr(original, "_cs302_one_step_adapter", False):
        raise RuntimeError("One-step adapter is already installed on this sampler class")
    metadata = sampler_provenance(sampler_class, repo)
    metadata.update(parameterization=parameterization, one_step_schedule_calls=0)

    def make_schedule(self, num_steps):
        if num_steps != 1:
            return original(self, num_steps)
        import numpy as np

        betas = np.asarray(self.original_betas, dtype=np.float64)
        arrays = schedule_arrays(betas)
        if self.num_timesteps != len(betas):
            raise ValueError("Sampler num_timesteps does not match original_betas")
        alpha_bar = float(np.prod(1.0 - betas))
        # Required by native sample(): one reverse update, at original t=T-1.
        self.timesteps = np.array([len(betas) - 1], dtype=np.int32)
        for name, value in arrays.items():
            self.register(name, value)
        observed = {
            "original_training_timesteps": len(betas),
            "selected_original_timesteps": [len(betas) - 1],
            "terminal_alpha_bar": alpha_bar,
            "terminal_noise_std": float(np.sqrt(1.0 - alpha_bar)),
            "original_betas_sha256_float64": hashlib.sha256(betas.tobytes()).hexdigest(),
            "posterior_variance": 0.0,
            "log_variance_sentinel": float(np.log(1e-20)),
        }
        if metadata.get("schedule", observed) != observed:
            raise ValueError("The original beta schedule changed during the one-step run")
        metadata["schedule"] = observed
        metadata["one_step_schedule_calls"] += 1

    make_schedule._cs302_one_step_adapter = True
    sampler_class.make_schedule = make_schedule
    try:
        yield metadata
    finally:
        sampler_class.make_schedule = original
