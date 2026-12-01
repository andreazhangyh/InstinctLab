"""Strict checkpoint auditing for an explicitly requested total resume budget.

This module does not import Isaac Sim. Existing train.py behavior is unchanged
unless --total_iterations is supplied. Periodic Instinct checkpoints are written
after their labelled update, while the final checkpoint labels the next update;
the saved Adam counters distinguish those boundaries without repeating an update.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import torch


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        tmp = stream.name
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(tmp, path)


def _equal_finite(actual, expected, path, counters):
    """Compare actual post-load state, including every optimizer tensor/setting."""
    if torch.is_tensor(expected):
        if not torch.is_tensor(actual) or actual.shape != expected.shape or actual.dtype != expected.dtype:
            raise ValueError(f"state tensor shape/dtype mismatch: {path}")
        actual_cpu = actual.detach().cpu()
        if not bool(torch.isfinite(expected).all()) or not bool(torch.isfinite(actual_cpu).all()):
            raise ValueError(f"nonfinite state tensor: {path}")
        if not torch.equal(actual_cpu, expected):
            raise ValueError(f"state tensor differs from source: {path}")
        counters["tensors"] += 1
        counters["tensor_elements"] += expected.numel()
    elif isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f"state dictionary keys mismatch: {path}")
        for key, value in expected.items():
            _equal_finite(actual[key], value, f"{path}.{key}", counters)
    elif isinstance(expected, (tuple, list)):
        if not isinstance(actual, type(expected)) or len(actual) != len(expected):
            raise ValueError(f"state sequence mismatch: {path}")
        for index, value in enumerate(expected):
            _equal_finite(actual[index], value, f"{path}[{index}]", counters)
    else:
        if isinstance(expected, float) and (not math.isfinite(expected) or not math.isfinite(actual)):
            raise ValueError(f"nonfinite state scalar: {path}")
        if actual != expected:
            raise ValueError(f"state scalar differs from source: {path}")
        counters["scalars"] += 1


def _optimizer_summary(state, name):
    if not state.get("state") or not state.get("param_groups"):
        raise ValueError(f"missing populated optimizer state: {name}")
    steps = []
    for param, values in state["state"].items():
        if "step" not in values:
            raise ValueError(f"missing Adam step: {name}.{param}")
        value = float(values["step"])
        if not math.isfinite(value) or value <= 0 or value != int(value):
            raise ValueError(f"invalid Adam step: {name}.{param}")
        steps.append(int(value))
    if len(set(steps)) != 1:
        raise ValueError(f"ambiguous optimizer update boundary: {name}")
    learning_rates = [float(group["lr"]) for group in state["param_groups"]]
    if any(not math.isfinite(lr) or lr <= 0 for lr in learning_rates):
        raise ValueError(f"invalid saved optimizer learning rate: {name}")
    return {"steps": steps[0], "parameter_states": len(steps), "learning_rates": learning_rates}


def prepare_total_iteration_resume(runner, checkpoint_path, total_iterations, log_dir):
    """Verify a loaded runner, restore its LR scalar, and return remaining budget.

    Audit failure is persisted and raises before learn(). RNG, simulator and
    rollout buffers were never saved by this repository; they cannot be restored.
    """
    source = Path(checkpoint_path).resolve()
    report_path = Path(log_dir) / "resume_verification.json"
    report = {
        "schema_version": 1,
        "passed": False,
        "status": "failed",
        "source_checkpoint": str(source),
        "target_total_iterations": total_iterations,
        "limitations": [
            "The source checkpoint does not contain Python/NumPy/Torch/CUDA RNG states; the configured seed restarts RNG streams.",
            "Simulator/environment state, episode state, AMP history and rollout buffers are reset rather than restored.",
            "Weights and both optimizer states resume exactly, but the interrupted rollout trajectory is not bitwise reproducible.",
        ],
    }
    try:
        if type(total_iterations) is not int or total_iterations <= 0:
            raise ValueError("total iteration budget must be a positive integer")
        report["source_sha256"] = _sha256(source)
        saved = torch.load(source, map_location="cpu", weights_only=True)
        saved_iteration = saved.get("iter")
        if type(saved_iteration) is not int or saved_iteration < 0:
            raise ValueError("checkpoint iter must be a nonnegative integer")
        report["saved_iteration"] = saved_iteration
        labelled = re.fullmatch(r"model_(\d+)\.pt", source.name)
        if labelled and int(labelled.group(1)) != saved_iteration:
            raise ValueError("checkpoint filename disagrees with its saved iteration")
        if runner.current_learning_iteration != saved_iteration:
            raise ValueError("runner iteration differs from the source checkpoint")
        if getattr(runner, "cfg", {}).get("ckpt_manipulator", False):
            raise ValueError("total-budget exact resume cannot use a checkpoint manipulator")
        actual_state = runner.alg.state_dict()
        required = {"model_state_dict", "optimizer_state_dict", "discriminator", "discriminator_optimizer"}
        if not required.issubset(actual_state) or not required.issubset(saved):
            raise ValueError("exact AMP resume requires model, discriminator and both optimizer states")
        counters = {"tensors": 0, "tensor_elements": 0, "scalars": 0}
        for key, value in actual_state.items():
            if key not in saved:
                raise ValueError(f"source checkpoint lacks actual algorithm state: {key}")
            _equal_finite(value, saved[key], key, counters)
        normalizer_keys = set()
        for name, normalizer in runner.normalizers.items():
            key = f"{name}_normalizer_state_dict"
            normalizer_keys.add(key)
            if key not in saved:
                raise ValueError(f"source checkpoint lacks normalizer: {name}")
            _equal_finite(normalizer.state_dict(), saved[key], key, counters)
        extra_keys = set(saved) - set(actual_state) - normalizer_keys - {"iter", "infos"}
        if extra_keys:
            raise ValueError(f"unrestored checkpoint state: {sorted(extra_keys)}")
        policy = _optimizer_summary(saved["optimizer_state_dict"], "ppo")
        discriminator = _optimizer_summary(saved["discriminator_optimizer"], "discriminator")
        if len(set(policy["learning_rates"])) != 1:
            raise ValueError("PPO learning_rate scalar cannot represent unequal group learning rates")
        steps_per_iteration = int(runner.alg.num_learning_epochs) * int(runner.alg.num_mini_batches)
        if steps_per_iteration <= 0 or policy["steps"] % steps_per_iteration:
            raise ValueError("saved PPO Adam steps do not identify a complete training iteration")
        completed = policy["steps"] // steps_per_iteration
        if completed not in (saved_iteration, saved_iteration + 1):
            raise ValueError("saved Adam step count disagrees with checkpoint iteration boundary")
        if discriminator["steps"] != policy["steps"]:
            raise ValueError("paired AMP resume requires equal full PPO/discriminator update counts")
        if total_iterations < completed:
            raise ValueError("target total budget is below already completed updates")
        if _sha256(source) != report["source_sha256"]:
            raise ValueError("source checkpoint changed during verification")

        previous_scalar_lr = float(runner.alg.learning_rate)
        runner.alg.learning_rate = policy["learning_rates"][0]
        runner.current_learning_iteration = completed
        runner.alg.current_learning_iteration = completed
        report.update({
            "next_iteration": completed,
            "remaining_iterations": total_iterations - completed,
            "completed_updates": completed,
            "saved_boundary": "periodic_after_update" if completed == saved_iteration + 1 else "final_before_next_update",
            "steps_per_iteration": steps_per_iteration,
            "ppo_optimizer": policy,
            "discriminator_optimizer": discriminator,
            "ppo_learning_rate_before_restore": previous_scalar_lr,
            "ppo_learning_rate": runner.alg.learning_rate,
            "expected_final_optimizer_steps": total_iterations * steps_per_iteration,
            "verified_state": counters,
            "verified_algorithm_keys": sorted(actual_state),
            "verified_normalizers": sorted(normalizer_keys),
            "restored_scope": ["actor_critic", "discriminator", "PPO optimizer", "discriminator optimizer", "normalizers", "PPO learning-rate scalar", "next update index"],
            "passed": True,
            "status": "passed",
        })
        _atomic_json(report_path, report)
        return report
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        _atomic_json(report_path, report)
        raise
