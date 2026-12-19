"""Evaluate either requested condition on the verified paired PushT panel."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import stable_worldmodel as swm
import torch
from hydra import compose, initialize_config_dir
from torchvision import tv_tensors

root = Path(os.environ["STABLEWM_HOME"]).resolve(strict=True)
repo = Path(os.environ["MOTIONJEPA_REPO"]).resolve(strict=True)
sys.path.insert(0, str(repo))
import eval as author_eval

out = Path(os.environ["PUSHT_EVAL_OUTPUT"]).resolve()
out.mkdir(parents=True, exist_ok=True)
mode = os.environ.get("PUSHT_BACKGROUND", "wood")
if mode not in {"wood", "clean"}:
    raise ValueError("PUSHT_BACKGROUND must be wood or clean")
epoch = int(os.environ.get("EPOCH", "10"))
smoke = os.environ.get("SMOKE_EVAL") == "1"
count = 2 if smoke else 250
checkpoint = Path(os.environ["PUSHT_CHECKPOINT"]).resolve(strict=True)
with checkpoint.open("rb") as stream:
    checkpoint_sha = hashlib.file_digest(stream, "sha256").hexdigest()
condition_wood = mode == "wood"
baseline = json.loads(
    (Path(__file__).resolve().parents[1] / "results/main_250start/wood-sigreg.json").read_text()
)
state = {
    "prepare_calls": 0,
    "kinds": {"pixels": 0, "goal": 0},
    "white_pixels": {"pixels": 0, "goal": 0},
    "overlay_calls": {"pixels": 0, "goal": 0},
    "changed_pixels": {"pixels": 0, "goal": 0},
    "expected_episodes": None,
    "pending": [],
    "reset_calls": 0,
}

orig_init = swm.policy.WorldModelPolicy.__init__


def policy_init(self, *args, **kwargs):
    import h5py
    from sklearn.preprocessing import StandardScaler

    with h5py.File(root / "datasets/pusht_expert_train.h5", "r") as f:
        actions = f["action"][:]
    actions = actions[~np.isnan(actions).any(axis=1)]
    expected = StandardScaler().fit(actions)
    actual = kwargs["process"]["action"]
    assert np.array_equal(actual.mean_, expected.mean_) and np.array_equal(
        actual.scale_, expected.scale_
    )
    state["action_mean"] = actual.mean_.tolist()
    state["action_scale"] = actual.scale_.tolist()
    return orig_init(self, *args, **kwargs)


swm.policy.WorldModelPolicy.__init__ = policy_init

orig_overlay = author_eval.add_static_episode_wood_numpy
if condition_wood:
    orig_prepare = author_eval.WoodWorldModelPolicy._prepare_info

    def overlay(images, episode_ids, cfg):
        assert state["pending"]
        kind = state["pending"].pop(0)
        images = np.asarray(images)
        ids = np.asarray(episode_ids).reshape(len(images), -1)[:, 0].astype(np.int64)
        assert np.array_equal(ids, state["expected_episodes"])
        result = orig_overlay(images, episode_ids, cfg)
        state["overlay_calls"][kind] += 1
        state["changed_pixels"][kind] += int(np.any(result != images, axis=-1).sum())
        return result

    def wood_prepare(self, info):
        assert not state["pending"]
        current = info.get("episode_idx", info.get("ep_idx"))
        goal = info.get("goal_episode_idx", info.get("goal_ep_idx"))
        cached = current if current is not None else self._wood_episode_idx
        if cached is None:
            cached = goal
        if "pixels" in info:
            assert cached is not None
            state["pending"].append("pixels")
            state["kinds"]["pixels"] += 1
        if "goal" in info:
            assert goal is not None or cached is not None
            state["pending"].append("goal")
            state["kinds"]["goal"] += 1
        state["prepare_calls"] += 1
        result = orig_prepare(self, info)
        assert not state["pending"]
        return result

    author_eval.add_static_episode_wood_numpy = overlay
    author_eval.WoodWorldModelPolicy._prepare_info = wood_prepare
else:
    orig_prepare = swm.policy.WorldModelPolicy._prepare_info

    def forbidden_overlay(*args, **kwargs):
        raise AssertionError("clean evaluation called wood overlay")

    author_eval.add_static_episode_wood_numpy = forbidden_overlay

    def clean_prepare(self, info):
        before = {}
        for key in ("pixels", "goal"):
            if key in info:
                arr = np.asarray(info[key])
                assert (
                    arr.dtype == np.uint8 and arr.ndim in (4, 5) and arr.shape[-1] == 3
                )
                before[key] = arr.reshape(-1, *arr.shape[-3:])[0].copy()
                state["kinds"][key] += 1
                state["white_pixels"][key] += int(
                    np.all(before[key] >= 245, axis=-1).sum()
                )
        result = orig_prepare(self, info)
        for key, raw in before.items():
            expected = self.transform[key](
                tv_tensors.Image(torch.from_numpy(raw.copy()).permute(2, 0, 1))
            )
            observed = result[key].reshape(-1, *result[key].shape[-3:])[0]
            assert torch.equal(expected, observed), (
                f"clean {key} transformed from a different image"
            )
        state["prepare_calls"] += 1
        return result

    swm.policy.WorldModelPolicy._prepare_info = clean_prepare

orig_evaluate = swm.World.evaluate


def evaluate(self, *args, **kwargs):
    dataset = kwargs["dataset"]
    episodes = np.asarray(kwargs["episodes_idx"], dtype=np.int64)
    starts = np.asarray(kwargs["start_steps"], dtype=np.int64)
    assert len(episodes) == len(starts) == count
    ep = dataset.get_col_data("episode_idx")
    step = dataset.get_col_data("step_idx")
    _, inv = np.unique(ep, return_inverse=True)
    last = np.zeros(inv.max() + 1, dtype=step.dtype)
    np.maximum.at(last, inv, step)
    valid = np.flatnonzero(step <= last[inv] - 25)
    rows = np.sort(
        valid[
            np.random.default_rng(42).choice(len(valid) - 1, size=count, replace=False)
        ]
    )
    assert np.array_equal(ep[rows], episodes) and np.array_equal(step[rows], starts)
    if not smoke:
        assert (
            hashlib.sha256(rows.astype("<i8").tobytes()).hexdigest()
            == "c25e36df6e60e0a91e989795aecc461e994026199513e6e31f4f9680c08f0e8b"
        )
        for k, v in [
            ("rows", rows.tolist()),
            ("episodes", episodes.tolist()),
            ("start_steps", starts.tolist()),
            ("goal_offset", kwargs["goal_offset"]),
            ("eval_budget", kwargs["eval_budget"]),
        ]:
            assert baseline[k] == v, (k, mode)
    state["expected_episodes"] = episodes
    seeds = [42000 + i for i in range(count)]
    if not smoke:
        assert seeds == baseline["reset_seeds"]
    original_reset = self.reset

    def seeded_reset(seed=None, options=None):
        assert seed is None
        state["reset_calls"] += 1
        return original_reset(seed=seeds, options=options)

    self.reset = seeded_reset
    metrics = orig_evaluate(self, *args, **kwargs)
    assert state["reset_calls"] == 1 and state["prepare_calls"] >= 2
    assert state["kinds"]["pixels"] >= 2 and state["kinds"]["goal"] >= 1
    if condition_wood:
        assert all(
            state["overlay_calls"][k] > 0 and state["changed_pixels"][k] > 0
            for k in ("pixels", "goal")
        )
    else:
        assert all(state["white_pixels"][k] > 0 for k in ("pixels", "goal"))
        assert all(v == 0 for v in state["overlay_calls"].values())
    success = np.asarray(metrics["episode_successes"], dtype=bool)
    assert (
        len(success) == count
        and abs(float(metrics["success_rate"]) - 100 * success.mean()) < 1e-6
    )
    planner = {
        "seed": 42,
        "num_samples": 300,
        "n_steps": 30,
        "topk": 30,
        "horizon": 5,
        "receding_horizon": 5,
        "action_block": 5,
    }
    report = {
        "condition": mode,
        "smoke": smoke,
        "count": count,
        "successes": success.tolist(),
        "success_rate_percent": float(metrics["success_rate"]),
        "rows": rows.tolist(),
        "episodes": episodes.tolist(),
        "start_steps": starts.tolist(),
        "reset_seeds": seeds,
        "goal_offset": kwargs["goal_offset"],
        "eval_budget": kwargs["eval_budget"],
        "planner": planner,
        "checkpoint_sha256": checkpoint_sha,
        "action_mean": state["action_mean"],
        "action_scale": state["action_scale"],
        "observation": "authors wood overlay" if condition_wood else "clean frames",
        "prepare_calls": state["prepare_calls"],
        "image_prepare_calls": state["kinds"],
        "overlay_calls": state["overlay_calls"],
        "changed_pixels": state["changed_pixels"],
        "white_pixels": state["white_pixels"],
        "note": "The two-task smoke panel is not the 250-task panel."
        if smoke
        else "Identical physical starts, goals, reset seeds, success criteria and CEM configuration to the wood panel; clean evaluation changes all visual inputs.",
    }
    if not smoke:
        for key in (
            "rows",
            "episodes",
            "start_steps",
            "reset_seeds",
            "goal_offset",
            "eval_budget",
            "planner",
            "action_mean",
            "action_scale",
        ):
            assert report[key] == baseline[key], key
    dest = out / (
        f"eval-smoke-{mode}.json" if smoke else f"eval-{mode}-epoch{epoch:02d}-250.json"
    )
    with dest.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
    print(
        "PAIRED_AUDIT",
        json.dumps(
            {
                "condition": mode,
                "smoke": smoke,
                "successes": int(success.sum()),
                "total": count,
                "state": {
                    k: v
                    for k, v in state.items()
                    if k not in ("expected_episodes", "pending")
                },
            }
        ),
        flush=True,
    )
    return metrics


swm.World.evaluate = evaluate

output = out / (
    f"raw-smoke-{mode}.txt" if smoke else f"raw-{mode}-epoch{epoch:02d}-250.txt"
)
overrides = [
    "cache_dir=" + json.dumps(str(root / "datasets")),
    "policy=" + json.dumps(str(checkpoint)),
    "policy_cache_dir=" + json.dumps(str(root)),
    f"eval.num_eval={count}",
    "eval.goal_offset_steps=25",
    "eval.eval_budget=50",
    f"wood.enabled={str(condition_wood).lower()}",
    f"wood.eval={str(condition_wood).lower()}",
    "output.filename=" + json.dumps(str(output)),
    "+eval.show_progress=false",
]
with initialize_config_dir(version_base=None, config_dir=str(repo / "config/eval")):
    cfg = compose(config_name="pusht", overrides=overrides)
    planner = {
        "seed": int(cfg.seed),
        "num_samples": int(cfg.solver.num_samples),
        "n_steps": int(cfg.solver.n_steps),
        "topk": int(cfg.solver.topk),
        "horizon": int(cfg.plan_config.horizon),
        "receding_horizon": int(cfg.plan_config.receding_horizon),
        "action_block": int(cfg.plan_config.action_block),
    }
    assert planner == baseline["planner"]
    assert bool(author_eval.wood_enabled(cfg, "eval")) == condition_wood
    if condition_wood:
        assert (
            int(cfg.wood.seed) == 42
            and cfg.wood.mask_mode == "white"
            and int(cfg.wood.white_threshold) == 245
        )
    print(
        "PRECHECK_CEM",
        json.dumps(
            {
                "planner": planner,
                "condition": mode,
                "smoke": smoke,
                "sha256": checkpoint_sha,
            }
        ),
        flush=True,
    )
    author_eval.run.__wrapped__(cfg)
