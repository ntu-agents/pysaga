#!/usr/bin/env python3
"""The vec runner fills its batch with exactly what N single environments would.

    python -m pysaga.epymarl.check_vec_runner <epymarl checkout> [n_envs] [key=value ...]
    python -m pysaga.epymarl.check_vec_runner <epymarl checkout> [n_envs] --backends
    python -m pysaga.epymarl.check_vec_runner <epymarl checkout> [n_envs] --device mps|cuda [key=value ...]

key=value sets an env_args entry, as a command line's "with env_args.key=value"
does: map_name=gen:forest map_seed=episode runs the batch on a map per episode.

Needs jpype, torch and the checkout set up by python -m pysaga.epymarl. Builds the arguments the way src/main.py does -- default.yaml,
the saga env config, the ippo alg config -- runs ONE batch through VecRunner with
the untrained policy, and then replays every world: its seed and the actions the
runner wrote into the batch, through a single SagaEnv, comparing the rewards, the
terminal flags, the observations, the masks and the state stored at every
timestep. That is the runner's whole job, and it is the part no environment test
can see: which row went to which world, at which timestep, in which dtype.

--backends runs the same batch on the game's environment and on the JAX one
(pysaga.epymarl.backend: both from the bank of starts) and compares them to the bit:
every field at every timestep, the episode infos in the runner's order and the logged
statistics, on a scenario whose episodes end by the round and one by the cutoff, each
counted; and numpy's global generator, which a learner may sample by, left by each environment as
the seeding left it, its making and its package's first import included. It needs a Python that
holds jax as well.

--device runs the plain check with the batch and the policy on an accelerator (the Mac's mps, a
GPU's cuda), as use_cuda puts them, and replays the batch read back on the host: what the
environment hands is on the host, and every value the runner writes must reach the batch's device
(torch refuses a host value into a device's batch where the worlds are a list of indices).
"""

import os
import pickle
import sys
import types

import numpy as np
import torch as th
import yaml


def one_batch(checkout, n_envs, overrides, backend=None, device="cpu"):
    """ONE batch through VecRunner as src/main.py would build it (default.yaml, the saga env
    config, the ippo alg config; seed 12345 on the CPU) with the untrained policy, its environment
    made by the backend named (pysaga.epymarl.backend), or today's where none is, the batch and the
    policy on the device named: (runner, batch,
    logger, env_info, the episode infos in the order the runner took them, args, and whether numpy's
    global generator was as the seeding left it once the batch was run)."""
    from pysaga.epymarl import backend as backends
    from pysaga.epymarl.vec_runner import VecRunner
    from components.episode_buffer import ReplayBuffer
    from components.transforms import OneHot
    from controllers import REGISTRY as mac_REGISTRY
    from utils.logging import Logger, get_logger

    def load(rel):
        with open(os.path.join(checkout, "src", "config", rel), encoding="utf-8") as f:
            return yaml.safe_load(f)

    def update(d, u):
        for k, v in u.items():
            if isinstance(v, dict):
                d[k] = update(d.get(k, {}), v)
            else:
                d[k] = v
        return d

    config = load("default.yaml")
    config = update(config, load("envs/saga.yaml"))
    config = update(config, load("algs/ippo.yaml"))
    config.update(runner="vec", batch_size_run=n_envs, buffer_size=n_envs, batch_size=n_envs,
                  seed=12345, use_cuda=device.startswith("cuda"), device=device)
    config["env_args"]["seed"] = config["seed"]
    config["env_args"].update(overrides)
    args = types.SimpleNamespace(**config)

    if backend is None:
        os.environ.pop(backends.SETTING, None)
    else:
        os.environ[backends.SETTING] = backend
    np.random.seed(args.seed)
    seeded = pickle.dumps(np.random.get_state())
    th.manual_seed(args.seed)
    logger = Logger(get_logger())
    runner = VecRunner(args=args, logger=logger)
    env_info = runner.get_env_info()
    args.n_agents = env_info["n_agents"]
    args.n_actions = env_info["n_actions"]
    args.state_shape = env_info["state_shape"]
    # The infos the runner takes, in its order (the runner adds episode_limit to each)
    infos, info_of = [], runner.env.episode_info
    runner.env.episode_info = lambda i: infos.append(info_of(i)) or infos[-1]

    scheme = {
        "state": {"vshape": env_info["state_shape"]},
        "obs": {"vshape": env_info["obs_shape"], "group": "agents"},
        "actions": {"vshape": (1,), "group": "agents", "dtype": th.long},
        "avail_actions": {"vshape": (env_info["n_actions"],), "group": "agents", "dtype": th.int},
        "terminated": {"vshape": (1,), "dtype": th.uint8},
    }
    scheme["reward"] = {"vshape": (1,)} if args.common_reward else {"vshape": (args.n_agents,)}
    groups = {"agents": args.n_agents}
    preprocess = {"actions": ("actions_onehot", [OneHot(out_dim=args.n_actions)])}
    buffer = ReplayBuffer(scheme, groups, args.buffer_size, env_info["episode_limit"] + 1,
                          preprocess=preprocess, device=device)
    mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)
    mac.agent.to(device)                                 # as run.py's mac.cuda() does with use_cuda
    runner.setup(scheme=scheme, groups=groups, preprocess=preprocess, mac=mac)

    th.manual_seed(args.seed)
    batch = runner.run(test_mode=False)
    return runner, batch, logger, env_info, infos, args, pickle.dumps(np.random.get_state()) == seeded


#: The two scenarios --backends runs, each on both backends: one whose episodes end by the round's
#: end and one whose end by the cutoff; a kit and a map with no shop, which the JAX version steps
BACKEND_CASES = (
    ("episodes ended by the round", dict(map_name="Green", kit="basic", time_limit=5)),
    ("episodes ended by the cutoff", dict(map_name="Green", kit="basic", time_limit=10, cutoff=3)),
)


def backends(checkout, n_envs):
    """The same batch on both backends: every field of the batch at every timestep, the filled
    mask, the episode infos in the runner's order and the logged statistics, equal to the bit."""
    fail = 0

    def check(what, ok, detail=""):
        nonlocal fail
        print("  %-60s %s%s" % (what, "PASS" if ok else "FAIL", ("   " + detail) if detail else ""))
        if not ok:
            fail += 1

    for name, overrides in BACKEND_CASES:
        print("\n%s, %d worlds, the game's environment and the JAX one:" % (name, n_envs))
        out = {b: one_batch(checkout, n_envs, overrides, b) for b in ("java", "jax")}
        (_, bj, lj, ej, ij, args, kj), (_, bx, lx, ex, ix, _, kx) = out["java"], out["jax"]
        # The jax arm's first batch makes the package's first import: JAX's own import draws from it
        for arm, kept in (("game's", kj), ("JAX", kx)):
            check("numpy's global generator untouched by the %s environment" % arm, kept)
        check("the environment's description", ej == ex, "%s against %s" % (ej, ex) if ej != ex else "")
        for key in ("obs", "state", "avail_actions", "actions", "reward", "terminated", "filled"):
            a, b = bj[key].numpy(), bx[key].numpy()
            same = a.shape == b.shape and (np.array_equal(a.view(np.int32), b.view(np.int32)) if a.dtype == np.float32
                                           else np.array_equal(a, b))
            check("%s at every timestep" % key, same)
        check("the episode infos, in the runner's order", ij == ix, "" if ij == ix else "%s against %s" % (ij[:1], ix[:1]))
        logged = lambda lg: {k: [float(v) for _, v in vals] for k, vals in lg.stats.items()}
        check("the logged statistics", logged(lj) == logged(lx))
        # What the batch reached, so a batch of nothing but walking does not pass for equality
        by_cutoff = sum(bool(i["episode_limit"]) for i in ij)
        reached = by_cutoff if "cutoff" in name else len(ij) - by_cutoff
        check("reached: %s" % name, reached > 0, "%d of %d" % (reached, len(ij)))
    print("\n" + ("ALL PASS" if fail == 0 else "%d FAILURE(S)" % fail))
    return 1 if fail else 0


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    checkout = os.path.abspath(sys.argv[1])
    argv = sys.argv[2:]
    device = "cpu"
    if "--device" in argv:
        at = argv.index("--device")
        if at + 1 >= len(argv):
            print("--device names a device: mps or cuda", file=sys.stderr)
            return 2
        device = argv[at + 1]
        argv = argv[:at] + argv[at + 2:]
        usable = th.cuda.is_available() if device.startswith("cuda") else \
            th.backends.mps.is_available() if device == "mps" else False
        if not usable:
            print("--device %s: torch has no such device here" % device, file=sys.stderr)
            return 2
    rest = [a for a in argv if a != "--backends"]
    n_envs = int(rest[0]) if rest and "=" not in rest[0] else 6
    overrides = dict(a.split("=", 1) for a in rest if "=" in a)
    sys.path.insert(0, os.path.join(checkout, "src"))
    if "--backends" in argv:
        return backends(checkout, n_envs)

    from pysaga.env import SagaEnv
    runner, batch, logger, env_info, _, args, _ = one_batch(checkout, n_envs, overrides, device=device)
    print("The batch and the policy on %s" % batch.device)
    batch.to("cpu")

    fail = 0

    def check(what, ok, detail=""):
        nonlocal fail
        print("  %-60s %s%s" % (what, "PASS" if ok else "FAIL", ("   " + detail) if detail else ""))
        if not ok:
            fail += 1

    filled = batch["filled"][:, :, 0].numpy()
    lengths = filled.sum(axis=1) - 1               # filled at reset, then once per step
    print("one batch of %d episodes, lengths %s, t_env %d" % (n_envs, lengths.tolist(), runner.t_env))
    check("t_env counts every step of every world", runner.t_env == int(lengths.sum()))
    check("every episode ran to a terminal or the limit", all(1 <= l <= env_info["episode_limit"] for l in lengths))

    print("\nreplaying every world through a single SagaEnv:")
    mismatch = {"map": 0, "reward": 0, "terminated": 0, "obs": 0, "avail": 0, "state": 0, "end": 0}
    for i in range(n_envs):
        # The same options the runner's environment was made with, every one of them: the map alone
        # left a kit or a time limit given on the command line out, and the replay played another game
        single = SagaEnv(**dict(args.env_args, common_reward=args.common_reward,
                                reward_scalarisation=args.reward_scalarisation))
        single.reset(seed=runner.env.episode_seed(i))
        if single.map_info()["sim_hash"] != runner.env.map_info(i)["sim_hash"]:
            mismatch["map"] += 1
        # What the batch holds before the first step must be what the world showed
        if not np.array_equal(batch["obs"][i, 0].numpy(), np.array(single.get_obs(), dtype=np.float32)):
            mismatch["obs"] += 1
        length = int(lengths[i])
        ended_at = None
        for t in range(length):
            acts = batch["actions"][i, t, :, 0].numpy().tolist()
            obs, r, term, trunc, _ = single.step(acts)
            stored_r = batch["reward"][i, t].numpy()
            if not np.allclose(stored_r, np.asarray(r, dtype=np.float32).reshape(-1)):
                mismatch["reward"] += 1
            if int(batch["terminated"][i, t, 0]) != int(term):
                mismatch["terminated"] += 1
            if not np.array_equal(batch["obs"][i, t + 1].numpy(), np.array(obs, dtype=np.float32)):
                mismatch["obs"] += 1
            if not np.array_equal(batch["avail_actions"][i, t + 1].numpy(), np.array(single.get_avail_actions())):
                mismatch["avail"] += 1
            if not np.array_equal(batch["state"][i, t + 1].numpy(), single.get_state()):
                mismatch["state"] += 1
            if term or trunc:
                ended_at = t
                break
        if ended_at != length - 1:
            mismatch["end"] += 1
    for k, v in mismatch.items():
        check("%s matches in every world at every timestep" % k, v == 0, "%d mismatches" % v)

    # The runner logs its stats at the end of the batch and clears them, as the
    # parallel runner does, so they are read back from the logger
    logged = {k: v[-1][1] for k, v in logger.stats.items()}
    check("the logged episode length is the batch's mean", "ep_length_mean" in logged
          and abs(float(logged["ep_length_mean"]) - float(lengths.mean())) < 1e-6,
          "%s against %.3f" % (logged.get("ep_length_mean"), lengths.mean()))
    check("the episode info reached the log, per team", {"kills_mean", "win_team1_mean", "win_team2_mean", "draw_mean", "episode_limit_mean"} <= set(logged),
          ", ".join(sorted(k for k in logged if k.endswith("_mean"))))
    check("every logged value is a number", all(isinstance(v, (int, float, np.integer, np.floating, bool)) for v in logged.values()))

    print("\n" + ("ALL PASS" if fail == 0 else "%d FAILURE(S)" % fail))
    return 1 if fail else 0


if __name__ == "__main__":
    sys.exit(main())
