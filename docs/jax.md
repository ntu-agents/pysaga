# Saga Online in JAX

The game's rules also run in JAX, so that thousands of worlds can step together on a GPU and
train with [JaxMARL](https://github.com/bold-lab-ai/JaxMARL) or
[Mava](https://github.com/instadeepai/Mava). The JAX version is an exact and complete replica of
the Java game: every step gives exactly the Java game's result, bit for bit, and every release is
checked against recordings of the Java game before it goes out.

1. [What you need](#what-you-need)
2. [Write an export](#write-an-export)
3. [JaxMARL](#jaxmarl)
4. [Mava](#mava)
5. [A replay of an episode played in JAX](#a-replay-of-an-episode-played-in-jax)
6. [Where an episode starts](#where-an-episode-starts)
7. [What it does not cover yet](#what-it-does-not-cover-yet)
8. [When it is worth using](#when-it-is-worth-using)
9. [How it is tested](#how-it-is-tested)

## What you need

The RL package, installed as in the [quickstart](rl-quickstart.md#1-install), and JAX:

```
pip install jax                      # or jax[cuda12] for an NVIDIA GPU
```

The package asks for no particular version of JAX. The runs that test and time it were made on
JAX 0.5.3 with Mava's environment, 0.11.2 with JaxMARL's, and 0.12.1 alone. For the adapters,
install JaxMARL or Mava as their own pages say; the runs used JaxMARL at commit `3f4f3d3` and Mava
at `9f67e61`.
Java is needed once, to write an export. Training in JAX does not use it.

With JAX 0.6.1 or later, JAX's persistent compilation cache keeps a compiled program for the next
run: name a folder in the environment variable `JAX_COMPILATION_CACHE_DIR` before the run starts.
Let one run at a time write to a folder. JAX writes an entry in place, so a run that reads one
while another writes it, or finds one whose writer was stopped, compiles that program again. Below
0.6.1 the package refuses to run with that cache set, because JAX serves some of its programs wrong
from it there: turn the cache off, and every run compiles afresh. Mava's environment is on JAX
0.5.3.

## Write an export

An export is one file (`.sagax`) that holds everything the JAX version needs to play a scenario:
its settings, the game's tables, the map and a bank of starting positions. The package's own
environment writes it, from the same options you would give it to train:

```python
from pysaga.vec import VecSagaEnv

env = VecSagaEnv(1, map_name="Green", mode="tdm", team_size=2)
path = env.export("exports")         # exports/<name>.sagax
```

The file's name is a hash of what went into it, so the same options give the same file, and an
export already written is reused. An export is tied to the package's version: one written by
another version is refused, with the reason. So is one of a scenario the JAX version does not
cover, naming what it reaches ([What it does not cover yet](#what-it-does-not-cover-yet)).

## JaxMARL

```python
import jax
import jax.numpy as jnp
from pysaga.jaxenv.jaxmarl import SagaJaxMARL

env = SagaJaxMARL(path)

def act(key, state):
    """A random legal action for each agent."""
    avail = env.get_avail_actions(state)
    keys = dict(zip(env.agents, jax.random.split(key, env.num_agents)))
    return {a: jax.random.categorical(keys[a], jnp.log(avail[a])) for a in env.agents}

@jax.jit
def play(key):
    """An episode's first ten steps, compiled as one program."""
    key, k_reset = jax.random.split(key)
    obs, state = env.reset(k_reset)
    def one(carry, _):
        key, state = carry
        key, k_act, k_step = jax.random.split(key, 3)
        obs, state, rewards, dones, infos = env.step(k_step, state, act(k_act, state))
        return (key, state), rewards
    (key, state), rewards = jax.lax.scan(one, (key, state), None, length=10)
    return state, rewards

state, rewards = play(jax.random.PRNGKey(0))    # compiles, then runs
state, rewards = play(jax.random.PRNGKey(1))    # runs at once
```

The first call compiles the program before it runs (seconds to minutes; see below); every later call runs at once.
Real training goes through the library's own compiled loop in the same way, and `jax.vmap` over
keys plays many worlds in one call.

Each learner of the scenario is an agent, `agent_0` and on. A trained opponent the scenario names
is not an agent: it plays inside the world, at its own rate. An episode that ends starts again
inside the same step. JaxMARL knows only "done", so the round's end and the cutoff are both done,
and `infos` says which (`terminated`, `truncated`) and who won. The observation a step returns
after an episode ended is already the next episode's start, so a learner cannot bootstrap from the
last state of an episode that was cut off; use Mava's adapter where that matters. The action masks are
`get_avail_actions`; the critic's view of the whole world is `obs["world_state"]`, one row an
agent. A learner with no central critic, such as independent PPO, can leave it out with
`SagaJaxMARL(path, critic=False)`: the observations then hold no `world_state`, nothing else changes,
and steps are about 2% faster on a GPU. Each agent gets its own reward: for one reward a team, sum them.

## Mava

```python
import jax
import jax.numpy as jnp
from pysaga.jaxenv.mava import SagaMava

env = SagaMava(path, add_global_state=True)

@jax.jit
def play(key):
    """An episode's first ten steps with random legal actions, compiled as one program."""
    key, k_reset = jax.random.split(key)
    state, timestep = env.reset(k_reset)
    def one(carry, _):
        key, state, timestep = carry
        key, k_act = jax.random.split(key)
        mask = timestep.observation.action_mask
        actions = jax.random.categorical(k_act, jnp.log(mask), axis=-1)
        state, timestep = env.step(state, actions)
        return (key, state, timestep), timestep.reward
    (key, state, timestep), rewards = jax.lax.scan(one, (key, state, timestep), None, length=10)
    return timestep, rewards

timestep, rewards = play(jax.random.PRNGKey(0))  # compiles, then runs
```

The environment never resets itself: wrap it in Mava's own wrappers (its auto-reset, agent ids and
episode metrics), as Mava's `make_env` does. The round's end is a termination (discount 0) and the
cutoff a truncation (discount 1), so a system that bootstraps does so at the cutoff and not at a
real end. `extras["env_metrics"]["won_episode"]` says whether the first learner's side won. An
episode needs a time limit (the round's clock or a cutoff); a scenario with neither is refused.
As with JaxMARL, the agents are the scenario's learners, and a trained opponent plays inside the
world.

## A replay of an episode played in JAX

An episode played in JAX is saved as the game's own replay file, which `pysaga.replay` plays and
checks to its state hash. Here with `env` and `act` from the JaxMARL example, one episode played
step by step until it ends:

```python
from pysaga.jaxenv import replay

pick, step = jax.jit(act), jax.jit(env.step_env)      # step_env: no reset at the episode's end
k_reset = jax.random.PRNGKey(2)
obs, state = env.reset(k_reset)
actions = []
for k_act in jax.random.split(jax.random.PRNGKey(3), 30):
    chosen = pick(k_act, state)
    actions.append([int(chosen[a]) for a in env.agents])
    obs, state, rewards, dones, infos = step(k_act, state, chosen)
    if dones["__all__"]:
        break

replay.save("episode.json", path, [{"actions": actions, "state": jax.device_get(state.carry["state"])}])
```

Each episode is its actions until its end and the state it ended in, which holds the seed it was
reset from; a list of them is one file. The export must be one pySaga wrote (`env.export`): the
file needs what it recorded of the scenario. On a set of maps, the file holds every map of the set
and each episode plays the one its key chose. A trained opponent is recorded by its file's path and
a hash of the file, so the episode plays again only where that file is found at that path,
unchanged. `python -m pysaga.replay episode.json` plays it again, and checks that it reaches the
state the JAX version reached.

## Where an episode starts

An episode is reset from a key, and the same key always gives the same episode: each one is an
exact game episode, reproducible from its key. Its start is taken from the export's bank of
starts, chosen by the key (on a set of maps, its map first, then a start of that map's): every possible start where the map's starts are its spawn points and
number at most 65,536, and a sample of 16,384 where they are more (seven players in a deathmatch on a
map of five points make 78,125) or not finite (a map such as Green, whose starts are random); on a set
of maps, its maps share the 16,384.

These are not the episodes the package's own vector environment plays for a seed, which draws a
start afresh and moves its seeds on by its number of worlds.

## What it does not cover yet

An export of a scenario the JAX version cannot play is refused when it is read, naming what the
scenario reaches. Not covered yet, and what to give instead:

- **an endless stream of new maps, or maps on a schedule**: an export holds one map or a set. A
  new map every episode is a set of generated maps (`map_seed="set"`, 64 by default, at most
  1,024), each episode playing one of them by its seed, so give `map_seed="set"` in place of
  `map_seed="episode"`, and no `map_schedule`;
- **a reward or an action mask written in Python**: give a reward by its name, a dictionary of
  weights or the same weights in text.

## When it is worth using

The JAX version pays where training stays on the GPU with many worlds at once, as JaxMARL's and
Mava's systems keep it. One measurement, on one NVIDIA RTX PRO 6000 (Blackwell) workstation card:
a learner duelling the built-in attack bot (`attack:0`) with IPPO, on a 20 x 20 generated arena with no shop,
`pool=16`, a decision every 4 ticks. A learner that has not yet learned scores a return of 10 to
12 here, and the best is about 18. The figures on this page were measured with the observation
function's number 3, where a duel's observation has 370 numbers. This version's number is 5, and it has 481.

| | Agent steps a second | Return 13 | Return 16 | Return 17 |
| --- | --- | --- | --- | --- |
| JaxMARL, 4,096 worlds on the GPU | 1.3 million | 1 minute | 2 minutes | 2.5 minutes |
| EPyMARL on the package's own environment, 128 worlds | 17,000 | 4 minutes | not in 75 minutes | not in 75 minutes |

On an Apple M4 Pro laptop, EPyMARL on the package's own environment steps about 28,000 times a
second at 128 worlds.

The times are from launch, the JaxMARL compile included; the export, written once before, is not.
Each is the median of three seeds, after each side's settings were tuned on a fourth. EPyMARL's
runs had one CPU core (two threads). Given 32 cores, it stepped about a tenth faster at the same
number of worlds, and more worlds raised its rate (32,000 a second at 256 worlds on one core,
56,000 at 512 on 32 cores) but not its return. JaxMARL stepped 23 to 75 times as fast: 75 times
EPyMARL's best-learning setting and 23 times its fastest. The two use different PPO code, so the learning gap is not the
environment's alone. Without any learner, the JAX duel steps about 2.4 million decisions a second
at 4,096 worlds, 2.4 times what the package's own environment steps at its best batch (about
1 million at 1,024 worlds) on the same machine's 64 CPU threads.

A learner that leaves the device every step and plays a few dozen worlds (EPyMARL's, for one) is
faster on the package's own environment, which stays the one to use there: at 64 worlds, the
package's own environment stepped 157,000 decisions a second on 64 CPU threads, the JAX version
48,000 on the GPU and 5,000 on the CPU.

A program is compiled before its first step: on that GPU, 20 seconds for a duel, 30 for a
team fight of two a side, a set of maps or an objective mode, 45 for a trained opponent deciding
every tick, and about a minute for the macro action space or monsters. A CPU takes longer.

What a scenario holds changes its speed, measured three times each at 4,096 worlds on that GPU: a
set of 64 maps costs 6% against its one map, domination 3% and capture the flag 16% against a team
deathmatch on the same map, and a trained opponent 24% where it decides every tick, its network run
in every world, and nothing measurable where it decides every fourth.

The pool's size costs the JAX version time in every world, whether its rows are in use or not,
which the game does not pay. The pool is the most casts and timed items
live at once in a world ([`pool`](rl-reference.md#how-an-episode-ends), 64 by default): a duel at
the default steps about a third fewer decisions a second than at `pool=16` at 4,096 worlds, and fewer still at more worlds. Give the export the smallest pool your scenario needs,
`VecSagaEnv(1, ..., pool=16)`. A cast into a full pool is refused, in the game and in the JAX version
alike, so a smaller pool can change a round.

The memory a run needs is the learner's more than the game's: a world's state is kilobytes, tens of
them in the largest scenario, and a learner keeps every step of its rollout for every world. A team deathmatch of five a side, whose agents each
see nine others, is the largest; on a 96 GB card it runs with JaxMARL's IPPO at 4,096 worlds, and
with Mava's feed-forward IPPO at 2 x 1,024 and its recurrent IPPO at 2 x 512.

## How it is tested

The game writes its own results, and the JAX version must equal them exactly:

- every arithmetic operation and every rule the steps are built from, on tables of drawn cases;
- a corpus of recorded episodes of the scenarios above (both kits, every ability's kind, duels and
  team deathmatch, domination, capture the flag and Monster Attack on shipped and generated maps,
  with shops, items used and bought, timed items and progression, the built-in bots and trained
  opponents, every observability option, rewards and zero-sum games): the state after every tick,
  field by field and by the game's own state hash, and each decision's
  observations, masks, rewards and ends;
- episodes played in JAX, saved as replay files and played again by the game to the same state;
- the vector environment's episodes, step for step, beside the JAX version's.

This runs on a CPU in three environments (JAX 0.5.3, 0.11.2 with JaxMARL, and 0.12.1), and a
release is refused until it has passed on the released sources. The GPU and Mava are checked on
the research group's workstations at measured points.
