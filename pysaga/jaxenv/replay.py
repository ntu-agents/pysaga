"""The game's replay file (saga-replay) of episodes played on the JAX core, which the game
re-simulates (its replay player, and pysaga's rl-replay page) to the state hash recorded.

It is written without Java, from the export's replay record, which pysaga writes when it makes the
export (VecSagaEnv.export): the file's head as the game's own writer makes it (the format, the
game's numbers, the options), what an episode says of its bots, and every map of the export as a
replay records an episode's map, with the texts of those not generated. An episode adds what is its
own: its seed (the state's own), the placement of the bank's entry it started from (env.start_entry), the map of the
set its seed plays, its action rows and the state hash it reached (statehash). VecSagaJax.save_replay
and a library's evaluation loop both write through save: one writer.

An export with no such record (one the game wrote alone, as the test corpus's) writes no replay,
refused by name.
"""
import json

import numpy as np

from . import core, env, statehash, vec

#: What the export's replay record holds for a file (pysaga.vec._replay_record)
RECORD = ("head", "start", "entries", "texts")

#: What an episode played is given as (episodes_of): its seed is not among them, since the state it
#: reached holds the episode's own (its seed words), the one statement of it
PLAYED = ("actions", "state", "world")


def record(export):
    """The export's replay record, or refused by name where it carries none a file can be written
    from."""
    r = export.meta.get("replay")
    if not isinstance(r, dict) or any(k not in r for k in RECORD):
        raise core.Refused("%s carries no replay record a file can be written from: make the export through "
                           "pysaga (VecSagaEnv.export), which records what a replay file needs" % export.path)
    return r


def opened(source):
    """The export a source names: an Export, or the path of one."""
    return source if isinstance(source, core.Export) else core.Export(source)


def episodes_of(export, r, played):
    """The file's episodes of what was played on the export (r its record), and the simHashes of
    the maps they played. Each of played is a dict of PLAYED's: "actions" its rows [decisions,
    learners], "state" the state it reached (one world's, on the host), whose seed words are the
    episode's seed, and "world" the world it played in (the episode's place in the list where not
    given). Any other key is refused by name, a seed given beside the state's among them."""
    # What was played is refused by its keys alone, before the export is split, whatever it holds
    for k, one in enumerate(played):
        other = sorted(set(one) - set(PLAYED))
        if other:
            raise core.Refused("episode %d played is given %s: an episode is %s alone, its seed the state's own"
                               % (k, ", ".join(other), ", ".join(PLAYED)))
    s, d = env.split(export)
    out, hashes = [], set()
    for k, one in enumerate(played):
        actions, state = one["actions"], one["state"]
        low, high = (np.asarray(state[n]).astype(np.uint32) for n in ("seed_low", "seed_high"))
        seed = vec.seed_of(low, high)
        m, entry = (int(np.asarray(v)) for v in env.start_entry(s, d, low, high))
        hashed = int(np.asarray([statehash.state_hash(state, s.world.capacity)]).view(np.int64)[0])
        rows = np.asarray(actions, dtype=np.int64).reshape(-1, len(s.learners))
        played_on = dict(r["entries"][m])
        hashes.add(played_on["sim_hash"])
        out.append(dict({"world": int(one.get("world", k)), "seed": int(seed), "actions": rows.tolist(), "hash": hashed,
                         "map": played_on, "placement": int(export.placement[entry])}, **r["start"]))
    return out, hashes


def save(path, source, played, learner=None):
    """The replay file at path of the episodes played (episodes_of) on the export source (an Export
    or its path): the head the export records, the learner's name (what trained the learners, None
    where nobody said), the texts of the maps the episodes played and the episodes."""
    export = opened(source)
    r = record(export)
    episodes, hashes = episodes_of(export, r, played)
    out = dict(r["head"], env=dict(r["head"]["env"], learner=learner),
               maps={h: t for h, t in r["texts"].items() if h in hashes}, episodes=episodes)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f)
