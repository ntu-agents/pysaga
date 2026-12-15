"""An episode played again, its rows kept, and the most eventful window of a clip chosen from them.

The rows come from the one door to an episode (pysaga.replay.replay_episode). A window is scored
by what happens near the clip's follower, in a box the size of the cut the video shows, centred on
it: the health lost there, the distinct abilities in flight from casters there, and the characters
standing there. A window in which the follower is absent, dead or put elsewhere (a respawn or a
teleport: a step longer than a walk) is never chosen, since the picture would rest on a corpse or
jump. The box is the cut centred on the follower, as the camera holds it away from a map's edges;
near an edge the camera stops and the picture shows a little more of one side, which the score
does not follow, so a window is chosen, never drawn, by it.
"""

from pysaga.replay import casts_row

#: What a distinct ability in flight inside the box adds to a window's score: about one hit.
VARIETY = 60.0
#: What each character standing in the box adds, every decision, averaged over the window.
CROWD = 20.0
#: The seconds at an episode's start no window may take: the spawn, before anyone meets.
SETTLE = 3.0
#: A step longer than this, in pixels between two decisions, is a placement, not a walk.
JUMP = 64


class Played(object):
    """An episode played again: rows (one a decision, and one at its end), the seconds a decision
    lasts, the follower's slot, whether its hash was reached (ok), whether its map is the one recorded
    (map_ok) and whether the file's state schema alone differs from this game's (schema_alone)."""

    def __init__(self, rows, decision_s, slot, ok, schema_alone, across, map_ok=True):
        self.rows, self.decision_s, self.slot = rows, decision_s, slot
        self.ok, self.schema_alone, self.across, self.map_ok = ok, schema_alone, across, map_ok


def play(env, path, episode, follow):
    """Episode `episode` of a replay file played again on `env` (made by pysaga.replay.options from
    the same file and episode): each decision's places, health, presence and life of every slot, and
    the casts in flight."""
    import jpype
    import json
    with open(path, encoding="utf-8") as f:
        text = f.read()
    parsed = jpype.JClass("saga.sim.rl.ReplayFile").parse(text, path)
    sources = jpype.JClass("saga.sim.rl.ReplaySources")(parsed)
    e = json.loads(text)["episodes"][episode]
    from pysaga.replay import replay_episode
    jenv = env._env
    st = jenv.world().state()
    rows = []

    def each(acts):
        cap = int(st.capacity)
        rows.append({"x": [int(st.pixelX(i)) for i in range(cap)], "y": [int(st.pixelY(i)) for i in range(cap)],
                     "hp": [int(st.health[i]) for i in range(cap)],
                     "on": [int(st.present[i]) != 0 for i in range(cap)],
                     "alive": [int(st.alive[i]) != 0 for i in range(cap)],
                     "casts": casts_row(st)})

    ok, map_ok, _ = replay_episode(env, parsed, sources, e, episode, each)
    slot = int(jenv.slotOf(int(follow)))
    across = parsed.across()
    return Played(rows, env.frame_skip * 0.05, slot, ok, bool(parsed.schemaAlone()), None if across is None else str(across), map_ok)


def score(rows, slot, a, window, half):
    """A window [a, a + window] of decisions following `slot`: its score, or None where the
    follower is absent, dead or placed in it."""
    hw, hh = half
    lost = 0
    crowd = 0
    seen = set()
    for d in range(a, a + window + 1):
        r, prev = rows[d], rows[d - 1]
        if not r["on"][slot] or not r["alive"][slot]:
            return None
        fx, fy = r["x"][slot], r["y"][slot]
        if abs(fx - prev["x"][slot]) > JUMP or abs(fy - prev["y"][slot]) > JUMP:
            return None
        inside = [i for i, on in enumerate(r["on"]) if on and abs(r["x"][i] - fx) <= hw and abs(r["y"][i] - fy) <= hh]
        crowd += len(inside)
        lost += sum(max(0, prev["hp"][i] - r["hp"][i]) for i in inside if prev["on"][i])
        c = r["casts"]
        near = set(inside)
        seen.update(c[k] for k in range(0, len(c), 4) if c[k + 1] in near)
    return lost + VARIETY * len(seen) + CROWD * crowd / float(window + 1)


def best(played, seconds, cut):
    """The best window of `seconds` following the played episode's follower, as decisions
    [from, to), or None where no window of that length holds the follower present throughout."""
    window = max(1, int(round(seconds / played.decision_s)))
    settle = int(round(SETTLE / played.decision_s))
    rows = played.rows
    half = (cut[0] / 2.0, cut[1] / 2.0)
    top = None
    for a in range(max(1, settle), len(rows) - window - 1):
        s = score(rows, played.slot, a, window, half)
        if s is not None and (top is None or s > top[0]):
            top = (s, a)
    if top is None:
        return None
    return top[1], top[1] + window
