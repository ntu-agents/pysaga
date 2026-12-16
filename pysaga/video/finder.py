"""An episode played again, its rows kept, and the most eventful window of a clip chosen from them.

The rows come from the one door to an episode (pysaga.replay.replay_episode). A window is scored
by what happens near the clip's follower, in the middle of a box the size of the cut the video
shows, centred on it (INNER): the health lost there, the distinct abilities in flight from casters
there, and how far apart the characters there stand (SPREAD), less the pairs standing on each other
(STACKED). A window in which the follower is absent, dead or put elsewhere (a respawn or a teleport:
a step longer than a walk) is never chosen, since the picture would rest on a corpse or jump; one in
which it comes near a map's edge (EDGE), where the fight runs off to the picture's side, is chosen
only where no other is (best's keep_edge, which make() says). The box is the cut centred on the follower, as the
camera holds it away from a map's edges, so a window is chosen, never drawn, by it. Two clips of one
episode never show the same moment (best's taken).

The rules and their weights are those the game's own films were chosen by, each from what a person
saw in one (tools/film, 2026-12-04 and 12-12).
"""

from pysaga.replay import casts_row

#: What a distinct ability in flight inside the box adds to a window's score: about one hit, so
#: three different casts outscore one cast three times.
VARIETY = 60.0
#: The part of the box, about its middle, in which characters, hits and casts count: a fight at the
#: picture's edge counts nothing.
INNER = 0.7
#: What a window gains for each pixel its characters in the box stand from their middle, on average
#: over its decisions: a fight across the picture outscores a crowd in one spot.
SPREAD = 1.0
#: Two characters whose centres come this close stand on each other on screen (a figure is 32 px).
STACK_PX = 8
#: What each such pair takes from a window's score at each decision: a pair stacked through a whole
#: window outweighs a few hits (two bots of one side walking one path as one figure).
STACKED = 12.0
#: How far from a map's edges the follower keeps, as a part of the cut: there the camera stops, and
#: the fight runs off to the picture's side. Less where the map is not that much larger than the
#: cut, and nothing on an axis the whole map fits in the cut along (edge_box).
EDGE = 0.25
#: The seconds at an episode's start no window may take: the spawn, before anyone meets.
SETTLE = 3.0
#: A step longer than this, in pixels between two decisions, is a placement, not a walk.
JUMP = 64


class Played(object):
    """An episode played again: rows (one a decision, and one at its end), the seconds a decision
    lasts, the follower's slot, whether its hash was reached (ok), whether its map is the one recorded
    (map_ok), whether the file's state schema alone differs from this game's (schema_alone), and the
    map's size in pixels (map_px)."""

    def __init__(self, rows, decision_s, slot, ok, schema_alone, across, map_px, map_ok=True):
        self.rows, self.decision_s, self.slot = rows, decision_s, slot
        self.ok, self.schema_alone, self.across, self.map_ok = ok, schema_alone, across, map_ok
        self.map_px = map_px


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
    compiled = jenv.map().compiled
    tile = int(jpype.JClass("saga.map.render.Tileset").TILE)
    map_px = (int(compiled.width) * tile, int(compiled.height) * tile)
    return Played(rows, env.frame_skip * 0.05, slot, ok, bool(parsed.schemaAlone()), None if across is None else str(across),
                  map_px, map_ok)


def edge_box(map_px, cut):
    """Where the follower may stand, in pixels (x0, y0, x1, y1): EDGE of the cut in from every edge of
    the map, at most what leaves a cut's width between the two margins, and none on an axis along
    which the whole map fits in the cut (there the picture shows it all)."""
    def margin(m, c):
        return min(EDGE * c, max(0.0, (m - c) / 2.0))
    mx, my = margin(map_px[0], cut[0]), margin(map_px[1], cut[1])
    return mx, my, map_px[0] - mx, map_px[1] - my


def stacked(r, inside):
    """The pairs of living characters among `inside` that stand on each other at a decision."""
    alive = sorted(i for i in inside if r["alive"][i])
    return sum(1 for k, i in enumerate(alive) for j in alive[k + 1:]
               if abs(r["x"][i] - r["x"][j]) < STACK_PX and abs(r["y"][i] - r["y"][j]) < STACK_PX)


def spread_of(r, inside):
    """How far the living characters among `inside` stand from their middle, on average, in pixels."""
    alive = [i for i in inside if r["alive"][i]]
    if len(alive) < 2:
        return 0.0
    mx = sum(r["x"][i] for i in alive) / float(len(alive))
    my = sum(r["y"][i] for i in alive) / float(len(alive))
    return sum(((r["x"][i] - mx) ** 2 + (r["y"][i] - my) ** 2) ** 0.5 for i in alive) / len(alive)


def score(rows, slot, a, window, half, region):
    """A window [a, a + window] of decisions following `slot`: its score, or None where the
    follower is absent, dead, placed, or outside `region` (edge_box; None: anywhere) in it. `half` is half the
    cut; what counts stands in its middle INNER part."""
    hw, hh = half[0] * INNER, half[1] * INNER
    lost = 0
    pairs = 0
    spread = 0.0
    seen = set()
    for d in range(a, a + window + 1):
        r, prev = rows[d], rows[d - 1]
        if not r["on"][slot] or not r["alive"][slot]:
            return None
        fx, fy = r["x"][slot], r["y"][slot]
        if abs(fx - prev["x"][slot]) > JUMP or abs(fy - prev["y"][slot]) > JUMP:
            return None
        if region is not None and not (region[0] <= fx <= region[2] and region[1] <= fy <= region[3]):
            return None
        inside = [i for i, on in enumerate(r["on"]) if on and abs(r["x"][i] - fx) <= hw and abs(r["y"][i] - fy) <= hh]
        lost += sum(max(0, prev["hp"][i] - r["hp"][i]) for i in inside if prev["on"][i])
        pairs += stacked(r, inside)
        spread += spread_of(r, inside)
        c = r["casts"]
        near = set(inside)
        seen.update(c[k] for k in range(0, len(c), 4) if c[k + 1] in near)
    return lost + VARIETY * len(seen) + SPREAD * spread / float(window + 1) - STACKED * pairs


def best(played, seconds, cut, taken=(), keep_edge=True):
    """The best window of `seconds` following the played episode's follower, as decisions
    [from, to), or None where no window of that length holds the follower present throughout
    (and, with keep_edge, away from the map's edges: edge_box). A window overlapping one of `taken`
    (the windows other clips of the episode show) is not chosen."""
    window = max(1, int(round(seconds / played.decision_s)))
    settle = int(round(SETTLE / played.decision_s))
    rows = played.rows
    half = (cut[0] / 2.0, cut[1] / 2.0)
    region = edge_box(played.map_px, cut) if keep_edge else None
    top = None
    for a in range(max(1, settle), len(rows) - window - 1):
        if any(a < o1 and o0 < a + window for o0, o1 in taken):
            continue
        s = score(rows, played.slot, a, window, half, region)
        if s is not None and (top is None or s > top[0]):
            top = (s, a)
    if top is None:
        return None
    return top[1], top[1] + window
