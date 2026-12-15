#!/usr/bin/env python3
"""Render a saga-replay file -- what the environment's save_replay() writes -- as a page you can watch.

    python -m pysaga.replay saga_replay.json [-o replays.html] [--title NAME] [--intro TEXT]

EPyMARL's own replay switch is the way to get one: with a checkpoint,

    python src/main.py --config=ippo --env-config=saga with checkpoint_path=results/models/<token> \\
        evaluate=True save_replay=True test_nepisode=8 runner=vec batch_size_run=8 ...

runs the evaluation episodes and then calls the environment's save_replay(), which
writes saga_replay.json in the working directory: the environment's options, and for
every world its last episode's seed and action sequence plus the state hash it ended
on. The simulation is deterministic, so that is the whole episode. This script
rebuilds the environment from the file, replays each episode, checks the hash it
reaches against the one recorded (a different build or content table would play a
different game and say so), and writes one page with the map, every character's
position, health and facing at every decision, each learner's action, and the action
mix -- replay_viewer.html (beside this file) with the data embedded. Each map is drawn plain:
every cell coloured by whether it can be walked and seen through, which is what an agent
perceives of the terrain, with its points marked. The package carries none of the game's
pictures. To watch an episode as the game draws it, with its sprites and sounds, play the
file in the game client, the jar its downloads repository releases: java -jar <the jar> -replay
FILE [N] (./run-local.sh replay FILE [N] in a checkout).
"""

import argparse
import base64
import json
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DIRN = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
TYPES = {0: "warrior", 1: "magician"}


def slot_row(st, s):
    """What a replay shows of slot s in a state, the one writer of it: its place, health, life,
    facing and whether a knockback carries it. The replay page draws these, and a film's scene is
    fingerprinted by them (tools/film/film.py, plays), so the two cannot differ."""
    return [int(st.pixelX(s)), int(st.pixelY(s)), int(st.health[s]), int(st.alive[s]), int(st.facing[s]),
            int(st.kbRemaining[s] > 0)]


def casts_row(st):
    """The casts in flight in a state, in the pool's order: each active row's ability, caster and
    projectile place. What a film's window was chosen for besides the places (its abilities), so a
    change that moves a shot or the ability a bot starts moves a scene's fingerprint (film.plays)."""
    out = []
    for r in range(int(st.poolCapacity)):
        if st.abActive[r] != 0:
            out += [int(st.abNumber[r]), int(st.abSrc[r]), int(st.abPosX[r]), int(st.abPosY[r])]
    return out


def load(path):
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    if "episodes" not in r:                   # the first format: one episode, no environment
        # It was recorded on Arcadia, the map the game shipped with until 2026 and no longer
        # does: naming it makes the replay fail on the missing map rather than play elsewhere
        r = {"env": {"map_name": "Arcadia"}, "episodes": [{"world": 0, "seed": r["seed"], "actions": r["actions"]}]}
        print("note: %s names no environment; assuming the default duel on Arcadia" % path)
    return r


def options(path, episode=0):
    """The environment a replay file's episode plays (the first where none is given), whole, as
    SagaEnv's options: the one door from a replay file to an environment, which every reader takes,
    pysaga.replay's main too. The options it recorded, but what a recorded option cannot be given
    again as it stands:
    - the map the game's one rule finds for the episode (ReplaySources.mapOf, firstMap for a file
      that names one map for all), never a path in the file, and the seed mode it plays it by
      (ReplayFile.seedModeOf): a set's member is one map, never a set made again (map_set_size gone);
    - the bots the episode played (its own, or the first format's, which kept them in the options);
    - no normaliser: the file names it by its content's hash, and the scaling is the learner's input,
      outside the dynamics, so a replay needs no file of it;
    - no mask_fn_applied: a user's mask, which no file holds; the recorded actions never ask it;
    - no reward or zero_sum where the reward was a Python one ("custom"), which no file holds;
    - and the learner's name dropped (a name, not an option).
    A file of a newer format is refused by the game's reader with its reason."""
    from pysaga import bridge
    import jpype
    bridge.start_jvm(bridge.repo_root())
    r = load(path)
    with open(path, encoding="utf-8") as f:
        parsed = jpype.JClass("saga.sim.rl.ReplayFile").parse(f.read(), os.path.basename(path))
    recorded = dict(r.get("env", {}))
    dropped = ("learner", "map_set_size", "normalise", "mask_fn_applied", "scripted")
    out = {k: v for k, v in recorded.items() if k not in dropped}
    if out.get("reward") == "custom":
        out.pop("reward")
        out.pop("zero_sum", None)    # never set beside a Python reward; a file of before has none
    sources = jpype.JClass("saga.sim.rl.ReplaySources")(parsed)
    played = parsed.episodes.get(int(episode)) if parsed.episodes.size() else None
    found = None if played is None else sources.mapOf(played)
    out["map_name"] = str(found if found is not None else sources.firstMap())
    if found is not None:
        out["map_seed"] = str(parsed.seedModeOf(played))
    eps = r.get("episodes") or []
    bots = (eps[int(episode)].get("scripted") if eps else None) or recorded.get("scripted") or {}
    out["scripted"] = {int(k): v for k, v in bots.items()} or None
    return out


def replay_episode(env, parsed, sources, e, k, each=None):
    """Episode k of a replay file played again on `env`, the one door every reader of an episode
    takes (this page, pysaga.video): its map made from the file by the game's rule
    (ReplaySources.mapOf) where the episode names one, reset from its seed and the placement it
    began from, and its recorded actions stepped until it ends. each(actions) is called before
    every step with the decision's actions, and once more at the end with None, the state then the
    environment's (env._env.world().state()). Returns (ok, map_ok, hash): whether the map is the
    one recorded and the recorded hash, where the file holds one, was reached."""
    entry = e.get("map")
    if entry is not None:
        je = parsed.episodes.get(k)
        env.set_map_source(str(sources.mapOf(je)), str(parsed.seedModeOf(je)))
    env.reset(seed=int(e["seed"]), options={"placement": e.get("placement")})
    jenv = env._env
    map_ok = entry is None or str(jenv.mapSimHash()) == entry["sim_hash"]
    done = False
    for acts in e["actions"]:
        if done:
            break
        if each is not None:
            each(acts)
        _, _, term, trunc, _ = env.step(acts)
        done = term or trunc
    if each is not None:
        each(None)
    h = int(jenv.hash())
    return map_ok and (("hash" not in e) or int(e["hash"]) == h), map_ok, h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("replay")
    ap.add_argument("-o", "--out", default="replays.html")
    ap.add_argument("--title", default="Saga Replays")
    ap.add_argument("--intro", default="")
    args = ap.parse_args()

    from pysaga import bridge
    from pysaga.env import SagaEnv
    root = bridge.repo_root()

    r = load(args.replay)
    # The game's reader judges the file first: a newer format is refused with its reason, which is
    # passed on (ReplayFile.parse). How its numbers differ from this game's is the game's rule too
    # (ReplayFile.across), said now and again as the reason where a hash is not reached
    import jpype
    bridge.start_jvm(root)
    with open(args.replay, encoding="utf-8") as f:
        try:
            parsed = jpype.JClass("saga.sim.rl.ReplayFile").parse(f.read(), os.path.basename(args.replay))
            # Where the file's map is found: the game's one rule (ReplaySources), never a path in the file
            sources = jpype.JClass("saga.sim.rl.ReplaySources")(parsed)
            across = parsed.across()
            # A trained slot whose policy file is no longer the one it played is named here, by the
            # game's rule (ReplayFile.Episode.policyRefusal), never met as a hash that differs
            for k in range(parsed.episodes.size()):
                refused = parsed.episodes.get(k).policyRefusal()
                if refused is not None:
                    sys.exit("%s: episode %d: %s" % (args.replay, k, refused))
        except jpype.JException as e:
            sys.exit(str(e.getMessage()))
    across = None if across is None else str(across)
    if across:
        print("note: %s: %s" % (args.replay, across))
    # Every environment starts on the first episode's environment (options, the one door); each
    # episode then takes its own map (set_map_source below) and bots (env_for), so a set's members
    # and a map per episode come from the episodes
    env_args = options(args.replay)
    file_scripted = r.get("env", {}).get("scripted")    # the first format kept the bots here
    learner = r.get("env", {}).get("learner") or "learner"  # what trained the learners: a name, not an option
    envs = {}

    def env_for(scripted):
        """One environment per distinct set of bots: a batch may hold several."""
        key = json.dumps(scripted, sort_keys=True)
        if key not in envs:
            envs[key] = SagaEnv(**dict(env_args, scripted={int(k): v for k, v in scripted.items()} or None))
        return envs[key]

    # A map's picture is drawn from the map the episode played on: no picture is stored with a map, and a file of version 2 names each
    # episode's map -- a generated one by its source and seed, any other by its text,
    # carried in the file ("maps") so that a shipped map changed since replays as it was
    import jpype
    from pysaga.bridge import start_jvm
    start_jvm(root)
    render = jpype.JClass("saga.map.render.RenderTool")
    game_dir = jpype.JClass("java.io.File")(os.path.join(root, "game"))
    pictures = {}

    def uri(png):
        return "data:image/png;base64," + base64.b64encode(png).decode()

    def picture(jenv):
        """A map's picture: plain, by walk and sight, with its points."""
        h = str(jenv.mapSimHash())
        if h not in pictures:
            plain = bytes(render.plainPngOfText(game_dir, jenv.mapText()))
            w, hh = struct.unpack(">II", plain[16:24])
            pictures[h] = {"w": int(w), "h": int(hh), "plain": uri(plain)}
        return h

    seconds = int(env_args.get("frame_skip", 4)) * 0.05   # the file's ticks of 50 ms a decision

    episodes = []
    mismatch = 0
    learners = []
    for k, e in enumerate(r["episodes"]):
        scripted = e.get("scripted", file_scripted) or {}
        scripted = {int(k): v for k, v in scripted.items()}
        env = env_for(scripted)
        jenv = env._env
        st = jenv.world().state()
        n_slots = int(jenv.nCharacters())              # the agents' slots, then the monsters
        learners = [int(jenv.slotOf(k)) for k in range(env.n_agents)]

        def snap(actions):
            row = [int(st.tick)]
            for s in range(n_slots):
                row += slot_row(st, s)
            row += [int(a) for a in actions] if actions is not None else [-1] * len(learners)
            return row

        def name(s):
            if int(st.kind[s]) != 0:
                kind = jenv.world().npcKind(s)
                return "%s (monster)" % (str(kind.name) if kind is not None else "monster")
            return ("%s, team %d" % (TYPES.get(int(st.type[s]), "?"), int(st.team[s]))
                    + ((" (" + scripted[s] + " bot)") if scripted and s in scripted else ""))

        frames = []
        slots = []

        def each(acts):
            # The slots as the episode began, read at its first decision
            if not slots:
                slots.extend({"slot": s, "team": int(st.team[s]), "type": TYPES.get(int(st.type[s]), str(int(st.type[s]))),
                              "name": name(s)} for s in range(n_slots))
            frames.append(snap(acts))

        # The episode played again by the one door (replay_episode), a row kept at each decision
        ok, map_ok, h = replay_episode(env, parsed, sources, e, k, each)
        map_key = picture(jenv)
        if not ok:
            mismatch += 1
        w = int(jenv.winner())
        own = set(int(st.team[s]) for s in learners)
        if w > 0:
            result = ("won" if w in own and len(own) == 1 else "lost" if w not in own else "team %d won" % w)
        elif w < 0:
            result = "draw"
        else:
            result = "time ran out"
        cls = "good" if result == "won" else "bad" if result == "lost" else "warn"
        kills = sum(int(st.kills[s]) for s in learners)
        deaths = sum(int(st.deaths[s]) for s in learners)
        dealt = sum(int(st.dmgDealtTotal[s]) for s in learners)
        taken = sum(int(st.dmgTakenTotal[s]) for s in learners)
        label = "world %d, seed %d" % (int(e.get("world", 0)), int(e["seed"]))
        label = learner + " " + label
        if scripted:
            label = learner + " vs " + ", ".join(scripted[s] for s in sorted(scripted)) + " -- world %d, seed %d" % (int(e.get("world", 0)), int(e["seed"]))
        episodes.append({"label": label, "map": map_key, "result": result + ("" if ok else " (replay differs)" if map_ok else " (another map)"), "resultClass": cls,
                         "summary": "%d decisions, %d kills, %d deaths, dealt %d, taken %d" % (len(frames) - 1, kills, deaths, dealt, taken),
                         "slots": slots, "learners": learners, "frames": frames})
        print("%-40s %-14s %4d decisions  hash %s%s" % (label, result, len(frames) - 1, "ok" if ok else "DIFFERS",
                                                       "" if map_ok else "  (the map is not the one recorded)"))

    bots = sorted(set(v for e in r["episodes"] for v in (e.get("scripted", file_scripted) or {}).values()))
    data = {"maps": pictures,
            "seconds_per_decision": seconds,
            "intro": args.intro or ("Replayed from %s: %s, %s kit%s." % (
                os.path.basename(args.replay), env_args.get("mode", "duel"), env_args.get("kit", "dealt"),
                (", learner against " + ", ".join(bots)) if bots else "")),
            "episodes": episodes}
    with open(os.path.join(HERE, "replay_viewer.html"), encoding="utf-8") as f:
        page = f.read()
    page = page.replace("/*__TITLE__*/", args.title).replace("/*__DATA__*/", json.dumps(data).replace("</", "<\\/"))
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    print("wrote %s (%d episodes, %d bytes)%s" % (args.out, len(episodes), os.path.getsize(args.out),
                                                  "" if not mismatch else "; %d episode(s) did not replay to the recorded hash%s" % (
                                                      mismatch, " -- " + across if across else "")))
    return 1 if mismatch else 0


if __name__ == "__main__":
    sys.exit(main())
