"""Videos of agents playing, made from replay files in the game's own graphics and sounds.

    from pysaga import video
    video.make([
        video.Clip("eval.json", episode=0, follow=0, start=12.0, end=20.0, caption="QMIX vs built-in bots"),
        video.Clip("eval.json", episode=4, follow=1, auto=8.0),
    ], out="qmix.mp4", size=(1280, 720))

    python -m pysaga.video clips.json -o qmix.mp4 [--size 1280x720] [--no-sound] [--no-intro] [--no-end]

Each clip is a replay file's episode (what an environment's save_replay() writes, from the Java or
the JAX environment), the learner it follows, and its window: start and end in seconds of play, or
auto, a length for pySaga to choose the most eventful window of (finder). pySaga first plays each
episode again and refuses one that does not reach its recorded hash, naming why (the game's client
is not the one that recorded it). The game's client then films each window from the episode's first
tick, through the render child the game look uses (pysaga.frames), and the clips are cut around
their follower, scaled by whole pixels, crossfaded, given the intro and end cards and their sound
(compose), and encoded as an MP4 (mp4, with ffmpeg: pip install "pysaga[video]").

The same replay files and options give the same frames and sound on one machine and one version of
the game's client.
"""

import json
import os
import tempfile

import numpy as np

from .spec import Clip, read, size_of
from . import compose, finder, mp4

__all__ = ["Clip", "make", "read"]

#: How long the intro's logo is held over the opening, then fades out, and how long the end card shows, in seconds.
INTRO_HOLD, INTRO_FADE, END_SECONDS = 1.0, 0.5, 4.0
#: The longest video made unless limit=None is given, in seconds.
LIMIT = 600.0
#: The picture's quality unless crf is given: x264's own default.
CRF = 23


def _one_episode(path, episode):
    """A replay file's text holding its episode `episode` alone, as a film's child plays the first."""
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    eps = r.get("episodes") or []
    if not 0 <= episode < len(eps):
        raise ValueError("%s holds %d episode(s); there is no episode %d" % (path, len(eps), episode))
    r = dict(r, episodes=[eps[episode]])
    return json.dumps(r).encode("utf-8")


def make(clips, out, size=(1280, 720), fps=30, sound=True, intro=True, end=True, names=False, fade=0.6,
         limit=LIMIT, crf=CRF, client=None, say=print):
    """The video `out` (an MP4) of the clips, in order.

    size   the video's (width, height): the cut of the game's 900 x 600 round it shows is size divided
           by the least whole scale that fits it, so 1280 x 720 shows 640 x 360 of the round, each
           pixel two; a size that does not divide is snapped down to one that does, and said
    fps    frames a second
    sound  the game's sound effects, as the game played them
    intro  the game's logo over the first second, fading out
    end    the end card after the last clip, with the game's address on it
    names  the characters' names over their heads
    fade   the crossfade between clips, in seconds (0: a cut)
    limit  the longest video made, in seconds; None for no bound
    crf    the picture's quality, x264's constant rate factor, 0 to 51: lower is better and larger
           (18 looks the same as the game; 23, the default, about two thirds of its size; 28 about
           half again)
    client the game's client jar to film with (installed: the one python -m pysaga.fetch_client fetched)

    Returns a dict: the path, the size, frames, seconds, and each clip's episode, follower and window
    in decisions, with a note where its hash could not be confirmed."""
    from pysaga.env import SagaEnv
    from pysaga.frames import GameLook, Render
    from pysaga.replay import options

    clips = [c if isinstance(c, Clip) else Clip(**c) for c in clips]
    if not clips:
        raise ValueError("a video of no clips")
    want = size_of(size)
    fps = int(fps)
    if not 1 <= fps <= 120:
        raise ValueError("a video of %d frames a second, not 1 to 120" % fps)
    cut_size, scale, out_size = compose.cut_of(want)
    if out_size != want:
        say("video: %d x %d is no whole scale of a cut of the round; made at %d x %d" % (want + out_size))
    seconds = sum(c.seconds() for c in clips) + (END_SECONDS if end else 0)
    if limit is not None and seconds > limit:
        raise ValueError("a video of %.0f s, longer than limit=%.0f s: give a larger limit, or limit=None" % (seconds, limit))
    fade_frames = int(round(fade * fps))
    if isinstance(crf, bool) or not isinstance(crf, int) or not 0 <= crf <= 51:
        raise ValueError("crf=%r is no quality: a whole number from 0 (best, largest) to 51" % (crf,))

    # Each episode played again first: its hash, its follower's slot and, for auto, its rows. A clip of
    # given seconds takes its window here; an auto clip chooses after them all (below), so that two
    # clips of one episode never show the same moment
    plans = []
    for c in clips:
        if not os.path.isfile(c.replay):
            raise ValueError("no replay file %s" % c.replay)
        env = SagaEnv(**options(c.replay, c.episode))
        played = finder.play(env, c.replay, c.episode, c.follow)
        note = None
        if not played.map_ok:
            raise RuntimeError("%s, episode %d: the map this game makes for it is not the one recorded" % (c.replay, c.episode))
        if not played.ok:
            if not played.schema_alone:
                raise RuntimeError("%s, episode %d does not replay to its recorded hash on this version of the game%s"
                                   % (c.replay, c.episode, (": " + played.across) if played.across else ""))
            note = "the recorded hash could not confirm the play: " + played.across
        last = len(played.rows) - 1
        window = None
        if c.auto is None:
            window = (int(round(c.start / played.decision_s)), int(round(c.end / played.decision_s)))
            if window[1] > last:
                raise ValueError("%s, episode %d lasts %.1f s; a clip to %.1f s is past its end"
                                 % (c.replay, c.episode, last * played.decision_s, c.end))
        # The environment is closed once the episode is played again; the film's own is made at its turn
        env.close()
        plans.append([c, window, note, played])
    for p in plans:
        c, played = p[0], p[3]
        if c.auto is not None:
            same = (os.path.abspath(c.replay), c.episode)
            taken = [q[1] for q in plans if q[1] is not None and (os.path.abspath(q[0].replay), q[0].episode) == same]
            p[1] = finder.best(played, c.auto, cut_size, taken)
            if p[1] is None:
                # A learner that keeps near a map's edge is filmed there rather than not at all, and said
                p[1] = finder.best(played, c.auto, cut_size, taken, keep_edge=False)
                if p[1] is not None:
                    edge = "no window keeps learner %d from the map's edge; chosen near it" % c.follow
                    p[2] = edge if p[2] is None else p[2] + "; " + edge
            if p[1] is None:
                raise RuntimeError("%s, episode %d: no window of %s s holds learner %d present and standing throughout%s"
                                   % (c.replay, c.episode, c.auto, c.follow,
                                      ", apart from the episode's other clips" if taken else ""))
        # A clip as long as two crossfades or shorter cannot be faded into and out of: refused before any film
        frames = int(round((p[1][1] - p[1][0]) * played.decision_s * fps))
        if (len(clips) > 1 or end) and frames <= 2 * fade_frames:
            raise ValueError("%s, episode %d: a clip of %d frames is too short for crossfades of %d (fade=%s s)"
                             % (c.replay, c.episode, frames, fade_frames, fade))
    plans = [(c, window, note) for c, window, note, _ in plans]

    # The work folder beside the video, so the last move is on one file system wherever /tmp is
    work = tempfile.mkdtemp(prefix=".pysaga-video-", dir=os.path.dirname(os.path.abspath(out)))
    picture = mp4.Pictures(os.path.join(work, "picture.mp4"), out_size, fps, crf)
    composer = compose.Composer(picture.write, fade_frames)
    tracks, rate, done = [], None, []
    end_card = None
    try:
        for k, (c, (a, b), note) in enumerate(plans):
            first, final = k == 0, k == len(plans) - 1
            env = SagaEnv(**options(c.replay, c.episode))
            look = GameLook(env, client=client)
            try:
                film = look.film(_one_episode(c.replay, c.episode), a, b, fps, learner=c.follow, names=names, sound=sound,
                                 caption=c.caption, intro=intro and first, outro=end and final, card=out_size, scale=scale,
                                 intro_logo=scale, end_logo=scale)
                composer.piece()
                for tick, x, y, img in film.frames():
                    if first and intro and composer.card is None:
                        composer.intro(film.cards[Render.CARD_INTRO], INTRO_HOLD * fps, INTRO_FADE * fps)
                    if img.shape[:2] != (cut_size[1], cut_size[0]):
                        raise RuntimeError("the game's client sent a frame of %d x %d, not the cut of %d x %d asked"
                                           % (img.shape[1], img.shape[0]) + cut_size)
                    composer.frame(compose.scaled(img, scale))
            finally:
                look.close()
                env.close()
            if film.end["comparable"] and not film.end["reached"]:
                if note is None:
                    raise RuntimeError("%s, episode %d: the game's client did not reach the recorded hash%s"
                                       % (c.replay, c.episode, (": " + film.end["across"]) if film.end["across"] else ""))
            if final and end:
                end_card = film.cards[Render.CARD_END]
            if sound:
                # A clip in which nothing was heard has no track and no rate: silence where it plays
                tracks.append(film.track if film.track is not None else np.zeros((0, 2), dtype=np.float32))
                if film.rate:
                    if rate and film.rate != rate:
                        raise RuntimeError("the clips' sounds came at %d and %d Hz" % (rate, film.rate))
                    rate = film.rate
            done.append({"replay": c.replay, "episode": c.episode, "follow": c.follow, "decisions": [a, b],
                         "frames": film.end["frames"], "note": note})
            say("video: clip %d of %d, %s episode %d, learner %d, decisions %d-%d%s"
                % (k + 1, len(plans), os.path.basename(c.replay), c.episode, c.follow, a, b, (" (" + note + ")") if note else ""))
        if end_card is not None:
            composer.piece()
            black = np.zeros((out_size[1], out_size[0], 3), dtype=np.uint8)
            shown = compose.over(black, end_card, 1.0)
            for _ in range(int(round(END_SECONDS * fps))):
                composer.frame(shown)
        total = composer.finish()
        picture.close()
        if sound and rate:
            mp4.with_sound(picture.path, compose.join_sound(tracks, composer.starts, fade_frames, fps, rate, total), rate, out, work)
        else:
            os.replace(picture.path, out)
    finally:
        picture.kill()
        for name in os.listdir(work):
            os.remove(os.path.join(work, name))
        os.rmdir(work)
    return {"path": out, "size": out_size, "frames": total, "seconds": round(total / float(fps), 2), "clips": done}

