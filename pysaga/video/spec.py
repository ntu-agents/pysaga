"""What a video is made of: its clips and its switches, read and refused by name."""

import json
import os

#: What a clip of a video file (python -m pysaga.video clips.json) may name.
CLIP_KEYS = ("replay", "episode", "follow", "start", "end", "auto", "caption", "marks")
#: What a video file may name beside its clips: make()'s options.
VIDEO_KEYS = ("clips", "size", "fps", "sound", "intro", "end", "names", "fade", "limit", "crf", "weather")


class Clip(object):
    """One clip of a video: a replay file, one of its episodes, the learner it follows (its own
    number, 0 first), and either start and end, in seconds of play, or auto, a length in seconds
    for pySaga to choose the clip's most eventful window of (the finder). marks: each character's
    team colour drawn under it. caption: a line drawn
    into the clip's frames, or none."""

    def __init__(self, replay, episode=0, follow=0, start=None, end=None, auto=None, caption="", marks=False):
        self.replay = str(replay)
        self.episode = int(episode)
        self.follow = int(follow)
        self.start = None if start is None else float(start)
        self.end = None if end is None else float(end)
        self.auto = None if auto is None else float(auto)
        self.caption = str(caption or "")
        if not isinstance(marks, bool):
            raise ValueError("a clip's marks is true or false, not %r" % (marks,))
        self.marks = marks
        if self.episode < 0 or self.follow < 0:
            raise ValueError("a clip of episode %d following learner %d: both count from 0" % (self.episode, self.follow))
        if (self.auto is None) == (self.start is None and self.end is None):
            raise ValueError("a clip names either start and end, or auto: %r" % (self,))
        if self.auto is None:
            if self.start is None or self.end is None:
                raise ValueError("a clip with a window names both its start and its end: %r" % (self,))
            if self.start < 0 or self.end <= self.start:
                raise ValueError("a clip's window [%s, %s) is no window of seconds" % (self.start, self.end))
        elif self.auto <= 0:
            raise ValueError("a clip of auto=%s seconds" % self.auto)

    def seconds(self):
        """How long the clip runs, in seconds of play."""
        return self.auto if self.auto is not None else self.end - self.start

    def __repr__(self):
        window = ("auto=%s" % self.auto) if self.auto is not None else ("start=%s, end=%s" % (self.start, self.end))
        return "Clip(%r, episode=%d, follow=%d, %s)" % (self.replay, self.episode, self.follow, window)


def size_of(size):
    """A size given as (width, height) or "WIDTHxHEIGHT", as two positive even integers' wish."""
    if isinstance(size, str):
        parts = size.lower().split("x")
        if len(parts) != 2:
            raise ValueError("a size %r is not WIDTHxHEIGHT" % size)
        size = parts
    w, h = int(size[0]), int(size[1])
    if w < 16 or h < 16:
        raise ValueError("a video of %d x %d pixels" % (w, h))
    return w, h


def read(path):
    """A video file: a list of clips, or {"clips": [...], and make()'s options}. Each clip's replay
    is found beside the file where it is not absolute. Returns (clips, options)."""
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    if isinstance(spec, list):
        spec = {"clips": spec}
    if not isinstance(spec, dict) or not isinstance(spec.get("clips"), list) or not spec["clips"]:
        raise ValueError("%s: a video file is a list of clips, or an object with a list \"clips\"" % path)
    unknown = sorted(set(spec) - set(VIDEO_KEYS))
    if unknown:
        raise ValueError("%s: no option %s (it may name %s)" % (path, ", ".join(unknown), ", ".join(VIDEO_KEYS)))
    here = os.path.dirname(os.path.abspath(path))
    clips = []
    for k, c in enumerate(spec["clips"]):
        if not isinstance(c, dict) or "replay" not in c:
            raise ValueError("%s: clip %d names no replay" % (path, k))
        unknown = sorted(set(c) - set(CLIP_KEYS))
        if unknown:
            raise ValueError("%s: clip %d: no key %s (a clip may name %s)" % (path, k, ", ".join(unknown), ", ".join(CLIP_KEYS)))
        c = dict(c)
        c["replay"] = os.path.join(here, c["replay"])
        clips.append(Clip(**c))
    options = {k: v for k, v in spec.items() if k != "clips"}
    return clips, options
