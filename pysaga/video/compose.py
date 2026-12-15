"""The video's frames and sound composed from the films the game's client sent (each frame the
cut the video shows, around its follower): each frame scaled by whole pixels, the clips crossfaded into one another and into the end
card, the intro laid over the opening, and each clip's sound laid where its picture is.

Streamed, never held: a frame goes on to the encoder as soon as nothing later can change it, so
the frames held at once are a crossfade's (fade frames), whatever the video's length. The sound,
about 0.2 MB a second, is held whole and joined at the end.
"""

from collections import deque

import numpy as np

#: The round's frame the game draws, in pixels: what a cut is taken from.
FRAME = (900, 600)
#: The joined sound's peak, below full scale: about -1 dBFS.
PEAK = 0.89


def cut_of(size, frame=FRAME):
    """The cut of the round's frame a video of `size` shows, and its whole-pixel scale: the least
    scale at which size fits in the frame, each side of the cut even. Returns ((w, h), scale,
    (w * scale, h * scale)), the last the video's size, which is `size` where it divides. The game's
    client cuts each frame it films to it, around the follower (its card's size by its scale): the
    rule is written there too (the film request's cut), and make() refuses a frame of another size,
    which holds the two together at run time."""
    w, h = size
    scale = max(1, -(-w // frame[0]), -(-h // frame[1]))
    cw, ch = (w // scale) // 2 * 2, (h // scale) // 2 * 2
    return (cw, ch), scale, (cw * scale, ch * scale)


def scaled(img, scale):
    """A cut frame scaled by whole pixels."""
    if scale > 1:
        img = np.repeat(np.repeat(img, scale, axis=0), scale, axis=1)
    return np.ascontiguousarray(img)


def over(base, card, part):
    """An RGBA card laid over an RGB frame by its alpha times `part` (0 to 1)."""
    a = card[:, :, 3:4].astype(np.float32) * (part / 255.0)
    return (card[:, :, :3].astype(np.float32) * a + base.astype(np.float32) * (1.0 - a) + 0.5).astype(np.uint8)


class Composer(object):
    """The video's frames, composed as they come and handed to `sink` (one RGB array a frame).

    piece() begins a clip or the end card, frame() adds its next frame; a piece after the first
    begins `fade` frames before the last ends, the two crossfaded. intro(card, hold, fade) lays an
    RGBA card over the opening: whole for `hold` frames, then fading out over `fade`. finish() hands
    on what is held and returns the frames handed on. starts holds each piece's first frame."""

    def __init__(self, sink, fade):
        self.sink, self.fade = sink, int(fade)
        self.held = deque()
        self.tail = None
        self.count = 0
        self.into = 0
        self.starts = []
        self.lengths = []
        self.card = None

    def intro(self, card, hold, fade):
        self.card, self.hold, self.card_fade = card, int(hold), int(fade)

    def piece(self):
        if self.starts:
            if self.lengths[-1] <= 2 * self.fade:
                raise ValueError("a piece of %d frames is too short for crossfades of %d" % (self.lengths[-1], self.fade))
            # The last piece's held frames are never handed on alone: each is crossfaded into one of
            # this piece's first, which take their places, so this piece begins where they would have
            self.tail = list(self.held)
            self.held.clear()
        self.starts.append(self.count)
        self.lengths.append(0)
        self.into = 0

    def frame(self, img):
        if self.tail and self.into < self.fade:
            t = (self.into + 1.0) / (self.fade + 1.0)
            img = (self.tail[self.into].astype(np.float32) * (1.0 - t) + img.astype(np.float32) * t + 0.5).astype(np.uint8)
        self.into += 1
        self.lengths[-1] += 1
        self.held.append(img)
        if len(self.held) > self.fade:
            self._emit(self.held.popleft())

    def _emit(self, img):
        if self.card is not None and self.count < self.hold + self.card_fade:
            k = self.count - self.hold
            img = over(img, self.card, 1.0 if k < 0 else 1.0 - (k + 1.0) / (self.card_fade + 1.0))
        self.sink(img)
        self.count += 1

    def finish(self):
        while self.held:
            self._emit(self.held.popleft())
        return self.count


def join_sound(tracks, starts, fade, fps, rate, total):
    """The clips' tracks (float32 (n, 2) each, unscaled), each laid from its clip's first frame,
    faded in and out over the crossfades as its picture is, summed and scaled to PEAK: the video's
    track of `total` frames, float32 (n, 2)."""
    n = int(round(total * rate / float(fps)))
    out = np.zeros((n, 2), dtype=np.float64)
    ramp = int(round(fade * rate / float(fps)))
    last = len(tracks) - 1
    for k, (track, first) in enumerate(zip(tracks, starts)):
        t = np.asarray(track, dtype=np.float64).copy()
        if len(t) == 0:
            continue
        if k > 0 and ramp:
            m = min(ramp, len(t))
            t[:m] *= np.linspace(0.0, 1.0, m, endpoint=False)[:, None]
        if (k < last or len(starts) > len(tracks)) and ramp:
            m = min(ramp, len(t))
            t[len(t) - m:] *= np.linspace(1.0, 0.0, m, endpoint=False)[:, None]
        a = int(round(first * rate / float(fps)))
        b = min(n, a + len(t))
        if b > a:
            out[a:b] += t[:b - a]
    peak = float(np.abs(out).max()) if n else 0.0
    if peak > 0:
        out *= PEAK / peak
    return out.astype(np.float32)
