"""Frames: an agent's picture of the game, for models that read images.

A plain frame is drawn from the agent's observation alone, over the map's plain picture (each
cell by whether it can be walked and seen through, the map's points marked). Everything that
moves in it -- characters, their health, casts in flight, flags, capture points -- is read from
the observation's own fields, so a frame shows nothing the observation hides: a character the
agent cannot place is not drawn, and one whose side it does not know is drawn grey. The view is
centred on the agent; what lies off the map is black. A frame is integers throughout, so the
same observation gives the same bytes on every machine.

The terrain shown is the map's own, as far as the view reaches, as a player's screen shows it.
"""
import os
import re
import struct

import numpy as np

#: What a frame's view covers by default, in the game's pixels: the round's own picture.
VIEW = (800, 600)

# The colours of what moves, 0xRRGGBB (the map's own come from the game's plain picture)
SELF = 0xffffff
ALLY = 0x2b64c9
ENEMY = 0xc4452c
UNKNOWN = 0x8a8a80
MONSTER = 0x7a5230     # brown: the map's monster red is too near the enemies' red to tell apart
OUTSIDE = 0x000000
HEALTH = 0x3cb043

_BOX = 12          # a character's square, in the game's pixels
_BAR = 14          # its health bar's width
_SHOT = 6          # a cast in flight

#: What a frame reads of an observation, by name: the one list of it. Every group is in every
#: mode's and observability's layout (only the number of others changes, and there is always one:
#: Monster Attack's monsters fill the blocks), so every group is required. A layout where a
#: group matches no field, or one of its items lacks a part, is refused by name when a PlainLook
#: is made for it: a field renamed is never drawn as nothing.
READS = {
    "self": r"^self:(x|y|alive|health)$",
    "capture": r"^self:capture(\d+):(known|dx|dy|held-own|held-other)$",
    "flag": r"^self:flag(\d+):(known:position|dx|dy)$",
    "other": r"^(a\d+):(known:position|known:health|known:identity|dx|dy|alive|health|npc|same-team)$",
    "cast": r"^((?:self|a\d+):cast\d+):(known:position|dx|dy)$",
}


def _parts(pattern):
    """The parts a pattern's items must each have: its last group's alternatives."""
    return pattern[pattern.rindex("(") + 1:pattern.rindex(")")].split("|")


def layout(names):
    """What READS finds in a layout's field names: {group: [(item, {part: index})]}, items in field
    order. Refuses a group with no item, and an item without every one of its group's parts."""
    found = {}
    for group, pattern in READS.items():
        items = {}
        for i, n in enumerate(names):
            m = re.match(pattern, n)
            if m:
                item = m.group(1) if m.re.groups > 1 else group
                items.setdefault(item, {})[m.group(m.re.groups)] = i
        if not items:
            raise ValueError("a frame reads %s (%s), and the observation has no field of it" % (group, pattern))
        for item, parts in items.items():
            missing = [x for x in _parts(pattern) if x not in parts]
            if missing:
                what = group if item == group else "%s %s" % (group, item)
                raise ValueError("a frame reads %s of %s, and the observation has no such field" % (", ".join(missing), what))
        found[group] = list(items.items())
    return found


def _rgb(c):
    return np.array([(c >> 16) & 0xff, (c >> 8) & 0xff, c & 0xff], dtype=np.uint8)


class PlainLook(object):
    """Draws plain frames of an environment's agents (pysaga.SagaEnv, or a ModelEnv's env).

    view   (width, height) of the game's pixels around the agent (VIEW by default)
    size   (width, height) of the image handed out, scaled by nearest pixel; None: the view's

    frame(agent, vector) -> numpy uint8 array (height, width, 3).
    """

    #: What a kept frame is drawn from (saga.sim.rl.ModelPlay.Keep): the observation's row.
    keep = "ROWS"

    def __init__(self, env, view=VIEW, size=None):
        self.env = env
        jp = env._jpype
        self._jenv = env._env
        self._plain = jp.JClass("saga.map.render.PlainPicture")
        self._tile = int(jp.JClass("saga.map.render.Tileset").TILE)
        self._scale = float(jp.JClass("saga.sim.rl.ObsLayout").POSITION_SCALE)
        self._ink = _rgb(int(self._plain.INK))
        self._capture = _rgb(int(self._plain.CAPTURE))
        self._teams = [_rgb(int(c)) for c in self._plain.TEAM]
        self.view = (int(view[0]), int(view[1]))
        if min(self.view) <= 0:
            raise ValueError("a view of %r pixels" % (view,))
        self.size = None if size is None else (int(size[0]), int(size[1]))
        if self.size is not None and min(self.size) <= 0:
            raise ValueError("an image of %r pixels" % (size,))
        self._maps = {}
        self._layouts = {}
        for k in range(env.n_agents):
            self._layout(k)                       # refused now, by name, where a frame could not be drawn

    def _map(self):
        """The current map's plain picture, (height, width, 3), made once a map."""
        key = str(self._jenv.mapSimHash())
        if key not in self._maps:
            compiled = self._jenv.map().compiled
            w, h = int(compiled.width) * self._tile, int(compiled.height) * self._tile
            p = np.asarray(self._plain.pixels(compiled), dtype=np.int64).reshape(h, w)
            self._maps[key] = np.stack([(p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff], axis=-1).astype(np.uint8)
        return self._maps[key]

    def _layout(self, agent):
        if agent not in self._layouts:
            names = [str(f) for f in self._jenv.obsFieldNames(int(agent))]
            self._layouts[agent] = (len(names), layout(names))
        return self._layouts[agent]

    def frame(self, agent, vector):
        """Agent `agent`'s plain frame of the observation `vector` (its fields in the game's order)."""
        width, found = self._layout(agent)
        if len(vector) != width:
            raise ValueError("an observation of %d numbers for %d fields" % (len(vector), width))
        v = [float(x) for x in vector]

        def read(parts):
            return {p: v[i] for p, i in parts.items()}
        me = read(found["self"][0][1])
        others = {a: read(parts) for a, parts in found["other"]}
        vw, vh = self.view
        sx, sy = self._px(me["x"]), self._px(me["y"])
        ox, oy = sx - vw // 2, sy - vh // 2
        img = self._crop(ox, oy)

        def at(f):
            return sx + self._px(f["dx"]) - ox, sy + self._px(f["dy"]) - oy

        # Capture points, as the agent knows them: whose they are
        for _, parts in found["capture"]:
            f = read(parts)
            if f["known"]:
                colour = _rgb(ALLY) if f["held-own"] else _rgb(ENEMY) if f["held-other"] else self._capture
                x, y = at(f)
                _frame(img, x - 8, y - 8, 16, 16, 2, colour)
        # Flags where the agent knows they are, in their team's colour
        for item, parts in found["flag"]:
            f = read(parts)
            n = int(item)
            if f["known:position"]:
                x, y = at(f)
                _fill(img, x, y - 10, 1, 12, self._ink)
                _fill(img, x + 1, y - 10, 7, 5, self._teams[n] if n < len(self._teams) else self._ink)
        # Casts in flight the agent can place, in their caster's colour
        for item, parts in found["cast"]:
            f = read(parts)
            if f["known:position"]:
                owner = item.split(":")[0]
                colour = _rgb(SELF) if owner == "self" else self._side(others[owner])
                x, y = at(f)
                _fill(img, x - _SHOT // 2 - 1, y - _SHOT // 2 - 1, _SHOT + 2, _SHOT + 2, self._ink)
                _fill(img, x - _SHOT // 2, y - _SHOT // 2, _SHOT, _SHOT, colour)
        # The other characters the agent can place; then itself, on top
        bars = []
        for f in others.values():
            if not f["known:position"]:
                continue
            if f["known:health"] and not f["alive"]:
                continue
            x, y = at(f)
            _fill(img, x - _BOX // 2 - 1, y - _BOX // 2 - 1, _BOX + 2, _BOX + 2, self._ink)
            _fill(img, x - _BOX // 2, y - _BOX // 2, _BOX, _BOX, self._side(f))
            if f["known:health"]:
                bars.append((x, y, f["health"]))
        if me["alive"]:
            x, y = vw // 2, vh // 2
            _fill(img, x - _BOX // 2 - 2, y - _BOX // 2 - 2, _BOX + 4, _BOX + 4, self._ink)
            _fill(img, x - _BOX // 2, y - _BOX // 2, _BOX, _BOX, _rgb(SELF))
            bars.append((x, y, me["health"]))
        for x, y, h in bars:
            top = y - _BOX // 2 - 6
            _fill(img, x - _BAR // 2 - 1, top - 1, _BAR + 2, 5, self._ink)
            _fill(img, x - _BAR // 2, top, int(round(min(max(h, 0.0), 1.0) * _BAR)), 3, _rgb(HEALTH))
        return self._scaled(img)

    def now(self, agent, vector, play):
        """The frame of a question, asked now: from the observation."""
        return self.frame(agent, vector)

    def kept(self, agent, kept, i, row):
        """The i-th frame kept between questions (ModelPlay.Kept): from its row."""
        return self.frame(agent, row)

    def close(self):
        pass

    def _side(self, f):
        """A character's colour as the agent knows it: a monster's, an ally's, an enemy's, or grey."""
        if not f["known:identity"]:
            return _rgb(UNKNOWN)
        if f["npc"]:
            return _rgb(MONSTER)
        return _rgb(ALLY) if f["same-team"] else _rgb(ENEMY)

    def _px(self, v):
        """A position's pixels: the observation holds pixels / POSITION_SCALE, exactly in float32."""
        return int(round(float(v) * self._scale))

    def _crop(self, ox, oy):
        """The view's part of the map from (ox, oy), black where it lies off the map."""
        m = self._map()
        vw, vh = self.view
        out = np.empty((vh, vw, 3), dtype=np.uint8)
        out[:] = _rgb(OUTSIDE)
        x0, y0 = max(ox, 0), max(oy, 0)
        x1, y1 = min(ox + vw, m.shape[1]), min(oy + vh, m.shape[0])
        if x0 < x1 and y0 < y1:
            out[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = m[y0:y1, x0:x1]
        return out

    def _scaled(self, img):
        if self.size is None or self.size == self.view:
            return img
        w, h = self.size
        rows = (np.arange(h) * img.shape[0]) // h
        cols = (np.arange(w) * img.shape[1]) // w
        return img[rows][:, cols]


def weather_name(weather):
    """A weather option as the render stream names it: "" for None. Which names there are is the client's."""
    if weather is None:
        return ""
    if not isinstance(weather, str) or not weather:
        raise ValueError("weather %r: a kind's name, as \"snow\", or None" % (weather,))
    return weather


class GameLook(object):
    """Draws the game's own frames of an environment's agents: its pictures, drawn by a render child
    of the game client (saga.render.Render) from the state the agent observes, so a frame shows nothing
    the observation hides (characters and casts it cannot place, flags it cannot see). In a checkout
    the child runs the checkout's classes; installed, the client jar that python -m
    pysaga.fetch_client fetched.

    One child per map: its key is the environment's text the child builds its world from
    (pysaga.env.render_environment), the same for every episode of one map. A map changed starts a
    child (about two seconds) and ends the last one. Each child is one JVM of at most HEAP of memory,
    with a home of its own, removed when it ends.

    view   (width, height) of the game's pixels around the agent's character (VIEW by default)
    size   (width, height) of the image handed out, scaled by nearest pixel; None: the view's
    hud    True: the agent's own HUD laid over the view, as a player's window draws it at its edges
           (its ability bar, its health, strength and intelligence, the menu of windows); a view too
           small to hold it whole is refused by the child, by name, at the first frame
    weather  one kind of weather drawn over the map ("cloudy", "fog", "rain", "thunder", "snow"), a
           picture alone; None: none. A film may name "round" too, the weather its round had, which
           follows the round's seed: a frame of an agent, which never observes the seed, refuses it.
           A name there is not is refused by the child, by name, at the first frame

    frame(agent, request) -> numpy uint8 array (height, width, 3), request a frame's request's bytes
    (ModelPlay.request).
    """

    #: What a kept frame is drawn from (saga.sim.rl.ModelPlay.Keep): its frame's request.
    keep = "REQUESTS"

    #: The render child's heap at most (-Xmx).
    HEAP = "384m"

    def __init__(self, env, view=VIEW, size=None, client=None, hud=False, weather=None):
        from . import bridge
        self.env = env
        self.hud = bool(hud)
        self.weather = weather_name(weather)
        jp = env._jpype
        self._jp = jp
        self._jenv = env._env
        self.view = (int(view[0]), int(view[1]))
        if min(self.view) <= 0:
            raise ValueError("a view of %r pixels" % (view,))
        self.size = None if size is None else (int(size[0]), int(size[1]))
        if self.size is not None and min(self.size) <= 0:
            raise ValueError("an image of %r pixels" % (size,))
        self._java = os.path.join(str(jp.JClass("java.lang.System").getProperty("java.home")), "bin", "java")
        self._schema = int(jp.JClass("saga.sim.GameState").SCHEMA)
        self._content = str(jp.JClass("saga.sim.Tsv").contentHash(jp.JClass("java.io.File")(str(self._jenv.gameDir()), "config/sim")))
        self._catalog = str(jp.JClass("saga.map.Maps").catalogHash(jp.JClass("java.io.File")(str(self._jenv.gameDir()))))
        self._dynamics = int(jp.JClass("saga.sim.World").DYNAMICS)
        self._bots = int(jp.JClass("saga.sim.rl.Bots").VERSION)
        self._version = bridge.build()
        if bridge.installed():
            from .fetch_client import client_jar
            self._jar = client if client is not None else client_jar()
            self._classes = None
        else:
            self._jar = client
            self._classes = None if client is not None else bridge.classpath(None)
            self._cwd = os.path.join(bridge.repo_root(None), "Dev", "Prog", "Saga Online")
        self._child, self._key, self._home = None, None, None
        self._text = None         # (map entry, key, text) of the map the environment plays

    def now(self, agent, vector, play):
        """The frame of a question, asked now: from the frame's request of the agent's state now."""
        return self.frame(agent, play.request(int(agent)))

    def kept(self, agent, kept, i, row):
        """The i-th frame kept between questions (ModelPlay.Kept): from its request."""
        return self.frame(agent, kept.request(int(i)))

    def frame(self, agent, request):
        """Agent `agent`'s game frame of the request's bytes (the agent's slot is in the request)."""
        render = self._standing()
        try:
            img, x, y, layer = render.frame(request)
        except RenderRefused:
            self._end()
            raise
        out = self._around(img, x, y)
        if layer is not None:
            out = _laid(out, layer)
        return self._scaled(out)

    def close(self):
        """Ends the render child, if one stands."""
        self._end()

    def film(self, text, start, stop, fps, **kw):
        """A film of the one episode a replay file's text holds (Render.film's arguments): a child of
        its own, since a child films or draws frames, never both (the standing one is ended first).
        Read the answer's frames() whole, then close() this look."""
        self._end()
        self._child, self._key = self._start(text), None
        try:
            return self._child.film(start, stop, fps, **kw)
        except BaseException:
            self._end()
            raise

    def _standing(self):
        """The child of the environment's text now: the standing one where its key is that text's,
        else a new one (the last one ended first)."""
        from .env import _map_entry, render_environment
        import hashlib
        # The text is built once a map, remembered by the map entry the environment plays (the one
        # part of it that changes in an environment's life; the last alone, as one child stands at a
        # time); the key stays the text's hash
        entry = tuple(sorted(_map_entry(self._jenv).items()))
        if self._text is None or self._text[0] != entry:
            text = render_environment(self.env).encode("utf-8")
            self._text = (entry, hashlib.sha256(text).hexdigest(), text)
        _, key, text = self._text
        if self._child is not None and self._key == key:
            return self._child
        self._end()
        self._child, self._key = self._start(text), key
        return self._child

    def _start(self, text):
        import shutil
        import tempfile
        from . import bridge
        heap = "-Xmx" + self.HEAP
        if self._classes is not None:
            cmd = [self._java, "-Djava.awt.headless=true", heap, "-cp", self._classes, "saga.render.Render"]
            cwd = self._cwd
        else:
            if self._jar is None or not os.path.isfile(self._jar):
                raise RuntimeError("the game look needs the game's client: python -m pysaga.fetch_client")
            base = os.path.join(bridge.home(), "pysaga", "render")
            os.makedirs(base, exist_ok=True)
            _prune(base)
            self._home = tempfile.mkdtemp(prefix="home-", dir=base)
            # The mark the client's launcher removes a render's home by, as it ends (its one user)
            with open(os.path.join(self._home, RENDERHOME), "w", encoding="utf-8", newline="\n") as f:
                f.write("pysaga %d\n" % os.getpid())
            # Headless and no update besides -render's own: a client from before the render ignores the
            # flag and would start as a game; so it opens no window and reaches no server, and its
            # first words, not the render's, refuse it (Render)
            cmd = [self._java, heap, "-Djava.awt.headless=true", "-Dsaga.noupdate=1", "-Dsaga.home=" + self._home,
                   "-jar", self._jar, "-render"]
            cwd = self._home
        logs = os.path.join(bridge.home(), "pysaga", "logs")
        os.makedirs(logs, exist_ok=True)
        log = tempfile.mkstemp(prefix="render-", suffix=".log", dir=logs)
        os.close(log[0])
        cap = int(self._jenv.world().state().capacity)
        render = Render(cmd, cwd, log[1], self._schema, self._content, self._catalog, self._version, cap, text,
                        hud=self.hud, view=self.view, weather=self.weather, dynamics=self._dynamics, bots=self._bots)
        if self._home is not None:
            with open(os.path.join(self._home, RENDERHOME), "a", encoding="utf-8", newline="\n") as f:
                f.write("child %d\n" % render.child.pid)
        return render

    def _end(self):
        import shutil
        if self._child is not None:
            try:
                # A child that ended cleanly leaves no log; one that did not keeps it, as its refusal named it
                if self._child.close() == 0:
                    try:
                        os.remove(self._child.child.log)
                    except OSError:
                        pass
            finally:
                self._child, self._key = None, None
        if self._home is not None:
            shutil.rmtree(self._home, ignore_errors=True)
            self._home = None

    def _around(self, img, x, y):
        """The view round (x, y), where the child drew the agent's character; black beyond the picture."""
        vw, vh = self.view
        ox, oy = x - vw // 2, y - vh // 2
        out = np.zeros((vh, vw, 3), dtype=np.uint8)
        x0, y0 = max(ox, 0), max(oy, 0)
        x1, y1 = min(ox + vw, img.shape[1]), min(oy + vh, img.shape[0])
        if x0 < x1 and y0 < y1:
            out[y0 - oy:y1 - oy, x0 - ox:x1 - ox] = img[y0:y1, x0:x1]
        return out

    _scaled = PlainLook._scaled


class RenderRefused(RuntimeError):
    """A render child's refusal, said in its own words; `status` is the child's exit status, and the
    message says what it means (pysaga.render_status, the client's own table)."""

    def __init__(self, message, status=None):
        from .render_status import STATUSES
        if status is not None:
            message = "%s (exit %d: %s)" % (message, status, STATUSES.get(status, "a status this pysaga does not know"))
        RuntimeError.__init__(self, message)
        self.status = status


class Render(object):
    """A render child of the game client (its render stream), spoken to as its parent: the
    one speaker of that stream in pysaga. Started by the one door for children (pysaga.children),
    every read bounded; the handshake sends what a frame depends on -- the state's schema, the game
    content's hash and the map catalogue's, the simulation's dynamics and the built-in bots' version --
    and the child refuses a pair that does not fit, by name (RenderRefused, with both remedies). Then
    the environment's text, then frame(request) per frame, or film(...) once, the child's last."""

    #: The render stream's first words, the client's own.
    MAGIC = "saga-render 6"

    #: A request's kind, its first byte: a frame, or a film.
    ASK_FRAME, ASK_FILM = 0, 1

    #: A film's records, each opened by its tag: a frame, the track, the end record.
    REC_FRAME, REC_TRACK, REC_END, REC_CARD = 1, 2, 3, 4

    #: Which card a card's record holds.
    CARD_INTRO, CARD_END = 0, 1

    def __init__(self, cmd, cwd, log, schema, content, catalog, version, capacity, text, bound=None,
                 hud=False, view=VIEW, weather="", *, dynamics, bots):
        # The simulation's dynamics and the bots' version, which the client refuses unless they are
        # its own, have no default: a caller that left them out was refused at its first frame.
        from .children import BOUND, Child
        self.child = Child(cmd, cwd=cwd, log=log, bound=BOUND if bound is None else bound)
        self.version = version
        self.hud, self.view = bool(hud), (int(view[0]), int(view[1]))
        try:
            self.child.write(_utf(self.MAGIC) + _pack(schema) + _utf(content) + _utf(catalog)
                             + _pack(dynamics) + _pack(bots) + _utf(version)
                             + (b"\x01" if self.hud else b"\x00") + _pack(self.view[0]) + _pack(self.view[1])
                             + _utf(weather))
            # The child's first words, compared as they are read: a client with no render (one from
            # before it, fetched by --version) starts as a game and prints, and nothing it prints is
            # read as a handshake
            first = _utf(self.MAGIC)
            if self.child.read(len(first)) != first:
                raise RenderRefused("this client has no render, or speaks another: fetch a later one "
                                    "(python -m pysaga.fetch_client)", self.child.close())
            self.magic = self.MAGIC
            self.schema, self.content, self.catalog = _int(self.child.read(4)), _text(self.child), _text(self.child)
            self.dynamics, self.bots = _int(self.child.read(4)), _int(self.child.read(4))
            self.client, self.answer = _text(self.child), _text(self.child)
            if self.answer != "ok":
                raise RenderRefused("the game's client %s refused this pysaga (%s): %s" % (self.client, version, self.answer),
                                    self.child.close())
            self.child.write(_pack(capacity) + _pack(len(text)) + text)
        except BaseException:
            self.child.close()
            raise

    def frame(self, request):
        """The frame of a request's bytes: (an RGB array (height, width, 3), x, y, layer) with (x, y)
        where the viewed character was drawn in it, and layer the HUD's RGBA array of the view's size
        (height, width, 4) where the look asked the HUD, else None. A refusal is raised
        (RenderRefused) and ends the child."""
        self.child.write(bytes([self.ASK_FRAME]) + bytes(request))
        w = _int(self.child.read(4))
        if w < 0:
            why = _text(self.child)
            raise RenderRefused("the game's client refused a frame: " + why, self.child.close())
        h, x, y = _int(self.child.read(4)), _int(self.child.read(4)), _int(self.child.read(4))
        img = np.frombuffer(self.child.read(w * h * 3), dtype=np.uint8).reshape(h, w, 3)
        layer = None
        if self.hud:
            vw, vh = self.view
            layer = np.frombuffer(self.child.read(vw * vh * 4), dtype=np.uint8).reshape(vh, vw, 4)
        return img, x, y, layer

    #: Whom a film follows: a learner by its number, or a slot.
    FOLLOW_LEARNER, FOLLOW_SLOT = 0, 1
    #: The end card's words: the game's address, under its logo and beside its marks, so a video never
    #: ends on the game's card over words the game did not write. Fixed (the user, 2026-12-16).
    END_WORDS = "Saga-Online.app"

    def film(self, start, stop, fps, learner=None, slot=None, names=True, sound=True, caption="", intro=False,
             outro=False, card=(1920, 1080), scale=3, intro_logo=3, end_logo=2, marks=False):
        """A film of the episode the environment holds, the child's only request (a child that drew frames
        refuses it): a learner followed by its number, or a slot (one of the two), decisions [start, stop),
        fps frames a second, marks: each character's team colour drawn under it, the caption drawn
        into each frame, and the cards asked (intro, outro) drawn at the video's size `card`, a scene's
        pixel `scale` pixels there, the logo at intro_logo and end_logo, the end card's words the game's
        address (END_WORDS), never another's. Returns a Film, whose frames() yields each frame as
        it is read (tick, x, y, an RGB array (height, width, 3)) and then reads the track and the end."""
        if (learner is None) == (slot is None):
            raise ValueError("a film follows a learner or a slot: name one")
        by, who = (self.FOLLOW_LEARNER, learner) if slot is None else (self.FOLLOW_SLOT, slot)
        self.child.write(bytes([self.ASK_FILM, by]) + _pack(who) + _pack(start) + _pack(stop) + _pack(fps)
                         + (b"\x01" if names else b"\x00") + (b"\x01" if marks else b"\x00")
                         + (b"\x01" if sound else b"\x00") + _utf(caption)
                         + (b"\x01" if intro else b"\x00") + (b"\x01" if outro else b"\x00")
                         + _pack(card[0]) + _pack(card[1]) + _pack(scale) + _pack(intro_logo) + _pack(end_logo) + _utf(self.END_WORDS))
        return Film(self)

    def close(self):
        """Ends the child (its input closed); returns its exit status."""
        return self.child.close()


class Film(object):
    """A film's answer, read as it comes: frames() yields (tick, x, y, rgb) for each frame the child
    draws, holding none of them; the cards asked are read before the frames (cards: {CARD_INTRO or
    CARD_END: an RGBA array (height, width, 4)}); once it ends, rate, track (float32 (samples, 2),
    unscaled) and end (the child's end record: frames, samples, comparable, reached, slot, across) are set. A refusal is
    raised (RenderRefused) and ends the child."""

    def __init__(self, render):
        self.render, self.rate, self.track, self.end, self.cards = render, None, None, None, {}

    def _refused(self, tag):
        if tag < 0:
            why = _text(self.render.child)
            raise RenderRefused("the game's client refused the film: " + why, self.render.child.close())
        raise RenderRefused("the film's answer holds a record of tag %d" % tag, self.render.child.close())

    def frames(self):
        child = self.render.child
        while True:
            tag = _int(child.read(4))
            if tag == Render.REC_FRAME:
                tick = struct.unpack(">q", child.read(8))[0]
                child.read(8)   # where the follower is drawn on the map: the client's own test reads it
                w, h, x, y = (_int(child.read(4)) for _ in range(4))
                yield tick, x, y, np.frombuffer(child.read(w * h * 3), dtype=np.uint8).reshape(h, w, 3)
            elif tag == Render.REC_CARD:
                which, w, h = (_int(child.read(4)) for _ in range(3))
                self.cards[which] = np.frombuffer(child.read(w * h * 4), dtype=np.uint8).reshape(h, w, 4)
            elif tag == Render.REC_TRACK:
                self.rate, n = _int(child.read(4)), _int(child.read(4))
                self.track = np.frombuffer(child.read(n * 8), dtype="<f4").reshape(n, 2)
            elif tag == Render.REC_END:
                frames, samples = _int(child.read(4)), _int(child.read(4))
                comparable, reached = child.read(1) != b"\x00", child.read(1) != b"\x00"
                self.end = {"frames": frames, "samples": samples, "comparable": comparable, "reached": reached,
                            "slot": _int(child.read(4)), "across": _text(child)}
                return
            else:
                self._refused(tag)


#: The mark of a render's home (saga.launch.Standalone's RENDERHOME): pysaga made it for one child.
RENDERHOME = ".render-home"


def _laid(view, layer):
    """The HUD's layer (RGBA) laid over the view it was drawn for, by its alpha, in integers: the same
    bytes on every machine."""
    a = layer[:, :, 3:4].astype(np.uint32)
    out = (layer[:, :, :3].astype(np.uint32) * a + view.astype(np.uint32) * (255 - a) + 127) // 255
    return out.astype(np.uint8)


def _prune(base):
    """Removes the render homes under `base` whose child is gone: each child removes its own as it
    ends, and one left (the child killed outright) is removed here. POSIX only, where a process can
    be asked for without being touched; on Windows a left home stays."""
    import shutil
    if os.name == "nt":
        return
    for name in os.listdir(base):
        home = os.path.join(base, name)
        try:
            with open(os.path.join(home, RENDERHOME), encoding="utf-8") as f:
                lines = f.read().split("\n")
        except OSError:
            continue
        pids = [int(l.split()[1]) for l in lines if l.startswith("child ")]
        if not pids:
            continue
        try:
            os.kill(pids[0], 0)
        except ProcessLookupError:
            shutil.rmtree(home, ignore_errors=True)
        except OSError:
            pass


def _pack(n):
    return struct.pack(">i", int(n))


def _int(b):
    return struct.unpack(">i", b)[0]


def _utf(s):
    b = s.encode("utf-8")
    return struct.pack(">H", len(b)) + b


def _text(child):
    n = struct.unpack(">H", child.read(2))[0]
    return child.read(n).decode("utf-8")


def _fill(img, x, y, w, h, colour):
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x0 < x1 and y0 < y1:
        img[y0:y1, x0:x1] = colour


def _frame(img, x, y, w, h, t, colour):
    _fill(img, x, y, w, t, colour)
    _fill(img, x, y + h - t, w, t, colour)
    _fill(img, x, y, t, h, colour)
    _fill(img, x + w - t, y, t, h, colour)


class FrameStack(object):
    """Frames stacked by their ticks for a model that reads several.

    size     how many frames a stack holds at most
    spacing  the ticks between two of them

    push(frames) takes [(tick, image), ...] in tick order (an Observation's frames). get()
    returns (images, ticks): for the latest frame, and each `spacing` ticks before it, the
    latest frame at or before that tick, oldest first, as a numpy array (n, height, width, 3).
    A stack is never padded: where there is no frame for a place (the episode's start, or
    frames further apart than the spacing), it holds fewer, and `ticks` says which it holds.
    """

    def __init__(self, size, spacing):
        if int(size) < 1 or int(spacing) < 1:
            raise ValueError("a stack of %r frames %r ticks apart" % (size, spacing))
        self.size, self.spacing = int(size), int(spacing)
        self._frames = []

    def clear(self):
        """A new episode: no frame."""
        self._frames = []

    def push(self, frames):
        for tick, image in frames:
            tick = int(tick)
            if self._frames and tick <= self._frames[-1][0]:
                if tick == self._frames[-1][0]:
                    continue
                raise ValueError("a frame of tick %d after one of tick %d: clear() begins an episode" %
                                 (tick, self._frames[-1][0]))
            self._frames.append((tick, image))
        if self._frames:
            oldest = self._frames[-1][0] - (self.size - 1) * self.spacing
            keep = 0
            while keep + 1 < len(self._frames) and self._frames[keep + 1][0] <= oldest:
                keep += 1
            self._frames = self._frames[keep:]

    def get(self):
        if not self._frames:
            return None, []
        chosen = []
        i = len(self._frames) - 1
        target = self._frames[-1][0]
        for _ in range(self.size):
            while i >= 0 and self._frames[i][0] > target:
                i -= 1
            if i < 0 or (chosen and chosen[-1] == i):
                break
            chosen.append(i)
            target -= self.spacing
        chosen.reverse()
        ticks = [self._frames[i][0] for i in chosen]
        return np.stack([self._frames[i][1] for i in chosen]), ticks
