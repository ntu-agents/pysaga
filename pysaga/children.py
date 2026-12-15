"""Children: the one door through which pysaga starts a program that runs beside it.

A child is started with its standard input and output pipes kept by its owner and its standard
error written to a log file of its own. Every read of its output waits at most a bound, through a
thread that reads its stream into a queue: a child that stops answering is ended and refused by
name, with its log's last lines, and never holds its owner. A child that ends is refused the same
way. Every child still standing is ended when its owner closes it and when the interpreter exits.

Its users: the game look's render (pysaga.frames.GameLook) and a video's encoder (pysaga.video.mp4). A short command that pysaga
runs to its end (bridge's build-dir ask, java's version) is no child and does not pass here.
"""
import atexit
import os
import queue
import subprocess
import tempfile
import threading
import weakref

#: How long a read waits for a child's answer by default, in seconds.
BOUND = 60.0

#: How long a child asked to end (its input closed) is given before it is killed, in seconds.
GRACE = 5.0

# Every child still standing, ended at exit
_standing = weakref.WeakSet()


class ChildError(RuntimeError):
    """A child that ended, or answered nothing within its bound: said with its log's last lines."""


class Child(object):
    """A program started beside pysaga: `cmd` (a list), run in `cwd`. Its standard error goes to
    `log` (a path; a temporary file where None). write(bytes) sends, read(n) receives exactly n
    bytes or raises ChildError, close() ends it and returns its exit status."""

    def __init__(self, cmd, cwd=None, log=None, bound=BOUND):
        self.cmd = list(cmd)
        self.bound = float(bound)
        if log is None:
            handle, log = tempfile.mkstemp(prefix="saga-child-", suffix=".log")
            os.close(handle)
        self.log = str(log)
        self._err = open(self.log, "wb")
        self._p = subprocess.Popen(self.cmd, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err)
        self._answers = queue.Queue()
        self._held = b""
        threading.Thread(target=self._pump, name="saga-child-%d" % self._p.pid, daemon=True).start()
        _standing.add(self)

    @property
    def pid(self):
        return self._p.pid

    def _pump(self):
        """The child's output into the queue, chunk by chunk; b"" at its end."""
        out = self._p.stdout
        while True:
            try:
                chunk = out.read1(1 << 16)
            except (OSError, ValueError):
                chunk = b""
            self._answers.put(chunk)
            if not chunk:
                return

    def tail(self, lines=12):
        """The last lines of the child's log."""
        try:
            with open(self.log, "rb") as f:
                text = f.read().decode("utf-8", "replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def _refuse(self, why):
        status = self._p.poll()
        said = "%s (%s)" % (why, "exit %d" % status if status is not None else "running")
        tail = self.tail()
        raise ChildError(said + ("; its log %s ends:\n%s" % (self.log, tail) if tail else "; its log %s is empty" % self.log))

    def write(self, data):
        """Sends bytes to the child; a child gone is refused by name."""
        try:
            self._p.stdin.write(data)
            self._p.stdin.flush()
        except (OSError, ValueError):
            self._refuse("the child no longer reads")

    def read(self, n):
        """Exactly n bytes of the child's answer, each wait at most the bound: a child that ended,
        or answered nothing in time, is refused by name (and ended)."""
        while len(self._held) < n:
            try:
                chunk = self._answers.get(timeout=self.bound)
            except queue.Empty:
                self.kill()
                self._refuse("the child answered nothing in %g s" % self.bound)
            if not chunk:
                self._answers.put(chunk)
                self._refuse("the child ended")
            self._held += chunk
        out, self._held = self._held[:n], self._held[n:]
        return out

    def close(self, grace=GRACE):
        """Ends the child: its input closed, then killed past `grace` seconds (GRACE; an encoder
        finishing its file is given longer). Returns its exit status."""
        try:
            self._p.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            status = self._p.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self._p.kill()
            status = self._p.wait()
        self._done()
        return status

    def kill(self):
        """Ends the child at once."""
        try:
            self._p.kill()
        except OSError:
            pass
        self._p.wait()
        self._done()

    def _done(self):
        _standing.discard(self)
        try:
            self._err.close()
        except OSError:
            pass


@atexit.register
def _end_all():
    """Every child still standing ended as the interpreter exits."""
    for c in list(_standing):
        try:
            c.close()
        except Exception:
            pass
