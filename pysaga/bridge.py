"""JVM startup and classpath for the Saga simulation core.

JPype runs the simulation in-process, so there is no serialisation per step and no
socket. One JVM per Python process: under a parallel runner each worker forks and
starts its own, which is why the JVM must be started after the fork, never before.

Two ways to find the simulation and its data:

- INSTALLED (the wheel): the package carries both, `_data/saga-sim.jar` and
  `_data/game/`. Nothing outside the package is read -- not SAGA_ROOT, not SAGA_BUILD:
  a developer's checkout exported in the environment would otherwise put the wheel's
  classes on another build's tables and maps, and nothing would say so (the tables'
  checksums guard a hand edit, not a build). An explicit root= is accepted only when its
  game/BUILD names the wheel's own build.
- A CHECKOUT: the repository the package sits in (or SAGA_ROOT), with the classes
  SAGA_BUILD names, else those run-local.sh says are this checkout's build as it stands
  (./run-local.sh build-dir): a build's folder is named by what it was built from, so the
  script that names it is asked, never a second reckoning of it here.
"""

import os
import pathlib
import shutil
import subprocess
import sys
import threading

_STARTED = False
_START_LOCK = threading.Lock()      # the check and the start as one: two threads never both start a JVM

# The classes are compiled with --release 21, so an older JVM cannot load them -- it
# starts, and the first class fails with UnsupportedClassVersionError out of JPype. And
# floating point is only reproducible because strictfp has been the default since
# JDK 17 (JEP 306). So the minimum is enforced, not assumed.
MIN_JAVA = 21

_DATA = pathlib.Path(__file__).resolve().parent / "_data"


def installed():
    """True when this package is the wheel, carrying its own simulation and data."""
    return (_DATA / "saga-sim.jar").is_file()


def _build_of(root):
    f = pathlib.Path(root, "game", "BUILD")
    return f.read_text(encoding="utf-8").strip() if f.is_file() else None


def repo_root(explicit=None):
    """The folder holding game/: the wheel's own data, or the checkout."""
    if installed():
        if not (_DATA / "game").is_dir():
            raise RuntimeError("This installation of pysaga is broken: %s is there and %s is not. "
                               "Reinstall the wheel." % (_DATA / "saga-sim.jar", _DATA / "game"))
        if explicit:
            mine, theirs = _build_of(_DATA), _build_of(explicit)
            if theirs != mine:
                raise RuntimeError("root=%s holds the data of build %s, and this installed pysaga is build %s: "
                                   "the simulation would run on another build's tables and maps. Leave root "
                                   "out to use the package's own data." % (explicit, theirs or "(none named)", mine))
            return str(pathlib.Path(explicit).resolve())
        return str(_DATA)
    if explicit:
        return str(pathlib.Path(explicit).resolve())
    env = os.environ.get("SAGA_ROOT")
    if env:
        return str(pathlib.Path(env).resolve())
    return str(pathlib.Path(__file__).resolve().parent.parent)


def classpath(root):
    """The simulation's classes: the wheel's jar, or where run-local.sh compiles them."""
    if installed():
        return str(_DATA / "saga-sim.jar")
    build = os.environ.get("SAGA_BUILD")
    if not build:
        script = pathlib.Path(repo_root(root), "run-local.sh")
        # The bash that runs the script: SAGA_BASH where given, else the one the PATH finds. On Windows a
        # bare "bash" is looked for in the system's folder first, and found WSL's, not Git's
        bash = os.environ.get("SAGA_BASH") or shutil.which("bash") or "bash"
        asked = subprocess.run([bash, str(script), "build-dir"], capture_output=True, text=True, encoding="utf-8")
        build = asked.stdout.strip().splitlines()[-1] if asked.returncode == 0 and asked.stdout.strip() else ""
        # The script's spelling (Git Bash's /c/... on Windows) in this Python's
        if build and os.name == "nt" and build.startswith("/"):
            build = subprocess.run(["cygpath", "-w", build], capture_output=True, text=True, encoding="utf-8").stdout.strip() or build
        if not build:
            raise RuntimeError("The checkout's build could not be asked of %s: %s"
                               % (script, (asked.stderr or asked.stdout).strip()))
    if not pathlib.Path(build, "saga/sim/rl/SagaEnv.class").exists():
        raise RuntimeError(
            "Not built: no simulation classes in %s.\n"
            "Run ./run-local.sh build" % build)
    return build


def build():
    """The build this package runs: the wheel's, or the checkout's compiled classes'."""
    if installed():
        return _build_of(_DATA) or "unknown"
    try:
        props = pathlib.Path(classpath(None), "saga", "build.properties").read_text(encoding="utf-8")
        for line in props.splitlines():
            if line.startswith("stamp="):
                return line[len("stamp="):]
    except Exception:
        pass
    return "dev"


def policy_spec(arg, prefix):
    """THE ONE RULE for an argument that names a policy file or a bot: an existing file is the file, given
    as prefix and its absolute path ("neural:", "sample:"), and anything else is a name, given as it is.
    The file is asked first, so a path holding ":" (C:\\...) is a file: a ":" was read as a bot's name
    (imitate's lag-sweep, 2026-12-02)."""
    arg = str(arg)
    return prefix + os.path.abspath(arg) if os.path.isfile(arg) else arg


def owner_only(path):
    """A file made its owner's alone: pysaga's one rule for it, the same as the game's (nothing else in
    pysaga sets or judges a file's mode). POSIX: rw-------. Windows: icacls cuts the folder's inheritance and
    gives the account full control (_owner_only_acl). Never raises past the caller's save: a file left as it
    was is said, the file named."""
    path = str(path)
    if os.name == "nt":
        _owner_only_acl(path, subprocess.run)
        return
    try:
        os.chmod(path, 0o600)
    except OSError as ex:
        _left_as_it_was(path, str(ex))


def _left_as_it_was(path, why):
    print("pysaga: %s was not made its owner's alone (%s) -- left as it was" % (path, why), file=sys.stderr)


def _owner_only_acl(path, run):
    """Windows' half of owner_only, with the program runner handed in (subprocess.run; the bridge test fakes
    icacls). The account is named by USERDOMAIN and USERNAME, else by its SID as whoami says it; a grant is
    judged by icacls' exit status alone, its words (in the console's code page) said only when it fails, and
    the file is read back after. Every way out but success passes the one exit, left, which puts the
    folder's list back (icacls /reset) once any icacls was asked: the inheritance may have been cut before
    its grant failed, and a file with an empty list is unreadable to its owner too."""
    asked = []

    def icacls(*args):
        asked.append(args)
        r = run(["icacls", path] + list(args), capture_output=True, timeout=JAVA_ASK_SECONDS)
        return r.returncode, (r.stdout + r.stderr).decode("utf-8", errors="replace").strip()

    def left(why):
        if asked:
            try:
                rc, said = icacls("/reset")
                if rc != 0:
                    why += "; its folder's list was not put back either (icacls: %s)" % said
            except (OSError, subprocess.SubprocessError) as ex:
                why += "; its folder's list was not put back either ( %s )" % ex
        _left_as_it_was(path, why)

    try:
        user, domain = os.environ.get("USERNAME", ""), os.environ.get("USERDOMAIN", "")
        rc, said = icacls("/inheritance:r", "/grant:r", (domain + "\\" + user if domain else user) + ":F")
        if rc != 0:
            who = run(["whoami", "/user", "/fo", "csv", "/nh"], capture_output=True, timeout=JAVA_ASK_SECONDS)
            sid = who.stdout.decode("utf-8", errors="replace").strip().split(",")[-1].strip('"')
            if sid.startswith("S-"):
                rc, said = icacls("/inheritance:r", "/grant:r", "*%s:F" % sid)
        if rc != 0:
            return left("icacls: %s" % said)
        try:
            with open(path, "rb") as f:
                f.read(1)
        except OSError as ex:
            return left("it could not be read back once made so ( %s )" % ex)
    except (OSError, subprocess.SubprocessError) as ex:
        left(str(ex))


def home():
    """The game's home folder, where a checkout's working files live: SAGA_HOME where it is set and
    not empty, else ~/.saga-online, as run-local.sh names it."""
    return os.environ.get("SAGA_HOME") or os.path.expanduser("~/.saga-online")


def write_text(path, text):
    """A text file the package writes whole: UTF-8 and LF on every system, whatever reads it (a program
    of another language, a person). Path.write_text names no newline before Python 3.10, which the
    package supports, and on Windows wrote CRLF; check_pysaga_text refuses it and every text open that
    names no encoding (and, writing, no newline)."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def fixtures():
    """The small maps the conformance checks use: the wheel's copy, or the checkout's."""
    if installed():
        return str(_DATA / "fixtures")
    return str(pathlib.Path(repo_root(), "tools", "simtest", "maps"))


def _libjvm(java_home):
    for rel in ("lib/server/libjvm.dylib", "lib/server/libjvm.so",
                "jre/lib/server/libjvm.dylib", "bin/server/jvm.dll"):
        p = pathlib.Path(java_home, rel)
        if p.exists():
            return str(p)
    return None


# How long the PATH's java may take to say what it is, s: a java that hangs never holds an import up
JAVA_ASK_SECONDS = 15
# macOS's /usr/bin/java is a stub that asks the registry again, and opens an install dialog with no JDK
_MAC_STUB = "/usr/bin/java"
_SAID = False


def _mac_registry():
    """The home of a JDK of MIN_JAVA or later in macOS's registry, else None."""
    if sys.platform != "darwin":
        return None
    try:
        return subprocess.check_output(["/usr/libexec/java_home", "-v", "%d+" % MIN_JAVA],
                                       stderr=subprocess.DEVNULL, timeout=JAVA_ASK_SECONDS).decode().strip() or None
    except Exception:
        return None


def _path_java(timeout):
    """The home of the java on the PATH, when it says it is MIN_JAVA or later; else None, and why."""
    found = shutil.which("java")
    if not found:
        return None, "no java on the PATH"
    if sys.platform == "darwin" and os.path.realpath(found) == _MAC_STUB:
        return None, "the PATH's java is macOS's stub (%s)" % found
    try:
        # Its own lines UTF-8 (Java 19 and later read these; an older Java ignores them, and is passed
        # over for its age): a java.home in a user's folder of letters outside ASCII comes back whole
        r = subprocess.run([found, "-Dstdout.encoding=UTF-8", "-Dstderr.encoding=UTF-8", "-XshowSettings:properties", "-version"],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "the PATH's java (%s) did not answer in %d s" % (found, timeout)
    except OSError as ex:
        return None, "the PATH's java (%s) could not be run: %s" % (found, ex)
    props = {}
    for line in (r.stderr + r.stdout).splitlines():
        k, eq, v = line.strip().partition(" = ")
        if eq:
            props[k] = v.strip()
    spec, home = props.get("java.specification.version", ""), props.get("java.home")
    major = int(spec.split(".")[-1]) if spec.split(".")[-1].isdigit() else 0
    if not home or major < MIN_JAVA:
        return None, "the PATH's java (%s) is Java %s, older than %d" % (found, spec or "of no version said", MIN_JAVA)
    return home, None


def java_homes(passed, timeout=JAVA_ASK_SECONDS):
    """THE ONE FINDER of the Java pysaga runs, for the simulation in this process (find_jvm) and for a
    tool started as a program (balance.java): each candidate's home in order, with how it was found --
    JAVA_HOME, then macOS's registry of JDKs, then the java on the PATH (when it says it is MIN_JAVA or
    later) -- each asked only when the caller asks for the next, so a good JAVA_HOME asks nothing else
    (a child process in every process that starts a JVM, each of EPyMARL's workers among them). What it
    passes over is appended to passed, for the one refusal (no_java). JPype's own choice comes last, in
    find_jvm alone: on Windows it reads only JAVA_HOME and registry keys today's JDK installers do not
    write, so a machine with Java 21 on the PATH alone found no JVM (2026-12-02)."""
    home = os.environ.get("JAVA_HOME")
    if home:
        yield home, "JAVA_HOME"
    else:
        passed.append("JAVA_HOME is not set")
    reg = _mac_registry()
    if reg:
        yield reg, "macOS's registry"
    home, why = _path_java(timeout)
    if home:
        yield home, "the PATH's java"
    else:
        passed.append(why)


def _say_chosen(where, how):
    """Which Java runs, said once a process, where it was found other than as before: the PATH's java or
    JPype's choice. JAVA_HOME's and macOS's registry's go unsaid, as they always did."""
    global _SAID
    if how not in ("JAVA_HOME", "macOS's registry") and not _SAID:
        _SAID = True
        print("pysaga: Java from %s (%s); JAVA_HOME names another" % (how, where) if os.environ.get("JAVA_HOME")
              else "pysaga: Java from %s (%s), as JAVA_HOME is not set" % (how, where), file=sys.stderr)


def no_java(passed):
    """The one refusal when no Java is found: what was tried, and what to do."""
    return ("No Java %d or later found (%s): install Java %d or later and put it on the PATH, or set "
            "JAVA_HOME to it." % (MIN_JAVA, "; ".join(passed) or "nothing found", MIN_JAVA))


def find_jvm():
    """The JVM library of the first Java java_homes finds, else JPype's own choice, else one refusal
    that says what was tried. JPype's default is whichever JVM the OS registered first, which on a
    machine with several installed is easily the oldest -- here it selected Corretto 8 while `java`
    on PATH was Temurin 21 -- so it comes last."""
    passed = []
    for home, how in java_homes(passed):
        lib = _libjvm(home)
        if lib:
            _say_chosen(home, how)
            return lib
        passed.append("%s (%s) holds no JVM library" % (how, home))
    try:
        import jpype
        lib = jpype.getDefaultJVMPath()
    except Exception as ex:
        raise RuntimeError(no_java(passed + ["JPype found none (%s)" % type(ex).__name__])) from None
    _say_chosen(lib, "JPype's default")
    return lib


def start_jvm(root=None):
    """Idempotent. Safe to call from every environment instance."""
    global _STARTED
    import jpype

    with _START_LOCK:
        if jpype.isJVMStarted():
            _STARTED = True
            return
        _start(jpype, repo_root(root))


def _start(jpype, root):
    """The start itself, under _START_LOCK."""
    global _STARTED

    # saga.sim cannot import saga.gc, so nothing here can reach AWT. Asserting
    # headless makes an accidental dependency fail loudly rather than by opening a
    # window on a training machine.
    # --enable-native-access: JPype reaches Java through JNI, which Java 24 and later
    # warn about at every start unless allowed; Java 21 accepts the option too.
    jpype.startJVM(
        find_jvm(),
        "-Djava.awt.headless=true",
        "--enable-native-access=ALL-UNNAMED",
        classpath=[classpath(root)],
        convertStrings=True,
    )

    version = str(jpype.JClass("java.lang.System").getProperty("java.version"))
    head = version.split(".")[0]
    if head.isdigit() and int(head) < MIN_JAVA:
        raise RuntimeError(
            "Java %s is too old: the simulation needs %d or later. "
            "Set JAVA_HOME to a newer JDK." % (version, MIN_JAVA))

    _STARTED = True
