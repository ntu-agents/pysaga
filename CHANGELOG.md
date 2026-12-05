# Changelog

What changed in each version of pySaga, newest first. A version's number is the game's
it simulates.

## 0.3.1742 (2026-12-05)

### Added

- `loadout` gives chosen slots their own hotbar and weapon in place of the kit's:
  `loadout={slot: {"abilities": [...], "weapon": n}}`, on `SagaEnv` and `VecSagaEnv`, and in
  an EPyMARL config file. The game refuses a bar or weapon no character could hold when the
  environment is made, with the reason. A replay file records it.

### Changed

- The `kite` bot stands still while its shot recharges inside its band, where it walked to and
  fro. It fires and stands only where its shot reaches an enemy it sees, and walks closer to one
  behind a wall or beyond the shot's reach. With an ability that is no shot, such as the weapon
  strike, it closes and attacks with it. `kite:MIN:MAX` with a band narrower than 13 px is refused.
- A replay file names the version of the game's rules it was played under and, where a
  built-in bot played, the bots' version. `pysaga.replay` says where either differs from the
  installed version's, and gives it as the reason when a hash is not reached. A native dataset
  names the bots' version where a built-in bot played.
- A replay file's format is version 3, and it names a loadout only where one was given. A
  file of a newer version than the installed pySaga reads is refused, where it would have
  replayed to a wrong hash. An older pySaga does not read a file that names a loadout.

### Compatibility

- The built-in bots are version 2, a number the compatibility table now names. Results
  measured against `kite` before differ, and a replay file in which `kite` played, recorded
  before, does not reach its hash.

| | 0.3.1742 | 0.3.1645 |
| --- | --- | --- |
| Rules | 3 | 3 |
| State schema | 1 | 1 |
| Action space | 1 | 1 |
| Observation layout | 32351223be38 | 32351223be38 |
| Content tables | b6c1c95f0742 | b6c1c95f0742 |
| Built-in bots | **2** (changed) | not recorded |

Its simulation is the game's 0.3.1742.

## 0.3.1645 (2026-12-02)

### Added

- Java is found on the PATH when `JAVA_HOME` names none and the system registers none:
  a `java` of version 21 or newer there is used, and said once. When no Java is
  found, the error names what was tried.
- `python -m pysaga.epymarl` clones EPyMARL at a fixed commit (`--ref` names another; a fork given
  by `--url` is cloned at its head). It says when a checkout is from before EPyMARL's own fix of its
  run folder names, which `git pull` updates, and refuses such a checkout on Windows, where its run
  cannot save a model.
- `python -m pysaga.epymarl --needs` prints the pip specs an EPyMARL run needs, one a line.
- The quickstart has a paragraph for Windows.

- A recorded round's dataset names each episode's `input_delay` in its JSON: how many ticks ahead
  that player's actions were sent, -1 for rounds recorded before it was kept. A player who comes
  back at another delay starts a new episode.

### Changed

- `python -m pysaga.imitate lag-sweep` takes an argument that is an existing file as a policy file,
  a path holding `:` included, and names it by its absolute path; anything else is a bot's name.
- The default map Ravenford is renamed Stoneybridge: `map_name="Stoneybridge"`. The name
  Ravenford is no longer found.
- A Mega Monster is hit anywhere on its picture, twice its kind's size: a box or an area that
  reaches any part of it hits it. Every other character is hit at its position as before.
  Rounds played under this rule have `dynamics` 3.
- A map's scatter stands an object on the cell it draws by its first cell that is no overhang
  (a tree's trunk), keeps its body (every cell but its overhangs) inside the scatter's area, and
  puts no cell of it on a cell a `path` layer painted last.
- Sand grows nothing: a plant's foot never stands on it. The shipped maps Frostmere and Riftholm
  changed with it, so their simHashes did.
- A replay's map is written with every scatter as the objects it placed.
- A recorded round's raw layer (`--raw`) is refused when its recording holds a header that is not
  known to be free of players' names; the name in a `joined` header is replaced like the others.
- A joining player's recording holds no tick from before the join: the ticks its world stepped
  alone before the joining state arrived are left out.
- A recorded round's dataset ends every episode at a gap in the round's ticks (a stretch the
  recordings disagreed on, or a round left empty and entered again), as a timeout; episodes after
  the gap begin anew.
- In a checkout on Windows, the package finds its build through the `bash` the `PATH` names (Git
  Bash's), or the one `SAGA_BASH` names, where it found the system's.
- On Windows, a recorded round's dataset keeps its map of players' names readable by the
  account alone.

### Compatibility

The rules are 3 (they were 2): a Mega Monster is hit anywhere on its picture. The state schema,
the action space, the observation layout and the content tables are unchanged.

- Trained policies load and run as before. A round with Mega Monsters (Monster Attack) plays
  differently from the rounds they were trained on; a round without one steps as before.
- Datasets: a round recorded before this version has `dynamics` 2, a round recorded from it on
  has 3. `--dynamics` and `offline.load(dirs, dynamics={3})` choose by it.
- Replays: a replay file reaches its recorded hash with the version that wrote it. Played with
  this version, an episode in which a Mega Monster is hit may end on another hash, which is
  said. A replay file that names the map Ravenford is no longer played.

| | 0.3.1645 | 0.3.1384 |
| --- | --- | --- |
| Rules | **3** (changed) | 2 |
| State schema | 1 | 1 |
| Action space | 1 | 1 |
| Observation layout | 32351223be38 | 32351223be38 |
| Content tables | b6c1c95f0742 | b6c1c95f0742 |

Its simulation is the game's 0.3.1644.

## 0.3.1384 (2026-11-29)

### Added

- `input_source` in recorded-play datasets, one per decision: where the labelled input
  came from -- `0` a key or button pressed, `1` a click's goal (the game turning a click
  into walking and casting), `2` a bot, `-1` not known (a no-op label, or a recording made
  before sources were recorded). Each episode's JSON counts the three.

### Changed

- An episode in team deathmatch, domination and capture the flag starts only at the
  spawn points the map gives each team; a spawn point with no team serves deathmatch and
  Monster Attack, as in the game, and in Monster Attack every spawn point serves, capture
  points included. A team with no spawn point to start at is refused at reset, naming it.
- A map file edited on disk is read again at the next reset, with or without
  `set_map_source`; an unchanged file is not read again.

### Fixed

- After `load_state()`, the next reset plays the map of the source set with
  `set_map_source`, whether or not a reset came between `save_state()` and `load_state()`.
- `map_info()` names the source of the episode under way, also after `set_map_source`
  until the next reset and after `load_state()`.

### Compatibility

| | 0.3.1384 | 0.2.1082 |
| --- | --- | --- |
| Rules | 2 | 2 |
| State schema | 1 | 1 |
| Action space | 1 | 1 |
| Observation layout | 32351223be38 | 32351223be38 |
| Content tables | b6c1c95f0742 | b6c1c95f0742 |

Its simulation is the game's 0.3.1384.

## 0.2.1082 (2026-11-19)

### Added

- `zero_sum` option on `SagaEnv`, `VecSagaEnv` and `saga.yaml`: zero-sum rewards,
  applied after the win reward, over every slot, scripted bots included:
  - `none` (the default) leaves the rewards as they are, to the bit;
  - `opponents`: each agent's reward less the mean, over the other sides, of each
    side's mean reward;
  - `all`: each agent's reward less every agent's mean;
  - `team`: a side's total less the other sides' mean total, the same for every member.

  A side is a group of agents who are not each other's enemies: a team in a team mode,
  each player alone in a duel or a deathmatch. Refused with fewer than two sides
  (Monster Attack), with `common_reward`, and with a reward written in Python.
- Replay files record `zero_sum`.

### Compatibility

Rules, state, action space and observation unchanged from 0.2.1070.
