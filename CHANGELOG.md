# Changelog

What changed in each version of pySaga, newest first. A higher middle number
means that the simulation changed. The last number is a build number.

## 0.4.3093 (2026-12-31)

### Added

- An agent observes its own economy: its maximum health, strength and intelligence, the experience
  it still needs, its unspent ability and skill points, its coins, the weapon in hand, what it has
  learned in each row of its ability tree and what each slot of its bag holds.
- An agent observes where each shop of the map is, in every mode.
- The state for a centralised critic holds everything a learner's own block does, and the shops.
- The JaxMARL environment can be made without the critic's state: `SagaJaxMARL(path, critic=False)`.
  Its observations then hold no `world_state`.
- Four stronger built-in bots for the full game, one an element: `full:earth`, `full:fire`,
  `full:ice` and `full:wind`. They learn abilities, spend their points, heal, and buy and use
  healing items. They perceive what a human player does (`"screen+minimap"`), whatever the learners
  perceive. The JAX environment has them too. They leave a protected enemy alone.
- The same four under the names `play:earth`, `play:fire`, `play:ice` and `play:wind` also go for
  the points in domination and for the flags in capture the flag. The JAX environment has them too.
- A player character that comes back to life is protected for 3 seconds: nothing an enemy or a
  monster does reaches it. The protection ends with the character's first attack, or when it takes
  a flag.
- An agent observes who is protected: `guarded`, in its own block, in every other character's block
  under the status group, and in the state.
- A tileset may give a ground a further picture for each other ground it lies over (`"over"`), whose edge
  shows that ground, and may name the grounds a block with a kerb is drawn against (`"against"`).
- The `observability` mode `"screen"`: a learner perceives whatever stands in the picture a player's screen shows
  round its character, 900 x 600 pixels, walls or none.
- The switch `"+minimap"` after any mode but `"full"`: a learner also knows where every living, visible character is
  and on which side, and where every flag is. `"screen+minimap"` is what a human player perceives.
- Six new maps: `"Ashring"` (71 x 45 cells), a ring road round a crater of lava; `"Glassmere"` (71 x 51), a
  frozen lake with a wooded trail on each side; `"Longspan"` (111 x 41), one causeway over a lake;
  `"Quartermoot"` (81 x 61), four quarters of four elements that play alike, for 2 to 4 teams; `"Deepgate"`
  (71 x 61), a village and the mine under it, joined by teleports; and `"Millrace"` (75 x 55), a river town
  whose ring lane has bounce stones that throw a runner clockwise.

### Changed

- A damaging shot holds whoever shoots it still for half its cooldown, 1 to 3 seconds. Before, seven
  of the shots held for half a second and the others not at all.
- Earth Aura 1, 2 and 3 take 15, 25 and 35% off a hit (20, 40 and 60% before).
- Wind Draft's pull and Wind Pressure's push move their target as fast in every direction. Along a
  diagonal they were 1.41 times as fast. Several at once move it by the mean of their directions.
- Wind Draft 1 and 2 pull 50 pixels a second (33 and 66 before).
- Shockwave 1, 2 and 3 do 0.5 times Focus damage besides their throw, and have a cooldown of 4 seconds
  (no damage and 3 seconds before).
- Ball Lightning has a cooldown of 5 seconds, holds its caster for 2.5 and flies 60 pixels a second (6,
  3 and 53.3 before).
- Explosion 1, 2 and 3 have a cooldown of 2, 2.5 and 3 seconds (1.25, 1.75 and 2.25 before).
- Earthquake 1, 2 and 3 do 1.35, 1.75 and 2.2 times Focus damage a hit (1.5, 2 and 2.5 before) and have
  a cooldown of 4, 4.5 and 5 seconds (3.75, 4.25 and 4.75 before).
- Fire Run 1 and 2 have a cooldown of 2 seconds (6 before), and a second one cannot be cast while the
  caster's last one runs. Before, several added up.
- Fire 3 does 2.75 times Focus damage (3 before).
- The built-in bots that attack look for their target where it will stand a step ahead when they
  strike. They did so only when their decisions took effect later.
- Life, Power and Focus Spring (warrior) and Drain (magician) are one ability each, the third of
  their row: the former second, which lasts 10 seconds. It asks 16 of the character's own stat and
  12 of the other (18 and 14 before), and Life Spring and Life Drain have a cooldown of 6 seconds
  (5.75 before). The former first of each, 5 seconds long, is
  gone. No row of the ability tree holds more than three abilities, so a fourth tier's `spell:`
  flag stays 0. The actions and the observation keep their size.
- A dataset made of recorded play holds what a human player perceives (`"screen+minimap"`) unless
  `--observability` says otherwise, and `pysaga.offline` collects, exports and evaluates with the same
  default (`"los"` before).
- Every built-in bot and every walking macro action steps on a bounce tile or a teleport only where no
  other way leads to its target. The bots no longer kill themselves on Longreach's bounce tiles, and
  they cross Riftholm's teleports.
- A built-in bot and a walking macro action keep the direction they walk in while it lies on a shortest
  way to their target. Before, a bot changed between two directions at nearly every decision.
- A monster keeps its direction in the same way.
- An attacking bot, and a macro action that attacks or helps a character, reaches one that only a
  teleport leads to.
- The `flag` bot, in a round that is not capture the flag on a map that has flags, no longer runs
  to the other team's flag.
- Chain Explosion and Passage hold their caster still for as long as they run, as in the game. Before,
  an agent could walk through them, while a person at the keyboard stood.
- Chain Explosion goes out from where it was cast. Before, its flames moved with a caster that was
  thrown or pulled.
- An ability that holds its caster while it runs lets it move on the first tick after it ends, one
  tick sooner for Explosion, Earthquake and Frost Nova.
- The own block has 309 numbers (215 before), another character's 76 (74 before), and an observation
  of a duel 484 (388 before). The state has 175 numbers a character (97 before). Every earlier field keeps its name and its meaning,
  and its place in the vector may have moved: read a field by its name.
- What an agent perceives of who a character is has two parts, each a reveal group with its own flag: `side`
  (`same-team` and `npc`) with `known:side`, and `figure` (the type, the element and `mega`) with
  `known:figure`. The flag `known:identity` is gone, and the word `identity` in an `observability`
  still names both.
- The observation function is number 7. A policy exported for number 4 is refused, and
  `neural:<file>:lenient` plays it by the fields' names. Recorded rounds are converted again to
  hold the new fields.
- An environment refuses a map with more than eight shops.
- A picture or a video asked with cloudy weather shows fewer clouds.
- The JAX version takes less time a step on a GPU than in 0.3.2713. On one RTX PRO 6000 with 4,096
  worlds, a duel takes a third less, and so does a team deathmatch of three against three with
  built-in bots. Capture the flag of two against two with macro actions takes 22% less with 256
  worlds, and about the same as before with 4,096 or more.

### Fixed

- A rendered frame of a stunned or rooted character no longer depends on the frame drawn before it.

### Compatibility

This is the first release of the simulation 0.4. Since 0.3.2713 the rules, the state, the observation,
the content tables, the balance constants and the built-in bots changed, and so did one default of
pySaga's, a dataset's `observability`. The two action spaces and the map generator did not.

- Trained policies: a policy exported from an earlier release is refused, and `neural:<file>:lenient`
  plays it by the fields' names. It then plays a game whose rules, abilities and bots differ from the
  ones it was trained on.
- Results: a result measured against a built-in bot before differs, since every bot walks and fights
  otherwise.
- Datasets: recorded rounds are converted again, and a dataset made without `--observability` holds
  what a human player perceives.
- Replays: a replay file of an earlier release is not expected to reach its hash. pySaga and the client
  of one release go together, as always.

| | 0.4.3093 | 0.3.2713 |
| --- | --- | --- |
| Rules | **12** (changed) | 9 |
| State schema | **5** (changed) | 4 |
| Action space | 1 | 1 |
| Macro action space | 1 | 1 |
| Observation layout | **12077751d7e3** (changed) | 8edaf1354cb4 |
| Observation function | **7** (changed) | 4 |
| Content tables | **93d39ce01d5e** (changed) | 7712db7920dc |
| Balance constants | **bab797804f27** (changed) | 9cefc23da9b2 |
| Built-in bots | **6** (changed) | 2 |
| Map generator | 28 | 28 |
| Starts, rewards and endings | **2** (changed) | 1 |

Its simulation is the game's 0.4.3093.

## 0.3.2713 (2026-12-27)

### Changed

- The middle number of a version is the simulation's, from 0.3.2684 on. It rises when the rules, the
  balance constants, the content tables, the observations, the actions, the built-in bots, the
  generated maps, or an episode's start, rewards or ending have changed. A changed map of the game,
  or a correction of the JAX environments to the game, does not raise it and is listed here.

### Fixed

- An episode with monsters no longer ends with an error when a monster chooses a new target on two
  ticks in a row. The JAX environments were not affected.

### Compatibility

| | 0.3.2713 | 0.3.2684 |
| --- | --- | --- |
| Rules | 9 | 9 |
| State schema | 4 | 4 |
| Action space | 1 | 1 |
| Macro action space | 1 | 1 |
| Observation layout | 8edaf1354cb4 | 8edaf1354cb4 |
| Observation function | 4 | 4 |
| Content tables | 7712db7920dc | 7712db7920dc |
| Balance constants | 9cefc23da9b2 | 9cefc23da9b2 |
| Built-in bots | 2 | 2 |
| Map generator | 28 | 28 |
| Starts, rewards and endings | 1 | 1 |

Its simulation is the game's 0.3.2713.

## 0.3.2684 (2026-12-22)

### Added

- `weather`, one kind of weather over the game's own frames (`image=dict(look="game", weather="snow")`)
  and over videos (`--weather`), which can show the round's own weather too. Neither has any by default.

### Fixed

- The game's own frames show the map's points: spawn flags, capture points, shops and teleports.

### Compatibility

- The game's own frames and videos need the client of this release or later (`python -m pysaga.fetch_client`).

| | 0.3.2684 | 0.3.2600 |
| --- | --- | --- |
| Rules | 9 | 9 |
| State schema | 4 | 4 |
| Action space | 1 | 1 |
| Observation layout | 8edaf1354cb4 | 8edaf1354cb4 |
| Observation function | 4 | 4 |
| Content tables | 7712db7920dc | 7712db7920dc |
| Built-in bots | 2 | 2 |

Its simulation is the game's 0.3.2684.

## 0.3.2600 (2026-12-19)

### Added

- A video clip's `marks`: each character's team colour drawn under it.
- `players`: a deathmatch of 3 to 7, everyone for themselves, starting at the map's spawn points; none
  or 2 is the duel.
- `classes`: chosen slots as warriors or magicians in place of the mode's, each keeping its team.

### Changed

- A video's `auto` window starts once every player has come near an opponent, where every player does.

### Fixed

- The JAX version reads a scenario whose spawn points make more than 65,536 starts, such as a
  Monster Attack party of seven on a map of five points, starting it from a sample of 16,384.
- Frames and videos of an episode draw its round in the episode's own mode: a domination episode's
  capture points and their counts show, and the game's windows show its teams.
- Videos move as smoothly as the game: no repeated frames, and the picture follows its character
  to the pixel.
- Videos of capture the flag show the flags, standing and carried.
- Videos of domination play a capture's count and its take.
- Videos show an item an agent used, with its picture and sound.

### Compatibility

| | 0.3.2600 | 0.3.2513 |
| --- | --- | --- |
| Rules | 9 | 9 |
| State schema | 4 | 4 |
| Action space | 1 | 1 |
| Observation layout | 8edaf1354cb4 | 8edaf1354cb4 |
| Observation function | 4 | 4 |
| Content tables | 7712db7920dc | 7712db7920dc |
| Built-in bots | 2 | 2 |

Its simulation is the game's 0.3.2600.

## 0.3.2513 (2026-12-16)

### Added

- `crf`, a video's picture quality (`--crf`); videos are about a third smaller by default.

### Changed

- A video's `auto` window prefers characters standing apart over ones on top of each other, counts
  what happens in the middle of the picture, keeps away from the map's edges where it can, and two
  clips of one episode never show the same moment.

### Compatibility

| | 0.3.2513 | 0.3.2505 |
| --- | --- | --- |
| Rules | 9 | 9 |
| State schema | 4 | 4 |
| Action space | 1 | 1 |
| Observation layout | 8edaf1354cb4 | 8edaf1354cb4 |
| Observation function | 4 | 4 |
| Content tables | 7712db7920dc | 7712db7920dc |
| Built-in bots | 2 | 2 |

Its simulation is the game's 0.3.2513.

## 0.3.2505 (2026-12-15)

### Added

- Videos of agents from replay files (`pysaga.video`, `python -m pysaga.video`): clips of episodes
  from the Java or the JAX environment, each following a learner over a window given in seconds or
  chosen as the most eventful (`auto`), in the game's own graphics and with its sound effects,
  crossfaded, with an intro and an end card, encoded as MP4. ffmpeg comes with the `video` extra
  (`pip install "pysaga[video]"`). A replay that does not reach its recorded hash is refused, unless
  only the layout of the game's state changed since, which is said.

### Changed

- A replay file records the state's schema (format version 8). When a replay does not reach its
  recorded hash, `python -m pysaga.replay` and the client name a schema that differs: a field added
  to the state moves the hash even where the play is the same.

### Compatibility

The replay format moved. A client of an earlier release refuses a replay file this pySaga writes,
so pySaga and the client of one release go together, as always. A video needs the client of this release too:
an earlier client cannot film, and says so.

| | 0.3.2505 | 0.3.2432 |
| --- | --- | --- |
| Rules | 9 | 9 |
| State schema | 4 | 4 |
| Action space | 1 | 1 |
| Observation layout | 8edaf1354cb4 | 8edaf1354cb4 |
| Observation function | 4 | 4 |
| Content tables | 7712db7920dc | 7712db7920dc |
| Built-in bots | 2 | 2 |

Its simulation is the game's 0.3.2505.

## 0.3.2432 (2026-12-13)

### Added

- Large models play characters (`pysaga.models`): `ModelEnv` asks each model when its character
  is free and lands its answer after its latency, a fallback playing in between; `ModelRunner`
  calls the models under a clock (`"paused"`, `"fixed:<ms>"` or `"measured"`). An observation
  gives the fields by name, the legal actions by name and the time a decision is given. An
  episode replays exactly, with no model.
- `awaits`: the learners whose action at a step may be -1, no decision. A replay file records it.
- Images for models (`ModelEnv(image=...)`): each observation carries the character's plain frame,
  drawn from its observation, and the frames kept between its questions with their ticks;
  `pysaga.frames.FrameStack` stacks them.
- The game look (`image=dict(look="game")`): frames drawn with the game's own pictures by the game's
  client in a process beside pysaga, showing only what the character observes.
  `python -m pysaga.fetch_client` fetches the client for an installed pysaga.
- The game look with the HUD (`image=dict(look="game", hud=True)`): the character's own ability
  bar, with its selection and cooldown, and its health, strength and intelligence bars, laid over
  its view as a player's window shows them.
- The game's rules also run in JAX (`pysaga.jaxenv`), which steps many worlds at once on a GPU,
  with environments for JaxMARL (`SagaJaxMARL`) and Mava (`SagaMava`). It covers duels, team
  deathmatch, domination, capture the flag and Monster Attack with every ability and item, with
  progression and with the map's monsters, on every shipped map and on generated maps, and gives
  the game's own result step for step.
- The JAX version plays a set of maps (`map_seed="set"`, or a list in `map_name`): each episode
  on one map of the set, chosen by its key.
- The JAX version plays trained opponents that draw their actions (`sample:`), decide at their
  own rate, are bound by their fields' names (`:lenient`) or were trained with progression.
- The JAX version plays trained opponents of either action space beside learners of either.
- The JAX version plays every built-in bot as an opponent.
- The JAX version plays the macro action space (`action_space="macro"`); a macro action runs as it
  does in the game.
- An episode played in JAX is saved as the game's replay file (`pysaga.jaxenv.replay.save`), each
  episode by its actions and the state it ended in, which holds its seed; `pysaga.replay` plays it
  and checks it to its hash.
- `VecSagaEnv.export(folder)` writes a scenario's export (`.sagax`) for the JAX version. An export
  written by another version, or of a scenario the JAX version cannot play, is refused with the
  reason.
- `pool`: the most abilities and timed items in use at once in a world, 64 by default. A cast
  or a timed item used when the pool is full is refused. A replay file records it.
- A dataset's `datasheet.json` names the version of the observation its rounds were converted
  with (`observation`).
- `python -m pysaga.epymarl.check_vec_runner <checkout> --device cuda` (or `mps`) checks the
  vectorised runner with its batch and policy on that device.
- `reward` takes weights as text, `"damage_dealt:0.01,kill:5"`, which a command line can pass
  (EPyMARL's `with env_args.reward=...`). A reward of weights is named by that text
  (`reward_name`).
- A set of maps: `map_name` takes a list of maps, and `map_seed="set"` with `map_set_size` (64 by
  default, at most 1,024) a set of maps generated from one `gen:` spec. An episode of seed `s`
  plays map `s` mod the set's size.
- A replay file records where each episode started and the file each trained opponent played.
  An episode whose opponent's file has changed since is refused with the reason.
- `VecSagaEnv.describe_obs(i, agent_id)` describes world `i`'s observation of a learner by its
  fields' names, and `obs_field_names(agent_id)` names the fields.

### Changed

- The observation shows what the learner's own hotbar holds: each slot's ability by its place in
  the ability tree, its row and tier as a cast is named (`slot:0:row` ... `slot:8:tier`), 0 for an
  empty slot. The critic's state holds every character's.
- The world's state records each character's last cast: its ability, where its picture stands
  and its tick. No observation or critic's state holds it.
- Each round `imitate.dagger` returns also gives its clone's agreement with the expert by the
  expert's margin (`margin_agreed`, `margin_disagreed`), as `imitate.run` gives them with a shadow.
- The observation shows the objectives: the learner's own deaths in every mode; in domination, a
  place for each capture point (where it is, which team holds it, which team is capturing it and
  the count); in every mode with teams, each team's score and the score limit; and in Monster
  Attack, the players' deaths, the lives and the players present. The critic's state holds the
  same. The own block grows from 120 numbers to 197.
- Domination on a map with more than 8 capture points is refused, with the map and its count in
  the message.
- With `auto_reset=True`, a world's `episode_info` and `get_stats` after the step that ended its
  episode give the ended episode's figures and winner, not the new episode's; `episode_seed` gives
  the seed of the episode under way; and `save_replay` writes each world's episode since its last
  reset, automatic or not, which replays to its hash.
- Every named reward (`dense`, `sparse`, `zero`, `ladder`) is a weighted sum of the reward terms,
  the same one a dictionary of weights gives. The rewards are the same, but a reward of zero may
  now be `-0.0` where it was `0.0`, or the reverse.
- `zero_sum` computes in single precision, in a fixed order, so a zero-sum reward's last digits
  may differ from before.
- An action that is an order -- selecting a slot, using an ability, learning, placing, clearing,
  spending a point, buying, using an item -- now takes effect at the start of the step, on the
  state the agent observed. Moving and stopping take effect as before. A cast lands one tick
  sooner than it did.
- Each order has the conditions it has for a player: a stunned or thrown agent may buy, use an
  item and spend points, and a dead one may select a slot, learn, place, clear and spend. The
  action mask offers them so. An agent can use an ability from the step after the one it comes
  back to life on, not on that step.
- In the macro action space an attack on a character who comes back to life on the next step is
  no longer offered.
- The simulation computes in integers alone, and a fraction of the content tables is a whole
  number of hundredths. A state moves only where a floating-point result did: a resistance's
  share at a tie of a half, a bounce's heading off the eight compass directions, the experience
  to the next level past level 35, and a damage past 32,767, which is now held there instead of
  wrapping.
- A view cone decides in whole numbers too. A character exactly on the edge of a cone of 180
  degrees or more is now seen.
- Each element of an observation and of the state is one division of two whole numbers, so
  a value may differ from before in the last bit of a float.
- Every random draw of the simulation is a function of the seed, the step, where it is drawn
  and what it is drawn for, never of the draws made before it. An episode of a given seed
  plays out differently than before: its random start, the monsters' strolls, stands and
  picks, the Monster Attack spawner's choices and a kill's credits. A sampling policy
  (sample:) draws another sequence for a given seed.
- A state record holds the episode's seed in place of the random generator's position.
- `low_health(f)` takes its share to two places at most, and a finer one is refused. A mask's
  parameter is a whole number.
- A character walks at most 495 pixels a second, whatever its buffs, equipment and potion add;
  no character of today's content walks faster. The speed an observation shows is unchanged.
- No step depends on the order its characters and abilities are handled in. Abilities running in
  the same step act on the state the step found, and their effects on one character are combined:
  changes to a figure are added and the figure is held to its bounds once. A state moves where two
  effects met on one character in one step, for example a heal and a drain on a character near
  full health.
- A character pulled by two pulses in one step walks one straight line of their combined length,
  so a pulled character's path can differ by a pixel or two from before.
- Orders of one step are judged on the state the step found. When more abilities and timed items
  are started than the pool has room for, the characters listed first get them and the others'
  are refused.
- Experience earned in one step is worked out from the levels at the step's start and added at
  its end, and a Monster Attack hunter picks from the targets as the step found them.
- A thrown character that hits a wall turns back on an axis it moves along, and a throw
  starting on ground that cannot be walked stops at the first wall.
- An opponent `skillup:<bot>` takes one of the game's built-in bots alone. A trained policy
  (`neural:<file>`) inside it is refused with the reason.
- An opponent `guard:<slot>` or `attack:<slot>` naming no slot of the scenario, and a `capture` or
  `defend` opponent where a map of the scenario, or of its set, has no capture point, are refused
  when the opponent or the map is set.
- A replay file names a map file by its name alone and plays it from the map's text it carries,
  so a replay plays from any folder. An export names no folder of its own, so one scenario run
  from two folders makes one export.
- A dataset names a trained policy by its file's name alone, without its folder.

### Fixed

- `describe_obs` gives the raw values where `normalise` is given, as documented. It gave the
  normalised ones.
- A character thrown nearly horizontally into a wall's top or bottom edge died at once; it now
  bounces back once.
- `runner=vec` runs on a GPU (`use_cuda=True`). It stopped at its first step, the environment's
  values being on another device than the batch.
- A replay file of an environment with a reward of weights replays; a file written before by such
  an environment still cannot.

### Compatibility

The rules, the state schema and the content tables moved, and the observation function has a
number of its own; the action space is unchanged. The table below
gives each number, this release's and the last's.

- The rules: an order takes effect at the start of a step, with its own conditions, and a
  player in a round starts knowing the weapon strike; the simulation computes in integers; a
  walk has a top speed; every random draw is keyed by the seed, the step and what it is drawn
  for; no step depends on the order its characters and abilities are handled in; a thrown
  character turns back on an axis it moves along.
- The state schema: a state record of the last release's schema is read and lifted, its
  resistance and a retaliation's amount becoming hundredths.
- The content tables hold the same numbers, a fraction's column renamed for hundredths
  (`rFactor100`) and a shot's speed given to two places.
- Trained policies: the observation function's number rises and the observation is wider. A
  policy file names the observation function it was trained on, and this release refuses one
  trained on the last release's or one that names none: a policy trained before needs training
  again.
- Datasets: a round's `dynamics` is the rules' number it was recorded with, the table's Rules, so
  a round recorded from this version on has the new one. `--dynamics` and
  `offline.load(dirs, dynamics={...})` choose by it.
- Replays: a replay file reaches its recorded hash with the version that wrote it. Played with
  this version, an episode may end on another hash, which is said. A replay file's format moved:
  an older version refuses a new file with its reason, and this version reads every older file.

| | 0.3.2432 | 0.3.1822 |
| --- | --- | --- |
| Rules | **9** (changed) | 3 |
| State schema | **4** (changed) | 1 |
| Action space | 1 | 1 |
| Observation layout | **8edaf1354cb4** (changed) | 32351223be38 |
| Observation function | **4** (changed) | not recorded |
| Content tables | **7712db7920dc** (changed) | b6c1c95f0742 |
| Built-in bots | 2 | 2 |

Its simulation is the game's 0.3.2432.

## 0.3.1822 (2026-12-07)

### Changed

- Making a bot key (`-makebotkey`) needs an account whose email is confirmed; the game's
  account page sends the link to confirm it.

### Compatibility

| | 0.3.1822 | 0.3.1814 |
| --- | --- | --- |
| Rules | 3 | 3 |
| State schema | 1 | 1 |
| Action space | 1 | 1 |
| Observation layout | 32351223be38 | 32351223be38 |
| Content tables | b6c1c95f0742 | b6c1c95f0742 |
| Built-in bots | 2 | 2 |

Its simulation is the game's 0.3.1822.

## 0.3.1814 (2026-12-07)

### Changed

- The worlds of a `VecSagaEnv` on one map share what the game reads of it: the macro action
  space steps about 8% faster over 64 worlds.
- The game client the docs name is now `saga-online.jar`, from the same downloads repository.

### Fixed

- A macro chosen on the step a character comes back to life no longer begins and ends at once:
  an attack on that character, or any macro of the agent itself, does nothing there, and the
  agent decides again at its next step. `can_begin` no longer offers them.

### Compatibility

| | 0.3.1814 | 0.3.1796 |
| --- | --- | --- |
| Rules | 3 | 3 |
| State schema | 1 | 1 |
| Action space | 1 | 1 |
| Observation layout | 32351223be38 | 32351223be38 |
| Content tables | b6c1c95f0742 | b6c1c95f0742 |
| Built-in bots | 2 | 2 |

Its simulation is the game's 0.3.1814.

## 0.3.1796 (2026-12-06)

### Added

- A second action space, `action_space="macro"`: a player's clicks. A step, a walk to one of
  64 fixed regions or to a landmark (a shop, a start point, a capture point, a flag), an
  attack on a character followed until it ends, a cast on an ally, an untargeted use, and the
  same learning, shopping and item actions. The game carries a macro out over many decisions;
  between an agent's decision points its mask holds continue alone. `macro_interrupts`
  (`damaged`, `enemy_seen`, `ally_down`, `low_health(f)`) and `macro_check` make it decide
  sooner, `masks` narrows what it is offered (thirteen named masks), and `mask_fn` sets a custom
  mask. The mask works out no route: a macro chosen that cannot be carried out does nothing,
  and the agent decides again. `describe_actions()` names every action; `at_decision_point()`,
  `decided()` and `macro_ticks()` report per agent, outside the episode's info. On `SagaEnv` and
  `VecSagaEnv` (which refuses `mask_fn`), and in EPyMARL's config, where several masks or
  interrupts are one string separated by `;`.
- `pysaga.MacroLevel`: one transition per agent and macro, its reward summed and discounted
  over the macro's steps, for independent learners.
- A policy trained in the macro action space records it, its masks and interrupts in its file
  and plays by them, as a bot and in a scripted slot. Its export is refused while the
  environment has a `mask_fn`, unless `drop_mask_fn=True`, and the file then says a mask was
  dropped.
- `pysaga.dataset` labels a recorded round in the macro action space (`action_space`,
  `--action-space macro`): a click as its macro, a walk by the nearest walk the space offers,
  with `label_distance` and each episode's walk labels in the summary. A bot that played the
  macro action space is labelled with its own choices exactly.

### Changed

- A replay file's format is version 4, and it names the macro action space where an episode
  played in it. An older pySaga does not read such a file.
- The simulation's licence permits a commercial party's research whose results are published,
  and teaching at a school or university where tuition is paid. Publications that use it must
  cite the pysaga repository.

### Fixed

- With more than one learner, the masks of `get_avail_actions` and of `VecSagaEnv` gave every
  learner but the last the last learner's targets: a learner's targeted casts were offered or
  refused by another character's list. Every version since 0.2.1082 has it. A trained policy
  playing in the game, which is asked one agent at a time, had the right mask.
- In Monster Attack, once a monster's slot had been freed, a learner's targeted action could aim
  at another character than the one its observation and its mask named, or at none. It now
  aims at the character of the block it names. A replay of a Monster Attack episode recorded
  by an earlier version may no longer reach its hash.

### Compatibility

| | 0.3.1796 | 0.3.1742 |
| --- | --- | --- |
| Rules | 3 | 3 |
| State schema | 1 | 1 |
| Action space | 1 | 1 |
| Observation layout | 32351223be38 | 32351223be38 |
| Content tables | b6c1c95f0742 | b6c1c95f0742 |
| Built-in bots | 2 | 2 |

Its simulation is the game's 0.3.1796.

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
