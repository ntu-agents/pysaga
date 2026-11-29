# Changelog

What changed in each version of pySaga, newest first. A version's number is the game's
it simulates.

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
