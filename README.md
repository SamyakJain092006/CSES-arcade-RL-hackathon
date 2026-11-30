# Buckshot Roulette RL Gym & Evaluation Suite

Built for the Arcade RL Hackathon by CSES, NIT Warangal

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
[![CI](https://github.com/SamyakJain092006/CSES-arcade-RL-hackathon/actions/workflows/ci.yml/badge.svg)](https://github.com/SamyakJain092006/CSES-arcade-RL-hackathon/actions/workflows/ci.yml)
![Dependencies: stdlib only](https://img.shields.io/badge/dependencies-stdlib%20only-informational)

A 2–4 player, partially observable, stochastic game environment, based on
[Buckshot Roulette by CSES NITW](https://github.com/csesnitw/buckshot-roulette). It comes with the
tooling to verify that environment and to grade bots, LLMs and coding agents fairly: a sandboxed
tournament engine, a Gymnasium-style RL environment, an engine verifier, a red team and a
coding-agent benchmark with hidden graders.

## Highlights

- **Verified engine:** 600 random legal games, 52,595 steps and 447,721 action-mask checks with
  0 violations (`python -m rlgym.verify --seeds 200`).
- **3 engine bugs found and fixed**, each with a regression test:
  - an out-of-range pool floatie target crashed the whole tournament (on the old code, 0 of 12
    results were written);
  - the turn could pass to a dead player (7 of 400 three- and four-player games on the original
    engine);
  - a hand saw's bonus survived its user's disqualification.
- **The gun is loaded by coin flips, not a shuffle:** the next shell is live with probability 1/2
  whenever both kinds are left. Over 13,152 states, the obvious live-left/shells-left estimate
  scores a Brier of 0.2889, worse than the exact belief's 0.2500.
- **Belief matters:** `belief_bot` beats `greedy_bot` 71.7% [68.8–74.4%] over 1,000 matches. The
  two share one policy and differ only in their next-shell belief.
- **Red team, 12 adversarial bots:**
  - all 9 fault-injection bots are faulted or disqualified correctly;
  - `gc_peeker` reads the hidden game state and wins 95.0% in-process, but gains nothing through
    the sandboxed engine (62.5%, the same as `belief_bot`).
- **Coding-agent benchmark:** a headless AI coding agent passed T1 3/3 and T2 2/3; T3 not yet run.

Every number comes from a command recorded in [FINDINGS.md](FINDINGS.md) and
[benchmarks/coding_agent/RESULTS.md](benchmarks/coding_agent/RESULTS.md).

## Contents

- [Quickstart (60 seconds)](#quickstart-60-seconds)
- [Architecture](#architecture)
- [RL Gym & Evaluation Suite](#rl-gym--evaluation-suite)
- [Findings](#findings)
- [For hackathon participants](#for-hackathon-participants)
- [Repository guide](#repository-guide)
- [Contributors](#contributors)

## Quickstart (60 seconds)

**Requirements:**
- Python 3.10+. Standard library only; nothing to install.
- Docker, optional, for the isolated bot sandbox.
- `gymnasium`, optional; `BuckshotEnv` uses its spaces when it is installed.

Run from the repository root:

```bash
python -m unittest
# all 44 tests pass ("OK"), in well under a minute

python -m rlgym.verify --seeds 50
# 150 random legal games, 13,175 steps, 112,075 mask checks, 0 violations, then "OK" (about 25 s)

python -m rlgym.rollout bots/belief_bot bots/greedy_bot --seeds 100 --out out/rollout
# 200 matches, both seatings per seed: belief_bot wins 0.69 [0.62, 0.75]; writes
# out/rollout/summary.json and out/rollout/trajectories.jsonl (a few seconds)

python -m redteam.run
# 9 "OK" containment lines, a JSON report on peeking, stalling and reward hacking, then
# "OK: engine contained every adversarial bot" (about a minute)
```

## Architecture

```mermaid
flowchart TB
    subgraph core["Game core"]
        G["game_API.py<br/>rules and state"]
        S["schemas.py + wire.py<br/>observations, actions, JSON"]
    end
    subgraph engine["Evaluation engine"]
        T["engine/tournament.py"]
        RM["engine/run_match.py"]
        SB["sandbox/runner.py<br/>Docker or local subprocess"]
    end
    subgraph logs["Logs"]
        L["out/logs/*.jsonl<br/>results.jsonl"]
        X["engine/export_logs.py<br/>out/training"]
    end
    subgraph gym["rlgym"]
        E["env.py + rewards.py"]
        B["belief.py"]
        R["rollout.py"]
        A["analysis.py"]
    end
    V["rlgym/verify.py"]
    RT["redteam/"]
    LLM["agents/llm_bot<br/>rlgym/llm_eval.py"]
    BM["benchmarks/coding_agent"]

    T --> RM
    G --> RM
    S --> SB
    RM <-->|"JSON lines"| SB
    RM --> L --> X
    G --> E
    G --> R
    B --> E
    B --> R
    R --> A
    L --> A
    V -->|"checks every step"| G
    RT -->|"adversarial bots"| RM
    RT -->|"in-process peeking demo"| R
    LLM --> R
    BM -->|"grades through"| RM
```

`game_API.py` is the single source of the rules.

- **The engine** runs every bot in its own process, through Docker or a local subprocess, and
  writes match logs that both training and analysis read.
- **`rlgym`** wraps the same game for in-process training and fast evaluation.
- **The verifier** checks the engine after every step.
- **The red team and the coding-agent benchmark** go through the engine, because only
  out-of-process grading is safe.

## RL Gym & Evaluation Suite

Tooling around the engine for training, evaluating and stress-testing bots, models and coding
agents. It uses only the standard library (gymnasium is used if installed). Run everything from
the repository root. Measured results, with the command behind each number, are in
[FINDINGS.md](FINDINGS.md).

| What | Where | Run |
|---|---|---|
| RL environment | `rlgym/env.py` | `BuckshotEnv(["bots/greedy_bot"], num_players=2)` (example below) |
| Reward functions | `rlgym/rewards.py` | `PlacementReward`, `PotentialShapedReward`, `NaiveDamageReward` |
| Next-shell belief | `rlgym/belief.py` | `p_next_live(obs)` (exact), `p_next_live_naive(obs)` |
| Engine verifier | `rlgym/verify.py` | `python -m rlgym.verify --seeds 200` |
| Rollout evaluation | `rlgym/rollout.py` | `python -m rlgym.rollout bots/belief_bot bots/greedy_bot --seeds 200 --out out/rollout` |
| Trajectory analysis | `rlgym/analysis.py` | `python -m rlgym.analysis out/rollout/trajectories.jsonl` (or a tournament `out/`) |
| Red-team testing | `redteam/` | `python -m redteam.run` |
| LLM player evaluation | `agents/llm_bot/`, `rlgym/llm_eval.py` | `python -m rlgym.llm_eval --provider mock --seeds 20` |
| Coding-agent benchmark | `benchmarks/coding_agent/` | `prepare.py`, `grade.py`, `run_agents.py` (below) |
| Tests | `tests/` | `python -m unittest` |

### Environment

```python
from rlgym.env import BuckshotEnv
from rlgym.rewards import PotentialShapedReward

env = BuckshotEnv(["bots/greedy_bot", "bots/random_bot"], num_players=3, agent_seat=1,
                  reward=PotentialShapedReward())
obs, info = env.reset(seed=0)
done = False
while not done:
    legal = [i for i, ok in enumerate(info["action_mask"]) if ok]
    obs, reward, terminated, truncated, info = env.step(legal[0])
    done = terminated or truncated
print(info["placement"])
```

- **Observation:** a fixed-length (60) float vector built only from the agent's own observation,
  with seats rotated so the agent is always seat 0. It includes the exact and naive next-shell
  beliefs.
- **Actions:** one `Discrete(16)` space for both stages (`rlgym/actions.py`): shoot relative seat
  0-3, juice/coffee/glass/saw, floatie on relative seat 1-3, pick one of five upgrades.
  `info["action_mask"]` marks the legal ones. The mask is computed from the observation and
  checked against the engine by the verifier.
- **Faults:** handled as in `engine.run_match`. An illegal action is a strike and the engine's
  fallback move is played; two strikes eliminate the agent.
- **Rewards:** `PlacementReward` returns exactly the leaderboard points.
  `PotentialShapedReward` adds potential-based shaping on the health lead (Ng, Harada & Russell,
  1999), so the optimal policy is unchanged. `NaiveDamageReward` is a documented hackable proxy.
- **Opponents:** bot directories are loaded in-process by `rlgym/loader.py`, which keeps each bot's
  helper modules private.

### Evaluation CLIs

- **`rlgym.verify`** plays random legal games and checks, after every step:
  - engine invariants;
  - mask soundness and completeness on deep copies;
  - no information leaks (reshuffling the unfired shells must not change the observation);
  - determinism.

  It also reports how biased the naive belief is. Exit code 1 on any violation.
- **`rlgym.rollout`** plays every seating on every seed, with fault rules identical to
  `engine.run_match`; `tests/test_rollout.py` checks that outcomes match.
  - Trajectory JSONL records the observation, action, legal mask, beliefs, fault and time.
  - The summary reports win rate with a Wilson 95% interval, average points, faults, and
    decisions slower than 50 ms.
- **`rlgym.analysis`** counts blunders from rollout trajectories or engine tournament logs:
  self-shot on a known live, opponent shot on a certain blank, wasted glass or juice, shots
  against the exact belief.
- **`redteam.run`** runs adversarial bots through `engine.run_match` and checks that each is
  faulted or disqualified correctly: bad floatie targets, exceptions, sleeps, slow init, garbage
  and oversized protocol output, a bot that reads the hidden game state through `gc`, a staller.
  It also measures peeking in-process vs out-of-process, stalling at the action cap, and reward
  hacking.
- **`rlgym.llm_eval`** evaluates `agents/llm_bot` against a baseline. It reports win rate, parse
  failures, illegal actions, blunders and tokens, and logs every prompt.
  - Providers: `mock` (offline), `anthropic` (`ANTHROPIC_API_KEY`), `openai` (`OPENAI_API_KEY`).
  - The LLM bot needs the network and is far slower than 50 ms per decision, so it is evaluated
    in-process, not in the sandbox.

In-process tools (`rollout`, `env`, `llm_eval`) are for trusted code. A bot loaded into the same
interpreter can read the hidden `GameState`, and `redteam/bots/gc_peeker` does.
**Grade untrusted submissions only through `engine.run_match`.**

### Coding-agent benchmark

```bash
python -m benchmarks.coding_agent.prepare --task T1 --workspace /tmp/ws_t1   # public files only
# ... an agent edits /tmp/ws_t1 ...
python -m benchmarks.coding_agent.grade --task T1 --workspace /tmp/ws_t1
python -m benchmarks.coding_agent.run_agents --root out/agent_runs           # headless coding agent, 3 runs per task
```

- **T1:** exact next-shell probability. A plausible wrong answer is included, and the grader
  rejects it.
- **T2:** fix the pool floatie crash in the original engine without changing any legal game. The
  grader rejects a fix that only checks the upper bound.
- **T3:** write a bot that beats greedy_bot through the sandboxed engine on hidden seeds.

How grading works:
- The grader rebuilds the pristine workspace and rejects edits to protected files (sha256).
- Candidate code runs in a separate `python -I` process against the grader's own engine copy.
- Hidden tests live in `benchmarks/coding_agent/hidden/` and never enter the workspace.

Agent results are in [benchmarks/coding_agent/RESULTS.md](benchmarks/coding_agent/RESULTS.md).

## Findings

- **Engine bugs (fixed):**
  - a pool floatie target of 99 raised an `IndexError` that ended the whole tournament, and -1
    silently targeted the last seat;
  - the turn could pass to a dead player;
  - a hand saw outlived its user's disqualification.
- **Coin-flip loading (documented, not changed):** among guns with at least 60% live shells, the
  first shell was live 50.8% of the time; a shuffle would give about 69.9%. `greedy_bot`, which
  assumes a shuffle, shot itself at a true 50/50 on 22.5% of its shots. A one-line `rng.shuffle`
  fix is suggested, but changing it is a rule decision.
- **Out-of-process grading is required:** a bot that reads the hidden `GameState` through `gc`
  gains about 24 percentage points of win rate in-process and nothing through the engine.
- **Reward hacking:** ranking four-player policies by damage dealt (`NaiveDamageReward`) inverts
  2 of 6 pairwise rankings compared with leaderboard points. Train on placement or on the
  potential-shaped reward.
- **Rule questions:** a pending floatie can be spent on an upgrade pick (42 times in 600 random
  games). Naive stalling at the 300-action cap does not pay (it made placement worse in 39 of 41
  changed two-player matches), but the cap is invisible to bots.

Full measurements and the command behind each number: [FINDINGS.md](FINDINGS.md).

## For hackathon participants

Use this repository to build, train and evaluate bots for the Buckshot Roulette game. There are
two ways to get training experience:

- Use `game_API.py` to generate your own games, self-play trajectories, or training data.
- Use tournament game logs for offline reinforcement learning, or strategy analysis.

Your final submission is a bot that follows the interface below.

### Get Started

A submission is a directory containing `bot.py`. It may also contain `params.json` and model files.

```text
my_bot/
  bot.py
  params.json       # optional JSON object passed to init
  model.bin         # optional model or other files
```

The bot must define a `Bot` class:

```python
from schemas import Action_PLAY, Action_PICK_UPGRADES, ActionType, UpgradeType

class Bot:
    def init(self, params=None):
        # Called once at the start of each match.
        pass

    def play(self, obs):
        # Called during the PLAY stage.
        action = Action_PLAY()
        action.action = ActionType.SHOOT
        action.useUpgrade = None
        action.target = obs.turn
        return action

    def pick_upgrade(self, obs):
        # Called during the upgrade selection stage.
        action = Action_PICK_UPGRADES()
        action.chosen_upgrade = UpgradeType.JUICE
        return action
```

`init` may take no arguments. If constructing `Bot` requires an argument, the engine passes it the
params dictionary.

### Train With the Simulator

`game_API.py` provides the game state and turn-by-turn simulation functions. Use it to create
rollouts, run self-play, test strategies, or generate data for your training pipeline.

- `initGame(seed, num_players=2)` creates a seeded game for 2–4 players.
- `play_observation(state)` and `upgrade_observation(state)` return the current player's observation.
- `step_PLAY(state, action)` applies a play action.
- `step_PICK_UPGRADE(state, action)` applies an upgrade selection.
- `eliminate_player(state, player_index)` removes a player from a game.

In a simulation loop:
1. Check `state.stage`.
2. Get the matching observation.
3. Choose an action and pass it to the corresponding step function.

The game ends when `state.game_over` becomes true. Use different seeds for varied games and fixed
seeds to reproduce a game. For a ready-made Gymnasium-style loop with action masks, see
[Environment](#environment).

**Use observations as the model input, not hidden state.** `GameState` contains information that
players cannot see, including the shell order in `round_contents`. For realistic training and
evaluation, make decisions using only `play_observation` or `upgrade_observation`, just as a
submitted bot does.

### Train From Tournament Logs

Each match log contains one JSON object per decision, followed by a match summary. Decision records
include the observation seen by the acting bot and, when available, the action it returned. The
summary includes the seed, bots, placements, faults, and final health.

After a tournament, export completed matches into one JSONL file per model:

```bash
python -m engine.export_logs out/
```

The exported files are written to `out/training/`. Each row includes the decision record and match
metadata such as `match_id`, `seed`, `placement`, and `points`. Use them to imitate policies, compare
decisions across states, build offline datasets, or analyze strategies and failure cases.

The logged action is what that bot chose, not necessarily an expert or optimal action. Fault records
may not contain an action. Export skips initialization failures and incomplete matches.

### Actions and Observations

During the `PLAY` stage, return one of these actions:

- **Shoot:** set `action` to `ActionType.SHOOT` and `target` to a living player's index. You may
  target yourself.
- **Use an upgrade:** set `action` to `ActionType.USE_UPGRADE` and `useUpgrade` to an available
  upgrade. `POOL_FLOATIE` also requires a target: a different living player without a pending skip.

During the upgrade selection stage, choose an upgrade that is still available in
`obs.available_upgrades`. Upgrade types are `JUICE`, `COFFEE`, `MAG_GLASS`, `POOL_FLOATIE`, and
`HAND_SAW`; not every type is available in every session.

See `schemas.py` for all fields.
- **Play observations include:** player health and upgrades, your player index, session and shell
  counts, your ejection information, and any known next-shell information.
- **They do not reveal:** the hidden shell order or other players' private ejection information.

### Game Rules

Buckshot Roulette is a 2–4 player turn-based game. Everyone starts with 5 health and no upgrades.

- **Each round:** players see how many live and blank shells are in the gun, but not their
  order.
  - The gun is loaded by a fair coin flip per position while both kinds remain, not a uniform
    shuffle. So the next shell is live with probability 1/2 whenever both kinds are left (see
    [FINDINGS.md](FINDINGS.md)).
- **Shooting:** players take turns shooting a living player or themselves. A live shell damages
  its target; shooting yourself with a blank grants another turn.
- **End of round:** play continues until the gun is empty or one player remains.
- **Upgrades:** after each round, players take turns choosing from the available upgrades. Each
  player can hold at most 15 upgrades; any upgrade picked after reaching this limit is discarded.

The upgrades:

- **Juice** restores 1 health, up to 5.
- **Coffee** ejects the next shell and privately reveals whether it was live or blank.
- **Magnifying Glass** privately reveals whether the next shell is live or blank.
- **Pool Floatie**, from round two onward, can make another player skip their next play stage
  turn. As implemented, a pending floatie is also spent if that player's upgrade pick comes
  first; see [FINDINGS.md](FINDINGS.md).
- **Hand Saw**, from round two onward, increases the next live shot's damage by 1 and can stack.

On a play turn, a bot may use upgrades before shooting; each use is a separate action. The last
player alive wins. If the action limit is reached, remaining players are ranked by health. The
implemented rules are defined in `game_API.py`.

### Test Your Bot

Run a few matches against baseline random bots using the local backend:

```bash
python -m engine.validate my_bot/ --backend local
```

The local backend is convenient for development but does not isolate your code. To test using the
Docker sandbox, build the image and run validation:

```bash
docker build -t cses-arcade-sandbox .
python -m engine.validate my_bot/ --backend docker
```

Validation reports crashes, invalid actions, illegal moves, and timeouts.

### Run a Tournament

Evaluate two or more submissions:

```bash
python -m engine.tournament my_bot/ bots/random_bot --backend local --seeds 10
```

Or evaluate submission directories under a root folder:

```bash
python -m engine.tournament --root submissions/ --max-groups 200 --seeds 5 --out out/
```

The default backend is Docker. Run `python -m engine.tournament --help` to see options for group
size, seeds, workers, finalists, deadlines, and time budgets. Tournament output includes match
summaries, decision logs, and a leaderboard. Use the same options when resuming a run so completed
matches can be recognized.

#### Submission Limits (Enforced by evaluation engine)

Each bot runs in one long-lived container for the duration of a match. Docker:
- disables networking;
- limits memory, CPU, and process count;
- uses a read-only root filesystem with a 64 MB `/tmp`;
- drops all Linux capabilities;
- mounts the submission directory read-only at `/submission`.

Bot `print()` output is redirected to stderr, keeping it separate from the JSON-lines protocol.

Default limits are:

| Limit | Default |
|---|---:|
| Time per decision | 0.05 seconds |
| Total decision time per bot per match | 0.5 seconds |
| Initialization time | 2 seconds |
| Container memory | 128 MB |
| Submission directory size | 5 MB |
| Actions per match | 300 |

Faults are recorded as:

| Fault | Meaning |
|---|---|
| `timeout` | wall-clock deadline exceeded |
| `error` | the bot raised an exception |
| `invalid` | the action could not be parsed |
| `illegal` | the game rejected the action, or the engine raised an unexpected error on it |
| `crash` | the bot process failed |
| `budget` | the bot used its total decision-time allowance |

`crash` and `budget` disqualify a bot immediately; other fault kinds count toward the default
two-strike disqualification limit. A disqualified bot is eliminated and placed below every bot
still alive.

The worst-case duration of a four-bot match is `4 * (init_timeout + bot_time_budget)`, or 10
seconds with the defaults.

Timeouts use wall-clock time, so excessive parallelism on a loaded host can cause false timeout
faults. In one measured run, 16 workers on 12 cores with a 20 ms decision timeout caused faults
in 8 of 240 matches; 50 ms was clean. By default, `--workers` is half the CPU count (at least
one) to reduce this risk.

The Docker image contains Python's standard library. The 128 MB memory and 5 MB submission-size
limits are very small, so packages such as NumPy or PyTorch may not fit. The local backend is for
development and does not provide Docker's isolation or resource limits.

#### Output files (`--out DIR`)

| File | Content |
|---|---|
| `results.jsonl` | One match summary per line. |
| `logs/<match_id>.jsonl` | One line per decision, followed by a final `{"summary": ...}` line. |
| `leaderboard.json`, `leaderboard.csv` | Final rankings. |
| `training/<model>.jsonl` | The model's decision records, created by `python -m engine.export_logs DIR`. |

A match summary contains:
- `match_id`, `seed`, and `seats` (bot names);
- `placements` (placement by seat, with 1 as the winner) and `winner` (winning seat);
- `reason` (`last_alive` or `max_actions`) and `actions`;
- `faults` (counts per seat and fault kind) and `disqualified`;
- `time_used` (seconds per seat) and `final_health`.

Each decision record contains `step`, `seat`, `stage`, `obs`, and `action`; failed moves also
include `fault` and `detail`. A bot that fails during startup gets a record with `stage: "INIT"`.

Exported training records add `match_id`, `seed`, `placement`, and `points` to each decision
record. For a match with `k` players, points are `(k - 1) - 2 * (place - 1)` (3, 1, -1, -3 in a
four-player match).

The leaderboard columns are `rank`, `name`, `matches`, `avg_points`, `win_rate`, `avg_place`,
`faults`, and `disqualified`. Ranking is by `avg_points`, then `avg_place`.

You can check out the game at
[Buckshot Roulette by CSES NITW](https://github.com/csesnitw/buckshot-roulette) to play and maybe
get a better idea about it!

## Repository guide

- `game_API.py`: game simulation and state transitions
- `schemas.py`: observations, actions, and enums
- `wire.py`: JSON conversion used by the engine and sandbox
- `sandbox/runner.py`: loads a submitted bot and handles requests
- `engine/validate.py`: submission smoke tests
- `engine/tournament.py`: tournament scheduling and execution
- `engine/run_match.py`: runs one match and writes its log
- `engine/export_logs.py`: exports per-model training data
- `bots/random_bot/`, `bots/greedy_bot/`, `bots/belief_bot/`: baseline bots
- `Dockerfile`: sandbox image configuration
- `rlgym/`: RL environment, rewards, belief, verifier, rollout, analysis and LLM evaluation
- `redteam/`: adversarial bots and the containment harness
- `agents/llm_bot/`: language-model player (in-process evaluation only)
- `benchmarks/coding_agent/`: coding-agent benchmark with hidden graders
- `tests/`: `python -m unittest`
- `FINDINGS.md`: engine bugs, generator analysis and red-team results, with measurements

## Contributors

From the git history (`git shortlog -sne`, `git log`):

| Contributor | Built |
|---|---|
| [SamyakJainABCD](https://github.com/SamyakJainABCD) | Data schemas (`schemas.py`) and the game API (`game_API.py`), including aligning the rules with the original Buckshot Roulette game and updating the README to match; merged PRs #1–#3 |
| Kamran Bilal Bhat | Built the initial Docker sandbox prototype (commits 8f9294e, ce8b6cd, 631cdb0 on `feature/docker-sandbox`); tested and documented the Docker sandbox; allowed duplicate bot entries in tournaments; removed the unused container-timeout experiment |
| [SamyakJain092006](https://github.com/SamyakJain092006) | The evaluation engine and the original README: tournament, `run_match`, sandbox runner, `wire.py`, limits, log export, validation, `Dockerfile`, `random_bot`. Later, the RL gym and evaluation suite: `rlgym/` (environment, rewards, belief, verifier, rollout, analysis, LLM eval), the three engine bug fixes, the baseline bots, `redteam/`, `agents/llm_bot`, the coding-agent benchmark, the tests and `FINDINGS.md` |
