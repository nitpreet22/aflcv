# footylab

Analyse Australian rules football matches from the command line: player and team stats from
Champion Data transactions, possession-chain search, highlight clips from every camera angle, and a
computer-vision pipeline that finds the ground in each camera, tracks every player and umpire, names
their team and puts them on a map of the ground.

Every command prints a readable table or, with `--json`, data for scripts and coding agents
(`.claude/skills/footylab/SKILL.md` teaches Claude Code to drive it).

![Stats and possession-chain search in the terminal](https://github.com/nitpreet22/australian-football-analytics/raw/main/docs/media/stats.gif)

## What it does

| | |
|---|---|
| **Stats** from the transaction export, with stat definitions checked against official per-player numbers | `footylab stats player --match <id> --stats disposals,clearances` |
| **Chain search**: exact filters, free text (BM25, after `footylab search index`) or "chains like this one" | `footylab search text "intercept mark defensive 50" --match <id>` |
| **Clips** of any stat, player or chain, from one angle or all four in a grid | `footylab clips make --match <id> --player "Max Gawn" --stats hitouts --reel` |
| **Outcome models**: expected score, chain outcome, action value | `footylab models train xscore --season 2025` |
| **Ground calibration**: where the ground is in each camera's picture, every frame | `footylab ground calibrate --match <id> --period 1 --start 0:00 --end 5:00` |
| **Tracking**: players, umpires and the ball, per camera, placed on the ground | `footylab objects track ...` |
| **Teams** without any per-club training (colour + the laws' centre-bounce positions) | `footylab objects teams ...` |
| **Fusion**: one set of people on the ground from all cameras | `footylab objects fuse ...` then `footylab objects review ...` |
| **Team shape and running**: how far up the ground, length, width, metres per player-minute, with and without the ball; by ball zone, and how far each team moves after a turnover | `footylab objects shape --match <id> [--context ball-zone\|turnovers]` |
| **Player loads and heatmaps**: players named by their jersey numbers, minutes placed, running per minute, where they played | `footylab objects players --match <id> --heatmaps <dir>` |
| **Numbers and pressure at the ball**: for every located transaction, players around the ball, outnumbers, players goal-side, and whether the chain scored | `footylab objects contests --match <id> --by team,zone` |
| **Chain replays**: any possession chain as a video beside a top-down board of every player and the ball's path | `footylab objects replay --match <id> --chains <id>:<chain>` |
| **Set-ups**: numbers at every centre bounce, ball-up and throw-in, attackers against defenders at every inside-50 entry, and what came of them | `footylab objects setups --match <id>` |
| **Match report**: one shareable HTML page with all of the above, heatmaps and goal replays | `footylab report --match <id> --heatmaps --replays 2` |

A goal, from the broadcast and three fixed cameras, cut straight from the transactions
(`footylab clips make --match 166431312 --stats goals --player Jefferson --layout grid`):

![A goal from four synced angles](https://github.com/nitpreet22/australian-football-analytics/raw/main/docs/media/clip_goal.gif)

The ground found in each fixed camera (`footylab ground overlay`): the painted lines are drawn from the
fitted camera model, refined against the lines in the picture for the cameras behind the goals.

![Ground lines fitted to three cameras](https://github.com/nitpreet22/australian-football-analytics/raw/main/docs/media/ground.gif)

Tracked players and umpires in each camera, and the fused players on the ground with their team
(`footylab objects review`):

![Tracking and the fused top-down view](https://github.com/nitpreet22/australian-football-analytics/raw/main/docs/media/tracking.gif)

## Install

Python 3.11+. From PyPI, the package is `australian-football-analytics` and the command it installs is `footylab`:

```sh
pip install australian-football-analytics                    # stats, chain search
pip install "australian-football-analytics[video,models]"     # + clips (bundled ffmpeg) and outcome models
pip install "australian-football-analytics[cv]"               # + the vision pipeline (a GPU helps a lot)
footylab --version
```

From source, for development, with [uv](https://docs.astral.sh/uv/):

```sh
git clone https://github.com/nitpreet22/australian-football-analytics && cd australian-football-analytics
uv venv --python 3.12 && uv pip install -e ".[dev,cv]"
pytest -q
```

The trained models (RF-DETR player/umpire/ball detector, the 40-point ground keypoint model and a small
jersey-number classifier that runs on a CPU) are on Hugging Face:

```sh
uv pip install huggingface_hub && hf download nitpreet22/australian-football-analytics --local-dir models
```

## Your data

footylab does not ship match data. You need, for each match:

- the **Champion Data transaction export** (CSV) and its code descriptions (`Statistic Code
  Explanations.xlsx`, `transactionMetadata.json`);
- for clips and vision: the **match video** for each camera angle (broadcast, side-on, behind each
  goal), and **SportsCode tags** with the centre bounces (used to line the transactions up with the
  video).

Everything is loaded into one DuckDB file (`warehouse/footylab.duckdb`, override with `--db` or
`FOOTYLAB_DB`):

```sh
footylab data load-transactions "AFL Club TRX 2025.csv"
footylab data load-codes --xlsx "Statistic Code Explanations.xlsx" --json-file transactionMetadata.json
footylab data verify
footylab matches list --team Melbourne --round 1
footylab stats player --match 166431312 --stats hitouts,clearances --sort hitouts --limit 5
```

Video and sync:

```sh
footylab data load-tags "Centre Bounces.xml" --match 166431312
footylab video add --match 166431312 --angle broadcast "Angle 1.mov"     # also side, behind_left, behind_right
footylab sync fit --match 166431312
footylab clips make --match 166431312 --chains 166431312:6300 --layout grid
```

## The vision pipeline

For a window of the match (`--period N --start M:SS --end M:SS`, one `--bounce N`, or every
`--centre-bounces`):

```sh
M="--match 166431312 --period 2 --start 28:40 --end 29:40"
footylab ground calibrate $M --checkpoint models/keypoints.pth --device cuda   # ground in each camera
footylab objects track    $M --checkpoint models/detector.pth   --device cuda   # detect, track, place
footylab objects teams    $M                                                         # name the teams
footylab objects numbers  $M --number-model models/numbers.pth --device cpu --angles side,behind_left,behind_right
footylab objects fuse     $M                                                         # one set on the ground
footylab objects review   $M --out-dir outputs/review                                # the video above
```

How it works, in short:

- **Ground**: an RF-DETR keypoint model finds up to 40 named points of an AFL ground (`footylab
  keypoints schema`); a homography per frame is fitted to them and, for the behind-goal cameras,
  refined against the painted lines in the picture.
- **Tracking**: RF-DETR detects players, umpires and the ball; BoT-SORT
  ([roboflow/trackers](https://github.com/roboflow/trackers)) tracks them, compensating for camera
  movement; each box's feet are mapped onto the ground.
- **Teams**: no kit descriptions or per-club training. Players are split by colour (relative to the
  turf), and the two groups are named by the laws: at a centre bounce each ruck stands in their own
  defensive half (Laws 2025, 13.1), which the transactions' attacking directions turn into a team.
- **Fusion**: the cameras' players are matched on the ground moment by moment and followed over time.

### How good is it

Measured on one match (Melbourne v GWS, round 1 2025, MCG), with hand labels:

- ground position: 0.7 to 0.8 m median error for the cameras behind the goals, about 1.5 m side-on;
- teams: 89 to 91% of player detections right, umpires 29 of 30;
- fusion: about 40 players a moment for the 36 on the ground; about a third of fused tracks still mix
  two people for a while when players bunch together. Jersey-number reading (in progress) is the
  next step to fix that.

It has been tested on one ground and one pair of clubs so far.

## Training your own models

- Detector: `notebooks/rfdetrsmall_afl_player_colab.ipynb` (RF-DETR Small on Google Colab).
- Ground keypoints: label frames with `tools/keypoint-labeller/` (see `docs/keypoint-labelling.md`),
  export with `footylab keypoints export`, train with `tools/train_keypoints.py`.
- Evaluation tools for each stage are in `tools/eval_*.py`.

## Tests

```sh
pytest -q
```

Tests that need the licensed transaction export skip when it isn't present.

## Licence

Apache License 2.0 (see `LICENSE`). Third-party code, models and datasets are credited in `NOTICE`.
The code depends only on permissively licensed packages (no GPL/AGPL). Match data and video are not
part of this repository; you need your own rights to them.
