---
name: footylab
description: Analyse AFL matches with the footylab CLI - player and team stats from Champion Data transactions, SportsCode tags, and highlight clips cut from the four synced camera angles (broadcast, side, behind each goal). Use when a sports scientist asks for AFL stats, player or team comparisons, or video clips of events such as hitouts, clearances, goals or centre bounces.
---

# footylab

`footylab` turns a club's match data into answers and video. Every command takes `--json` (result on
stdout, messages on stderr) and `--db` (default `$FOOTYLAB_DB` or `warehouse/footylab.duckdb`). Run
`footylab <group> <command> --help` for options; `footylab data schema --json` describes every table.

Exit codes: 0 ok (also for no rows), 2 bad option or value (the message lists valid ones),
3 missing data (the message says which command loads it), 4 a check failed, 1 anything else.

## Before answering

1. `footylab data status` — what is loaded. If tables are missing, load them (below).
2. `footylab matches list --team <part of name> [--round N] --json` — find the `match_id`. Team
   names are as exported (e.g. "GWS GIANTS", "Gold Coast SUNS"); any part of a name matches.
   `--season` means every match in the export for that year, all rounds as exported.
3. `footylab stats list --json` — the stat names. Each lists its codes and how it was verified;
   say so when you report a stat that is only defined from code names, and that clangers can read
   1 lower than official for some players.

## Loading data (once per export)

```sh
footylab data load-transactions "assets/AFL Club TRX 2025.csv"
footylab data load-codes --xlsx "assets/Statistic Code Explanations.xlsx" --json-file assets/transactionMetadata.json
footylab data load-tags "assets/Centre Bounces.xml" --match 166431312
footylab data verify            # scores rebuild from events for every match; exit 4 if not
footylab video add --match 166431312 --angle broadcast "assets/Angle 1.mov"     # also side, behind_left, behind_right
footylab sync fit --match 166431312   # one offset per quarter from centre bounces; exit 4 if a quarter fails
```

Before clipping a match, check it is ready: `footylab video list --match <id>` (one row per angle)
and `footylab sync show --match <id>` (one offset per quarter). If either is empty, register the
videos or run `footylab sync fit` (see Loading data). `angle_offset_s` in `video list` is how far one
angle's file runs ahead of the others (0 for aligned club exports); it isn't the sync.

## Stats

```sh
footylab stats player --match 166431312 --stats hitouts,clearances --sort hitouts --limit 5 --json
footylab stats player --season 2025 --player "Max Gawn" --totals --json        # with a games column
footylab stats player --season 2025 --team melbourne --per-game --sort clearances --json   # averages per game
footylab stats team --season 2025 --stats inside_50s,clearances --totals --json  # with <stat>_against
```

For anything the stat catalogue doesn't cover, query DuckDB directly (read-only):
`python -c "import duckdb; print(duckdb.connect('warehouse/footylab.duckdb', read_only=True).sql('...'))"`.
Key facts about `events`: one row per player involvement, keyed by (match_id, match_trx_id,
sequence); `period_secs` is time since the quarter started; chains are `initial_trx_id` to
`final_trx_id` with `initial_state`/`final_state`; `truex/truey` are metres from the centre.
The `chains` table has one row per possession chain with positions oriented to the team in
possession (+80 is its attacking goal), outcome, points, disposals and the margin when it started;
`footylab data schema --table chains` describes every column.

## Clips

```sh
footylab clips make --match 166431312 --player "Max Gawn" --stats hitouts --dry-run --json   # check the plan first
footylab clips make --match 166431312 --player "Max Gawn" --stats hitouts --angles broadcast,side --reel
footylab clips make --match 166431312 --team Melbourne --stats centre_clearances --layout grid
```

- A clip runs `--before` (4 s) to `--after` (6 s) around each moment; nearby moments merge.
- `--limit N` keeps the first N clips in match order.
- Encoding takes about 10-12 s per clip per angle on this machine. Use `--dry-run` (it also shows
  the reel paths) and `--limit` before cutting a whole match, and run long jobs in the background.
- The label (quarter, clock, player, code) is burned in bottom-left; `--no-label` for clean video.
- Output goes to `outputs/clips/<match_id>/<name>/` with `manifest.json` (every clip's moments,
  times and files). Existing files are kept, so re-running fills gaps (more clips, more angles).
  Re-running with different `--before/--after/--merge-gap/--layout` or labels into the same folder
  exits 2; pass `--name` for a new folder or `--force` to re-encode.
- The broadcast angle often shows replays or close-ups; side and behind-goal angles always show
  the play. To check the sync by eye: `footylab clips make --match <id> --codes CEBO --layout grid --before 1 --after 3 --limit 3`.

## Finding passages of play (search)

Possession chains are the unit: `<match_id>:<chain_id>` references come back from every search
and go straight into `footylab clips make --chains`.

```sh
# exact: use filters for anything with counts, order, zones or players (it is exact; text search is not)
footylab search chains --match 166431312 --team melbourne --start cb --hitout-won --inside-50-within 3 --json
footylab search chains --season 2025 --team gws --outcome turnover --end-zone D50 --min-pressured 1 --json
footylab search chains --match 166431312 --involving "Petracca" --outcome score --json
footylab search chains --match 166431312 --where "c.duration_s > 60 AND c.disposals >= 8" --json   # raw SQL escape hatch
# fuzzy: words that don't map to a filter ("intercept", "smother", "bounce", a player's name)
footylab search index                     # once after loading data (about 10 s)
footylab search text "intercept mark defensive 50" --match 166431312 --k 10 --json
# "find more like this one", across a season
footylab search similar 166431312:6300 --season 2025 --k 10 --json
# then watch them
footylab clips make --match 166431312 --chains 166431312:100,166431312:6300 --before 2 --after 3 --layout grid
```

- `total` is the full count; `--limit` (default 50) only caps the rows returned.
- Read `footylab data schema --table chains` before writing `--where`. A text result's `score` only
  ranks results within one query; check the `description` before trusting a match.
- `video_s` in results is the time on the match video (null when the match isn't synced).

## Models

```sh
footylab models list --json                       # which models exist and are trained
footylab models train xscore --season 2025        # ~30 s; cross-validated by match against a baseline
footylab models card xscore --json                # data, features, log loss / Brier vs baseline, calibration
footylab models predict xscore --match 166431312 --by player --json   # also --by team|match|row
```

- `xscore`: expected points of a shot (6 P(goal) + P(behind)). `actual_minus_predicted` per
  player is finishing above or below expectation; small samples (a few shots) are noise.
- `chain_outcome`: how a possession chain ends (goal, behind, turnover, stoppage, end of quarter)
  from how and where it starts; `expected_points` is what the start was worth. Per team it shows
  whether a side converted the possession it won. Only modestly better than its baseline (see the
  card), so treat single matches as indicative.
- `action_value` (VAEP for AFL): every on-ball action's `rating` is the change, in points, of the
  expected next score within 10 actions from the acting team's side. `--by player` sums ratings
  (with per-game and the action types contributing most). Positive = created scoring position,
  negative = gave it away. Handballs and tackles have no position in the export, so they inherit
  the last known one; ratings for them are rougher. Totals carry a positive offset (about 140
  per team per game), so compare players and teams with each other rather than with points; the
  difference between two teams' ratings in a match tracks the final margin (r = 0.999 over 2025).
- Predictions are stored in `predictions_<model>` for SQL joins (e.g. with `events` on
  match_id, match_trx_id). Quote the card's evaluation when you report a model's numbers.

## Ground keypoints (labelling data for the pitch model)

One schema of 40 ground keypoints in metres serves all four angles; `docs/keypoint-labelling.md`
explains the coordinates (L/R ends, near/far wings) and the labelling rules.

```sh
footylab keypoints schema --match 166431312                  # the 40 points for that venue, as a table
footylab keypoints frames --match 166431312 --per-angle 25 --out outputs/keypoints/frames
footylab keypoints export outputs/keypoints/frames labels.json --out outputs/keypoints/dataset
```

- Labels come from the labelling page (a person clicks the points). The page's download, or a folder
  of per-frame JSON read back from the page's store, both work as `labels`.
- `export` writes Roboflow-style COCO folders that rfdetr trains on. Report its `to_review` list to
  the person: those frames are mirrored, degenerate or poorly fitted.
- `footylab keypoints import <roboflow COCO export> --scheme ... --source ... --out DIR` converts
  ground keypoints labelled elsewhere into our schema; add DIR to `export` with `--extra DIR`.
  Report its `held_back`, `wings_swapped` and `turned_half_round` counts. Sources and licences are
  listed in `docs/third-party-datasets.md`; keep that notice when shipping a model trained on them.
- The first keypoint model on this schema (48 frames) isn't accurate enough to project players to
  metres from video; don't claim positions from it.

## Ground tracks (where the ground is in each camera, over time)

```sh
footylab ground calibrate --match 166431312 --checkpoint <run>/checkpoint_best_ema.pth --period 1 --start 5:00 --end 6:00
footylab ground project --match 166431312 --angle behind_left --period 1 --clock 5:30 --pixel 960,700
footylab ground overlay --match 166431312 --period 1 --start 5:00 --end 6:00 --out outputs/ground/q1.mp4
```

- `calibrate` runs the keypoint model over a window of the synced side, behind_left and
  behind_right videos (not the broadcast, which zooms in too far) and stores a homography per
  sampled moment in `ground_tracks`: `fit`, `interpolated` (a short gap bridged from neighbours) or
  `none` (with the reason).
- It needs rf-detr and torch (the cv extra plus rf-detr's develop build). On a CPU, expect about
  2.4 s a frame, so whole matches go to a GPU.
- `project` turns a pixel into ground metres at a moment. Use `fit` or `interpolated` rows only.
- `overlay` writes a review video. Ask the person to check it before building on a new window.
- Accuracy on held-out labelled frames from our match: the keypoint fit is off by a median of 2.0 m.
  `calibrate` then refines behind_left and behind_right fits against the painted lines in the frame
  (`ground_tracks.refined`), which brings them to about 0.7–0.8 m; the side camera stays at about
  1.5 m (refining didn't help there). After recalibrating, run `footylab objects reproject` so stored
  player positions use the new fits.
- Fusion was retuned for the refined positions on two hand-labelled bounces (12 and 16); ground ids
  still pass between nearby players in packs (about a third of labelled tracks hold both teams).

## Players, umpires and teams (objects)

```sh
footylab objects track --match 166431312 --checkpoint <detector>.pth --bounce 12 --before 2 --after 55
footylab objects teams --match 166431312 --centre-bounces --before 2 --after 60
footylab data load-roster lineup.csv --match 166431312        # team,number,player (optional, filters number reads)
footylab objects numbers --match 166431312 --bounce 12 --before 2 --after 55 --device cuda
footylab objects fuse  --match 166431312 --bounce 12 --before 2 --after 55
footylab objects shape --match 166431312                       # team shape and running, per quarter and match
footylab objects shape --match 166431312 --context turnovers  # how far each team moves after a turnover (or ball-zone)
footylab objects contests --match 166431312 --by team,zone     # numbers and pressure at the ball
footylab objects replay --match 166431312 --chains 166431312:100   # chain replay: video beside a top-down board
footylab objects setups --match 166431312                      # stoppage and inside-50 set-ups and what came of them
footylab objects players --match 166431312 --heatmaps outputs/heatmaps   # players named by jersey number: running, position, heatmaps
footylab report --match 166431312 --heatmaps --replays 2        # one shareable HTML page of all of the above
footylab objects review --match 166431312 --bounce 12 --before 2 --after 55 --teams --out-dir outputs/objects
```

- `track` detects and tracks people and the ball per camera and places them on the ground (it
  needs `ground calibrate` over the same window first). It also stores each person's colour
  descriptor for `teams`.
- `teams` names each detection's team with no kit descriptions and no training on clubs:
  1. It splits the big players on the clearest camera by colour.
  2. It names the two groups from the rucks' starting positions before a centre bounce (the
     laws: each ruck is on their own defensive half) and the transactions' attack directions.
  3. It carries the names to the other cameras through clear ground matches.

  It learns over every window given, so give many: a camera's colour rendering holds over a match,
  and pooling gives each camera enough examples. Over the 26 centre-bounce windows (2 s before to
  60 s after each) it gets 91% of hand-labelled detections right (side 89%, behind_left 96%,
  behind_right 88%). A camera whose matches never cover both teams gets no team calls, not one team
  for everyone.
- `fuse` merges the cameras into one set of people on the ground, each labelled with the most
  common team of their detections. Ground ids still swap in packs and some people are split across
  two ids (about 41 players a moment for 36 on the field, bounce 12 + 55 s), so report counts and ids as
  approximate. Leave `--teams` off: as a hard gate it refuses correct merges at today's accuracy.
- `numbers` reads jersey numbers off the side camera's players 60 px and taller, once a second per image
  track, with Qwen3-VL-4B (needs a GPU in practice; `--import-reads` stores reads made elsewhere). An image
  track's number is its vote (2+ reads at probability 0.9, on the line-up when one is loaded); a track whose
  number changes is split where it changes. On Melbourne v GWS: 87% of confident reads right; 687 of 2,902
  side image tracks over the 26 windows named, covering half the player-seconds. When reads exist, `fuse`
  keeps each ground track to one number. That changes little on its own: labelled team mixing 14/36 -> 13/36
  and 8/28 -> 8/27, players a moment unchanged. Names reach only the moments a side detection is merged in
  (10-20% of player moments). `--join-numbers` (experimental) makes one number one track over the window, but
  spreads names wrongly in packs; don't report its names as reliable.
  `numbers --angles side,behind_left,behind_right` also reads the behind-goal cameras: named player moments
  10-20% -> 38-39% at the same precision (84% vs 85% of named people's teams right), but players a moment
  +0.2-0.3 and 2-5% more tracks, so it is opt-in.
  `numbers --number-model <checkpoint> --device cpu` reads with the small CPU classifier instead of Qwen
  (objects/number_classifier.py, training in tools/numbers): on the 197 hand-labelled crops at p >= 0.9, 47 right,
  2 wrong, 26 missed, 0 false reads (Qwen 46 / 5 / 24 / 2). A whole match on all three cameras takes 60-75 minutes
  on 4 CPU cores (most of it decoding video), in 3-minute pieces at about 1.3 GB.
- `shape` (needs `fuse`; no window = each quarter and the whole match, `--period N` alone = that quarter) reports
  per team, overall and with / without the ball / neither: minutes, players placed, centroid (metres up the ground
  towards the goal the team attacks), length and width (10th-90th percentile spread), and metres per player-minute
  with the part above 5.5 m/s. Melbourne v GWS, whole match: both teams sit about +9 to +11 m with the ball and -17 m
  without, 43-46 m wide with it and 41-42 m without. Running is about 144 m per player-minute (about 29 above
  5.5 m/s) with 1 s smoothing. It isn't checked against GPS and depends on the smoothing (+-15%), so compare teams,
  quarters and phases rather than quoting absolute distances.
  `--context ball-zone` gives the same shape at every located transaction by where the ball was from each team's
  own end (D50, DM, CB = centre bounces, AM, F50) and whether it had the ball. Melbourne v GWS: with the ball in
  their defensive midfield both teams sat about -10 m, without it about -30 m (20 m deeper); at centre bounces the
  length is about 90-100 m (players set in both arcs). `--context turnovers` follows every chain that ended in a
  turnover: each team's centroid move in the 5 and 10 s after (along its own attacking direction; negative after
  losing the ball = getting back) and the loser's players goal-side of the ball when it was lost. Melbourne lost 87
  and moved -5.0 m in 10 s (11.1 goal-side); GWS lost 81 and moved -3.9 m (12.2), and gained +5.8 m in 10 s after
  winning it (Melbourne +4.9). Moments come from the transactions' whole seconds, so small gaps are noise.
- `contests` (needs `fuse`; whole match by default, `--period N` for a quarter) takes every located transaction,
  snaps the ball to the nearest player of the team in possession within 8 m of Champion Data's coded spot (the
  carrier: coded spots are a median 4.3 m from them, with no time lag), and reports the nearest opponent, each
  team's players within 10 and 20 m (and the outnumber at 10 m), each team's players goal-side of the ball, and
  whether the chain scored. `--by team,zone` (default), `period`, `code`, `cd_pressure`, `chain_outcome`; `--events`
  gives one row per transaction. Against Champion Data's pressure ratings, opponents within 10 m were 3.6 for
  Physical, 1.8 for None and 0.9 for Set: the measures move with the ratings, but per event the gaps are near the
  error, so report them in aggregate. Counts run high (about 42 people placed for 36 players).
- `players` (needs `fuse` and imported number reads; whole match or `--period N`) names players by the jersey
  numbers on the camera tracks (`numbers`; every camera by default, `--angles` to narrow), places each named moment
  on the nearest fused player of that team within 4 m, and reports per player: minutes placed and the share of
  the window, metres per minute and the part above 5.5 m/s (only with a minute or more of running), the median
  position up the ground towards the goal they attack, and conflicts (moments their number was in two places at
  once, left out). `--heatmaps DIR` writes one PNG per player, the team attacking up; `--player` filters by name
  (heatmaps need OpenCV, as replays do). Coverage is partial: a player is placed only while a camera track
  carrying their number lives, so always quote minutes placed with a rate. Melbourne v GWS, whole match (159,812
  Qwen reads from all three cameras): all 46 listed players named, a median 31 (Melbourne) and 19 (GWS) minutes
  placed each; about 155 m per minute. Positions and heatmaps match roles
  (Lever and Sam Taylor about -43 to -53 m, van Rooyen and Cadman +35 to +39 m, Oliver and Gawn near the centre).
  Checked against the transactions (each names who had the ball; 459 checks where that player was named): before
  the veto, 54% of named positions were within 5 m of the ball and 18% more than 15 m away (clear misnaming). A
  camera track the transactions put away from the ball more often than at it loses its number: built from half
  the transactions and scored on the other half, clear misnaming fell to 12% for 3.5% of named detections (the CPU
  classifier's reads gave the same: 18% -> 12%, at 1% more named detections). Most named tracks never meet a
  transaction, so treat one player's figures as indicative.
- `report` (needs `fuse`; whole match or `--period N`) writes one static HTML page to
  outputs/reports/<match>-<window>/index.html: the score and key numbers per team, team shape, shape by ball zone
  (a chart), after turnovers, pressure at the ball, set-ups, player loads, and the method notes. `--heatmaps` adds
  a heatmap per named player and `--replays N` N goal-chain replays (both need OpenCV; replays need the video). The
  page has no scripts and links its heatmaps/ and replays/ relatively, so zip the folder to share it. Whole match on
  Melbourne v GWS with 46 heatmaps and 2 replays: about 7 minutes on 4 CPUs.
- `replay` renders each chain (references from `search chains`) as a 1920x1080 video: the broadcast (or
  `--angle`) at the top left, the chain's transactions under it with the current one lit, and the whole ground
  on the right with every fused player in their team's colour and the ball's path through the located
  transactions. It reads the warehouse and the video only (no GPU); a minute of chain takes a few minutes to render
  on a laptop CPU. The board shows fusion's people, so expect an extra dot or two in packs.
- `setups` (whole match, `--period`, `--kind centre-bounce|ball-up|throw-in|inside-50`, `--events`) takes every
  throw-up (centre bounce = CEBO or CETU, ball-up BUTU, throw-in THIN) and every inside-50 entry (IN50) and reports,
  per kind and team: first possessions and clearances won (from the codes that follow), numbers at the contest
  (players within 10 m of the spot, own minus opponent's), the share of next chains that scored, centre-bounce
  zone counts (`--events`), and for entries the attackers and defenders inside the 50 m arc and the score rate
  level-or-up against outnumbered. Ball-ups and throw-ins carry no location, so their spot is the next located
  transaction within 6 s (known for about half). Melbourne v GWS: Melbourne won 58% of centre-bounce first
  possessions against 27%, while GWS had 0.7 more players within 10 m.
- `objects.formation` has the laws' centre-bounce zones (6-6-6). Use it to check a window: before
  a bounce there should be 12 / 12 / 8 / 2 / 2 players in the L arc / R arc / centre square / wings,
  and nobody else between the arcs.

## Not built yet

More outcome models (stoppages, match outcome, total points) and ball tracking (the detector rarely
finds the ball on the wide views) are planned. Don't claim results from them.
