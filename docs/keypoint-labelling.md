# AFL ground keypoints: schema and labelling guide

One keypoint list, in ground metres, serves all four camera angles (broadcast, side, behind the L
goal, behind the R goal). A model trained on it finds these points in a frame, and the frame's
homography (pixels ↔ metres) follows from any four of them. Source of truth:
`src/footylab/keypoints/schema.py`; print it with `footylab keypoints schema --match <id>`.

## Coordinates

- Origin at the centre of the ground. **x** runs towards the **R goal**, **y** towards the
  **far wing**. Metres.
- **L end**: the goal the behind_left camera (angle 3) stands behind. **R end**: behind_right's
  (angle 4).
- **Near wing**: the wing the side (angle 2) and broadcast cameras film from (y < 0).
- Checked at the MCG, 2025 R1: the near-wing ground logos show on the right of the behind_left view
  and on the left of the behind_right view. A homography fitted to four centre-square corners on a
  behind_left frame put the centre circle and the far goal square within 3 px of the painted lines.
- Ground length (goal line to goal line) and width come from the transactions (`VENUE_LENGTH`,
  `VENUE_WIDTH`); the MCG is 160 × 141 m. Markings follow Law 3 of the Laws of Australian Football
  2025.

## The 40 keypoints

| Group | Keypoints | Kind |
|---|---|---|
| Centre square corners | `centre_square_{near,far}_{L,R}` (±25, ±25) | intersection |
| Centre square side middles | `centre_square_side_{L,R,near,far}` | on_line |
| 10 m circle | `centre_circle_{near,far}` where the centre line crosses it (0, ±5) | intersection |
| 10 m circle | `centre_circle_{L,R}` on the long axis (±5, 0) | on_line |
| Per end E ∈ {L, R}: posts | `E_behind_post_{near,far}` (±9.6), `E_goal_post_{near,far}` (±3.2), on the goal line | intersection |
| Goal line | `E_goal_line_middle` | on_line |
| Goal square | `E_square_{near,far}`: front corners, 9 m out | intersection |
| 50 m arc | `E_arc_middle`, `E_arc_{near,far}_{25,50}`: 50 m from the centre of the goal line, at 0°, 25° and 50° | on_line |
| Arc meets boundary | `E_arc_boundary_{near,far}` | boundary |

Kinds decide how a point is placed and whether it fits the homography:

- **intersection**: two painted lines meet, or a post's base meets the grass. Click it exactly.
- **on_line**: a set point along one painted line. Click anywhere on that line: only the click's
  offset across the line counts. The fit slides it along the line to its defined spot, because
  nobody can see where "25° round the arc" is. Each on_line keypoint carries `along`, the line's
  direction there.
- **boundary**: where an arc meets the boundary line. Labelled for the detector, but never used to
  fit, because each ground's boundary shape differs (it's modelled as an ellipse).

Names never contain `left` or `right`, because rf-detr turns such names into horizontal-flip pairs.
An image flip swaps the ends in a side view but the wings in a behind-goal view, so flipping must
stay off. rf-detr reports "0 flip pairs" for this schema.

## Labelling round trip

```sh
footylab keypoints frames --match 166431312 --per-angle 25 --out outputs/keypoints/frames
#   -> frames spread over playing time, frames.json, schema.json; publish them with the labelling page
#   (label in the browser; the page saves each frame to its store, or "Download labels" gives one JSON)
footylab keypoints export outputs/keypoints/frames labels.json --out outputs/keypoints/dataset
#   -> train/ valid/ test/ with _annotations.coco.json (Roboflow's COCO keypoint layout)
```

The labels can also be a folder of per-frame JSON documents, which is what reading the page's
store back with ArtifactData gives. `export` holds back mirrored or degenerate labels. It also lists
frames whose placed points sit more than 4 px from the fitted template, under `to_review`.

**What a label stores:** only the clicks. A label records which keypoints the labeller placed, and
where, plus which keypoints are covered. The page and the export fit the homography the same way
(`footylab.keypoints.geometry.fit_to_markings`):
- They start from the corners.
- They slide each on_line click along its line to its defined spot, then refit.
- They repeat until the clicks settle.

Corners and boundary points are labelled exactly as clicked, and on_line points at their slid
position. Every other keypoint is projected. A schema change therefore needs a re-export, not a
relabel. On the 2025 R1 batch, the page and the export agree on every frame's fit to 0.02 px.

**Frames left out or flagged:**
- Over 10 px RMS: held back, because some click is on the wrong marking. The page shows red ticks
  from each click to the template, and the longest one points at the problem.
- 4–10 px: exported, but listed under `to_review`.

**behind_right is exported as if seen from behind the L goal.** A picture from behind one goal looks
like one from behind the other, so a model can't tell from the picture which end it faces. On a run
with 126 behind_left frames and 16 behind_right, it mixed the two namings and no ground fitted
behind_right frames. The camera is always known, so behind_right labels are exported turned half
round (`schema.turn_half_round`: other end, other wing, i.e. the ground turned 180°). A model's
keypoints for behind_right footage must be turned back the same way before projecting to metres.
Labels themselves are unchanged; only the export renames.

**Train and validation split:** quarter 4 frames go to valid (`--valid-periods`), so neighbouring
moments never sit on both sides. `test` is a copy of `valid` until a second match is labelled.

## How to label a frame

1. Pick a keypoint on the ground diagram. The diagram turns to match the camera, and white-ringed
   dots are corners.
2. Click that point on the frame. The mouse wheel or a pinch zooms, dragging pans, and a loupe
   follows the pointer.
3. After four intersections spread across the frame, the pink ground template appears. Check that
   it sits on the painted lines.
4. Where it doesn't, drag the nearest keypoint onto the line; each drag refits the template.
   Dragged points keep exactly the position you give them.
5. Press **Enter** to mark the frame done. Press **S** to skip a frame with no ground in view, such
   as a crowd shot or a replay graphic. Skipped frames stay in the dataset as images without
   keypoints.

**Rules:**
- Goal posts: click where the padded post meets the grass, never higher up.
- Covered points: a keypoint inside the frame but hidden by a player, umpire, logo or graphic is
  marked covered (right-click it, or press H).
- Fit quality:
  - Aim for under 4 px.
  - Over 10 px means a click is on the wrong marking (often a faint arc), and the frame is held
    back.
  - The wide behind-goal lenses fit about 3 px across a whole frame.
- Mirrored labels: if near and far are swapped, the fit still looks perfect. The page detects this
  (the image Jacobian's sign) and won't mark the frame done.
- Tight shots: a frame with fewer than four corners can still be marked done, and only its placed
  points are labelled.

## Importing labels from elsewhere

Ground keypoints labelled in other Roboflow projects can join the dataset. Download a version in
COCO format, convert it into our schema, and add it to the export:

```sh
footylab keypoints import outputs/roboflow/nitpreets-workspace__sport-keypoints-d8fmg__v4 \
  --scheme sport-keypoints --source sportkp --match 166431312 --out outputs/keypoints/external/sportkp
footylab keypoints import outputs/roboflow/aeyron__afl-keypoint-detection__v2 \
  --scheme afl-keypoint-detection --source aeyron --angle broadcast --original-size 1920x1080 \
  --out outputs/keypoints/external/aeyron
footylab keypoints export outputs/keypoints/frames labels.json \
  --extra outputs/keypoints/external/sportkp --extra outputs/keypoints/external/aeyron --out outputs/keypoints/dataset
```

**Name map.** `src/footylab/keypoints/external.py` maps their names onto ours. Their clicks become a
label in the page's format, so the export fits and checks them exactly like ours.
- The old per-view template (`sport-keypoints`) names marks as seen from behind the L goal:
  "near"/"far" are the L/R ends, and "left"/"right" the far/near wings.
- aeyron's numbers 1–24 were mapped by fitting the centre square and seeing where every other
  number lands on the ground.
- Marks we don't export but whose position is exact help the fit and are never exported. They are
  the centre bounce spot and the inner circle on the centre line.
- `50m-field-*` isn't used: it was clicked at different places round the arc.

**Orientation.**
- A label that only fits mirrored had its wings the other way round, so they are swapped.
- The ground looks the same turned half way round, so the camera's side decides which end is which.
  Further up the picture must be further from the camera.
- The view comes from the frame name (our match), the old template's class, or `--angle`.

**Ground size.**
- Frames named like ours (`angle2_n120_t07876-45_…`) are from our match. They keep its venue and
  their quarter, so quarter 4 stays in validation.
- For other footage, one length is fitted per video from all its frames. This checks out against
  known grounds: aeyron's Adelaide Oval frames fit 168 m, and the ground is 167 m.
- Widths of other grounds are unknown, so boundary points are labelled there only where clicked.

**Held back.**
- Frames whose clicks fit no ground.
- Frames with fewer than 12 fit equations. Nobody has looked at an imported fit, so it needs spare
  clicks for its RMS to mean anything.
- Frames whose clicks cover under 400 m² of ground, such as one goal area alone (173 m²). A fit from
  that patch guesses the rest of the ground.
- The export's usual 10 px RMS check.
- A frame showing the same moment and angle as one of ours: our label wins.
