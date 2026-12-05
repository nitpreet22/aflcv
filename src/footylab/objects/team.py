"""Which team each detected person is on, with no training on particular clubs and no kit descriptions.

Each detection carries a colour descriptor (person_colour, recorded by objects.track): the person's own
pixels, told apart from the turf just around the box, described relative to that turf's colour so a
camera's overall colour rendering mostly cancels out. learn_teams fits the models over every window of a
match given (read one window at a time), and call_teams applies them to a window's rows:

1. Seed camera: the camera with the most boxes at least BIG_PX tall (the side camera in the MCG footage).
   Its big player boxes from all windows are split in two by colour (k-means after scaling and PCA); the
   least clear quarter is set aside.
2. Names, from the laws and the transactions: before a centre bounce each ruck stands in the ten-metre
   circle on their own defensive half (objects.formation), so of the players in the circle at a moment
   the one furthest toward L defends L; votes are pooled over every bounce in the windows, so a window
   whose rucks the seed camera didn't see is named from the others. The transactions say which way each
   team attacks each quarter; transaction_x_evidence (pooled) says which way their x runs on our ground.
3. Seed classifier: logistic regression on the two named groups plus the detector's umpires. Its
   confident calls on big boxes with a ground position are the seeds.
4. Every other camera: where a seed and one of the camera's detections are each other's nearest person on
   the ground at a moment, within MATCH_M, with nobody else within CLEAR_M of either, the detection's image
   track gets a vote for the seed's team; tracks with at least MIN_VOTES, AGREE of them for one team, are
   labelled. The camera's own classifier is trained on the labelled tracks of all windows (at most
   MAX_PER_TRACK detections each), and only if they include MIN_TRACKS_PER_TEAM tracks of each team:
   otherwise the camera gets no calls, rather than one team for everyone. Cameras render colour
   differently, so a classifier trained on one camera doesn't carry over to another; within a match a
   camera's rendering holds, so pooling its windows multiplies the examples (a window where the seed
   camera spent long zoomed in or without a ground track gave a camera one labelled track per team).

MEL v GWS, centre bounce 12 and the 55 s after it, scored on 147 hand-labelled crops: side 89%, behind the
L goal 94%, behind the R goal 80% (a classifier trained on each camera's own hand labels reaches 85-92%).
Over only the 10 s of a bounce the cameras rarely see a player clear of others, so the behind-goal
cameras reached 64-73%: give it a minute or more of play.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from footylab import sync
from footylab.objects.formation import in_ten_metre_circle

UMPIRE = "umpire"
BIG_PX = 60                       # boxes this tall show a shirt clearly enough to seed the teams
KEEP_SHARE = 0.75                 # the clearest share of the seed camera's split that names and trains
SPLIT_COMPONENTS = 5              # PCA components the two-way split works in
SEED_PROBABILITY = 0.8
MATCH_M, CLEAR_M = 3.0, 4.0       # two cameras place one person ~1.5 m apart (bounce 12)
MIN_VOTES, AGREE = 3, 0.75
MIN_TRACKS_PER_TEAM = 3           # a camera gets a classifier only with this many labelled tracks of each team
MAX_PER_TRACK = 100               # detections one labelled track contributes to its camera's training set
BEFORE_BOUNCE_S = (2.0, 0.5)      # the formation is set from 2 s to 0.5 s before the bounce's transaction time
NEAR_EVENT_M = 10.0               # people this close (along the ground) to a transaction's x count for its end

# person_colour: Lab (OpenCV 8-bit) histograms of the person's pixels, measured from the turf's colour
GROW = 0.5                        # the turf ring: the box grown by half its size on every side
FOREGROUND_SPREADS = 3.5          # a pixel this many turf spreads from the turf's colour is the person
MIN_SPREAD = (6.0, 3.0, 3.0)
L_EDGES = (-999.0, -40.0, -15.0, 15.0, 40.0, 999.0)
AB_EDGES = (-999.0, -8.0, 8.0, 999.0)


def person_colour(image_bgr: np.ndarray, box) -> list[float] | None:
    """A person's colours relative to the turf around them: the share of the box that is the person, then
    a lightness x a x b histogram of the person's pixels in the top half of the box (guernsey) and in the
    bottom half (shorts, socks). None if the box has no turf around it or no pixels."""
    import cv2

    x1, y1, x2, y2 = (float(v) for v in box)
    width, height = x2 - x1, y2 - y1
    left, top = max(int(x1 - GROW * width), 0), max(int(y1 - GROW * height), 0)
    right = min(int(x2 + GROW * width), image_bgr.shape[1])
    bottom = min(int(y2 + GROW * height), image_bgr.shape[0])
    region = cv2.cvtColor(image_bgr[top:bottom, left:right], cv2.COLOR_BGR2LAB).astype(np.float32)
    inner = (max(int(x1) - left, 0), max(int(y1) - top, 0), int(x2) - left, int(y2) - top)
    is_box = np.zeros(region.shape[:2], bool)
    is_box[inner[1]:inner[3], inner[0]:inner[2]] = True
    turf, pixels = region[~is_box], region[inner[1]:inner[3], inner[0]:inner[2]]
    if len(turf) < 20 or pixels.size == 0:
        return None
    turf_colour = np.median(turf, axis=0)
    spread = np.maximum(1.4826 * np.median(np.abs(turf - turf_colour), axis=0), MIN_SPREAD)
    is_person = (np.abs(pixels - turf_colour) / spread).max(axis=2) > FOREGROUND_SPREADS
    descriptor = [float(is_person.mean())]
    half = pixels.shape[0] // 2
    for part, mask in ((pixels[:half], is_person[:half]), (pixels[half:], is_person[half:])):
        person = part[mask] - turf_colour
        bins = (len(L_EDGES) - 1) * (len(AB_EDGES) - 1) ** 2
        if len(person) == 0:
            descriptor.extend([0.0] * bins)
            continue
        histogram, _ = np.histogramdd(person, bins=(L_EDGES, AB_EDGES, AB_EDGES))
        descriptor.extend((histogram.ravel() / len(person)).tolist())
    return [round(v, 4) for v in descriptor]


def transaction_x_evidence(events: list[tuple[float, float]], rows: list[dict]) -> int:
    """How strongly the transactions' x runs the same way as our ground x (positive) or the other way (negative):
    people near +x minus people near -x, summed over located transactions (match video time, transaction x)
    well away from the centre, at the nearest tracked moment (all cameras)."""
    xs_at = defaultdict(list)
    for row in rows:
        if row["role"] != "ball" and row["ground_x"] is not None:
            xs_at[round(row["video_s"], 1)].append(row["ground_x"])
    moments = np.array(sorted(xs_at))
    evidence = 0
    for video_s, event_x in events:
        if not len(moments):
            break
        nearest = moments[np.argmin(np.abs(moments - video_s))]
        if abs(nearest - video_s) > 0.5:
            continue
        xs = np.array(xs_at[nearest])
        evidence += int(np.sum(np.abs(xs - event_x) <= NEAR_EVENT_M)) - int(np.sum(np.abs(xs + event_x) <= NEAR_EVENT_M))
    return evidence


def transaction_x_sign(events: list[tuple[float, float]], rows: list[dict]) -> int:
    """+1 if the transactions' x runs the same way as our ground x, -1 if the other way (transaction_x_evidence).
    Raises ValueError without evidence."""
    evidence = transaction_x_evidence(events, rows)
    if evidence == 0:
        raise ValueError("No located transactions near tracked people: can't tell which way the transactions' x runs.")
    return 1 if evidence > 0 else -1


@dataclass
class Bounce:
    """A centre bounce: its match video time (from the transactions) and the team defending the L end then."""
    video_s: float
    defends_left: str


@dataclass
class MatchContext:
    """What the transactions say about a match: its two teams and which way each attacks each quarter (+1 toward
    the transactions' +x). x_sign, when known, is which way the transactions' x runs on our ground."""
    teams: tuple[str, str]
    attack_signs: dict[int, dict[str, int]]
    x_sign: int | None = None


@dataclass
class Window:
    """One stretch of tracked play: its object rows (all cameras), its centre bounces (quarter, match video time)
    and its located transactions (match video time, transaction x)."""
    rows: list[dict]
    bounces: list[tuple[int, float]]
    located: list[tuple[float, float]] = field(default_factory=list)


@dataclass
class TeamModels:
    """Fitted per match: the seed camera's classifier and one per other camera (absent where that camera's
    matches with seeds didn't cover both teams)."""
    teams: tuple[str, str]
    seed_camera: str
    seed: object
    cameras: dict[str, object]

    @property
    def classes(self) -> tuple[str, str, str]:
        return (*self.teams, UMPIRE)


def match_context(con, match_id: int) -> MatchContext:
    directions = con.execute("SELECT period, team, attack_sign FROM attack_directions WHERE match_id = ?",
                             [match_id]).fetchall()
    teams = tuple(sorted({team for _, team, _ in directions}))
    if len(teams) != 2:
        raise ValueError(f"Expected two teams in attack_directions for match {match_id}, found {teams}.")
    attack_signs = defaultdict(dict)
    for period, team, sign in directions:
        attack_signs[period][team] = int(sign)
    return MatchContext(teams, dict(attack_signs))


def load_window(con, match_id: int, start_s: float, end_s: float) -> Window:
    """A window's rows, centre bounces (with their starting formation inside it) and located transactions."""
    from footylab.objects.track import objects_in_window

    offsets = sync.period_offsets(con, match_id)
    located = con.execute("SELECT period, period_secs, stdx FROM events WHERE match_id = ? AND abs(stdx) >= 20",
                          [match_id]).fetchall()
    bounces = [(period, secs + offsets[period]) for period, times in sync.centre_bounce_times(con, match_id).items()
               for secs in times if start_s + BEFORE_BOUNCE_S[0] - 0.05 <= secs + offsets[period] <= end_s]
    return Window(objects_in_window(con, match_id, start_s, end_s), bounces,
                  [(secs + offsets[period], x) for period, secs, x in located
                   if period in offsets and start_s <= secs + offsets[period] <= end_s])


def assign_teams(rows: list[dict], bounces: list[Bounce], teams: tuple[str, str]) -> dict[int, tuple[str, float]]:
    """One window, bounces already resolved: team (a name in teams, or UMPIRE) and its probability for each row
    (by index) with a colour descriptor. See the module doc for the method."""
    window = Window(rows, [(1, bounce.video_s) for bounce in bounces])
    resolved = {(1, bounce.video_s): bounce.defends_left for bounce in bounces}
    models = _learn(lambda: iter([window]), teams, lambda period, video_s: resolved[(period, video_s)])
    return call_teams(rows, models)


def learn_teams(load_windows, context: MatchContext) -> TeamModels:
    """Fit the team models over every window of a match. load_windows() returns a fresh iterator of Window
    (read one at a time: a match doesn't fit in memory); it is called up to three times."""
    x_sign = context.x_sign
    if x_sign is None:
        evidence = sum(transaction_x_evidence(window.located, window.rows) for window in load_windows())
        if evidence == 0:
            raise ValueError("No located transactions near tracked people: can't tell which way the transactions' x runs.")
        x_sign = 1 if evidence > 0 else -1

    def defends_left(period: int, video_s: float) -> str:
        return next(team for team, sign in context.attack_signs[period].items() if sign * x_sign > 0)  # attacks R
    return _learn(load_windows, context.teams, defends_left)


def call_teams(rows: list[dict], models: TeamModels) -> dict[int, tuple[str, float]]:
    """Team (a name, or UMPIRE) and its probability for each row (by index) with a colour descriptor, on a camera
    that has a classifier."""
    calls = {}
    for angle in {row["angle"] for row in rows}:
        model = models.seed if angle == models.seed_camera else models.cameras.get(angle)
        indices = [i for i, row in enumerate(rows)
                   if row["angle"] == angle and row["role"] != "ball" and row.get("colour") is not None]
        if model is None or not indices:
            continue
        for i, p in zip(indices, _probabilities(model, [rows[i]["colour"] for i in indices], models.classes)):
            calls[i] = (models.classes[int(np.argmax(p))], round(float(p.max()), 3))
    return calls


def _learn(load_windows, teams: tuple[str, str], defends_left) -> TeamModels:
    """The method in the module doc, over windows read one at a time: the seed camera's classifier first, then
    every other camera's from its matches with the seeds."""
    seed_camera, seed_model = _fit_seed(load_windows, teams, defends_left)
    cameras = _fit_cameras(load_windows, seed_camera, seed_model, teams)
    return TeamModels(teams, seed_camera, seed_model, cameras)


def _fit_seed(load_windows, teams: tuple[str, str], defends_left) -> tuple[str, object]:
    """Steps 1-3: the camera with the most big boxes, its big players split in two and named by the rucks, and
    its classifier (the two teams plus the detector's umpires)."""
    big = defaultdict(lambda: {"players": [], "umpires": []})
    circles = []  # (camera, team defending L, [(x, descriptor) sorted by x]) per moment with 2+ players there
    for window in load_windows():
        for row in window.rows:
            if row["role"] != "ball" and row.get("colour") is not None and _height(row) >= BIG_PX:
                big[row["angle"]]["players" if row["role"] == "player" else "umpires"].append(_compact(row["colour"]))
        for period, video_s in window.bounces:
            in_circle = defaultdict(list)
            for row in window.rows:
                if (row["role"] == "player" and row["ground_x"] is not None and row.get("colour") is not None
                        and video_s - BEFORE_BOUNCE_S[0] <= row["video_s"] <= video_s - BEFORE_BOUNCE_S[1]
                        and in_ten_metre_circle(row["ground_x"], row["ground_y"])):
                    in_circle[(row["angle"], round(row["video_s"], 1))].append((row["ground_x"], _compact(row["colour"])))
            for (camera, _), players in in_circle.items():
                if len(players) >= 2:
                    circles.append((camera, defends_left(period, video_s), sorted(players, key=lambda p: p[0])))
    if not big:
        raise ValueError("No colour descriptors: track the window again with this version of objects track.")
    seed_camera = max(big, key=lambda camera: len(big[camera]["players"]) + len(big[camera]["umpires"]))
    group_of, clear = _split_in_two(np.asarray(big[seed_camera]["players"], dtype=float))
    team_of_group = _name_groups([(defends, players) for camera, defends, players in circles if camera == seed_camera],
                                 group_of, teams)
    descriptors = [d for d, g in clear] + big[seed_camera]["umpires"]
    labels = [team_of_group[g] for d, g in clear] + [UMPIRE] * len(big[seed_camera]["umpires"])
    return seed_camera, _fit(descriptors, labels)


def _fit_cameras(load_windows, seed_camera: str, seed_model, teams: tuple[str, str]) -> dict[str, object]:
    """Step 4: in every window, the seed camera's confident calls matched on the ground to the other cameras'
    image tracks; each camera's classifier is trained on its labelled tracks from all windows, if they cover
    both teams."""
    classes = (*teams, UMPIRE)
    labelled = defaultdict(lambda: {"descriptors": [], "labels": [], "tracks": Counter()})
    for window in load_windows():
        rows = window.rows
        seed_rows = [i for i, row in enumerate(rows) if row["angle"] == seed_camera and row["role"] != "ball"
                     and row.get("colour") is not None]
        seeds = {}
        for i, p in zip(seed_rows, _probabilities(seed_model, [rows[i]["colour"] for i in seed_rows], classes)):
            if p.max() >= SEED_PROBABILITY and _height(rows[i]) >= BIG_PX and rows[i]["ground_x"] is not None:
                seeds[i] = classes[int(np.argmax(p))]
        track_team = _correspondence_labels(rows, seeds, seed_camera)
        members = defaultdict(list)
        for i, row in enumerate(rows):
            if (row["angle"], row["track_id"]) in track_team and row.get("colour") is not None:
                members[(row["angle"], row["track_id"])].append(i)
        for (angle, _), indices in members.items():
            team = track_team[(angle, rows[indices[0]]["track_id"])]
            step = max(1, len(indices) // MAX_PER_TRACK)  # cap each track's share of the training set
            for i in indices[::step][:MAX_PER_TRACK]:
                labelled[angle]["descriptors"].append(_compact(rows[i]["colour"]))
                labelled[angle]["labels"].append(team)
            labelled[angle]["tracks"][team] += 1
    return {angle: _fit(data["descriptors"], data["labels"]) for angle, data in labelled.items()
            if all(data["tracks"][team] >= MIN_TRACKS_PER_TEAM for team in teams)}


def _height(row: dict) -> float:
    return row["y2"] - row["y1"]


def _compact(descriptor) -> np.ndarray:
    """A descriptor as float32: windows' worth of them are kept in memory while learning."""
    return np.asarray(descriptor, dtype=np.float32)


def _split_in_two(descriptors: np.ndarray) -> tuple:
    """K-means (2) on scaled, PCA-reduced descriptors (n x d). Returns a function giving any descriptor's group,
    and (descriptor, group) for the clearest KEEP_SHARE of them (by how much nearer one centre is than the other)."""
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if len(descriptors) < 20:
        raise ValueError(f"Only {len(descriptors)} big player boxes on the seed camera: too few to split the teams.")
    components = min(SPLIT_COMPONENTS, descriptors.shape[1])
    reduce = make_pipeline(StandardScaler(), PCA(components, random_state=0)).fit(descriptors)
    kmeans = KMeans(2, n_init=10, random_state=0).fit(reduce.transform(descriptors))
    distances = kmeans.transform(reduce.transform(descriptors))
    margin = np.abs(distances[:, 0] - distances[:, 1])
    clear = margin >= np.quantile(margin, 1 - KEEP_SHARE)
    groups = [(list(d), int(g)) for d, g, keep in zip(descriptors, distances.argmin(axis=1), clear) if keep]
    return (lambda descriptor: int(kmeans.predict(reduce.transform(np.asarray(descriptor, dtype=float)[None]))[0])), groups


def _name_groups(circles: list[tuple[str, list]], group_of, teams: tuple[str, str]) -> dict:
    """{group: team}: before a bounce, the player in the ten-metre circle furthest toward L defends L, the one
    furthest toward R defends R (relative positions, so a camera's shared offset cancels). circles: (team defending
    L, players sorted by x as (x, descriptor)) per moment, over every bounce seen."""
    votes = Counter()  # (group, team) -> moments
    for defends_left, players in circles:
        defends_right = teams[1] if defends_left == teams[0] else teams[0]
        votes[(group_of(players[0][1]), defends_left)] += 1
        votes[(group_of(players[-1][1]), defends_right)] += 1
    if not votes:
        raise ValueError("No rucks seen in the ten-metre circle before a centre bounce: the window needs one.")
    first, second = teams
    group_0_first = votes[(0, first)] + votes[(1, second)] >= votes[(0, second)] + votes[(1, first)]
    return {0: first, 1: second} if group_0_first else {0: second, 1: first}


def _fit(descriptors: list, labels: list[str]):
    """Logistic regression on colour descriptors (scaled), classes balanced."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000))
    return model.fit(np.asarray(descriptors, dtype=np.float32), labels)


def _probabilities(model, descriptors: list, classes: tuple) -> np.ndarray:
    """Class probabilities (n x len(classes)) in `classes` order; 0 for a class the model never saw."""
    raw = model.predict_proba(np.asarray(descriptors, dtype=np.float32))
    columns = [list(model.classes_).index(name) if name in model.classes_ else None for name in classes]
    return np.stack([raw[:, c] if c is not None else np.zeros(len(descriptors)) for c in columns], axis=1)


def _correspondence_labels(rows: list[dict], seeds: dict[int, str], seed_camera: str) -> dict:
    """{(angle, image track id): team} for other cameras' tracks, from clear one-to-one ground matches with seeds."""
    by_moment = defaultdict(lambda: defaultdict(list))
    for i, row in enumerate(rows):
        if row["role"] != "ball" and row["ground_x"] is not None:
            by_moment[round(row["video_s"], 1)][row["angle"]].append(i)
    votes = defaultdict(Counter)
    for cameras in by_moment.values():
        seeded = [i for i in cameras.get(seed_camera, []) if i in seeds]
        if not seeded:
            continue
        seed_xy = np.array([[rows[i]["ground_x"], rows[i]["ground_y"]] for i in cameras[seed_camera]])
        for angle, others in cameras.items():
            others = [i for i in others if rows[i]["track_id"] is not None]
            if angle == seed_camera or not others:
                continue
            other_xy = np.array([[rows[i]["ground_x"], rows[i]["ground_y"]] for i in others])
            distance = np.linalg.norm(seed_xy[:, None] - other_xy[None], axis=2)
            for s, i in enumerate(cameras[seed_camera]):
                if i not in seeds:
                    continue
                o = int(distance[s].argmin())
                clear_of_others = (np.delete(distance[s], o).min(initial=np.inf) >= CLEAR_M
                                   and np.delete(distance[:, o], s).min(initial=np.inf) >= CLEAR_M)
                if distance[s, o] <= MATCH_M and clear_of_others:
                    votes[(angle, rows[others[o]]["track_id"])][seeds[i]] += 1
    labels = {}
    for track, counts in votes.items():
        team, count = counts.most_common(1)[0]
        if sum(counts.values()) >= MIN_VOTES and count / sum(counts.values()) >= AGREE:
            labels[track] = team
    return labels
