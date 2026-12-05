"""One set of players on the ground: the cameras' detections merged at each moment, then tracked on
the ground over time.

Merge (merge_moment): the cameras sample the same synced moments. Their people, already in ground
metres, are matched camera by camera to the groups found so far (closest pairs, Hungarian, at most
MERGE_M apart); each group is one person, placed at the mean of its members. Someone only one
camera sees is still a group. Merging remembers: two cameras' image tracks merged in the last few
moments count as up to LINK_BONUS_M closer, so a pairing made while players stood apart holds through a
pack, where one person's two camera placements are no closer than their neighbours. On bounce 12 + 55 s
(first version, 2 m) this cut ground tracks holding hand-labelled players of both teams from 13/35 to 9/37.

Track (GroundTracker): each track predicts where its person will be from their last position and
velocity, and is matched to the nearest group within FOLLOW_M, a window that widens the longer the
track has gone unseen (a player hidden for a moment reappears further from the prediction).
Position and velocity are smoothed with an alpha-beta filter. A track counts once it has been seen CONFIRM_HITS times, and ends after
DROP_AFTER_S unseen. On the ground a person moves under a metre between frames at 10 fps, so this
holds ids where image-space trackers lose small, far-off players, and a person one camera loses is
often still seen by another.

Teams: each person is labelled with the most common team stored on their detections (`footylab objects
teams`). With use_teams, teams also act as a gate: two sightings only merge, and a sighting only
continues a ground track, when their teams don't conflict. At today's accuracy (about 85% per detection
on bounce 12 + 55 s) the gate does more harm than good: cameras often disagree about one person's team,
so correct merges are refused (56 people a moment instead of 51.5, shorter tracks). Leave it off.

Jersey numbers (objects.numbers; optional): a detection whose image track has an established number carries an
identity (team, number). Identities are a gate and a pull: a ground track never takes a sighting of a different
identity (so a camera tracker's swap ends the track instead of carrying it to another player), and a sighting of
its own identity counts IDENTITY_BONUS_M closer. A person carries the number of their own numbered members.

Experimental (join_numbers): each ground track takes the identity most of its numbered moments have
(name_tracks), and one identity is one player (join_by_identity): its people at one moment become one and its
pieces take one track id. It gives long tracks (11-12 players spanning 80% of a 62 s window, against 1-3)
but spreads names wrongly. On the two hand-labelled bounces, named people's teams agreed with the owner's labels
for 46 of 76 detections, against 22 of 26 with the gate alone and 90% for the stored colour team calls, because a
side detection's number hops between nearby ground tracks in packs. So it is off by default. With the gate
alone: ground tracks mixing labelled teams 14/36 -> 13/36 and 8/28 -> 8/27, team purity 0.89 -> 0.94 on bounce
16, 3-4% more tracks, players a moment unchanged (41). Splitting a group whose numbered member conflicts with its
ground track was tried too: players a moment 41 -> 43-45, so it isn't done.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import partial
from itertools import combinations
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

# With the behind-goal fits refined against the painted lines, two cameras place one isolated person a median
# 1.5 m apart (90% within 3.3 m). MERGE_M and LINK_BONUS_M were chosen on two hand-labelled bounces (12 and
# 16) together: ground tracks holding labelled players of both teams 41% -> 34% against 6 m and 2 m, at the
# same count (41 people a moment for 36 on the field); see tools/sweep_fusion.py. A 2 m FOLLOW_M
# scored lower still (30%) but only by splitting people into 14% more, shorter tracks, so it stays at 3 m.
MERGE_M = 5.0           # one person seen by two cameras lands within this
FOLLOW_M = 3.0          # how far a person's observation may be from where their track expected them
KEEP_M = 8.0            # a person keeping a camera's image track id may jump this far (a merge comes or goes)
ALPHA, BETA = 0.5, 0.1  # alpha-beta filter: how much a new observation moves position, and velocity
MAX_SPEED_MS = 10.0     # faster than any player; caps velocity noise
CONFIRM_HITS = 3
DROP_AFTER_S = 2.0
UNSEEN_GROWTH_MS = 2.0  # the follow window widens by this many metres per second a track goes unseen
MERGE_ORDER = ("behind_left", "behind_right", "side")  # the wide views first: they see the most people
NO_MATCH_COST = 1e6       # _match: the cost of a pair that is too far apart (or not allowed)
LINK_BONUS_M = 4.0        # merging: two cameras' image tracks merged in recent moments count as this much closer
LINK_FULL_AFTER = 5       # ... at full strength after this many moments merged in a row
LINK_FORGET_S = 1.0       # ... and not at all this long after they were last merged
IDENTITY_BONUS_M = 2.0    # following: a sighting of the track's own number counts this much closer
NAME_MIN_MOMENTS = 5    # naming: a ground track's identity needs this many moments of it ...
NAME_MIN_SHARE = 0.6    # ... and this share of the track's numbered moments
IDENTITY_SAME_M = 8.0     # joining: two people of one identity at one moment this close are one player


@dataclass
class Group:
    """One person at one moment: the camera detections (row indices) that see them, where, and the
    cameras' own image track ids for them ((angle, id) pairs)."""
    members: list[int]
    angles: list[str]
    roles: list[str]
    position: np.ndarray
    camera_tracks: set = field(default_factory=set)
    teams: list = field(default_factory=list)  # each member's team (a name, or None)
    identities: list = field(default_factory=list)  # each member's (team, number), or None

    @property
    def role(self) -> str:
        return Counter(self.roles).most_common(1)[0][0]

    @property
    def team(self) -> str | None:
        known = [team for team in self.teams if team is not None]
        return Counter(known).most_common(1)[0][0] if known else None

    @property
    def identity(self) -> tuple | None:
        known = [identity for identity in self.identities if identity is not None]
        return Counter(known).most_common(1)[0][0] if known else None


def _teams_agree(a: str | None, b: str | None) -> bool:
    return a is None or b is None or a == b


_identities_agree = _teams_agree   # (team, number) pairs: unknown agrees with anything


def _match(from_xy: np.ndarray, to_xy: np.ndarray, within_m, allowed: np.ndarray | None = None,
           bonus_m: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Closest one-to-one pairs (Hungarian) no further apart than within_m (one value, or one per from_xy row),
    and only where allowed (a from x to boolean matrix, e.g. teams that don't conflict). bonus_m (from x to)
    makes a possible pair count as that much closer; it never makes an impossible pair possible."""
    if not len(from_xy) or not len(to_xy):
        return []
    distance = np.linalg.norm(from_xy[:, None, :] - to_xy[None, :, :], axis=2)
    limit = np.broadcast_to(np.asarray(within_m, dtype=float), (len(from_xy),))
    possible = distance <= limit[:, None]
    if allowed is not None:
        possible &= allowed
    # Every impossible pair costs the same before solving: on raw distances the solver would give up a
    # close pair to shorten the far pairs it is forced to make, and those are dropped afterwards anyway.
    cost = np.where(possible, distance - (0.0 if bonus_m is None else bonus_m), NO_MATCH_COST)
    rows, cols = linear_sum_assignment(cost)
    return [(int(r), int(c)) for r, c in zip(rows, cols) if possible[r, c]]


def merge_moment(detections: list[dict], link_strength=None) -> list[Group]:
    """Group one moment's people across cameras. detections: dicts with index, angle, role, x, y, team
    (a name or None), identity ((team, number) or None) and camera_track ((angle, image track id), or None until
    the camera's tracker confirms it).
    link_strength(camera_track, camera_track) -> 0-1: how firmly two image tracks have been merged lately
    (see fuse); it adds up to LINK_BONUS_M to their match."""
    groups: list[Group] = []
    angles = sorted({d["angle"] for d in detections}, key=lambda a: MERGE_ORDER.index(a) if a in MERGE_ORDER else 99)
    for angle in angles:
        these = [d for d in detections if d["angle"] == angle]
        xy = np.array([[d["x"], d["y"]] for d in these]).reshape(-1, 2)
        centres = np.array([g.position for g in groups]).reshape(-1, 2)
        allowed = np.array([[_teams_agree(g.team, d.get("team")) and _identities_agree(g.identity, d.get("identity"))
                             for d in these] for g in groups], dtype=bool).reshape(len(groups), len(these))
        bonus = np.zeros((len(groups), len(these)))
        if link_strength is not None and LINK_BONUS_M > 0:
            for g, group in enumerate(groups):
                for d, detection in enumerate(these):
                    if detection.get("camera_track"):
                        bonus[g, d] = LINK_BONUS_M * max((link_strength(mine, detection["camera_track"])
                                                          for mine in group.camera_tracks), default=0.0)
        matched = set()
        for group_index, detection_index in _match(centres, xy, MERGE_M, allowed, bonus):
            group, detection = groups[group_index], these[detection_index]
            group.members.append(detection["index"])
            group.angles.append(angle)
            group.roles.append(detection["role"])
            group.teams.append(detection.get("team"))
            group.identities.append(detection.get("identity"))
            group.position = (group.position * (len(group.members) - 1) + xy[detection_index]) / len(group.members)
            if detection.get("camera_track"):
                group.camera_tracks.add(detection["camera_track"])
            matched.add(detection_index)
        for detection_index, detection in enumerate(these):
            if detection_index not in matched:
                groups.append(Group([detection["index"]], [angle], [detection["role"]], xy[detection_index].copy(),
                                    {detection["camera_track"]} if detection.get("camera_track") else set(),
                                    [detection.get("team")], [detection.get("identity")]))
    return groups


@dataclass
class _Track:
    id: int
    position: np.ndarray
    velocity: np.ndarray
    last_seen: float
    hits: int = 1
    roles: Counter = field(default_factory=Counter)
    camera_tracks: set = field(default_factory=set)  # the cameras' image track ids seen with it last time
    teams: Counter = field(default_factory=Counter)
    identities: Counter = field(default_factory=Counter)

    @property
    def team(self) -> str | None:
        return self.teams.most_common(1)[0][0] if self.teams else None

    @property
    def identity(self) -> tuple | None:
        return self.identities.most_common(1)[0][0] if self.identities else None


class GroundTracker:
    """Follows people on the ground from moment to moment (see module doc)."""

    def __init__(self):
        self.tracks: list[_Track] = []
        self.next_id = 1
        self.last_t: float | None = None

    def update(self, t: float, groups: list[Group]) -> list[tuple[int | None, Group, np.ndarray, np.ndarray]]:
        """Match this moment's groups to tracks. Returns (track id, group, smoothed position, velocity) per
        group; the id is None while its track is unconfirmed.

        A group carrying a camera's image track id that the track had last time is the same person
        (within KEEP_M): the cameras' trackers hold identity well in their own pictures. The rest are
        matched by distance, confirmed tracks first so a new track can't take an established person's
        observation; a track takes one group this way. A group left over close to a person already
        matched this moment is a second view of them that didn't merge, not someone new, but only if it
        adds cameras the person doesn't have yet (one camera never sees one person twice)."""
        dt = 0.0 if self.last_t is None else t - self.last_t
        self.last_t = t
        predicted = np.array([track.position + track.velocity * dt for track in self.tracks]).reshape(-1, 2)
        observed = np.array([group.position for group in groups]).reshape(-1, 2)
        assigned: dict[int, int] = {}  # group index -> track index
        for group_index, group in enumerate(groups):  # same person by the cameras' own track ids
            candidates = [(len(group.camera_tracks & track.camera_tracks), -np.linalg.norm(predicted[k] - observed[group_index]), k)
                          for k, track in enumerate(self.tracks)
                          if group.camera_tracks & track.camera_tracks
                          and _identities_agree(track.identity, group.identity)
                          and np.linalg.norm(predicted[k] - observed[group_index]) <= KEEP_M
                          and k not in assigned.values()]
            if candidates:
                assigned[group_index] = max(candidates)[2]
        for confirmed in (True, False):
            tracks = [i for i, track in enumerate(self.tracks)
                      if (track.hits >= CONFIRM_HITS) == confirmed and i not in assigned.values()]
            free = [i for i in range(len(groups)) if i not in assigned]
            windows = [FOLLOW_M + UNSEEN_GROWTH_MS * (t - self.tracks[k].last_seen - dt) for k in tracks]
            allowed = np.array([[_teams_agree(self.tracks[k].team, groups[g].team)
                                 and _identities_agree(self.tracks[k].identity, groups[g].identity)
                                 for g in free] for k in tracks], dtype=bool).reshape(len(tracks), len(free))
            same_identity = np.array([[self.tracks[k].identity is not None and self.tracks[k].identity == groups[g].identity
                                       for g in free] for k in tracks], dtype=bool).reshape(len(tracks), len(free))
            for a, b in _match(predicted[tracks], observed[free], windows, allowed, IDENTITY_BONUS_M * same_identity):
                assigned[free[b]] = tracks[a]
        for track_index in set(assigned.values()):
            group_indices = [g for g, k in assigned.items() if k == track_index]
            self._observe(self.tracks[track_index], predicted[track_index], observed[group_indices].mean(axis=0), dt, t,
                          [role for g in group_indices for role in groups[g].roles],
                          [team for g in group_indices for team in groups[g].teams if team is not None],
                          [i for g in group_indices for i in groups[g].identities if i is not None])
        def cameras_now(track_index: int) -> set[str]:
            return {angle for g, k in assigned.items() if k == track_index for angle in groups[g].angles}

        for group_index, group in enumerate(groups):
            if group_index in assigned:
                continue
            # A second view must come from cameras the person doesn't already have now: one camera
            # never sees one person twice, so a same-camera neighbour is someone else.
            near = [k for k in set(assigned.values())
                    if np.linalg.norm(self.tracks[k].position - group.position) <= MERGE_M
                    and _teams_agree(self.tracks[k].team, group.team)
                    and _identities_agree(self.tracks[k].identity, group.identity)
                    and not set(group.angles) & cameras_now(k)]
            if near:  # a second view of someone already matched
                assigned[group_index] = min(near, key=lambda k: np.linalg.norm(self.tracks[k].position - group.position))
                continue
            self.tracks.append(_Track(self.next_id, group.position.copy(), np.zeros(2), t, roles=Counter(group.roles),
                                      camera_tracks=set(group.camera_tracks),
                                      teams=Counter(team for team in group.teams if team is not None),
                                      identities=Counter(i for i in group.identities if i is not None)))
            self.next_id += 1
            assigned[group_index] = len(self.tracks) - 1
        for track_index in set(assigned.values()):
            self.tracks[track_index].camera_tracks = set().union(
                *(groups[g].camera_tracks for g, k in assigned.items() if k == track_index))
        results = [(self.tracks[assigned[i]], group) for i, group in enumerate(groups)]
        self.tracks = [track for track in self.tracks if t - track.last_seen <= DROP_AFTER_S]
        return [(track.id if track.hits >= CONFIRM_HITS else None, group, track.position.copy(), track.velocity.copy())
                for track, group in results]

    @staticmethod
    def _observe(track: _Track, predicted: np.ndarray, observed: np.ndarray, dt: float, t: float, roles: list[str],
                 teams: list[str], identities: list[tuple]) -> None:
        """Alpha-beta update of one track from this moment's observation of it."""
        surprise = observed - predicted
        track.position = predicted + ALPHA * surprise
        if dt > 0:
            track.velocity = track.velocity + BETA * surprise / dt
            speed = np.linalg.norm(track.velocity)
            if speed > MAX_SPEED_MS:
                track.velocity *= MAX_SPEED_MS / speed
        track.last_seen, track.hits = t, track.hits + 1
        track.roles.update(roles)
        track.teams.update(teams)
        track.identities.update(identities)


class _LinkMemory:
    """Which cameras' image tracks have been merged into one person lately, and for how many moments in a row."""

    def __init__(self):
        self.links: dict[frozenset, tuple[int, float]] = {}  # two image tracks -> (moments in a row, last merged)
        self.previous_t: float | None = None

    def strength(self, a: tuple, b: tuple, now: float) -> float:
        """0-1: full after LINK_FULL_AFTER moments merged in a row, none LINK_FORGET_S after the last."""
        streak, last_t = self.links.get(frozenset((a, b)), (0, -np.inf))
        return min(1.0, streak / LINK_FULL_AFTER) if now - last_t <= LINK_FORGET_S else 0.0

    def remember(self, groups: list[Group], now: float) -> None:
        for group in groups:
            for pair in combinations(sorted(group.camera_tracks), 2):
                streak, last_t = self.links.get(frozenset(pair), (0, -np.inf))
                in_a_row = self.previous_t is not None and last_t == self.previous_t
                self.links[frozenset(pair)] = (streak + 1 if in_a_row else 1, now)
        self.previous_t = now


def join_by_identity(fused: list[dict], rows: list[dict]) -> list[dict]:
    """One person per identity: at each moment, the confirmed people of one identity (two cameras' placements of
    one player that didn't merge, or a camera tracker's piece) within IDENTITY_SAME_M of the one seen by the
    most cameras, and seen by other cameras than theirs, become one person; then every moment of an identity takes
    one track id (its earliest). Someone else holding the identity too far away, or in a camera the kept person is
    already seen in, was named wrongly: they keep their own row and id and lose the name. fused: fuse's people
    after name_tracks. Returns the new list."""
    by_moment: dict[float, list[dict]] = defaultdict(list)
    for person in fused:
        by_moment[person["video_s"]].append(person)
    joined, first_id = [], {}
    for t in sorted(by_moment):
        people = by_moment[t]
        groups: dict[tuple, list[dict]] = defaultdict(list)
        for person in people:
            if person["identity"] is not None and person["track_id"] is not None:
                groups[person["identity"]].append(person)
            else:
                joined.append(person)
        for identity, same in groups.items():
            same.sort(key=lambda person: -person["cameras"])
            keep, apart = same[0], []
            for other in same[1:]:
                shared_camera = {rows[m]["angle"] for m in other["members"]} & {rows[m]["angle"] for m in keep["members"]}
                if shared_camera or np.hypot(other["x"] - keep["x"], other["y"] - keep["y"]) > IDENTITY_SAME_M:
                    # one camera never sees one player twice: the other is someone else, wrongly named
                    apart.append({**other, "identity": None, "team": None})
                    continue
                members = keep["members"] + other["members"]
                keep = {**keep, "members": members, "x": round((keep["x"] + other["x"]) / 2, 2),
                        "y": round((keep["y"] + other["y"]) / 2, 2),
                        "cameras": len({rows[m]["angle"] for m in members})}
            first_id.setdefault(identity, keep["track_id"])
            joined.append({**keep, "track_id": first_id[identity]})
            joined.extend(apart)
    return joined


def fuse(rows: list[dict], use_teams: bool = False, identities: list | None = None,
         join_numbers: bool = False) -> list[dict]:
    """Ground players from one window's object rows (any order; the ball is left out). Returns one dict
    per person per moment: video_s, track_id (None until confirmed), role, team (the members' most common
    stored team, or None), identity ((team, number) from jersey numbers, or None), x, y, vx, vy, cameras,
    members (indices into rows). use_teams also keeps people of different stored teams apart (see the module
    doc). identities: one (team, number) or None per row (objects.numbers.track_identities); with them, a ground
    track keeps to one number. join_numbers (experimental, see the module doc) also makes one number one person
    on one track (name_tracks, join_by_identity)."""
    people = [(index, row) for index, row in enumerate(rows) if row["role"] != "ball" and row["ground_x"] is not None]
    by_moment: dict[float, list[dict]] = {}
    for index, row in people:
        by_moment.setdefault(round(row["video_s"], 2), []).append(
            {"index": index, "angle": row["angle"], "role": row["role"], "x": row["ground_x"], "y": row["ground_y"],
             "team": row.get("team") if use_teams else None,
             "identity": identities[index] if identities is not None else None,
             "camera_track": (row["angle"], row["track_id"]) if row.get("track_id") is not None else None})
    tracker, memory, fused = GroundTracker(), _LinkMemory(), []
    for t in sorted(by_moment):
        groups = merge_moment(by_moment[t], partial(memory.strength, now=t))
        memory.remember(groups, now=t)
        people_now: dict[int, dict] = {}  # one row per person: groups matched to the same track join up
        for track_id, group, position, velocity in tracker.update(t, groups):
            key = track_id if track_id is not None else -len(people_now) - 1
            person = people_now.setdefault(key, {
                "video_s": t, "track_id": track_id, "x": round(float(position[0]), 2), "y": round(float(position[1]), 2),
                "vx": round(float(velocity[0]), 2), "vy": round(float(velocity[1]), 2), "angles": set(), "roles": [],
                "members": [], "identities": []})
            person["angles"].update(group.angles)
            person["roles"].extend(group.roles)
            person["members"].extend(group.members)
            person["identities"].extend(i for i in group.identities if i is not None)
        for person in people_now.values():
            person["cameras"] = len(person.pop("angles"))
            person["role"] = Counter(person.pop("roles")).most_common(1)[0][0]
            teams = [rows[m]["team"] for m in person["members"] if rows[m].get("team") is not None]
            person["team"] = Counter(teams).most_common(1)[0][0] if teams and person["role"] == "player" else None
            numbered = person.pop("identities")
            person["identity"] = Counter(numbered).most_common(1)[0][0] if numbered else None
            fused.append(person)
    if identities is not None and join_numbers:
        name_tracks(fused)
        fused = join_by_identity(fused, rows)
    return fused


def name_tracks(fused: list[dict]) -> None:
    """Give every moment of a confirmed ground track the track's identity (the one stitch_by_identity would
    accept: NAME_MIN_MOMENTS moments, NAME_MIN_SHARE of its numbered moments), and that identity's team;
    other moments keep their own (often None)."""
    votes: dict[int, Counter] = defaultdict(Counter)
    for person in fused:
        if person["track_id"] is not None and person["identity"] is not None:
            votes[person["track_id"]][person["identity"]] += 1
    named = {}
    for track_id, counts in votes.items():
        identity, count = counts.most_common(1)[0]
        if count >= NAME_MIN_MOMENTS and count >= NAME_MIN_SHARE * sum(counts.values()):
            named[track_id] = identity
    for person in fused:
        if person["track_id"] in named:
            person["identity"] = named[person["track_id"]]
            person["team"] = person["identity"][0]
