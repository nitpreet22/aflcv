"""Jersey numbers: reads of the number on players' backs, turned into an identity (team and number) for the
detections of each image track, which objects.fuse uses to keep people apart and to join a player's pieces.

Reads: one per detection read, stored in number_reads (camera, time, image track id, number, the reader's
probability). They come from a vision-language model on the side camera's bigger boxes (read_numbers: Qwen3-VL-4B-
Instruct, Apache-2.0, needs a GPU in practice) or from a file of reads made elsewhere (import_reads). On Melbourne
v GWS (round 1 2025, side camera, boxes 60 px and taller, owner labels): at probability 0.9 or more, 87% of reads
are right and 61% of the numbers a person can read are read; 2 false reads on 122 crops with no legible number.

Identity of an image track (track_identities): reads at MIN_P or above count as votes for their number; with a
line-up loaded (load_roster), a number not on the line-up of the detection's team is dropped. A number's team is
the most common team stored on the detections that read it. A number needs MIN_VOTES votes in the track. One
number: every detection of the track gets it. Several (the camera's tracker passed its id to another player):
each detection takes the number of the nearest vote in time, so the track splits halfway between reads. Owner-
labelled tracks (24): 12 named right, 3 wrong (one a real swap, two misreads of small digits), 0 named falsely.

The behind-goal cameras (read with angles=ALL_ANGLES): only 8-9% of their boxes reach 60 px, but players near a
goal often face away from that camera. Over the 26 centre-bounce windows, 46% of their 9,301 crops gave a confident
read, and 94% of those were on the line-up of the track's team (side: 95%). Fused with side and behind-goal
numbers, named moments rose from 10-20% to 38-39% and named players per window from 17 to 25-28, at the same
precision (named people's teams agreed with the owner's labels for 51 of 61 detections, against 22 of 26). But
players a moment rose by 0.2-0.3, there were 2-5% more tracks and team purity fell 0.01 on one bounce, so the
default stays the side camera only.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import duckdb
import numpy as np

MIN_P = 0.9          # a read's probability (product of its answer tokens') to count as a vote
MIN_VOTES = 2        # votes a number needs in one image track
READ_ANGLES = ("side",)   # the default; the behind-goal cameras can be added (see the module doc)
ALL_ANGLES = ("side", "behind_left", "behind_right")
MIN_BOX_PX = 60      # smaller players' numbers are rarely legible at 1080p (30% at 60-79 px, 54% at 100+)
READ_EVERY_S = 1.0   # one read a second per image track is enough for the vote
READER = "Qwen/Qwen3-VL-4B-Instruct"
QUESTION = ("This is cropped from wide TV footage of an Australian rules football match and shows a player, usually "
            "from behind. What number is printed on the player's guernsey? Reply with only the number (1 to 99), "
            "or 'none' if no number is legible.")


def ensure_tables(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS number_reads (
            match_id BIGINT, angle VARCHAR, video_s DOUBLE,
            track_id INTEGER,          -- the camera's image track id (object_tracks.track_id)
            number VARCHAR,            -- the number read, '' if none was legible
            probability DOUBLE,        -- the reader's probability for its answer
            reader VARCHAR
        )
        """
    )
    con.execute(
        """
        CREATE TABLE IF NOT EXISTS rosters (
            match_id BIGINT, team VARCHAR,   -- the squad name as in object_tracks.team and events.squad_name
            number VARCHAR, player VARCHAR,
            person_id BIGINT                 -- the player in the transactions (events.person_id), when matched
        )
        """
    )
    con.execute("ALTER TABLE rosters ADD COLUMN IF NOT EXISTS person_id BIGINT")   # line-ups loaded before the link


def save_reads(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float, reads: list[dict],
               reader: str) -> int:
    """Store a window's reads (dicts with angle, video_s, track_id, number, probability), replacing the window's
    earlier reads. Returns how many were stored."""
    ensure_tables(con)
    con.execute("DELETE FROM number_reads WHERE match_id = ? AND video_s BETWEEN ? AND ?", [match_id, start_s, end_s])
    con.executemany("INSERT INTO number_reads VALUES (?, ?, ?, ?, ?, ?, ?)",
                    [[match_id, r["angle"], r["video_s"], r["track_id"], r["number"], r["probability"], reader]
                     for r in reads])
    return len(reads)


def load_reads(con: duckdb.DuckDBPyConnection, match_id: int, start_s: float, end_s: float) -> list[dict]:
    """The window's stored reads ([] if none were ever made)."""
    if "number_reads" not in {row[0] for row in con.execute("SHOW TABLES").fetchall()}:
        return []
    cursor = con.execute("SELECT angle, video_s, track_id, number, probability FROM number_reads "
                         "WHERE match_id = ? AND video_s BETWEEN ? AND ?", [match_id, start_s, end_s])
    return [dict(zip(("angle", "video_s", "track_id", "number", "probability"), row)) for row in cursor.fetchall()]


def match_people(con: duckdb.DuckDBPyConnection, match_id: int, players: list[dict]) -> list[int | None]:
    """Each line-up entry's person_id in the match's transactions, or None: the one player of that team with the same
    surname, and if several share it, the same first initial ("C. Oliver" or "Clayton Oliver" -> Clayton Oliver)."""
    people = con.execute("SELECT DISTINCT squad_name, fullname, person_id FROM events WHERE match_id = ? AND person_id IS NOT NULL "
                         "AND fullname IS NOT NULL", [match_id]).fetchall() if _has_table(con, "events") else []

    def split(name: str) -> tuple[str, str]:
        parts = name.replace(".", ". ").split()
        return (parts[-1].lower(), parts[0][0].lower()) if parts else ("", "")

    found = []
    for p in players:
        surname, initial = split(p["player"])
        same = [(pid, full) for team, full, pid in people if team == p["team"] and split(full)[0] == surname]
        if len(same) > 1:
            same = [(pid, full) for pid, full in same if split(full)[1] == initial]
        found.append(same[0][0] if len(same) == 1 else None)
    return found


def _has_table(con: duckdb.DuckDBPyConnection, name: str) -> bool:
    return name in {row[0] for row in con.execute("SHOW TABLES").fetchall()}


def save_roster(con: duckdb.DuckDBPyConnection, match_id: int, players: list[dict]) -> dict:
    """Store a match's line-up (dicts with team, number, player), replacing any earlier one, each linked to their
    person_id in the transactions where one player matches (match_people). Returns counts stored and linked."""
    ensure_tables(con)
    people = match_people(con, match_id, players)
    con.execute("DELETE FROM rosters WHERE match_id = ?", [match_id])
    con.executemany("INSERT INTO rosters (match_id, team, number, player, person_id) VALUES (?, ?, ?, ?, ?)",
                    [[match_id, p["team"], str(p["number"]).lstrip("0"), p["player"], pid] for p, pid in zip(players, people)])
    return {"players": len(players), "linked": sum(pid is not None for pid in people),
            "unlinked": [p["player"] for p, pid in zip(players, people) if pid is None]}


def load_roster(con: duckdb.DuckDBPyConnection, match_id: int) -> dict[tuple[str, str], str] | None:
    """(team, number) -> player for the match, or None when no line-up is loaded."""
    if "rosters" not in {row[0] for row in con.execute("SHOW TABLES").fetchall()}:
        return None
    rows = con.execute("SELECT team, number, player FROM rosters WHERE match_id = ?", [match_id]).fetchall()
    return {(team, number): player for team, number, player in rows} or None


def track_identities(rows: list[dict], reads: list[dict],
                     roster: dict[tuple[str, str], str] | None = None) -> list[tuple[str, str] | None]:
    """(team, number) for each row of a window's object rows, or None where its image track has no established
    number (see the module doc). rows: object_tracks dicts (angle, video_s, track_id, team)."""
    read_at = {(r["angle"], round(r["video_s"], 2), r["track_id"]): r for r in reads}
    by_track: dict[tuple[str, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        if row.get("track_id") is not None and row["role"] == "player":
            by_track[(row["angle"], row["track_id"])].append(index)
    identities: list[tuple[str, str] | None] = [None] * len(rows)
    for (angle, track_id), indices in by_track.items():
        votes = []   # (time, number, team of that detection)
        for index in indices:
            read = read_at.get((angle, round(rows[index]["video_s"], 2), track_id))
            if read is None or read["probability"] < MIN_P:
                continue
            number = read["number"].lstrip("0")
            team = rows[index].get("team")
            if not number.isdigit() or not 1 <= int(number) <= 99 or team is None:
                continue
            if roster is not None and (team, number) not in roster:
                continue
            votes.append((rows[index]["video_s"], number, team))
        counts = Counter(number for _, number, _ in votes)
        established = {number for number, count in counts.items() if count >= MIN_VOTES}
        if not established:
            continue
        team_of = {number: Counter(team for _, n, team in votes if n == number).most_common(1)[0][0]
                   for number in established}
        anchors = sorted((t, number) for t, number, _ in votes if number in established)
        times = np.array([t for t, _ in anchors])
        for index in indices:
            nearest = anchors[int(np.argmin(np.abs(times - rows[index]["video_s"])))][1]
            identities[index] = (team_of[nearest], nearest)
    return identities


def parse_number(text: str) -> str:
    """The first number in a reader's answer, or '' (e.g. 'none')."""
    digits = re.findall(r"\d+", text)
    return digits[0].lstrip("0") if digits else ""


def crops_to_read(rows: list[dict], start_s: float, angles=READ_ANGLES) -> list[dict]:
    """The window's detections worth reading: players on these cameras with an image track, boxes MIN_BOX_PX or
    taller, one a READ_EVERY_S per track (the moments a whole number of seconds after start_s)."""
    every = round(READ_EVERY_S * 10)
    return [row for row in rows if row["angle"] in angles and row["role"] == "player"
            and row.get("track_id") is not None and row["y2"] - row["y1"] >= MIN_BOX_PX
            and round((row["video_s"] - start_s) * 10) % every == 0]


def back_crop(image: np.ndarray, row: dict) -> np.ndarray:
    """Where the number is: 12% to 60% of the box's height, its full width plus 15% each side. A copy, not a view:
    crops wait to be read in batches, and a view would keep its whole frame in memory until then."""
    x1, y1, x2, y2 = (float(row[k]) for k in ("x1", "y1", "x2", "y2"))
    height, width = y2 - y1, x2 - x1
    return image[int(y1 + 0.12 * height):int(y1 + 0.60 * height),
                 max(0, int(x1 - 0.15 * width)):int(x2 + 0.15 * width)].copy()


class Reader:
    """Qwen3-VL-4B-Instruct reading numbers off back crops, in batches (transformers; bf16 on a GPU)."""

    def __init__(self, device: str = "cuda", model: str = READER, batch: int = 16):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch, self.batch = torch, batch
        self.processor = AutoProcessor.from_pretrained(model)
        self.processor.tokenizer.padding_side = "left"
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForImageTextToText.from_pretrained(model, dtype=dtype, device_map=device).eval()
        eos = self.model.generation_config.eos_token_id
        self.end_ids = set(eos if isinstance(eos, list) else [eos])

    def read(self, crops_bgr: list[np.ndarray]) -> list[tuple[str, float]]:
        """(number or '', probability) per crop."""
        from PIL import Image

        results = []
        for first in range(0, len(crops_bgr), self.batch):
            images = []
            for crop in crops_bgr[first:first + self.batch]:
                image = Image.fromarray(np.ascontiguousarray(crop[:, :, ::-1]))
                if image.height < 224:   # enlarged so the vision encoder sees enough of a small number
                    image = image.resize((max(1, round(image.width * 224 / image.height)), 224), Image.BICUBIC)
                images.append(image)
            conversations = [[{"role": "user", "content": [{"type": "image", "image": image},
                                                           {"type": "text", "text": QUESTION}]}] for image in images]
            inputs = self.processor.apply_chat_template(conversations, tokenize=True, add_generation_prompt=True,
                                                        padding=True, return_dict=True, return_tensors="pt"
                                                        ).to(self.model.device)
            with self.torch.inference_mode():
                output = self.model.generate(**inputs, max_new_tokens=5, do_sample=False, output_scores=True,
                                             return_dict_in_generate=True)
            generated = output.sequences[:, inputs["input_ids"].shape[1]:]
            log_probs = self.model.compute_transition_scores(output.sequences, output.scores,
                                                             normalize_logits=True).float()
            texts = self.processor.batch_decode(generated, skip_special_tokens=True)
            for row, text in enumerate(texts):
                tokens = generated[row].tolist()
                stop = next((i for i, token in enumerate(tokens) if token in self.end_ids), len(tokens) - 1)
                results.append((parse_number(text), float(self.torch.exp(log_probs[row, :stop + 1].sum()))))
        return results


def read_numbers(frames_by_angle: dict, rows: list[dict], start_s: float, reader: Reader) -> list[dict]:
    """Read the window's numbers. frames_by_angle: angle -> iterable of (match video time, BGR frame) at the
    tracking rate. Returns reads for save_reads."""
    wanted = defaultdict(list)
    for row in crops_to_read(rows, start_s, angles=tuple(frames_by_angle)):
        wanted[(row["angle"], round(row["video_s"], 1))].append(row)
    crops, keys = [], []
    for angle, frames in frames_by_angle.items():
        for t, image in frames:
            for row in wanted.get((angle, round(t, 1)), []):
                crops.append(back_crop(image, row))
                keys.append(row)
    return [{"angle": row["angle"], "video_s": row["video_s"], "track_id": row["track_id"], "number": number,
             "probability": round(probability, 4)}
            for row, (number, probability) in zip(keys, reader.read(crops))]


def import_reads(reads_file: Path, crops_file: Path, angle: str = "side") -> list[dict]:
    """Reads made elsewhere (e.g. on Colab): reads_file maps a crop id to {number, p}; crops_file lists the
    crops (id, video_s, track_id, and angle when they aren't all from `angle`). Returns reads for save_reads."""
    reads = json.loads(Path(reads_file).read_text())
    crops = json.loads(Path(crops_file).read_text())
    crops = crops["items"] if isinstance(crops, dict) else crops
    return [{"angle": crop.get("angle", angle), "video_s": crop["video_s"], "track_id": crop["track_id"],
             "number": str(reads[crop["id"]]["number"]).lstrip("0"), "probability": reads[crop["id"]]["p"]}
            for crop in crops if crop["id"] in reads]
