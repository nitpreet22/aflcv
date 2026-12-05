"""Back crops for reading jersey numbers over the whole match (the whole-match tracks in the warehouse).

For one camera: every tracked player box 60 px or taller, once a second per track (the moments a whole number of
seconds after each quarter's start), cut as objects.numbers.back_crop does. Frames are decoded at the tracking rate
(10 fps), as the tracks were: ffmpeg's fps filter at 1 fps hands back the frame about 0.4 s after the one it is
labelled with, so the first version of these crops (match/, decoded at 1 fps) cut each box from a later frame than
it was tracked on. Writes match10/<angle>/crops/<id>.png and match10/<angle>/crops.json (id, angle, video_s,
track_id, team, box_px).

    python tools/numbers/make_match_crops.py <angle>        (side, behind_left or behind_right)

Written for Melbourne v GWS (MATCH, PATHS below): change those two for another match.
"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2

from footylab import sync
from footylab.ground.runner import read_frames
from footylab.objects.numbers import MIN_BOX_PX, back_crop
from footylab.warehouse import connect, resolve_db_path

MATCH = 166431312
PATHS = {"side": "assets/Angle 2.mov", "behind_left": "assets/Angle 3.mov", "behind_right": "assets/Angle 4.mov"}
angle = sys.argv[1]
OUT = Path(os.environ.get("JERSEY_DIR", "outputs/jersey")) / "match10" / angle
(OUT / "crops").mkdir(parents=True, exist_ok=True)

with connect(resolve_db_path(None), read_only=True) as con:
    offsets = sync.period_offsets(con, MATCH)
    lengths = dict(con.execute("SELECT period, max(period_secs) FROM events WHERE match_id = ? GROUP BY period", [MATCH]).fetchall())
    quarters = []
    for period in sorted(offsets):
        start, end = offsets[period], offsets[period] + lengths[period]
        rows = con.execute("SELECT video_s, x1, y1, x2, y2, track_id, team FROM object_tracks WHERE match_id = ? AND angle = ? "
                           "AND role = 'player' AND track_id IS NOT NULL AND y2 - y1 >= ? AND video_s BETWEEN ? AND ?",
                           [MATCH, angle, MIN_BOX_PX, start, end]).fetchall()
        quarters.append((period, start, end, rows))

items, started = [], time.time()
for period, start, end, rows in quarters:
    wanted = defaultdict(list)
    for row in rows:
        if round((row[0] - start) * 10) % 10 == 0:
            wanted[round(row[0], 1)].append(row)
    for t, image in read_frames(Path(PATHS[angle]), start, end + 0.5, 10, 1920, 1080):
        for video_s, x1, y1, x2, y2, track, team in wanted.get(round(t, 1), []):
            crop = back_crop(image, {"x1": x1, "y1": y1, "x2": x2, "y2": y2})
            if crop.size == 0:
                continue
            crop_id = f"q{period}-{angle}-{round(video_s * 10)}-{track}"
            cv2.imwrite(str(OUT / "crops" / f"{crop_id}.png"), crop)
            items.append({"id": crop_id, "angle": angle, "video_s": video_s, "track_id": track, "team": team,
                          "box_px": round(y2 - y1)})
    print(f"Q{period}: {len(items)} crops so far ({time.time() - started:.0f} s)", flush=True)
(OUT / "crops.json").write_text(json.dumps(items))
print(f"{angle}: {len(items)} crops from {len({i['track_id'] for i in items})} tracks in {time.time() - started:.0f} s")
