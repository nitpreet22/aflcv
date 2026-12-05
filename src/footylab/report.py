"""Match report: one static HTML page gathering the analyses of a match (or a quarter), for sharing.

Sections: the score and a few key numbers; team shape with and without the ball (objects.shape); shape by where the
ball is, as a chart; how far each team moves after a turnover; numbers and pressure at the ball (objects.contests);
stoppage and inside-50 set-ups (objects.setups); players named by their jersey numbers, with heatmaps when they
were drawn (objects.players); chain replays when they were rendered (objects.replay); and the method notes, so the
numbers travel with their caveats. Charts are inline SVG and the page has no scripts, so it opens from disk and
can be zipped with its heatmaps/ and replays/ folders.

gather() reads the warehouse; render() turns what it gathered (plus the relative paths of any heatmaps and replays)
into the page.
"""

from __future__ import annotations

from html import escape

import duckdb

from footylab.objects import contests, players, setups, shape

ZONE_NAMES = {"D50": "Defensive 50", "DM": "Defensive midfield", "CB": "Centre bounces", "AM": "Attacking midfield",
              "F50": "Forward 50"}
HOME_COLOUR, AWAY_COLOUR = "var(--home)", "var(--away)"
TEXT_COLUMNS = {"team", "phase", "ball_in", "zone", "kind", "number", "player"}   # left-aligned


def gather(con: duckdb.DuckDBPyConnection, match_id: int, label: str, start_s: float, end_s: float,
           length_m: float, width_m: float) -> dict:
    """Everything the page shows for the window, as plain rows. Player paths are kept for the heatmaps."""
    info = dict(zip(("date", "round", "venue", "home", "away", "home_score", "away_score"), con.execute(
        "SELECT match_date, round, venue_name, home_squad, away_squad, home_score, away_score FROM matches WHERE match_id = ?",
        [match_id]).fetchone()))
    teams = [info["home"], info["away"]]
    paths = players.player_paths(players.named_rows(con, match_id, start_s, end_s), length_m, width_m)
    paths = players.snap_to_fused(con, match_id, paths, start_s, end_s)
    setup_rows = setups.setups(con, match_id, start_s, end_s, length_m, width_m)
    return {
        "match_id": match_id, "label": label, "info": info, "teams": teams,
        "shape": shape.team_shape(con, match_id, start_s, end_s, length_m, width_m),
        "ball_zone": shape.shape_by_ball_zone(con, match_id, start_s, end_s, length_m, width_m),
        "turnovers": shape.after_turnovers(con, match_id, start_s, end_s, length_m, width_m),
        "contests": contests.summarise(contests.contests(con, match_id, start_s, end_s), ("team", "zone")),
        "setups": setups.summarise(setup_rows, teams),
        "players": players.player_loads(con, match_id, paths, start_s, end_s),
        "paths": paths,
    }


def _number(value, digits: int = 1) -> str:
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return escape(str(value))


def _table(rows: list[dict], columns: list[tuple[str, str]], colours: dict[str, str]) -> str:
    """A table of rows; columns are (key, heading); a 'team' cell gets its colour chip."""
    head = "".join(f"<th scope='col' class='{'text' if key in TEXT_COLUMNS else ''}'>{escape(heading)}</th>"
                   for key, heading in columns)
    body = []
    for row in rows:
        cells = []
        for key, _ in columns:
            value = row.get(key)
            if key == "team":
                chip = f"<span class='chip' style='background:{colours.get(value, 'var(--fg-3)')}'></span>"
                cells.append(f"<td class='text'>{chip}{escape(str(value))}</td>")
            elif key in TEXT_COLUMNS:
                cells.append(f"<td class='text'>{escape(str(value))}</td>")
            else:
                cells.append(f"<td>{_number(value, 2 if key.endswith(('_won', 'scored', 'found')) else 1)}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class='tablewrap'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def _ball_zone_chart(rows: list[dict], teams: list[str], colours: dict[str, str]) -> str:
    """Dot chart: each team's median position up the ground (x) for each zone the ball was in (rows), filled with
    the ball and hollow without it. Hover a dot for its numbers."""
    width, left, right, band = 720, 150, 24, 46
    zones = [z for z in shape.ZONE_ORDER if any(r["ball_in"] == z for r in rows)]
    height = 30 + band * len(zones)
    lo, hi = -80.0, 80.0

    def x_of(metres: float) -> float:
        return left + (metres - lo) / (hi - lo) * (width - left - right)

    parts = [f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='Team position by where the ball is'>"]
    for metres in range(-80, 81, 20):
        x = x_of(metres)
        parts.append(f"<line x1='{x:.1f}' x2='{x:.1f}' y1='18' y2='{height - 8}' class='{'axis' if metres == 0 else 'grid'}'/>")
        parts.append(f"<text x='{x:.1f}' y='12' text-anchor='middle'>{metres:+d}</text>" if metres else
                     f"<text x='{x:.1f}' y='12' text-anchor='middle'>centre</text>")
    for i, zone in enumerate(zones):
        y_mid = 30 + band * i + band / 2
        parts.append(f"<text x='0' y='{y_mid + 4:.1f}' class='row'>{escape(ZONE_NAMES[zone])}</text>")
        for j, team in enumerate(teams):
            y = y_mid + (j - 0.5) * 14
            for phase in ("with the ball", "without the ball"):
                row = next((r for r in rows if r["team"] == team and r["phase"] == phase and r["ball_in"] == zone), None)
                if row is None:
                    continue
                fill = colours[team] if phase == "with the ball" else "var(--panel)"
                tip = (f"{team}, {phase}, ball in {ZONE_NAMES[zone].lower()}: {row['centroid_m']:+.1f} m up the ground, "
                       f"{row['length_m']:.0f} m long, {row['width_m']:.0f} m wide ({row['transactions']} transactions)")
                parts.append(f"<circle cx='{x_of(row['centroid_m']):.1f}' cy='{y:.1f}' r='6' fill='{fill}' "
                             f"stroke='{colours[team]}' stroke-width='2.5'><title>{escape(tip)}</title></circle>")
    parts.append("</svg>")
    return "".join(parts)


def _tiles(report: dict) -> str:
    """A few key numbers per team: centre-bounce clearances, inside-50s and their scoring share, turnovers lost,
    running per player-minute."""
    tiles = []
    for team in report["teams"]:
        bounce = next((r for r in report["setups"] if r["kind"] == "centre bounce" and r["team"] == team), None)
        entries = next((r for r in report["setups"] if r["kind"] == "inside 50" and r["team"] == team), None)
        turnovers = next((r for r in report["turnovers"] if r["team"] == team), None)
        running = report["shape"].get(team, {}).get("all", {})
        items = [
            ("Centre-bounce clearances", f"{round(bounce['clearance_won'] * bounce['count'])} of {bounce['count']}" if bounce else "–"),
            ("Inside 50s", f"{entries['count']}, {entries['scored']:.0%} scored" if entries else "–"),
            ("Turnovers lost", str(turnovers["turnovers_lost"]) if turnovers else "–"),
            ("Running", f"{_number(running.get('metres_per_player_minute'), 0)} m per player-minute"),
        ]
        rows = "".join(f"<div><dt>{escape(name)}</dt><dd>{escape(value)}</dd></div>" for name, value in items)
        colour = HOME_COLOUR if team == report["teams"][0] else AWAY_COLOUR
        tiles.append(f"<div class='card'><h3><span class='chip' style='background:{colour}'></span>{escape(team)}</h3>"
                     f"<dl>{rows}</dl></div>")
    return f"<div class='tiles'>{''.join(tiles)}</div>"


def render(report: dict, heatmaps: dict[tuple[str, str], str] | None = None, replays: list[dict] | None = None) -> str:
    """The page. heatmaps: {(team, number): relative image path}; replays: dicts with title and a relative path."""
    info, teams = report["info"], report["teams"]
    colours = {teams[0]: HOME_COLOUR, teams[1]: AWAY_COLOUR}

    def home_first(rows: list[dict]) -> list[dict]:
        """The rows with the home team's first, keeping their order otherwise."""
        return sorted(rows, key=lambda r: teams.index(r["team"]) if r.get("team") in teams else len(teams))

    title = f"{info['home']} v {info['away']}"
    shape_rows = [{"team": team, "phase": phase, **values} for team in teams
                  for phase, values in report["shape"].get(team, {}).items()]
    zone_rank = {zone: i for i, zone in enumerate(shape.ZONE_ORDER)}
    contest_rows = sorted(report["contests"], key=lambda r: (teams.index(r["team"]) if r["team"] in teams else 9,
                                                             zone_rank.get(r["zone"], 9)))
    sections = [
        f"""<header><p class='eyebrow'>Round {info['round']} {info['date'].year} · {escape(info['venue'])} ·
        {info['date']:%d %B %Y} · {escape(report['label'])}</p><h1>{escape(title)}</h1>
        <p class='score'><span class='chip' style='background:{HOME_COLOUR}'></span>{escape(info['home'])} {info['home_score']}
        &nbsp;·&nbsp; <span class='chip' style='background:{AWAY_COLOUR}'></span>{escape(info['away'])} {info['away_score']}</p>
        {_tiles(report)}</header>""",
        f"""<section><h2>Team shape</h2><p class='sub'>Each team's median position up the ground (metres from the centre,
        + towards the goal it attacks), its length and width between its 10th and 90th percentile players, and running
        per player-minute (above 5.5 m/s: high speed), by who had the ball.</p>
        {_table(shape_rows, [('team', 'Team'), ('phase', 'Ball'), ('minutes', 'Minutes'), ('centroid_m', 'Position (m)'),
                             ('length_m', 'Length (m)'), ('width_m', 'Width (m)'), ('metres_per_player_minute', 'Running (m/min)'),
                             ('high_speed_per_player_minute', 'High speed (m/min)')], colours)}</section>""",
        f"""<section><h2>Where teams stand by where the ball is</h2><p class='sub'>At every located transaction: each team's
        median position up the ground for each zone the ball was in, counted from that team's own end. Filled: the team had
        the ball; hollow: it didn't. Hover a dot for its length, width and how many transactions it rests on.</p>
        <p class='legend'>{''.join(f"<span class='key'><span class='chip' style='background:{colours[t]}'></span>{escape(t)}</span>" for t in teams)}
        <span class='key'><span class='ring filled'></span>with the ball</span><span class='key'><span class='ring'></span>without</span></p>
        <div class='card chart'>{_ball_zone_chart(report['ball_zone'], teams, colours)}</div>
        <details><summary>Table</summary>{_table(home_first(report['ball_zone']), [('team', 'Team'), ('phase', 'Ball'), ('ball_in', 'Ball in'),
            ('transactions', 'Transactions'), ('centroid_m', 'Position (m)'), ('length_m', 'Length (m)'), ('width_m', 'Width (m)')], colours)}</details></section>""",
        f"""<section><h2>After a turnover</h2><p class='sub'>For possession chains that ended in a turnover: how far each team's
        average position moved towards the goal it attacks in the 5 and 10 seconds after (negative after losing the ball:
        getting back), and how many of the losing team's players were goal-side of the ball when it was lost.</p>
        {_table(home_first(report['turnovers']), [('team', 'Team'), ('turnovers_lost', 'Lost'), ('turnovers_won', 'Won'),
            ('goal_side_when_lost', 'Goal-side when lost'), ('moved_5s_after_losing_m', '5 s after losing (m)'),
            ('moved_10s_after_losing_m', '10 s after losing (m)'), ('moved_5s_after_winning_m', '5 s after winning (m)'),
            ('moved_10s_after_winning_m', '10 s after winning (m)')], colours)}</section>""",
        f"""<section><h2>Numbers and pressure at the ball</h2><p class='sub'>Every located transaction, by the zone it was in:
        the nearest opponent (median metres), the outnumber within 10 m (the team's players minus the opponents'), players
        goal-side of the ball, and the share whose chain scored.</p>
        {_table(contest_rows, [('team', 'Team'), ('zone', 'Zone'), ('transactions', 'Transactions'), ('carrier_found', 'Carrier found'),
            ('nearest_opponent_m', 'Nearest opponent (m)'), ('outnumber_10m', 'Outnumber at 10 m'), ('team_goal_side', 'Goal-side (team)'),
            ('opponents_goal_side', 'Goal-side (opponents)'), ('chain_scored', 'Chain scored')], colours)}</section>""",
        f"""<section><h2>Set-ups</h2><p class='sub'>Stoppages: first possessions and clearances won, numbers within 10 m of
        the contest (own minus opponents') and how often the next chain scored. Inside 50s: attackers and defenders in the
        arc, and how often the entry scored, level or outnumbered.</p>
        {_table(report['setups'], [('kind', 'Set-up'), ('team', 'Team'), ('count', 'Count'), ('first_possession_won', 'First possession'),
            ('clearance_won', 'Clearance'), ('numbers_within_10m', 'Numbers at 10 m'), ('next_chain_scored_for', 'Next chain scored'),
            ('attackers_in_arc', 'Attackers in arc'), ('defenders_in_arc', 'Defenders in arc'), ('scored', 'Scored'),
            ('scored_when_level_or_up', 'Scored, level or up'), ('scored_when_outnumbered', 'Scored, outnumbered')], colours)}</section>""",
        _players_section(report, colours, heatmaps or {}),
    ]
    if replays:
        videos = "".join(f"<figure class='card'><video controls preload='metadata' src='{escape(r['path'])}'></video>"
                         f"<figcaption>{escape(r['title'])}</figcaption></figure>" for r in replays)
        sections.append(f"""<section><h2>Chain replays</h2><p class='sub'>The match video beside a top-down board of
        every tracked player, with the chain's transactions and the ball's path.</p><div class='replays'>{videos}</div></section>""")
    sections.append(METHOD_NOTES)
    return PAGE.format(title=escape(title), body="\n".join(sections))


def _players_section(report: dict, colours: dict[str, str], heatmaps: dict[tuple[str, str], str]) -> str:
    teams = report["teams"]
    rows = sorted(report["players"], key=lambda r: (teams.index(r["team"]) if r["team"] in teams else 2, -r["minutes_seen"]))
    if not rows:
        return ("<section><h2>Players</h2><p class='sub'>No players are named: import jersey-number reads "
                "(<code>footylab objects numbers</code>) to see player loads and heatmaps.</p></section>")
    table = _table(rows, [("team", "Team"), ("number", "No."), ("player", "Player"), ("minutes_seen", "Minutes placed"),
                          ("share_of_window", "Share"), ("metres_per_minute", "Running (m/min)"),
                          ("high_speed_per_minute", "High speed (m/min)"), ("median_up_m", "Position (m)")], colours)
    figures = "".join(
        f"<figure><img loading='lazy' src='{escape(heatmaps[(r['team'], r['number'])])}' "
        f"alt='Where {escape(r['player'] or 'No. ' + r['number'])} played'><figcaption>{escape(r['player'])} "
        f"<span>{escape(r['team'])} #{escape(r['number'])} · {r['minutes_seen']:.0f} min</span></figcaption></figure>"
        for r in sorted(rows, key=lambda r: -r["minutes_seen"]) if (r["team"], r["number"]) in heatmaps)
    gallery = f"<div class='heatmaps'>{figures}</div>" if figures else ""
    return f"""<section><h2>Players</h2><p class='sub'>Players named by the jersey numbers the cameras read. A player is
    placed only while a camera follows them with their number known, so read every rate with its minutes placed. Running
    needs at least a minute of it. Heatmaps are turned so the player's team attacks up the page.</p>{table}{gallery}</section>"""


METHOD_NOTES = """<section><details><summary>How these numbers are made, and how far to trust them</summary>
<ul>
<li>Positions come from fusing the four synced cameras into one set of people on the ground: about 42 people a moment for
36 players, so counts near the ball run high. Compare teams, zones and quarters rather than reading one count as exact.</li>
<li>Transactions are Champion Data's, to the whole second. The ball is placed on the likely carrier: the nearest tracked
player of the team in possession within 8 m of the coded spot (found for about 80% of located transactions).</li>
<li>Running is measured on smoothed paths and isn't checked against GPS (about ±15%).</li>
<li>Teams are named from kit colour and the rucks' positions at centre bounces, with no per-club training: about 88% of
detections are named right.</li>
<li>Players are named by jersey numbers read by a vision-language model or the small number classifier. A camera
track whose number the transactions contradict loses it. On the test match, about one named moment in ten checked
against the transactions was clearly the wrong player.</li>
</ul></details></section>"""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><link rel="icon" href="data:,">
<style>
:root {{ --bg:#f5f7f4; --panel:#fff; --line:#dfe4dd; --grid:#e8ece6; --fg:#141814; --fg-2:#4a524b; --fg-3:#6c746d;
  --home:#2a78d6; --away:#eb6834; color-scheme: light dark; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#111512; --panel:#181d19; --line:#2b332d; --grid:#222924;
  --fg:#ecf0ec; --fg-2:#b9c2ba; --fg-3:#8d978f; --home:#3987e5; --away:#d95926; }} }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; }}
main {{ max-width: 1080px; margin: 0 auto; padding: 28px 16px 48px; display: grid; gap: 36px; }}
.eyebrow {{ font: 500 12px/1.4 ui-monospace, monospace; letter-spacing: .05em; text-transform: uppercase; color: var(--fg-3); margin: 0; }}
h1 {{ font-size: clamp(28px, 5vw, 44px); line-height: 1.05; margin: 6px 0; }}
h2 {{ font-size: 21px; margin: 0; }}
h3 {{ font-size: 15px; margin: 0 0 8px; }}
.score {{ font: 500 15px ui-monospace, monospace; color: var(--fg-2); margin: 0 0 16px; }}
section {{ display: grid; gap: 12px; min-width: 0; }}
.sub {{ color: var(--fg-2); max-width: 75ch; margin: 0; }}
.card {{ background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; min-width: 0; }}
.tiles {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; }}
dl {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px 16px; margin: 0; }}
dt {{ font-size: 12px; color: var(--fg-3); }} dd {{ margin: 0; font: 600 16px ui-monospace, monospace; }}
.chip {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; color: var(--fg-2); margin: 0; }}
.key {{ display: inline-flex; align-items: center; }}
.ring {{ display: inline-block; width: 11px; height: 11px; border-radius: 50%; border: 2px solid var(--fg-2); margin-right: 7px; }}
.ring.filled {{ background: var(--fg-2); }}
.chart {{ overflow-x: auto; }} .chart svg {{ display: block; width: 100%; min-width: 600px; height: auto; }}
svg text {{ fill: var(--fg-3); font: 11px ui-monospace, monospace; }} svg text.row {{ fill: var(--fg-2); font: 12px system-ui, sans-serif; }}
svg line.grid {{ stroke: var(--grid); }} svg line.axis {{ stroke: var(--line); stroke-width: 2; }}
.tablewrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 10px; background: var(--panel); }}
table {{ border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }}
th, td {{ padding: 7px 12px; text-align: right; white-space: nowrap; border-bottom: 1px solid var(--grid); }}
th {{ font-size: 12px; color: var(--fg-2); }} th.text, td.text {{ text-align: left; }}
details summary {{ cursor: pointer; font-weight: 600; }} details ul {{ color: var(--fg-2); max-width: 80ch; }}
.heatmaps {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 12px; }}
.heatmaps img {{ width: 100%; border-radius: 8px; display: block; }}
figure {{ margin: 0; }} figcaption {{ font-size: 13px; margin-top: 4px; }} figcaption span {{ display: block; color: var(--fg-3); font-size: 12px; }}
.replays {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }}
.replays video {{ width: 100%; border-radius: 6px; }}
</style></head>
<body><main>
{body}
</main></body></html>
"""
