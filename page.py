# Writes results.html from live.json, wrong.json and results.json.
import json
from datetime import date, datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def write():
    L = json.load(open(HERE / "live.json"))
    W = json.load(open(HERE / "results/wrong.json"))
    R = json.load(open(HERE / "results/results.json"))
    N = dict(EFHK="Helsinki", EFTU="Turku", EFTP="Tampere")
    days = [x["date"] for x in L["airports"]["EFHK"]]

    def cell(x):
        p = round(100 * x["p"])
        d = p - round(100 * x["season"])
        return f'<td title="Usual for the season: {round(100*x["season"])}%. Current app: {x["app"]}."><b>{p}%</b><i style="width:{p}%"></i><small>{"usual" if abs(d)<5 else f"{d:+d} vs usual"}</small></td>'

    live = "".join(
        f'<tr><th scope="row">{date.fromisoformat(d):%a} {date.fromisoformat(d).day} {date.fromisoformat(d):%b}</th>'
        + "".join(cell(L["airports"][c][i]) for c in N)
        + "</tr>"
        for i, d in enumerate(days)
    )
    X = lambda k: 60 + (k - 1) * 62
    Y = lambda v: 250 - (v - 15) * 7
    S = (("always", "Fly every day", "--s3"), ("close", "Current app", "--s2"), ("new", "New system", "--s1"))
    g = "".join(
        f'<line x1="60" x2="618" y1="{Y(v)}" y2="{Y(v)}" class="grid"/><text x="50" y="{Y(v)+4}" text-anchor="end">{v}</text>'
        for v in (20, 30, 40)
    ) + "".join(f'<text x="{X(k)}" y="272" text-anchor="middle">{k}</text>' for k in range(1, 11))
    for key, name, col in S:
        g += (
            f'<polyline fill="none" stroke="var({col})" stroke-width="2" points="'
            + " ".join(f'{X(w["k"])},{Y(w[key]):.1f}' for w in W)
            + '"/>'
            + "".join(
                f'<circle cx="{X(w["k"])}" cy="{Y(w[key]):.1f}" r="4" fill="var({col})" stroke="var(--bg)" stroke-width="2"/>'
                for w in W
            )
        )
    g += "".join(
        f'<rect class="hit" x="{X(w["k"])-31}" y="20" width="62" height="235" data-t="{w["k"]} day{"s" if w["k"]>1 else ""} ahead: new {w["new"]:.0f}, current app {w["close"]:.0f}, fly every day {w["always"]:.0f}"/>'
        for w in W
    )
    T = R["tables"]["DARK MONTHS 2026 (Jan-Mar, Oct-Dec), three Finnish airports"]
    rows = "".join(
        f'<tr><th scope="row">{w["k"]}</th><td>{w["new"]:.0f}</td><td>{w["close"]:.0f}</td><td>{w["always"]:.0f}</td><td>{w["hit_new"]}%</td><td>{w["hit_app"]}%</td><td>{w["right_new"]}%</td><td>{w["right_app"]}%</td></tr>'
        for w in W
    )
    Q = json.load(open(HERE / "score.json")) if (HERE / "score.json").exists() else dict(days=0, rows=[])
    per = lambda a, n: f"{a} of {n}" if n else "-"
    now = "".join(
        f'<tr><th scope="row">{r["lo"] if r["lo"]==r["hi"] else str(r["lo"])+"-"+str(r["hi"])}</th><td>{per(r["new"],r["n"])}</td><td>{per(r["always"],r["n"])}</td><td>{per(r["new_on_live"],r["live_n"])}</td><td>{per(r["live"],r["live_n"])}</td></tr>'
        for r in Q["rows"]
    )
    so_far = (
        f'<p>{Q["days"]} day{"s" if Q["days"]!=1 else ""} finished so far, at three airports. Wrong decisions, so lower is better.'
        + (" Too few to judge yet." if Q["days"] < 30 else "")
        + f'</p><div class="wide"><table><thead><tr><th>Days ahead</th><th>New system</th><th>Fly every day</th><th>New, where the live app has a call</th><th>Live app, same days</th></tr></thead><tbody>{now}</tbody></table></div><p class="dim">The live app uses TAFs up to the morning of the day, so its 1-day call is made later than the new system&#39;s.</p>'
        if Q["days"]
        else "<p>No finished days yet. The first score comes after the first forecast day has passed.</p>"
    )
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>VFR lab</title><style>
:root{{color-scheme:light;--bg:#fff;--ink:#191919;--dim:#666;--line:#e3e3e3;--s1:#257de0;--s2:#f47230;--s3:#00b894}}
@media(prefers-color-scheme:dark){{:root{{color-scheme:dark;--bg:#191919;--ink:#efefef;--dim:#9c9c9c;--line:#383838;--s1:#338ced;--s2:#e76624;--s3:#00a888}}}}
*{{box-sizing:border-box}}body{{margin:0 auto;max-width:720px;padding:24px 16px 48px;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,sans-serif}}h1{{font-size:26px;margin:0 0 4px}}h2{{font-size:19px;margin:36px 0 6px}}p{{margin:6px 0 12px}}.dim,small,caption{{color:var(--dim)}}small{{display:block;font-size:12px}}
table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}th,td{{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--line);vertical-align:top;font-weight:400}}thead th{{color:var(--dim);font-size:13px;vertical-align:bottom}}td i{{display:block;height:4px;border-radius:0 2px 2px 0;background:var(--s1);margin:3px 0}}
svg{{width:100%;height:auto;display:block}}svg text{{fill:var(--dim);font-size:13px}}.grid{{stroke:var(--line)}}.hit{{fill:transparent}}.hit:hover{{fill:var(--dim);fill-opacity:.1}}.key span{{margin-right:18px;white-space:nowrap}}.key b{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}}#tip{{min-height:24px;font-size:14px}}.wide{{overflow-x:auto}}.wide table{{min-width:560px}}</style></head><body>
<h1>VFR lab</h1><p class="dim">Chance of at least two VFR hours in a row between 08:00 and 17:00. Made from the ECMWF run of {date.fromisoformat(L["run"]):%d %B %Y}, 12 UTC, {"with" if L.get("ensembles") else "without"} the ECMWF and NOAA ensembles.</p>
<h2>Next ten days</h2><table><thead><tr><th>Day</th>{"".join(f"<th>{n}</th>" for n in N.values())}</tr></thead><tbody>{live}</tbody></table>
<h2>Live score</h2>{so_far}
<h2>Test on 2026: wrong decisions per 100 days</h2><p>Dark months of 2026 (January to March, October to December), at the same three airports. The new system had never seen 2026. A missed window and a wasted booking count the same. Lower is better.</p>
<p class="key">{"".join(f'<span><b style="background:var({c})"></b>{n}</span>' for _,n,c in S)}</p><svg viewBox="0 0 640 300" role="img" aria-label="Wrong decisions per 100 days by days ahead; the numbers are in the table below">{g}<text x="339" y="294" text-anchor="middle">Days ahead</text></svg><p id="tip" class="dim">Point at a day for its numbers.</p>
<div class="wide"><table><thead><tr><th>Days ahead</th><th>Wrong: new</th><th>Wrong: app</th><th>Wrong: fly every day</th><th>Windows found: new</th><th>Windows found: app</th><th>Right when it says go: new</th><th>Right when it says go: app</th></tr></thead><tbody>{rows}</tbody></table></div>
<p class="dim">The new system says go at 50% or more. The app says go when it shows likely or close call. The app is replayed with its own code on the same noon ECMWF runs; its use of TAFs on the last day is not included.</p>
<script>document.querySelectorAll(".hit").forEach(h=>["pointerenter","click"].forEach(e=>h.addEventListener(e,()=>document.getElementById("tip").textContent=h.dataset.t)))</script></body></html>"""
    open(HERE / "results.html", "w", encoding="utf-8").write(html)
    print(len(html))


if __name__ == "__main__":
    write()
