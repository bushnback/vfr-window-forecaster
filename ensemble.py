"""The ECMWF and NOAA ensembles as facts about a day: how likely the members make a dry, high cloud base, and how much they differ.
ens.py and gefs.py fetch the files. A forecast made on an evening uses that day's midnight runs, which are out by about 09 UTC."""

import glob, subprocess, sys, concurrent.futures as cf
from common import *

HOURS = (6, 9, 12, 15)  # UTC: the flying day, 08-17 local


def at(x, lead, h):
    """Values at a lead hour, between the two nearest steps if that hour was not saved (from 6 days on ECMWF gives every 6 hours)."""
    i = np.searchsorted(lead, h)
    return (
        x[..., i, :]
        if lead[i] == h
        else x[..., i - 1, :] + (x[..., i, :] - x[..., i - 1, :]) * (h - lead[i - 1]) / (lead[i] - lead[i - 1])
    )


def dew(T, RH):
    g = np.log(np.clip(RH, 1, 100) / 100) + 17.625 * T / (243.04 + T)
    return 243.04 * g / (17.625 - g)


NAMES = (
    ["K"]
    + [
        f"E {n}"
        for n in (
            "spread",
            "spread sd",
            "spread best2",
            "spread best2 sd",
            "share base 1500",
            "share base 1000",
            "share base 2500",
            "warm lid",
            "warm lid sd",
            "T",
            "Td",
            "u",
            "v",
            "p",
            "p sd",
            "Td change",
            "p change",
            "T change",
        )
    ]
    + [
        f"G {n}"
        for n in (
            "spread",
            "spread best2",
            "share base 1500",
            "cloud",
            "cloud clearest2",
            "share cloud<50",
            "share cloud<80",
            "ceiling ok",
            "ceiling ok best",
            "ceiling",
            "T change",
            "Td change",
        )
    ]
)


def file(a):
    d, which = a
    K = np.arange(1, 11)
    out = {}
    try:
        z = np.load(HERE / f"data/{which}/{d}.npz")
        x, L = z["x"], z["lead"].astype(int)
    except Exception:
        return d, which, None
    b2 = lambda v: np.maximum(np.minimum(v[:, :-1], v[:, 1:]).max(1), -99)
    for k in K:
        V = np.stack([at(x, L, k * 24 + h) for h in HOURS], 2)
        W = np.stack([at(x, L, max(0, k * 24 - 24 + h)) for h in HOURS], 2)  # field, airport, hour, member
        if which == "ens":
            Td, T, T9, p, u, v = V[0], V[1], V[2], V[3] / 100, V[4], V[5]
            s = np.maximum(0, T - Td)
            m = b2(s)
            q = T9 - T
            out[k] = np.stack(
                [
                    s.mean((1, 2)),
                    s.mean(1).std(1),
                    m.mean(1),
                    m.std(1),
                    (m >= 3.75).mean(1),
                    (m >= 2.5).mean(1),
                    (m >= 6.25).mean(1),
                    q.mean((1, 2)),
                    q.mean(1).std(1),
                    T.mean((1, 2)),
                    Td.mean((1, 2)),
                    u.mean((1, 2)),
                    v.mean((1, 2)),
                    p.mean((1, 2)),
                    p.mean(1).std(1),
                    (Td - W[0]).mean((1, 2)),
                    (p - W[3] / 100).mean((1, 2)),
                    (T - W[1]).mean((1, 2)),
                ],
                1,
            )
        else:
            RH, T, C, Z = V
            Td = dew(T, RH)
            s = np.maximum(0, T - Td)
            m = b2(s)
            el = np.array([AIRPORTS[c]["elev"] for c in FIN])[:, None, None]
            ok = ((Z - el) >= 457) * 1.0
            c2 = -b2(-C)
            out[k] = np.stack(
                [
                    s.mean((1, 2)),
                    m.mean(1),
                    (m >= 3.75).mean(1),
                    C.mean((1, 2)),
                    c2.mean(1),
                    (c2 < 50).mean(1),
                    (c2 < 80).mean(1),
                    ok.mean((1, 2)),
                    b2(ok).mean(1),
                    np.minimum(Z - el, 6000).mean((1, 2)),
                    (T - W[1]).mean((1, 2)),
                    (Td - dew(W[1], W[0])).mean((1, 2)),
                ],
                1,
            )
    return d, which, out


ENS = len(NAMES) - 1  # columns added to the day features
NE = len([x for x in NAMES if x[0] == "E"])


def ensembles(rows):
    """One line of features per row, from the midnight runs of the day its forecast was made. nan where a run is missing."""
    day = [str(r["date"] - timedelta(days=int(r["K"]))) for r in rows]
    J = [(d, w) for d in sorted(set(day)) for w in ("ens", "gefs")]
    if len(J) > 40:
        with cf.ProcessPoolExecutor(12) as e:
            R = {(d, w): o for d, w, o in e.map(file, J, chunksize=8)}
    else:
        R = {(d, w): o for d, w, o in map(file, J)}
    out = np.full((len(rows), ENS), np.nan)
    for n, (r, d) in enumerate(zip(rows, day)):
        i = FIN.index(r["code"]) if r["code"] in FIN else None
        for w, q in (("ens", slice(0, NE)), ("gefs", slice(NE, ENS))):
            if i is not None and R[d, w]:
                out[n, q] = R[d, w][r["K"]][i]
    return out


def fetch():
    """Get the newest ensemble runs. They need icechunk, which may live in its own environment (envz)."""
    own = HERE / "envz/Scripts/python.exe"
    for f in ("ens.py", "gefs.py"):
        p = subprocess.run(
            [str(own) if own.exists() else sys.executable, "-B", str(HERE / f), "latest"],
            cwd=HERE,
            capture_output=True,
            text=True,
            timeout=600,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        print(f, (p.stdout + p.stderr).strip()[-300:])
