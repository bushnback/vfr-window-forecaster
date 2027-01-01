# What does the model look at? And the user's idea: does dry, cold air arriving from the north mean clear skies? (2024-25 dark months, forecasts 3-7 days ahead)
import warnings

warnings.filterwarnings("ignore")
from tune import *

X, _ = load()
X = [r for r in X if r["code"] in FIN and r["date"].month in WINTER and 3 <= r["K"] <= 7]
y = target(X)
g = lambda r, k, o=0: r["D"][k][30 + o : 40 + o].mean()
td = np.array([g(r, "Td") - g(r, "Td", -24) for r in X])
u = np.array([g(r, "u") for r in X])
v = np.array([g(r, "v") for r in X])
dirn = (np.degrees(np.arctan2(-u, -v)) + 360) % 360
sp = np.array([g(r, "spread") for r in X])
low = np.array([g(r, "low") for r in X])
p = np.array([g(r, "p") - g(r, "p", -24) for r in X])


def show(n, m):
    print(f"  {n:44} {100*y[m].mean():3.0f}% had a window  ({m.sum()} forecasts)")


print("All:", round(100 * y.mean()), "%")
print("Forecast dew point against the day before:")
for a, b, n in (
    (-99, -5, "falls 5 C or more"),
    (-5, -2, "falls 2-5"),
    (-2, 2, "about the same"),
    (2, 5, "rises 2-5"),
    (5, 99, "rises 5 or more"),
):
    show(n, (td >= a) & (td < b))
print("Forecast wind from:")
for k, n in enumerate(("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")):
    show(n, ((dirn + 22.5) % 360 // 45) == k)
north = (dirn >= 292) | (dirn < 68)
show("dew point falls 2+ AND wind from NW-NE", north & (td <= -2))
show("dew point rises 2+ AND wind from SE-SW", (dirn > 112) & (dirn < 248) & (td >= 2))
show("dew point falls 2+ and forecast low cloud 40%+", (td <= -2) & (low >= 40))
show("other days with forecast low cloud 40%+", (td > -2) & (low >= 40))
