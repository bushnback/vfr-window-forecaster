"""The evening run: collect METARs, forecast from the newest noon run (once per run), score finished days, write the page.
Windows Task Scheduler starts this; what happened is in daily.log."""

import os, sys, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
if __name__ == "__main__":
    log = HERE / "daily.log"
    old = log.read_text(encoding="utf-8")[-200_000:] if log.exists() else ""
    log.write_text(old, encoding="utf-8")
    sys.stdout = sys.stderr = open(log, "a", encoding="utf-8", buffering=1)
    from datetime import datetime

    print(f"\n=== {datetime.now():%Y-%m-%d %H:%M}")
    bad = 0
    import live, score, page  # one step failing must not stop the others

    for name, step in (
        ("collect", score.collect),
        ("forecast", live.forecast),
        ("score", score.score),
        ("page", page.write),
    ):
        try:
            step()
        except Exception:
            bad += 1
            print(f"PROBLEM in {name}:")
            traceback.print_exc()
    print("finished" if not bad else f"finished with {bad} problem(s)")
    sys.exit(bad)
