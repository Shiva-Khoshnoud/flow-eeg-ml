"""Check a running web service through its HTTP interface (used by CI on the Docker image).

    python scripts/check_service.py --url http://127.0.0.1:8000

Steps: /health; calibrate a made-up person (`service-check`, synthetic windows in which heart rate
separates the states) and register it; /detectors info; detect on new synthetic windows (most labels
must be right); an unknown person must give 404. It registers a detector, so point the service at a
test registry (e.g. an empty folder mounted into the container), not your main one.
Needs only flowml's feature list and the standard library (urllib), so it also runs inside the image.
"""
import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request

from flowml.detector import FEATURES


def call(url, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def windows(state, n, seed, t0):
    """Synthetic 10-s windows with the 32 features; heart rate 6 bpm higher in flow."""
    rnd = random.Random(seed)
    rows = []
    for k in range(n):
        w = {f: rnd.gauss(0, 1) for f in FEATURES}
        w.update(hr_mean=70 + rnd.gauss(0, 1) + (6 if state == "flow" else 0), rsp_rate=15 + rnd.gauss(0, 1),
                 t_start_s=t0 + 10.0 * k)
        rows.append(w)
    return rows


def main():
    ap = argparse.ArgumentParser(description="Check a running flowml web service.")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--wait-s", type=float, default=60, help="wait this long for the service to start")
    ap.add_argument("--person", default="service-check")
    a = ap.parse_args()
    url = a.url.rstrip("/")

    deadline = time.time() + a.wait_s
    while True:
        try:
            status, body = call(url, "/health")
            break
        except OSError:
            if time.time() > deadline:
                sys.exit(f"FAIL: no answer from {url}/health within {a.wait_s:.0f} s")
            time.sleep(2)
    assert status == 200 and body["status"] == "ok", body
    print(f"health: ok, version {body['version']}, registry {body['registry']}")

    cal = [{**w, "state": s, "block": i // 6} for s, seed, t0 in (("flow", 1, 0), ("frustration", 2, 600))
           for i, w in enumerate(windows(s, 12, seed, t0))]
    status, body = call(url, f"/detectors/{a.person}/calibrate", {"windows": cal})
    assert status == 200, body
    print(f"calibrate: version {body['registered_version']}, windows {body['n_windows']}")

    status, body = call(url, f"/detectors/{a.person}")
    assert status == 200 and body["versions"], body
    print(f"info: {len(body['versions'])} version(s)")

    correct = 0
    for state, seed, t0 in (("flow", 3, 1200), ("frustration", 4, 1300)):   # one request per state
        status, body = call(url, f"/detectors/{a.person}/detect", {"windows": windows(state, 6, seed, t0)})
        assert status == 200, body
        correct += sum(r["label"] == state for r in body["results"])
    print(f"detect: {correct} of 12 labels right (synthetic data with a built-in difference)")
    assert correct >= 10, correct

    status, _ = call(url, "/detectors/nobody-here")
    assert status == 404, status
    print("all checks passed")


if __name__ == "__main__":
    main()
