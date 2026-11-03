"""Write a synthetic recording for testing `flowml run` (src/flowml/synthetic.py).

    python scripts/make_synthetic_recording.py --out data/processed/synthetic/synthetic_raw.fif
    python scripts/make_synthetic_recording.py --out data/processed/synthetic/null_raw.fif --hr-diff 0 --theta-uv 0

Default: 25 min, flow 360-600 s with heart rate +10 bpm and +4 µV central 6-Hz theta, frustration
840-1080 s without. --hr-diff 0 --theta-uv 0 gives no difference (the detector should be at chance).
Save under data/processed/ (git-ignored).
"""
import argparse
from pathlib import Path

from flowml.synthetic import make_recording


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/processed/synthetic/synthetic_raw.fif", help="file name ending in _raw.fif")
    ap.add_argument("--minutes", type=float, default=25.0)
    ap.add_argument("--flow", nargs=2, type=float, default=[360, 600], metavar=("START", "END"),
                    help="flow period in seconds (the built-in difference is here)")
    ap.add_argument("--frustration", nargs=2, type=float, default=[840, 1080], metavar=("START", "END"),
                    help="frustration period in seconds (only printed for the flowml run command)")
    ap.add_argument("--hr-diff", type=float, default=10.0, help="extra heart rate in flow, bpm (default 10)")
    ap.add_argument("--theta-uv", type=float, default=4.0, help="extra central 6-Hz theta in flow, uV (default 4)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.out.endswith(("_raw.fif", "-raw.fif")):
        ap.error("--out must end in _raw.fif")
    if args.frustration[1] > args.minutes * 60:
        ap.error("the frustration period is outside the recording")

    raw = make_recording(args.minutes, tuple(args.flow), hr_diff=args.hr_diff, theta_uv=args.theta_uv, seed=args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw.save(out, overwrite=True, verbose="error")
    f, r = (f"{v[0]:g} {v[1]:g}" for v in (args.flow, args.frustration))
    print(f"{args.minutes:g} min synthetic recording -> {out}")
    print(f"flow {f} s: heart rate +{args.hr_diff:g} bpm, central theta +{args.theta_uv:g} uV; frustration {r} s")
    print(f"next: flowml run --raw {out} --person synthetic --flow {f} --frustration {r} "
          f"--out-dir {out.parent / 'out'} --root {out.parent}")


if __name__ == "__main__":
    main()
