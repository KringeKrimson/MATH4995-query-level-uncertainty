"""Restore a disposable checkout with the path layout expected by frozen workflows."""
import argparse
from pathlib import Path
import subprocess

REPO = Path(__file__).resolve().parents[1]
LAYOUT_SNAPSHOT = "3f51234867c1146168254b2e466f1bdc9594e795"
PORTFOLIO_BASE = "4e3a2e56661f3515b964b1d43c846b63c968313f"
CAPTURE_DIRS = (
    "phase32-execution-2026-10-24",
    "phase33-execution-2026-10-24",
    "phase4c-execution-2026-10-26",
    "phase4d-execution-2026-10-27",
)


def restore(destination, inputs):
    revision = PORTFOLIO_BASE if inputs is not None else LAYOUT_SNAPSHOT
    if inputs is not None:
        captures = inputs / "query_level_uncertainty" / "outputs"
        sources = [inputs / ".audit", *(captures / name for name in CAPTURE_DIRS)]
        missing = [source for source in sources if not source.is_dir()]
        if missing:
            raise SystemExit("Required input directories are missing: " + ", ".join(p.name for p in missing))

    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    checkout = destination / "query_level_uncertainty"
    subprocess.run(
        ["git", "clone", "--no-hardlinks", "--no-checkout", "--quiet", str(REPO), str(checkout)],
        check=True,
    )
    subprocess.run(["git", "-C", str(checkout), "switch", "--detach", "--quiet", revision], check=True)

    if inputs is not None:
        (destination / ".audit").symlink_to(inputs / ".audit", target_is_directory=True)
        spec = REPO / "experiments/retrospective/PORTFOLIO_B_IMPLEMENTATION_SPEC.md"
        (destination / spec.name).write_bytes(spec.read_bytes())
        out = checkout / "outputs"
        out.mkdir(mode=0o700)
        for name in CAPTURE_DIRS:
            (out / name).symlink_to(captures / name, target_is_directory=True)
    print(checkout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New workspace directory outside the checkout")
    parser.add_argument(
        "--portfolio-inputs", type=Path,
        help="Existing workspace with .audit and four protected capture directories; use the Portfolio B source pin",
    )
    args = parser.parse_args()
    destination = args.destination.resolve()
    if destination.is_relative_to(REPO):
        parser.error("Use a scratch workspace outside this checkout")
    inputs = args.portfolio_inputs.resolve() if args.portfolio_inputs else None
    restore(destination, inputs)


if __name__ == "__main__":
    main()
