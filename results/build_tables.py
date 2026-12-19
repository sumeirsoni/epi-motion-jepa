"""Build or check planning tables from paired outcomes."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = (
    ("Ten-epoch runs", "main_250start"),
    ("Epoch-2 observer switch, evaluated after epoch 3", "epoch2_replay"),
    ("Three-epoch comparisons and early clean checkpoints", "diffepi_3epoch_ladder"),
)


def render(readme=False):
    lines = []
    for title, directory in GROUPS:
        lines.extend([f"## {title}", "", "| Outcome file | Successes | Rate |", "| --- | ---: | ---: |"])
        for path in sorted((ROOT / directory).glob("*.json")):
            data = json.loads(path.read_text())
            outcomes = data["successes"]
            assert len(outcomes) == 250 and all(type(value) is bool for value in outcomes), path
            count = sum(outcomes)
            assert abs(data.get("success_rate_percent", count / 2.5) - count / 2.5) < 1e-6
            link = f"{'results/' if readme else ''}{directory}/{path.name}"
            lines.append(f"| [{path.stem}]({link}) | {count}/250 | {count / 2.5:.1f}% |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = ROOT / "summary_tables.md"
    expected = "# PushT planning outcomes\n\n" + render()
    if args.check:
        assert output.read_text() == expected
        assert render(readme=True) in (ROOT.parent / "README.md").read_text()
    else:
        output.write_text(expected)


if __name__ == "__main__":
    main()
