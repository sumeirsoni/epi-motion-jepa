"""Build or check planning tables from paired outcomes."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = (
    ("Ten-epoch runs", "main_250start", (
        ("wood-sigreg-historical", "Historical SIGReg baseline (wood)"),
        ("wood-sigreg", "Matched SIGReg baseline (wood)"),
        ("wood-diff-epi", "Difference Epi, β_d = 0.1 (wood)"),
        ("wood-frame-epi", "Frame Epi, wood observer"),
        ("wood-full-epi", "Epi on both branches (wood)"),
        ("wood-clean-frame-observer", "Frame Epi, clean observer and wood encoder"),
        ("clean-frame-epi-epoch10", "Frame Epi, clean training and planning"),
        ("clean-diff-epi-epoch10", "Difference Epi, clean training and planning"),
    )),
    ("Epoch-2 observer switch", "epoch2_replay", (
        ("wood-frame-epi-epoch2", "Starting checkpoint (epoch 2)"),
        ("baseline-control-replay-250", "Same wood crop as encoder (epoch 3)"),
        ("baseline-independent-replay-250", "Independent wood crop (epoch 3)"),
        ("eval-clean_observer-250", "Clean frame observer (epoch 3)"),
    )),
    ("Three-epoch comparisons and early clean checkpoints", "diffepi_3epoch_ladder", (
        ("sigreg_both_matched-epoch03-250", "Matched SIGReg (wood)"),
        ("wood-beta-0p1", "Difference Epi, β_d = 0.1 (wood)"),
        ("sigreg_diffepi_wood_beta_1p0-epoch03-250", "Difference Epi, β_d = 1 (wood)"),
        ("sigreg_diffepi_wood_beta_10p0-epoch03-250", "Difference Epi, β_d = 10 (wood)"),
        ("sigreg_diffepi_wood_beta_50p0-epoch03-250", "Difference Epi, β_d = 50 (wood)"),
        ("sigreg_diffepi_clean_observer_beta_50-epoch03-250", "Clean difference observer, β_d = 50"),
        ("hybrid_diff_beta50-epoch03-250", "Hybrid: β_d = 50 plus 0.1× difference SIGReg"),
        ("clean-diff-epi-epoch2", "Difference Epi, clean training and planning (epoch 2)"),
        ("clean-diff-epi-epoch3", "Difference Epi, clean training and planning (epoch 3)"),
    )),
)


def render(readme=False):
    lines = []
    heading = "###" if readme else "##"
    for title, directory, conditions in GROUPS:
        folder = ROOT / directory
        stems = [stem for stem, _ in conditions]
        assert sorted(stems) == sorted(path.stem for path in folder.glob("*.json")), directory
        lines.extend([
            f"{heading} {title}", "",
            "| Condition | Outcome | Successes | Rate |",
            "| --- | --- | ---: | ---: |",
        ])
        for stem, condition in conditions:
            path = folder / f"{stem}.json"
            data = json.loads(path.read_text())
            outcomes = data["successes"]
            assert len(outcomes) == 250 and all(type(value) is bool for value in outcomes), path
            count = sum(outcomes)
            assert abs(data.get("success_rate_percent", count / 2.5) - count / 2.5) < 1e-6
            link = f"{'results/' if readme else ''}{directory}/{path.name}"
            lines.append(f"| {condition} | [JSON]({link}) | {count}/250 | {count / 2.5:.1f}% |")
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
