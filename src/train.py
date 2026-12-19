"""Launch a PushT ablation using a YAML configuration."""
import argparse
import os
import runpy
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    import yaml

    settings = yaml.safe_load(args.config.read_text())
    allowed = {
        "PUSHT_BACKGROUND", "PUSHT_DIFFERENCE_REG", "PUSHT_EPOCHS",
        "PUSHT_DIFF_OBSERVER", "BETA_D",
    }
    if isinstance(settings, dict) and "entrypoint" in settings:
        entrypoint = settings.pop("entrypoint")
        scripts = {
            "frame_epi_train.py", "train_clean_frame_observer.py",
            "train_full_epi.py", "train_observer_replay.py", "train_control.py",
        }
        if entrypoint not in scripts or settings.keys() - {"FRAME_EPI_METHOD", "BRANCH"}:
            parser.error("Unknown frame training recipe")
        os.environ.update({key: str(value) for key, value in settings.items()})
        import sys

        models = Path(__file__).parent / "models"
        sys.path.insert(0, str(models))
        runpy.run_path(str(models / entrypoint), run_name="__main__")
        return
    if not isinstance(settings, dict) or settings.keys() != allowed:
        parser.error("Expected the five settings in configs/wood-diff-epi.yaml")
    os.environ.update({key: str(value) for key, value in settings.items()})
    runpy.run_path(str(Path(__file__).with_name("train_ablation.py")), run_name="__main__")


if __name__ == "__main__":
    main()
