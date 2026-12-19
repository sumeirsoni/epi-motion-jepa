"""Run the shared frame diagnostics and print the crop_swap metrics."""
import json
import os
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("frame_checks.py")))
result = Path(os.environ["DIAGNOSTIC_OUTPUT"]) / "frame-checks.json"
print(json.dumps(json.loads(result.read_text())["crop_swap"], indent=2))
