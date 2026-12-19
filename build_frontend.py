"""Run after updating the Prism template or notebook results."""
from pathlib import Path
import json

root = Path(__file__).parent
def read(name):
    return (root / name).read_text(encoding="utf8")

results = read("results.html").replace("__REPORT__", read("results.json"))
page = read("prism.html").replace("__ACCURACY__", json.loads(read("results.json"))["metrics"][0]).replace("__RESULTS__", results.replace("__PNG__", "matrix.png"))
(root / "frontend/prism.html").write_text(page, encoding="utf8")
(root / "frontend/matrix.png").write_bytes((root / "matrix.png").read_bytes())
