"""Read the bundled numeric assets in both source and zipapp mode."""
from pathlib import Path
import json
from zipfile import ZipFile

ARCHIVE = Path(getattr(__loader__, "archive", None) or
               Path(__file__).resolve().parents[1] / "model" / "chotu-ko-v17.pyz")

def asset(name):
    with ZipFile(ARCHIVE) as archive:
        return archive.read("weights/" + name)

def table(name):
    return json.loads(asset(name))
