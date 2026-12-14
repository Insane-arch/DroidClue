"""Publish one saved DroidClue export. Runs under local Windows Python only."""
import base64
import hashlib
import io
import json
import msvcrt
import re
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

FILES = set("""comparison.csv features.csv folds.csv dataset.json metrics.json
frequency.png balance.png associations.png confusion.png ROC.png
Precision-recall.png comparison.png importance.png local.png""".split())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unpack(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        check(len(z.infolist()) == len(FILES) and set(z.namelist()) == FILES,
              "Expected exactly the 14 DroidClue artifacts.")
        check(sum(i.file_size for i in z.infolist()) <= 64 * 1024**2, "Oversized export.")
        # Reading every member also verifies its ZIP CRC.
        files = {name: z.read(name) for name in FILES}
    for name, content in files.items():
        check(content, "Empty artifact: " + name)
        if name.endswith(".png"):
            check(content.startswith(b"\x89PNG\r\n\x1a\n") and content.endswith(b"IEND\xaeB`\x82"),
                  "Incomplete PNG: " + name)
        elif name.endswith(".json"):
            check(json.loads(content), "Empty JSON: " + name)
        else:
            rows = {"comparison.csv": 3, "features.csv": 241, "folds.csv": 15}
            check(len(content.splitlines()) == rows[name] + 1, "Incomplete CSV: " + name)
    return files


def matches(folder, files):
    return (folder.is_dir() and {p.name for p in folder.iterdir()} == FILES and
            all((folder / name).read_bytes() == value for name, value in files.items()))


def publish(root, data, digest):
    check(hashlib.sha256(data).hexdigest() == digest, "SHA-256 mismatch.")
    files = unpack(data)
    archive = root / "DroidClue-Colab-results.zip"
    base = root / "results" / "colab"
    latest, history = base / "latest", base / "history"
    history.mkdir(parents=True, exist_ok=True)
    with (base / ".lock").open("a+b") as lock, tempfile.TemporaryDirectory(dir=base) as work:
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        previous = archive.read_bytes() if archive.exists() else None
        if previous == data and matches(latest, files):
            return "DroidClue already synced. ZIP and 14 local files verified."
        stage = Path(work) / "latest"
        stage.mkdir()
        pending = Path(work) / archive.name
        pending.write_bytes(data)
        for name, value in files.items():
            (stage / name).write_bytes(value)
        check(pending.read_bytes() == data and matches(stage, files), "Staging verification failed.")

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
        backup = history / stamp
        # Keep the old ZIP and directory together before replacing either.
        snapshot = Path(work) / "previous"
        snapshot.mkdir()
        if previous is not None and previous != data:
            old = unpack(previous)
            (snapshot / archive.name).write_bytes(previous)
            check((snapshot / archive.name).read_bytes() == previous, "History copy failed.")
            if not latest.exists():
                (snapshot / "latest").mkdir()
                for name, value in old.items():
                    (snapshot / "latest" / name).write_bytes(value)
        moved = latest.exists()
        if moved or any(snapshot.iterdir()):
            snapshot.rename(backup)
        try:
            if moved:
                latest.rename(backup / "latest")
            stage.rename(latest)
            if previous != data:
                pending.replace(archive)
        except Exception:
            if not stage.exists():
                latest.rename(stage)
            if moved and (backup / "latest").exists():
                (backup / "latest").rename(latest)
            if backup.exists():
                backup.rename(snapshot)
            raise
        check(archive.read_bytes() == data and matches(latest, files), "Local readback failed.")
        return "DroidClue synced. Verified ZIP and 14 files in results/colab/latest."


def saved_export(notebook, digest):
    doc = json.loads(notebook.read_text(encoding="utf-8-sig"))
    for cell in reversed(doc["cells"]):
        if "# DroidClue local sync" not in "".join(cell["source"]):
            continue
        for output in cell.get("outputs", []):
            html = "".join(output.get("data", {}).get("text/html", ""))
            match = re.search(r"droidclue:([a-f0-9]{64}):([A-Za-z0-9+/=]+)", html)
            if match and match[1] == digest:
                return base64.b64decode(match[2], validate=True)
    raise ValueError("Current export missing from saved notebook.")


if __name__ == "__main__":
    try:
        path, sha = Path(sys.argv[1]), sys.argv[2]
        print(publish(path.parent, saved_export(path, sha), sha))
    except Exception as error:
        sys.exit(str(error))
