"""Windows self-check using the verified Colab archive, never a live model."""
import hashlib
import io
import tempfile
import zipfile
from pathlib import Path
from unittest.mock import patch

from sync import matches, publish, unpack


def sha(data):
    return hashlib.sha256(data).hexdigest()


def repack(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buffer.getvalue()


if __name__ == "__main__":
    name = "DroidClue-Colab-results.zip"
    data = Path(name).read_bytes()
    files = unpack(data)
    second = repack(files)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        latest = root / "results/colab/latest"
        history = latest.parent / "history"
        publish(root, data, sha(data))
        publish(root, data, sha(data))
        assert not list(history.iterdir())
        corrupted = bytearray(second)
        corrupted[second.index(files["metrics.json"])] ^= 1
        missing = repack({k: v for k, v in files.items() if k != "ROC.png"})
        for bad, digest in [(data, "0" * 64), (missing, sha(missing)),
                            (corrupted, sha(corrupted)), (data[:-40], sha(data[:-40]))]:
            try:
                publish(root, bad, digest)
            except (ValueError, zipfile.BadZipFile):
                pass
            else:
                raise AssertionError("Invalid transfer accepted")
        with patch.object(Path, "replace", side_effect=PermissionError("locked ZIP")):
            try:
                publish(root, second, sha(second))
            except PermissionError:
                pass
            else:
                raise AssertionError("Expected a failed replacement")
        assert (root / name).read_bytes() == data and matches(latest, files)
        assert not list(history.iterdir())
        publish(root, second, sha(second))
        previous, = history.iterdir()
        assert (previous / name).read_bytes() == data and matches(previous / "latest", files)
        assert (root / name).read_bytes() == second and matches(latest, files)
        print("Passed duplicate, SHA, missing file, CRC, truncation, rollback and history checks.")
