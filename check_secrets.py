"""Local pre-commit check. Inspect staged blobs only and never print their contents."""
import re
import subprocess
import sys
from pathlib import PurePosixPath


def blocked(name, data):
    path = PurePosixPath(name.lower())
    if ".streamlit" in path.parts and path.name not in ("config.toml", "secrets.toml.example"):
        return True
    if (path.name.startswith((".env", "secrets.toml", "credentials.json")) or
            path.suffix in (".key", ".pem", ".p12", ".pfx")):
        return path.name != "secrets.toml.example"
    return bool(re.search(rb"gsk_[a-zA-Z0-9_-]{16,}|-----BEGIN [A-Z ]*PRIVATE KEY-----", data.replace(b"\x00", b"")))


if __name__ == "__main__":
    names = subprocess.check_output(["git", "diff", "--cached", "--name-only", "-z", "--diff-filter=ACMR"])
    for name in names.split(b"\0"):
        if name:
            path = name.decode("utf-8")
            blob = subprocess.check_output(["git", "cat-file", "blob", ":" + path])
            if blocked(path, blob):
                sys.exit("Commit stopped. Unstage private configuration or credential material.")
