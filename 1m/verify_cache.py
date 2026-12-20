import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
entries = (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
for entry in entries:
    expected, name = entry.split("  ", 1)
    actual = hashlib.sha256()
    with (root / name).open("rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            actual.update(part)
    if actual.hexdigest() != expected:
        raise SystemExit(f"SHA-256 mismatch: {name}")
print(f"OK: {len(entries)} SHA-256 checks passed")
