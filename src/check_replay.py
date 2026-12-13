"""проверка побайтового совпадения предиктов с отправленным файлом."""

import argparse
import hashlib
from pathlib import Path

EXPECTED = "94fdff474e30f05a8682b8053810ea324e9d88a3dda26880718aed90912fb9d7"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--reference", type=Path, default=Path(__file__).resolve().parents[1] / "answer.csv")
    args = parser.parse_args()
    expected, actual = sha256(args.reference), sha256(args.answer)
    if expected != EXPECTED:
        raise SystemExit("Reference differs from the submitted file.")
    if actual != expected:
        raise SystemExit(f"Predictions differ: expected {expected}, got {actual}")
    print(f"MATCH: {actual}")


if __name__ == "__main__":
    main()
