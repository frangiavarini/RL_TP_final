"""Congela una copia para subir: evita subir archivos que cambian durante el hash."""
import argparse
import shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source", type=Path)
    ap.add_argument("destination", type=Path)
    args = ap.parse_args()
    for src in args.source.rglob("*"):
        if not src.is_file() or src.suffix == ".tmp" or ".pending." in src.name:
            continue
        dst = args.destination / src.relative_to(args.source)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


if __name__ == "__main__":
    main()
