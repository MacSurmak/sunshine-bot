"""Downloads the full GeoNames `cities500.zip` dump and writes compact `data/world_cities.tsv.gz`.

Responsibility:
    Fetches the complete GeoNames settlements dataset (~237,000+ cities/towns/villages
    with population >= 500 across 246 countries/territories) and strips unused columns
    into a ~4.7 MB gzipped TSV mounted read-only into the bot container (`./data:/app/data`).

Usage:
    python3 scripts/fetch_world_cities.py
    make fetch-cities
"""

from __future__ import annotations

import gzip
import io
import sys
import zipfile
from pathlib import Path
from typing import Final

import httpx

_GEONAMES_URL: Final[str] = "https://download.geonames.org/export/dump/cities500.zip"
_OUTPUT_PATH: Final[Path] = Path("data/world_cities.tsv.gz")
_MIN_COLUMNS: Final[int] = 19
_TIMEOUT_SEC: Final[float] = 120.0


def build_world_cities_file(output_path: Path) -> tuple[int, int]:
    """Downloads `cities500.zip` and writes `gid, name, cc, lat, lon, pop, elev` TSV.GZ."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=_TIMEOUT_SEC) as client:
        response = client.get(_GEONAMES_URL)
        response.raise_for_status()
        archive_bytes = response.content

    total = 0
    countries: set[str] = set()
    with (
        zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf,
        zf.open("cities500.txt") as src,
        gzip.open(output_path, "wt", encoding="utf-8", compresslevel=9) as dst,
    ):
        for raw_line in src:
            parts = raw_line.decode("utf-8").rstrip("\n").split("\t")
            if len(parts) < _MIN_COLUMNS:
                continue
            gid, name, lat, lon, cc, pop, elev, dem = (
                parts[0],
                parts[1],
                parts[4],
                parts[5],
                parts[8],
                parts[14],
                parts[15],
                parts[16],
            )
            altitude = elev if elev else dem
            dst.write(f"{gid}\t{name}\t{cc}\t{lat}\t{lon}\t{pop}\t{altitude}\n")
            total += 1
            countries.add(cc)
    return total, len(countries)


def main() -> int:
    """CLI entrypoint building `data/world_cities.tsv.gz`."""
    total, country_count = build_world_cities_file(_OUTPUT_PATH)
    size_mb = _OUTPUT_PATH.stat().st_size / (1024 * 1024)
    sys.stdout.write(
        f"Saved {total} settlements across {country_count} countries to "
        f"{_OUTPUT_PATH} ({size_mb:.2f} MB)\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
