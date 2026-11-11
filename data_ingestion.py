"""Download Cricsheet IPL JSON data and keep only matches from selected seasons.

The zip is held in memory. Each match file is parsed, its date is read from
info.dates, and only matches from TARGET_YEARS are written to data/raw/.
"""

import io
import json
import os
import zipfile

import requests

URL = "https://cricsheet.org/downloads/ipl_json.zip"
OUTPUT_DIR = os.path.join("data", "raw")
TARGET_YEARS = {2023, 2024, 2025, 2026}


def download_zip(url: str) -> zipfile.ZipFile:
    """Download the zip file and return it as an in-memory ZipFile."""
    print(f"Downloading {url} ...")
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    print(f"Downloaded {len(response.content) / 1_000_000:.1f} MB")
    return zipfile.ZipFile(io.BytesIO(response.content))


def match_year(match: dict) -> int | None:
    """Return the year of the match's first day, or None if it can't be found."""
    info = match.get("info", {})
    dates = info.get("dates") or []
    if dates:
        try:
            return int(str(dates[0])[:4])
        except ValueError:
            pass
    # Fall back to the season field (e.g. "2023" or "2007/08").
    season = str(info.get("season", ""))
    return int(season[:4]) if season[:4].isdigit() else None


def extract_matches(archive: zipfile.ZipFile, output_dir: str, years: set[int]) -> int:
    """Write match files from the given years to output_dir. Returns the count."""
    os.makedirs(output_dir, exist_ok=True)
    saved = 0

    for entry in archive.infolist():
        if entry.is_dir() or not entry.filename.lower().endswith(".json"):
            continue

        raw = archive.read(entry)
        try:
            match = json.loads(raw)
        except json.JSONDecodeError:
            print(f"Skipping unreadable file: {entry.filename}")
            continue

        if match_year(match) not in years:
            continue

        # Use only the base name so paths inside the zip can't escape output_dir.
        out_path = os.path.join(output_dir, os.path.basename(entry.filename))
        with open(out_path, "wb") as f:
            f.write(raw)
        saved += 1

    return saved


def main() -> None:
    archive = download_zip(URL)
    with archive:
        count = extract_matches(archive, OUTPUT_DIR, TARGET_YEARS)
    years = ", ".join(str(y) for y in sorted(TARGET_YEARS))
    print(f"Saved {count} match files from {years} to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
