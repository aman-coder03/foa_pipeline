"""
pipeline.py - Batch FOA Ingestion + Update Workflow

Ingests multiple FOAs from a URL list, deduplicates against an existing
dataset, and appends only new records enabling incremental updates
without re-processing the full corpus.

Usage:
    python pipeline.py --urls urls.txt --out_dir ./data
    python pipeline.py --urls new_urls.txt --out_dir ./data --update
    python pipeline.py --demo --out_dir ./data

Output:
    data/
        foas.json         full dataset (list of records)
        foas.csv          flat CSV of all records
        pipeline_log.json run metadata and stats
"""

import argparse
import csv
import json
import logging
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(__file__))
from main import fetch_page, route_ingestion, build_record, SCHEMA_FIELDS
from tagger import tag_record

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Two built-in demo URLs covering both supported simpler.grants.gov sources
DEMO_URLS = [
    "https://simpler.grants.gov/opportunity/b14b3c3b-fdee-4eac-a25f-1d3046b063af",
    "https://simpler.grants.gov/opportunity/84978cf0-30db-4d36-83d4-615092886e7a",
]


def load_existing(out_dir: str) -> tuple[list[dict], set[str], set[str]]:
    """Load foas.json from a previous run and return (records, seen_ids, seen_urls)."""
    path = os.path.join(out_dir, "foas.json")
    if not os.path.exists(path):
        return [], set(), set()
    with open(path, encoding="utf-8") as f:
        records = json.load(f)
    seen_ids  = {r["foa_id"]     for r in records if r.get("foa_id")}
    seen_urls = {r["source_url"] for r in records if r.get("source_url")}
    log.info("Loaded %d existing records (%d unique IDs)", len(records), len(seen_ids))
    return records, seen_ids, seen_urls


def is_duplicate(record: dict, seen_ids: set, seen_urls: set) -> bool:
    """True if this record's FOA ID or URL already exists in the dataset.
    Generated IDs (FOA-GEN-*) are matched by URL only since the hash may differ."""
    foa_id = record.get("foa_id", "")
    url    = record.get("source_url", "")
    if foa_id.startswith("FOA-GEN-"):
        return url in seen_urls
    return foa_id in seen_ids or url in seen_urls


def save_dataset(records: list[dict], out_dir: str):
    """Write the full record list to foas.json and foas.csv."""
    os.makedirs(out_dir, exist_ok=True)

    json_path = os.path.join(out_dir, "foas.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    log.info("Dataset saved: %s (%d records)", json_path, len(records))

    # Flatten list fields to pipe-separated strings for CSV compatibility
    csv_path = os.path.join(out_dir, "foas.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCHEMA_FIELDS, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            flat = {
                k: ("|".join(v) if isinstance(v, list) else (v or ""))
                for k, v in r.items()
                if k in SCHEMA_FIELDS
            }
            writer.writerow(flat)
    log.info("CSV saved: %s", csv_path)


def save_log(log_data: dict, out_dir: str):
    """Append run stats to pipeline_log.json for reproducibility tracking."""
    path = os.path.join(out_dir, "pipeline_log.json")
    existing = []
    if os.path.exists(path):
        with open(path) as f:
            try:
                existing = json.load(f)
            except Exception:
                existing = []
    existing.append(log_data)
    with open(path, "w") as f:
        json.dump(existing, f, indent=2)


def ingest_url(url: str) -> dict | None:
    """Fetch, parse, and tag a single FOA URL. Returns the record or None on failure."""
    try:
        soup, raw_text = fetch_page(url)
        fields = route_ingestion(url, soup, raw_text)
        record = build_record(url, fields)
        record = tag_record(record)
        return record
    except Exception as e:
        log.error("Failed to ingest %s: %s", url, e)
        return None


def run_pipeline(urls: list[str], out_dir: str, update_mode: bool = False) -> dict:
    """Ingest a list of URLs, deduplicate, and save to the dataset.

    In update mode, loads the existing dataset first and only appends new records.
    Returns a summary stats dict."""
    os.makedirs(out_dir, exist_ok=True)

    if update_mode:
        existing_records, seen_ids, seen_urls = load_existing(out_dir)
    else:
        existing_records, seen_ids, seen_urls = [], set(), set()

    new_records = []
    skipped = 0
    failed  = 0

    for i, url in enumerate(urls, 1):
        log.info("[%d/%d] Processing: %s", i, len(urls), url)
        record = ingest_url(url)

        if record is None:
            failed += 1
            continue

        if is_duplicate(record, seen_ids, seen_urls):
            log.info("  Skipped (duplicate): %s", record.get("foa_id", url))
            skipped += 1
            continue

        seen_ids.add(record.get("foa_id", ""))
        seen_urls.add(url)
        new_records.append(record)
        log.info("  Ingested: %s | %s", record["foa_id"], record["title"][:50])

    all_records = existing_records + new_records
    if new_records or not update_mode:
        save_dataset(all_records, out_dir)

    stats = {
        "run_at":            datetime.utcnow().isoformat() + "Z",
        "mode":              "update" if update_mode else "full",
        "urls_attempted":    len(urls),
        "new_ingested":      len(new_records),
        "skipped_duplicates": skipped,
        "failed":            failed,
        "total_in_dataset":  len(all_records),
    }
    save_log(stats, out_dir)

    log.info(
        "Pipeline complete -- new: %d | skipped: %d | failed: %d | total: %d",
        stats["new_ingested"], stats["skipped_duplicates"],
        stats["failed"], stats["total_in_dataset"],
    )
    return stats


def main():
    parser = argparse.ArgumentParser(description="Batch FOA ingestion pipeline with update workflow")
    parser.add_argument("--urls",    help="Text file with one FOA URL per line")
    parser.add_argument("--out_dir", default="./data", help="Output directory (default: ./data)")
    parser.add_argument("--update",  action="store_true", help="Append only new FOAs to existing dataset")
    parser.add_argument("--demo",    action="store_true", help="Run with built-in demo URLs")
    args = parser.parse_args()

    if args.demo:
        urls = DEMO_URLS
        log.info("Running demo with %d built-in URLs", len(urls))
    elif args.urls:
        with open(args.urls, encoding="utf-8") as f:
            urls = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
        log.info("Loaded %d URLs from %s", len(urls), args.urls)
    else:
        parser.print_help()
        sys.exit(1)

    run_pipeline(urls, args.out_dir, update_mode=args.update)


if __name__ == "__main__":
    main()