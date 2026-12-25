#!/usr/bin/env python3
"""Fetch, pin, and strictly verify primary public systemic-risk and banking datasets.

Primary Sources (100% public, no API keys, zero mock data):
  1. Kenneth French Data Library:
       - 49_Industry_Portfolios_Daily_CSV.zip (Banks, Insur, RlEst, Fin)
       - F-F_Research_Data_Factors_daily_CSV.zip (Mkt-RF, RF -> total Market return)
  2. FRED (Federal Reserve Economic Data) Adrian-Brunnermeier-style Macro State Variables:
       - VIXCLS  (CBOE Volatility Index)
       - DTB3    (3-Month Treasury Bill Secondary Market Rate)
       - DGS10   (Market Yield on U.S. Treasury Securities at 10-Year Constant Maturity)
       - BAA10Y  (Moody's Seasoned Baa Corporate Bond Yield Relative to 10-Year Treasury)
       - T10Y3M  (10-Year Treasury Constant Maturity Minus 3-Month Treasury)
       - DFF     (Federal Funds Effective Rate, for DFF - DTB3 short-term funding spread)
       - TEDRATE (TED Spread, historical benchmark series through Jan 2022)
       - SOFR    (Secured Overnight Financing Rate, modern post-LIBOR benchmark)
       - SP500   (S&P 500 Index level)
  3. FDIC BankFind Financials API (ACTIVE:1 AND INSFDIC:1, strictly insured US banks):
       - Latest complete Call Report quarter top-50 US insured banks by total assets
         (ASSET, EQTOT, RBCT1, DEP, LIAB, FREPO, FREPP, CHBAL, OTHBRF, NETINC).

CLI:
  --download : Fetch missing raw datasets (refuses to re-pin corrupted existing files unless --repin).
  --refresh  : Force re-download of all raw datasets and overwrite data/manifest.json.
  --pin-processed : Update the pinned processed input binary hash in data/manifest.json after prepare_data.py.
  --verify   : Strictly read-only fail-closed check against data/manifest.json (raw files + processed input).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_INPUT = ROOT / "data" / "processed" / "covar_input.bin"
MANIFEST_PATH = ROOT / "data" / "manifest.json"

FDIC_REPDTE = "20260930"
FDIC_FILTER = f"ACTIVE:1 AND INSFDIC:1 AND REPDTE:{FDIC_REPDTE}"
FDIC_FIELDS = "CERT,NAME,REPDTE,ASSET,EQTOT,RBCT1,DEP,LIAB,FREPO,FREPP,CHBAL,OTHBRF,NETINC"


def build_sources() -> list[dict[str, str]]:
    fdic_query = urllib.parse.urlencode(
        {
            "filters": FDIC_FILTER,
            "fields": FDIC_FIELDS,
            "sort_by": "ASSET",
            "sort_order": "DESC",
            "limit": "50",
            "format": "json",
        },
        quote_via=urllib.parse.quote,
    )
    return [
        {
            "filename": "49_Industry_Portfolios_Daily_CSV.zip",
            "source": "Kenneth French Data Library",
            "url": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/49_Industry_Portfolios_Daily_CSV.zip",
            "description": "Daily value-weighted 49 industry portfolio returns (Banks, Insur, RlEst, Fin)",
        },
        {
            "filename": "F-F_Research_Data_Factors_daily_CSV.zip",
            "source": "Kenneth French Data Library",
            "url": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip",
            "description": "Daily Fama-French market excess return (Mkt-RF) and risk-free rate (RF)",
        },
        {
            "filename": "fred_VIXCLS.csv",
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS",
            "description": "CBOE Volatility Index (VIX) daily close",
        },
        {
            "filename": "fred_DTB3.csv",
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3",
            "description": "3-Month Treasury Bill secondary market rate",
        },
        {
            "filename": "fred_DGS10.csv",
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10",
            "description": "10-Year Treasury constant maturity yield",
        },
        {
            "filename": "fred_BAA10Y.csv",
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10Y",
            "description": "Moody's Baa corporate bond spread over 10-Year Treasury",
        },
        {
            "filename": "fred_T10Y3M.csv",
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=T10Y3M",
            "description": "10-Year minus 3-Month Treasury term spread",
        },
        {
            "filename": "fred_DFF.csv",
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF",
            "description": "Federal Funds effective rate (short-term funding spread DFF - DTB3)",
        },
        {
            "filename": "fred_TEDRATE.csv",
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=TEDRATE",
            "description": "TED Spread (historical pre-2022 interbank liquidity benchmark)",
        },
        {
            "filename": "fred_SOFR.csv",
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SOFR",
            "description": "Secured Overnight Financing Rate (modern interbank funding benchmark)",
        },
        {
            "filename": "fred_SP500.csv",
            "source": "FRED (Federal Reserve Bank of St. Louis)",
            "url": "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500",
            "description": "S&P 500 equity index daily close",
        },
        {
            "filename": f"fdic_top50_insured_{FDIC_REPDTE}.json",
            "source": "FDIC BankFind Financials API (ACTIVE:1 AND INSFDIC:1)",
            "url": f"https://api.fdic.gov/banks/financials?{fdic_query}",
            "description": f"Top-50 active FDIC-insured US banks Call Report snapshot ({FDIC_REPDTE})",
        },
    ]


EXPECTED_FILENAMES: frozenset[str] = frozenset(item["filename"] for item in build_sources())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def download_one(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        cmd = [
            "curl",
            "-4",
            "-sS",
            "-L",
            "--fail",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--max-time",
            "30",
            "-o",
            str(tmp),
            url,
        ]
        subprocess.run(cmd, check=True)
        if not tmp.exists() or tmp.stat().st_size == 0:
            raise RuntimeError(f"Empty download from {url}")
        os.replace(tmp, dest)
    finally:
        if tmp.exists():
            tmp.unlink()


def validate_fdic_json(fdic_path: Path) -> str | None:
    """Strictly validate FDIC top-50 insured bank Call Report snapshot beyond row count."""
    try:
        payload = json.loads(fdic_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"unreadable FDIC JSON: {exc}"
    rows = payload.get("data")
    if not isinstance(rows, list) or len(rows) != 50:
        return f"expected 50 FDIC insured banks, got {len(rows) if isinstance(rows, list) else 'invalid'}"
    certs: set[int] = set()
    prev_asset = float("inf")
    for idx, r in enumerate(rows):
        d = r.get("data") if isinstance(r, dict) else None
        if not isinstance(d, dict):
            return f"malformed FDIC row {idx}"
        if str(d.get("REPDTE")) != FDIC_REPDTE:
            return f"FDIC row {idx} REPDTE={d.get('REPDTE')} != {FDIC_REPDTE}"
        cert = int(d["CERT"])
        if cert in certs:
            return f"duplicate FDIC CERT {cert}"
        certs.add(cert)
        asset = float(d["ASSET"])
        eqtot = float(d["EQTOT"])
        rbct1 = float(d["RBCT1"])
        liab = float(d["LIAB"])
        if asset <= 0.0 or eqtot <= 0.0 or rbct1 <= 0.0 or liab < 0.0:
            return f"non-positive balance-sheet field in FDIC CERT {cert}"
        if asset > prev_asset + 1e-6:
            return f"FDIC rows not sorted descending by ASSET at row {idx}"
        prev_asset = asset
    return None


def do_download(refresh: bool, repin: bool = False) -> int:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    sources = build_sources()
    entries: list[dict[str, object]] = []

    # Load existing pinned hashes so --download NEVER silently re-pins a corrupted file without --repin
    existing_pins: dict[str, str] = {}
    existing_processed: dict[str, object] | None = None
    if MANIFEST_PATH.is_file():
        try:
            old_m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            for e in old_m.get("files", []):
                if isinstance(e, dict) and "filename" in e and "sha256" in e:
                    existing_pins[str(e["filename"])] = str(e["sha256"])
            if isinstance(old_m.get("processed_input"), dict):
                existing_processed = old_m["processed_input"]
        except (OSError, json.JSONDecodeError):
            pass

    # Remove any unexpected leftover files in data/raw when downloading/refreshing
    for p in list(RAW_DIR.iterdir()):
        if p.is_file() and p.name not in EXPECTED_FILENAMES:
            p.unlink()

    for item in sources:
        dest = RAW_DIR / item["filename"]
        if refresh or not dest.exists() or dest.stat().st_size == 0:
            print(f"[fetch] {item['filename']} <- {item['source']}")
            download_one(item["url"], dest)
        else:
            actual_sha = sha256_file(dest)
            pinned_sha = existing_pins.get(item["filename"])
            if pinned_sha and actual_sha != pinned_sha and not repin:
                print(
                    f"ERROR: existing {item['filename']} SHA-256 differs from data/manifest.json; "
                    f"refusing to re-pin corrupted file without --repin or --refresh",
                    file=sys.stderr,
                )
                return 1
            print(f"[keep]  {item['filename']} ({dest.stat().st_size} B)")

        size = dest.stat().st_size
        digest = sha256_file(dest)
        entries.append(
            {
                "filename": item["filename"],
                "relpath": f"data/raw/{item['filename']}",
                "source": item["source"],
                "url": item["url"],
                "description": item["description"],
                "bytes": size,
                "sha256": digest,
            }
        )

    # Strictly validate the FDIC JSON (50 distinct insured banks, REPDTE, sorted ASSET, positive capital)
    fdic_path = RAW_DIR / f"fdic_top50_insured_{FDIC_REPDTE}.json"
    fdic_err = validate_fdic_json(fdic_path)
    if fdic_err is not None:
        print(f"ERROR: {fdic_err}", file=sys.stderr)
        return 1

    manifest: dict[str, object] = {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # noqa: UP017
        "fdic_filter": FDIC_FILTER,
        "fdic_repdte": FDIC_REPDTE,
        "file_count": len(entries),
        "files": entries,
    }
    if PROC_INPUT.is_file() and (repin or refresh or existing_processed is None):
        manifest["processed_input"] = {
            "relpath": "data/processed/covar_input.bin",
            "bytes": PROC_INPUT.stat().st_size,
            "sha256": sha256_file(PROC_INPUT),
        }
    elif existing_processed is not None:
        manifest["processed_input"] = existing_processed

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Pinned {len(entries)} primary raw files in data/manifest.json")
    return 0


def do_pin_processed() -> int:
    """Update ONLY the processed_input pin in data/manifest.json after verifying raw files."""
    if do_verify(check_processed=False) != 0:
        return 1
    if not PROC_INPUT.is_file():
        print(f"FAIL: {PROC_INPUT} does not exist", file=sys.stderr)
        return 1
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    manifest["processed_input"] = {
        "relpath": "data/processed/covar_input.bin",
        "bytes": PROC_INPUT.stat().st_size,
        "sha256": sha256_file(PROC_INPUT),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[ok] Pinned data/processed/covar_input.bin ({PROC_INPUT.stat().st_size:,} B) in data/manifest.json")
    return 0


def do_verify(check_processed: bool = True) -> int:
    """Strictly read-only, fail-closed verification of exact expected file set & SHA-256."""
    if not MANIFEST_PATH.is_file():
        print("FAIL: data/manifest.json does not exist", file=sys.stderr)
        return 1
    if not RAW_DIR.is_dir():
        print("FAIL: data/raw directory does not exist", file=sys.stderr)
        return 1

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"FAIL: unreadable data/manifest.json: {exc}", file=sys.stderr)
        return 1

    if manifest.get("schema_version") != 1:
        print("FAIL: unsupported manifest schema_version", file=sys.stderr)
        return 1

    if manifest.get("fdic_filter") != FDIC_FILTER:
        print("FAIL: manifest fdic_filter mismatch", file=sys.stderr)
        return 1

    entries = manifest.get("files")
    if not isinstance(entries, list) or len(entries) != len(EXPECTED_FILENAMES):
        print(
            f"FAIL: manifest file count mismatch (got {len(entries) if isinstance(entries, list) else 'invalid'}, "
            f"expected {len(EXPECTED_FILENAMES)})",
            file=sys.stderr,
        )
        return 1

    manifest_names = [e.get("filename") for e in entries if isinstance(e, dict)]
    if len(manifest_names) != len(set(manifest_names)) or frozenset(manifest_names) != EXPECTED_FILENAMES:
        print("FAIL: manifest file set does not match exact expected primary sources", file=sys.stderr)
        return 1

    actual_entries = sorted(p.name for p in RAW_DIR.iterdir())
    for p in RAW_DIR.iterdir():
        if not p.is_file() or p.is_symlink():
            print(f"FAIL: non-regular file or symlink in data/raw: {p.name}", file=sys.stderr)
            return 1

    actual_set = frozenset(actual_entries)
    missing = sorted(EXPECTED_FILENAMES - actual_set)
    extra = sorted(actual_set - EXPECTED_FILENAMES)
    if missing or extra:
        print(f"FAIL: data/raw file set mismatch (missing={missing}, extra={extra})", file=sys.stderr)
        return 1

    for entry in entries:
        fname = entry["filename"]
        relpath = entry.get("relpath")
        if relpath != f"data/raw/{fname}":
            print(f"FAIL: unexpected relpath for {fname}: {relpath}", file=sys.stderr)
            return 1
        fpath = RAW_DIR / fname
        actual_size = fpath.stat().st_size
        if actual_size != entry.get("bytes") or actual_size <= 0:
            print(f"FAIL: size mismatch for {fname} (actual={actual_size}, manifest={entry.get('bytes')})", file=sys.stderr)
            return 1
        actual_sha = sha256_file(fpath)
        if actual_sha != entry.get("sha256"):
            print(f"FAIL: sha256 mismatch for {fname}", file=sys.stderr)
            return 1

    fdic_err = validate_fdic_json(RAW_DIR / f"fdic_top50_insured_{FDIC_REPDTE}.json")
    if fdic_err is not None:
        print(f"FAIL: {fdic_err}", file=sys.stderr)
        return 1

    if check_processed:
        proc_entry = manifest.get("processed_input")
        if not isinstance(proc_entry, dict) or proc_entry.get("relpath") != "data/processed/covar_input.bin":
            print("FAIL: data/manifest.json missing processed_input pin for data/processed/covar_input.bin", file=sys.stderr)
            return 1
        if not PROC_INPUT.is_file() or PROC_INPUT.is_symlink():
            print("FAIL: data/processed/covar_input.bin missing or symlink", file=sys.stderr)
            return 1
        p_size = PROC_INPUT.stat().st_size
        if p_size != proc_entry.get("bytes") or p_size <= 0:
            print(f"FAIL: size mismatch for covar_input.bin (actual={p_size}, manifest={proc_entry.get('bytes')})", file=sys.stderr)
            return 1
        if sha256_file(PROC_INPUT) != proc_entry.get("sha256"):
            print("FAIL: sha256 mismatch for data/processed/covar_input.bin", file=sys.stderr)
            return 1

    print(
        f"OK: Verified {len(entries)}/{len(EXPECTED_FILENAMES)} exact primary raw files"
        + (" + processed covar_input.bin (read-only)" if check_processed else " (read-only)")
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch and strictly verify primary public systemic-risk datasets."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--download", action="store_true", help="Download missing raw files and write manifest")
    mode.add_argument("--refresh", action="store_true", help="Force re-download all raw files and update manifest")
    mode.add_argument("--pin-processed", action="store_true", help="Pin data/processed/covar_input.bin in manifest")
    mode.add_argument("--verify", action="store_true", help="Read-only fail-closed verification of raw + processed files")
    parser.add_argument("--repin", action="store_true", help="Allow --download to overwrite mismatched existing pins")
    args = parser.parse_args()

    if args.verify:
        return do_verify(check_processed=True)
    if args.pin_processed:
        return do_pin_processed()
    return do_download(refresh=args.refresh, repin=args.repin)


if __name__ == "__main__":
    sys.exit(main())
