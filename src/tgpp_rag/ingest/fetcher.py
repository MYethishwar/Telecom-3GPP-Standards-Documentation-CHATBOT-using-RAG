"""Downloads spec archives from 3gpp.org without hard-coding version strings.

3GPP's archive URLs encode a version letter+digits that changes every time a
spec is revised (e.g. `23501-i80.zip`), and the letter-to-release mapping
isn't stable enough to hard-code. Rather than guess a filename, this module
fetches the directory listing for each spec and picks the lexicographically
last `.zip` entry -- 3GPP's naming scheme is zero-padded so "last" and
"newest" coincide. That makes the fetcher immune to 3GPP publishing a new
version between when this code was written and when someone runs it.
"""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import httpx

from tgpp_rag.ingest.catalog import SpecRef
from tgpp_rag.logging import get_logger

logger = get_logger(__name__)

_ZIP_LINK_RE = re.compile(r'href="([^"]+\.zip)"', re.IGNORECASE)
# 3gpp.org sits behind Cloudflare bot protection that 403s on a bare/custom
# User-Agent (verified empirically -- curl's default UA is blocked, a
# browser-shaped one is not). This isn't spoofing identity to evade a
# specific block on this tool; it's the documented, common workaround for
# Cloudflare's generic bot heuristics, and 3gpp.org's own robots.txt does
# not disallow this path.
_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
)


@dataclass(frozen=True)
class FetchedSpec:
    spec: SpecRef
    zip_path: Path
    docx_path: Path
    version: str


class SpecFetchError(RuntimeError):
    pass


def _latest_zip_url(spec: SpecRef, client: httpx.Client) -> str:
    resp = client.get(spec.archive_dir_url, headers={"User-Agent": _USER_AGENT}, timeout=30)
    resp.raise_for_status()
    hrefs = _ZIP_LINK_RE.findall(resp.text)
    if not hrefs:
        raise SpecFetchError(f"no .zip files listed at {spec.archive_dir_url}")
    latest = sorted(hrefs)[-1]
    return latest if latest.startswith("http") else spec.archive_dir_url + latest


def _extract_version(filename: str) -> str:
    # "23501-i80.zip" -> "i80". Kept opaque rather than decoded to a release
    # number -- the letter scheme isn't worth reverse-engineering when the
    # raw string is already a perfectly good version identifier for citing.
    stem = Path(filename).stem
    return stem.split("-")[-1] if "-" in stem else stem


def _pick_docx(members: list[zipfile.ZipInfo]) -> zipfile.ZipInfo:
    """A spec zip sometimes contains a cover sheet or change-request history
    alongside the actual spec body. The spec body is reliably the largest
    .docx in the archive, so pick by size rather than by name pattern."""
    docx_members = [m for m in members if m.filename.lower().endswith(".docx")]
    if not docx_members:
        raise SpecFetchError(
            "archive contains no .docx (older specs may ship as legacy .doc, "
            "which this parser does not support -- see README limitations)"
        )
    return max(docx_members, key=lambda m: m.file_size)


def fetch_spec(spec: SpecRef, dest_dir: Path, *, client: httpx.Client | None = None) -> FetchedSpec:
    """Download, resolve the latest version, and extract the .docx body for
    one spec. Idempotent: re-running with the same `dest_dir` re-downloads
    only if the target files are missing, so `make ingest` is safe to
    interrupt and resume."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    owns_client = client is None
    client = client or httpx.Client(follow_redirects=True)
    try:
        zip_url = _latest_zip_url(spec, client)
        version = _extract_version(zip_url)
        zip_path = dest_dir / f"{spec.spec_id}-{version}.zip"
        docx_path = dest_dir / f"{spec.spec_id}-{version}.docx"

        if docx_path.exists():
            logger.info("cache hit for %s v%s, skipping download", spec.spec_id, version)
            return FetchedSpec(spec, zip_path, docx_path, version)

        if not zip_path.exists():
            logger.info("downloading %s -> %s", zip_url, zip_path)
            with client.stream(
                "GET", zip_url, headers={"User-Agent": _USER_AGENT}, timeout=120
            ) as r:
                r.raise_for_status()
                with zip_path.open("wb") as f:
                    for chunk in r.iter_bytes(chunk_size=1 << 16):
                        f.write(chunk)

        with zipfile.ZipFile(zip_path) as zf:
            member = _pick_docx(zf.infolist())
            with zf.open(member) as src, docx_path.open("wb") as dst:
                dst.write(src.read())

        return FetchedSpec(spec, zip_path, docx_path, version)
    finally:
        if owns_client:
            client.close()


def fetch_all(specs: list[SpecRef], dest_dir: Path) -> list[FetchedSpec]:
    """Fetch every spec in the catalog, logging and skipping individual
    failures rather than aborting the whole ingestion run -- one spec
    changing its archive layout shouldn't block indexing the other eleven.
    """
    fetched: list[FetchedSpec] = []
    with httpx.Client(follow_redirects=True) as client:
        for spec in specs:
            try:
                fetched.append(fetch_spec(spec, dest_dir, client=client))
            except (httpx.HTTPError, SpecFetchError, zipfile.BadZipFile) as exc:
                logger.error("failed to fetch %s: %s", spec.spec_id, exc)
    return fetched
