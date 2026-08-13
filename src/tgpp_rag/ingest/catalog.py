"""The curated 5G-core spec set this project indexes by default.

3GPP publishes hundreds of specs across dozens of series; indexing all of
them is an infrastructure problem, not a RAG-quality one. This list is
deliberately narrow -- it covers system architecture, NAS signalling,
service-based interfaces, security, RAN, and OAM -- so that `make ingest`
finishes in minutes and the corpus stays small enough to reason about by
hand when debugging a bad answer.

Each entry names a spec, not a version: the fetcher resolves whatever the
current release's zip is at fetch time (see `fetcher.py`), so this file
doesn't go stale every time 3GPP ships a new drop.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpecRef:
    spec_id: str  # "23.501"
    series: str  # "23"
    short_title: str

    @property
    def archive_dir_url(self) -> str:
        return f"https://www.3gpp.org/ftp/Specs/archive/{self.series}_series/{self.spec_id}/"


CURATED_5G_CORE: list[SpecRef] = [
    SpecRef("23.501", "23", "System architecture for the 5G System (5GS)"),
    SpecRef("23.502", "23", "Procedures for the 5G System (5GS)"),
    SpecRef("23.503", "23", "Policy and charging control framework for the 5G System"),
    SpecRef("24.501", "24", "Non-Access-Stratum (NAS) protocol for 5G System (5GS)"),
    SpecRef("29.500", "29", "5G System; Technical Realization of Service Based Architecture"),
    SpecRef("29.502", "29", "5G System; Session Management Services"),
    SpecRef("29.518", "29", "5G System; Access and Mobility Management Services"),
    SpecRef("33.501", "33", "Security architecture and procedures for 5G System"),
    SpecRef("38.300", "38", "NR and NG-RAN Overall Description"),
    SpecRef("38.331", "38", "NR Radio Resource Control (RRC) protocol specification"),
    SpecRef("38.401", "38", "NG-RAN Architecture description"),
    SpecRef("28.541", "28", "Management and orchestration; 5G Network Resource Model (NRM)"),
]


def find_spec(spec_id: str) -> SpecRef | None:
    return next((s for s in CURATED_5G_CORE if s.spec_id == spec_id), None)
