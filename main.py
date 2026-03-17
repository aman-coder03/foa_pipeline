"""
FOA Ingestion + Semantic Tagging Pipeline

Ingests a single Funding Opportunity Announcement (FOA) from a URL,
extracts structured fields, applies hybrid semantic tags, and
outputs foa.json + foa.csv.

Usage:
    python main.py --url "<URL>" --out_dir ./out

Supported sources:
    - simpler.grants.gov opportunity pages
    - NSF Award / program pages
    - Generic HTML pages (fallback)
"""

import argparse
import csv
import hashlib
import json
import logging
import os
import re
import sys
from datetime import datetime
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup
from dateutil import parser as dateparser

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# All fields present in every exported record
SCHEMA_FIELDS = [
    "foa_id", "title", "agency", "open_date", "close_date",
    "eligibility", "program_description", "award_range_min",
    "award_range_max", "source_url", "tags_research_domains",
    "tags_methods", "tags_populations", "tags_sponsor_themes", "ingested_at",
]

# Keyword lists per ontology dimension used by the rule-based tagger
ONTOLOGY = {
    "research_domains": {
        "biomedical": [
            "biomedical", "clinical", "health", "medicine", "disease", "cancer",
            "genomics", "neuroscience", "immunology", "pharmacology", "pathology",
            "epidemiology", "public health", "mental health", "behavioral health",
        ],
        "computer_science": [
            "artificial intelligence", "machine learning", "deep learning",
            "data science", "natural language processing", "computer vision",
            "cybersecurity", "software", "algorithm", "computing", "robotics",
            "human-computer interaction",
        ],
        "environmental_science": [
            "climate", "environment", "ecology", "sustainability", "energy",
            "renewable", "carbon", "atmospheric", "ocean", "geoscience",
            "biodiversity", "conservation",
        ],
        "social_science": [
            "sociology", "psychology", "economics", "political science",
            "education", "anthropology", "communication", "social", "community",
            "policy", "criminology", "demography",
        ],
        "engineering": [
            "engineering", "materials", "manufacturing", "infrastructure",
            "aerospace", "civil", "mechanical", "electrical", "chemical",
            "nanotechnology", "sensors",
        ],
        "physical_sciences": [
            "physics", "chemistry", "mathematics", "astronomy", "astrophysics",
            "quantum", "optics", "nuclear", "particle",
        ],
        "life_sciences": [
            "biology", "botany", "zoology", "microbiology", "biochemistry",
            "genetics", "molecular", "cell biology", "ecology",
        ],
    },
    "methods": {
        "machine_learning": [
            "machine learning", "neural network", "deep learning", "classification",
            "regression", "clustering", "reinforcement learning", "transformer",
            "llm", "large language model", "generative ai",
        ],
        "statistical_analysis": [
            "statistical", "regression analysis", "hypothesis testing", "survey",
            "randomized controlled", "meta-analysis", "longitudinal", "cohort",
            "cross-sectional",
        ],
        "computational_modeling": [
            "simulation", "modeling", "computational", "finite element",
            "agent-based", "monte carlo", "numerical",
        ],
        "data_collection": [
            "data collection", "ethnography", "interview", "observation",
            "questionnaire", "remote sensing", "sensor", "imaging",
        ],
        "nlp": [
            "natural language processing", "text mining", "sentiment analysis",
            "information extraction", "named entity", "topic modeling",
        ],
        "experimental": [
            "laboratory", "experiment", "clinical trial", "in vitro", "in vivo",
            "randomized", "placebo", "double-blind",
        ],
    },
    "populations": {
        "children_youth": [
            "children", "youth", "adolescent", "pediatric", "k-12", "student",
            "early childhood",
        ],
        "elderly": ["elderly", "aging", "older adult", "geriatric", "senior"],
        "underserved_communities": [
            "underserved", "low-income", "minority", "rural", "disadvantaged",
            "marginalized", "equity", "disparity", "indigenous", "tribal",
        ],
        "veterans": ["veteran", "military", "armed forces", "service member"],
        "general_public": ["general population", "community", "public", "citizen"],
        "researchers_academics": [
            "researcher", "faculty", "graduate student", "postdoctoral",
            "academic", "university", "institution",
        ],
        "patients": ["patient", "caregiver", "survivor", "chronic", "disability"],
    },
    "sponsor_themes": {
        "basic_research": [
            "fundamental research", "basic research", "discovery", "exploratory",
            "curiosity-driven", "foundational",
        ],
        "applied_research": [
            "applied research", "translational", "implementation", "practical",
            "real-world", "technology transfer",
        ],
        "workforce_development": [
            "workforce", "training", "education", "fellowship", "career",
            "capacity building", "mentorship", "internship",
        ],
        "innovation_entrepreneurship": [
            "innovation", "startup", "commercialization", "entrepreneur",
            "small business", "sbir", "sttr", "technology development",
        ],
        "infrastructure": [
            "infrastructure", "facility", "equipment", "instrumentation",
            "core facility", "shared resource",
        ],
        "international_collaboration": [
            "international", "global", "partnership", "collaboration",
            "bilateral", "multilateral",
        ],
        "diversity_inclusion": [
            "diversity", "inclusion", "broadening participation",
            "underrepresented", "hbcu", "minority-serving",
        ],
    },
}


def apply_tags(text: str) -> dict:
    """Rule-based tagger: returns {category: [matched_labels]} via keyword matching."""
    text_lower = text.lower()
    return {
        category: [
            label for label, keywords in subcategories.items()
            if any(kw in text_lower for kw in keywords)
        ]
        for category, subcategories in ONTOLOGY.items()
    }


# Regex patterns tried in order when parsing date strings from page text
_DATE_PATTERNS = [
    r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b",
    r"\b([A-Za-z]+ \d{1,2},?\s*\d{4})\b",
    r"\b(\d{4}-\d{2}-\d{2})\b",
]


def _extract_date(text: str, keywords: list[str]) -> str | None:
    """Scan text for a date appearing after any of the given keyword labels.
    Uses a forward-only window to avoid bleeding into adjacent fields."""
    text_lower = text.lower()
    for kw in keywords:
        idx = text_lower.find(kw)
        if idx == -1:
            continue
        segment = text[idx + len(kw): idx + len(kw) + 150]
        segment = segment.split("\n\n")[0].split("\r\n\r\n")[0]
        for pattern in _DATE_PATTERNS:
            m = re.search(pattern, segment, re.IGNORECASE)
            if m:
                try:
                    parsed = dateparser.parse(m.group(1), fuzzy=True)
                    if parsed:
                        return parsed.date().isoformat()
                except Exception:
                    continue
    return None


def _extract_award_range(text: str) -> tuple[str | None, str | None]:
    """Extract min/max award amounts. Tries labelled fields first, then inline range."""
    m_min = re.search(r"Award\s+Minimum\s+\$\s*([\d,]+)", text, re.I)
    m_max = re.search(r"Award\s+Maximum\s+\$\s*([\d,]+)", text, re.I)
    if m_min or m_max:
        return (
            m_min.group(1).replace(",", "") if m_min else None,
            m_max.group(1).replace(",", "") if m_max else None,
        )
    m = re.search(
        r"\$\s*([\d,]+(?:\.\d+)?)\s*(?:to|-|\u2013|through)\s*\$\s*([\d,]+(?:\.\d+)?)",
        text, re.I,
    )
    if m:
        return m.group(1).replace(",", ""), m.group(2).replace(",", "")
    m = re.search(r"(?:up to|maximum(?:\s+of)?)\s*\$\s*([\d,]+)", text, re.I)
    if m:
        return None, m.group(1).replace(",", "")
    return None, None


def _generate_foa_id(url: str, title: str) -> str:
    """Deterministic FOA ID from SHA-256 hash of URL + title when no ID found on page."""
    h = hashlib.sha256(f"{url}|{title}".encode()).hexdigest()[:8].upper()
    return f"FOA-GEN-{h}"


def ingest_simpler_grantsgov(url: str, soup: BeautifulSoup, raw_text: str) -> dict:
    """Parse a simpler.grants.gov page using known data-testid selectors and CSS classes."""
    log.info("Using Simpler Grants.gov ingestion module")

    # First non-boilerplate h2 is the opportunity title
    title = ""
    for h2 in soup.find_all("h2"):
        t = h2.get_text(strip=True)
        if len(t) > 10 and t.lower() not in (
            "description", "eligibility", "award", "documents",
            "history", "grantor contact information",
        ):
            title = t
            break

    agency = ""
    m = re.search(r"Agency[:\s]+([^\n\r]{5,100})", raw_text, re.I)
    if m:
        agency = m.group(1).strip()

    # div[data-testid="opportunity-description"] holds the program text;
    # its first child div is the visible paragraph, second is the toggled expansion
    program_description = ""
    desc_div = soup.find("div", {"data-testid": "opportunity-description"})
    if desc_div:
        for child in desc_div.children:
            if getattr(child, "name", None) == "div":
                if child.get("data-testid") == "toggled-content-container":
                    continue  # skip hidden expanded text
                t = child.get_text(separator=" ", strip=True)
                if len(t) > 40:
                    program_description = t[:1000]
                    break

    # h3 "Eligible applicants" followed by ul/li holds eligibility text
    eligibility = ""
    for h3 in soup.find_all("h3"):
        if "eligible applicants" in h3.get_text(strip=True).lower():
            parts = []
            for sib in h3.find_next_siblings():
                if sib.name in ("h2", "h3"):
                    break
                t = sib.get_text(separator=", ", strip=True)
                if t and t != "--":
                    parts.append(t)
            eligibility = " | ".join(parts)[:500]
            break

    # Award cards: bold <p> = value, next <p> = label ("Award Minimum" / "Award Maximum")
    award_min, award_max = None, None
    for card in soup.find_all("div", class_=lambda c: c and "border" in c and "radius-md" in c):
        ps = card.find_all("p")
        if len(ps) >= 2:
            val = ps[0].get_text(strip=True).replace("$", "").replace(",", "")
            lbl = ps[1].get_text(strip=True).lower()
            if "award minimum" in lbl and val.replace(".", "").isdigit():
                award_min = val
            elif "award maximum" in lbl and val.replace(".", "").isdigit():
                award_max = val

    # FOA ID: bold label "Funding opportunity number:" -> next sibling div -> p
    foa_id = ""
    for p in soup.find_all("p", class_=lambda c: c and "text-bold" in c):
        if "funding opportunity number" in p.get_text(strip=True).lower():
            nxt = p.find_next_sibling("div")
            if nxt:
                foa_id = nxt.get_text(strip=True)
            break
    if not foa_id:
        m = re.search(r"Funding opportunity number[:\s]*\n?\s*([A-Z0-9][A-Z0-9\-]{3,39})", raw_text, re.I)
        if m:
            foa_id = m.group(1).strip()

    # Posted date: bold label "Posted date:" -> next sibling <p>
    open_date = ""
    for p in soup.find_all("p", class_=lambda c: c and "text-bold" in c):
        if "posted date" in p.get_text(strip=True).lower():
            nxt = p.find_next_sibling("p")
            if nxt:
                try:
                    open_date = dateparser.parse(nxt.get_text(strip=True), fuzzy=True).date().isoformat()
                except Exception:
                    pass
            break
    if not open_date:
        open_date = _extract_date(raw_text, ["posted date", "post date", "last updated"]) or ""

    # Closing date: status widget span holds the value or "--" for open-ended
    close_date = ""
    status = soup.find("div", {"data-testid": "opportunity-status-widget"})
    if status:
        span = status.find("span")
        if span:
            val = span.get_text(strip=True)
            if val and val != "--":
                try:
                    close_date = dateparser.parse(val, fuzzy=True).date().isoformat()
                except Exception:
                    pass
    else:
        close_date = _extract_date(raw_text, ["closing:", "close date", "deadline"]) or ""

    return {
        "foa_id": foa_id, "title": title, "agency": agency,
        "open_date": open_date, "close_date": close_date,
        "eligibility": eligibility, "program_description": program_description,
        "award_range_min": award_min, "award_range_max": award_max,
    }


def ingest_grantsgov(url: str, soup: BeautifulSoup, raw_text: str) -> dict:
    """Parse a classic grants.gov opportunity page."""
    log.info("Using Grants.gov ingestion module")

    title = ""
    for tag in ["h1", "h2"]:
        el = soup.find(tag)
        if el:
            candidate = el.get_text(strip=True)
            if len(candidate) > 10 and "skip" not in candidate.lower():
                title = candidate
                break

    agency = ""
    m = re.search(r"Agency[:\s]+([^\n\r]{5,80})", raw_text, re.I)
    if m:
        agency = m.group(1).strip()

    foa_id = ""
    m = re.search(r"Funding opportunity number[:\s]+([A-Z0-9\-]+)", raw_text, re.I)
    if m:
        foa_id = m.group(1).strip()
    if not foa_id:
        m = re.search(r"oppId=(\d+)", url)
        if m:
            foa_id = f"GRANTS-{m.group(1)}"

    open_date = _extract_date(raw_text, ["posted date", "post date", "open date", "opening date", "posted"])
    close_date = _extract_date(raw_text, ["closing", "close date", "application due", "due date", "deadline"])

    eligibility = ""
    for label in ["Eligible Applicants", "Eligibility", "Who Can Apply"]:
        m = re.search(rf"{label}[:\s]+(.{{20,500}}?)(?:\n\n|\r\n\r\n|$)", raw_text, re.I | re.S)
        if m:
            eligibility = m.group(1).strip()[:500]
            break

    program_description = ""
    m = re.search(r"Description\s*\n(.{100,2000}?)(?:\nEligibility|\nDocuments|\nAward|$)", raw_text, re.I | re.S)
    if m:
        program_description = m.group(1).strip()[:1000]
    if not program_description:
        skip = {"https", "lock", "official website", "secure", "sign in"}
        paragraphs = [
            p.get_text(strip=True) for p in soup.find_all("p")
            if len(p.get_text(strip=True)) > 100
            and not any(kw in p.get_text(strip=True).lower() for kw in skip)
        ]
        if paragraphs:
            program_description = max(paragraphs, key=len)[:1000]

    award_min, award_max = _extract_award_range(raw_text)

    return {
        "foa_id": foa_id, "title": title, "agency": agency,
        "open_date": open_date, "close_date": close_date,
        "eligibility": eligibility, "program_description": program_description,
        "award_range_min": award_min, "award_range_max": award_max,
    }


def ingest_nsf(url: str, soup: BeautifulSoup, raw_text: str) -> dict:
    """Parse an NSF program or solicitation page."""
    log.info("Using NSF ingestion module")

    title = ""
    h1 = soup.find("h1") or soup.find("h2")
    if h1:
        title = h1.get_text(strip=True)

    foa_id = ""
    m = re.search(r"NSF\s*(\d{2}-\d+)", raw_text)
    if m:
        foa_id = f"NSF-{m.group(1)}"

    open_date = _extract_date(raw_text, ["letter of intent", "full proposal", "preliminary", "opens"])
    close_date = _extract_date(raw_text, ["due date", "deadline", "full proposal due", "submission deadline"])

    eligibility = ""
    m = re.search(r"(?:Who May Submit|Eligible Organizations|Eligibility)[:\s]+(.{20,600}?)(?:\n\n|$)", raw_text, re.I | re.S)
    if m:
        eligibility = m.group(1).strip()[:500]

    program_description = ""
    skip = {"https", "lock", "official website", "secure", "sign in"}
    paragraphs = [
        p.get_text(strip=True) for p in soup.find_all("p")
        if len(p.get_text(strip=True)) > 100
        and not any(kw in p.get_text(strip=True).lower() for kw in skip)
    ]
    if paragraphs:
        program_description = max(paragraphs, key=len)[:1000]

    award_min, award_max = _extract_award_range(raw_text)

    return {
        "foa_id": foa_id, "title": title, "agency": "National Science Foundation",
        "open_date": open_date, "close_date": close_date,
        "eligibility": eligibility, "program_description": program_description,
        "award_range_min": award_min, "award_range_max": award_max,
    }


def ingest_generic(url: str, soup: BeautifulSoup, raw_text: str) -> dict:
    """Generic fallback for any funding page not matched by a specific module."""
    log.info("Using generic HTML ingestion module")

    title = ""
    for tag in ["h1", "h2", "title"]:
        el = soup.find(tag)
        if el:
            title = el.get_text(strip=True)
            break

    agency = ""
    for pat in [
        r"(?:Agency|Department|Organization|Sponsor|Funder)[:\s]+([^\n\r]{5,80})",
        r"(?:Issued by|Published by)[:\s]+([^\n\r]{5,80})",
    ]:
        m = re.search(pat, raw_text, re.I)
        if m:
            agency = m.group(1).strip()
            break

    open_date = _extract_date(raw_text, ["open", "post", "release", "publish", "start"])
    close_date = _extract_date(raw_text, ["close", "deadline", "due", "end", "expires"])

    eligibility = ""
    m = re.search(r"(?:eligib|who can apply|who may)[:\s]+(.{20,500}?)(?:\n\n|$)", raw_text, re.I | re.S)
    if m:
        eligibility = m.group(1).strip()[:500]

    program_description = ""
    paragraphs = [p.get_text(strip=True) for p in soup.find_all("p") if len(p.get_text(strip=True)) > 80]
    if paragraphs:
        program_description = max(paragraphs, key=len)[:1000]

    award_min, award_max = _extract_award_range(raw_text)

    foa_id = ""
    m = re.search(r"(?:FOA|Opportunity|Grant|Award|Solicitation)[- #:]+([A-Z0-9\-]{4,30})", raw_text, re.I)
    if m:
        foa_id = m.group(1).strip()

    return {
        "foa_id": foa_id, "title": title, "agency": agency,
        "open_date": open_date, "close_date": close_date,
        "eligibility": eligibility, "program_description": program_description,
        "award_range_min": award_min, "award_range_max": award_max,
    }


def route_ingestion(url: str, soup: BeautifulSoup, raw_text: str) -> dict:
    """Route to the correct ingestion module based on URL domain."""
    domain = urlparse(url).netloc.lower()
    if "simpler.grants.gov" in domain:
        return ingest_simpler_grantsgov(url, soup, raw_text)
    elif "grants.gov" in domain:
        return ingest_grantsgov(url, soup, raw_text)
    elif "nsf.gov" in domain:
        return ingest_nsf(url, soup, raw_text)
    else:
        return ingest_generic(url, soup, raw_text)


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; FOA-Pipeline/1.0; "
        "+https://github.com/aman-coder03/foa-pipeline)"
    )
}


def fetch_page(url: str) -> tuple[BeautifulSoup, str]:
    """Fetch a URL and return (BeautifulSoup, plain_text). Handles HTML and PDF."""
    log.info("Fetching: %s", url)
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()

    content_type = resp.headers.get("Content-Type", "")
    if "pdf" in content_type or url.lower().endswith(".pdf"):
        log.info("Detected PDF, extracting text via pdfminer")
        from pdfminer.high_level import extract_text as pdf_extract
        from io import BytesIO
        text = pdf_extract(BytesIO(resp.content))
        soup = BeautifulSoup(f"<pre>{text}</pre>", "lxml")
        return soup, text

    soup = BeautifulSoup(resp.text, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    plain = soup.get_text(separator="\n", strip=True)
    return soup, plain


def build_record(url: str, fields: dict) -> dict:
    """Assemble the final FOA record: normalise fields, apply hybrid tags, add metadata."""
    foa_id = fields.get("foa_id") or _generate_foa_id(url, fields.get("title", ""))

    tag_corpus = " ".join(filter(None, [
        fields.get("title", ""),
        fields.get("program_description", ""),
        fields.get("eligibility", ""),
        fields.get("agency", ""),
    ]))

    # Use hybrid tagger (rule + TF-IDF embedding) if tagger.py is present,
    # otherwise fall back to rule-based only
    try:
        from tagger import hybrid_tag
        tags_raw = hybrid_tag(tag_corpus)
        tags = {
            "research_domains": tags_raw.get("tags_research_domains", []),
            "methods":          tags_raw.get("tags_methods", []),
            "populations":      tags_raw.get("tags_populations", []),
            "sponsor_themes":   tags_raw.get("tags_sponsor_themes", []),
        }
    except ImportError:
        tags = apply_tags(tag_corpus)

    return {
        "foa_id":              foa_id,
        "title":               fields.get("title", ""),
        "agency":              fields.get("agency", ""),
        "open_date":           fields.get("open_date") or "",
        "close_date":          fields.get("close_date") or "",
        "eligibility":         fields.get("eligibility", ""),
        "program_description": fields.get("program_description", ""),
        "award_range_min":     fields.get("award_range_min") or "",
        "award_range_max":     fields.get("award_range_max") or "",
        "source_url":          url,
        "tags_research_domains": tags.get("research_domains", []),
        "tags_methods":          tags.get("methods", []),
        "tags_populations":      tags.get("populations", []),
        "tags_sponsor_themes":   tags.get("sponsor_themes", []),
        "ingested_at":         datetime.utcnow().isoformat() + "Z",
    }


def export_json(record: dict, out_dir: str) -> str:
    """Write record to foa.json in the given directory."""
    path = os.path.join(out_dir, "foa.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2, ensure_ascii=False)
    log.info("JSON written: %s", path)
    return path


def export_csv(record: dict, out_dir: str) -> str:
    """Write record to foa.csv with list fields pipe-separated."""
    path = os.path.join(out_dir, "foa.csv")
    flat = {k: ("|".join(v) if isinstance(v, list) else v) for k, v in record.items()}
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SCHEMA_FIELDS)
        writer.writeheader()
        writer.writerow(flat)
    log.info("CSV written: %s", path)
    return path


def main():
    parser = argparse.ArgumentParser(description="FOA Ingestion + Semantic Tagging Pipeline")
    parser.add_argument("--url", required=True, help="URL of the FOA page to ingest")
    parser.add_argument("--out_dir", default="./out", help="Output directory (default: ./out)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    try:
        soup, raw_text = fetch_page(args.url)
    except requests.HTTPError as e:
        log.error("HTTP error fetching URL: %s", e)
        sys.exit(1)
    except Exception as e:
        log.error("Failed to fetch URL: %s", e)
        sys.exit(1)

    fields = route_ingestion(args.url, soup, raw_text)
    record = build_record(args.url, fields)

    export_json(record, args.out_dir)
    export_csv(record, args.out_dir)

    log.info("Done. FOA ID: %s | Title: %s", record["foa_id"], record["title"][:60])
    log.info("Tags -- Domains: %s | Methods: %s", record["tags_research_domains"], record["tags_methods"])


if __name__ == "__main__":
    main()