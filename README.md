# FOA Ingestion + Semantic Tagging Pipeline

A modular, open-source pipeline that ingests Funding Opportunity Announcements (FOAs) from public sources, extracts structured fields, and applies hybrid semantic tags to support institutional research discovery and grant matching.

**Author:** Aman Srivastava - GSoC 2026 Application (ISSR4)

---

## Features

- Multi-source ingestion with dedicated modules for simpler.grants.gov and NSF, plus a generic HTML fallback
- PDF support via automatic detection and text extraction
- Structured extraction of all required FOA fields normalised to a consistent schema
- Hybrid semantic tagging combining rule-based keyword matching and TF-IDF embedding similarity across 4 ontology dimensions
- Batch ingestion pipeline with deduplication and incremental update support
- Evaluation module with 10 hand-labelled ground truth examples - overall F1: 0.777
- Fully deterministic: same URL always produces the same output

---

## Installation

```bash
pip install -r requirements.txt
```

Python 3.10+ required.

---

## Usage

### Single FOA (screening task)

```bash
python main.py --url "<FOA_URL>" --out_dir ./out
```

Example:

```bash
python main.py --url "https://simpler.grants.gov/opportunity/b14b3c3b-fdee-4eac-a25f-1d3046b063af" --out_dir ./out
```

Output:

```
out/
├── foa.json    # structured record with tags
└── foa.csv     # flat CSV with pipe-separated tag lists
```

### Batch ingestion

```bash
# Ingest a list of URLs
python pipeline.py --urls urls.txt --out_dir ./data

# Incremental update — appends only new FOAs, skips duplicates
python pipeline.py --urls new_urls.txt --out_dir ./data --update

# Demo mode — runs two built-in URLs with no setup
python pipeline.py --demo --out_dir ./data
```

### Evaluation

```bash
python evaluate.py --out_dir ./eval
```

---

## Output Schema

| Field | Description |
|---|---|
| `foa_id` | Opportunity ID extracted from page, or SHA-256 hash if not found |
| `title` | Full opportunity title |
| `agency` | Issuing agency name |
| `open_date` | Opening date in ISO 8601 format |
| `close_date` | Application deadline in ISO 8601 format |
| `eligibility` | Eligibility text excerpt |
| `program_description` | Program description (up to 1000 characters) |
| `award_range_min` | Minimum award amount in USD |
| `award_range_max` | Maximum award amount in USD |
| `source_url` | Original URL |
| `tags_research_domains` | Research domain tags |
| `tags_methods` | Methodology tags |
| `tags_populations` | Target population tags |
| `tags_sponsor_themes` | Sponsor theme tags |
| `ingested_at` | UTC timestamp of ingestion |

---

## Tagging Ontology

Tags are assigned across four dimensions using a hybrid approach: keyword matching (rule-based) combined with TF-IDF cosine similarity (embedding layer). Both layers are merged by union — a tag fires if either layer detects it.

| Dimension | Labels |
|---|---|
| Research domains | biomedical, computer_science, environmental_science, social_science, engineering, physical_sciences, life_sciences |
| Methods | machine_learning, statistical_analysis, computational_modeling, data_collection, nlp, experimental |
| Populations | children_youth, elderly, underserved_communities, veterans, general_public, researchers_academics, patients |
| Sponsor themes | basic_research, applied_research, workforce_development, innovation_entrepreneurship, infrastructure, international_collaboration, diversity_inclusion |

The embedding layer can be upgraded to neural sentence embeddings by replacing `TfidfEmbedder` in `tagger.py` with a `sentence-transformers` model — no other changes required.

---

## Architecture

```
URL
 |
fetch_page()          requests + BeautifulSoup / pdfminer
 |
route_ingestion()     domain-based module selection
 |-- ingest_simpler_grantsgov()
 |-- ingest_grantsgov()
 |-- ingest_nsf()
 |-- ingest_generic()
 |
build_record()        field normalisation + FOA ID generation
 |
hybrid_tag()          rule-based + TF-IDF embedding (tagger.py)
 |
export_json() + export_csv()
```

---

## File Structure

```
foa_pipeline/
├── main.py           #single FOA ingestion (screening task entry point)
├── tagger.py         #hybrid semantic tagging module
├── pipeline.py       #batch ingestion with deduplication and update workflow
├── evaluate.py       #evaluation against hand-labelled ground truth
├── requirements.txt
├── README.md
└── out/
    ├── foa.json
    └── foa.csv
```

---

## Evaluation Results

Tagging accuracy measured against 10 hand-labelled FOA examples:

| Category | F1 | Exact Match |
|---|---|---|
| research_domains | 0.749 | 40% |
| methods | 0.851 | 60% |
| populations | 0.747 | 60% |
| sponsor_themes | 0.760 | 50% |
| **Overall** | **0.777** | **53%** |

Run `python evaluate.py --out_dir ./eval` to reproduce these results.

---

## Extending the Pipeline

To add a new source, implement `ingest_<source>(url, soup, raw_text) -> dict` and add a routing condition in `route_ingestion()` in `main.py`.

To expand the ontology, add keywords to any subcategory in the `ONTOLOGY` dict in `main.py` and the `ONTOLOGY_ANCHORS` dict in `tagger.py`.

**Stretch goals not yet implemented:**
- Vector indexing with FAISS or ChromaDB for similarity search
- LLM-assisted classification for ambiguous FOAs
- Additional ingestion modules for NIH Reporter and DOE Grants
- Lightweight search interface (CLI or minimal UI)

---

## Notes

- Dates are parsed with `python-dateutil` and normalised to ISO 8601
- FOA IDs are extracted from page content where available; a deterministic SHA-256 hash of URL + title is generated as fallback
- Tag lists in CSV output are pipe-separated for easy downstream parsing
- The `User-Agent` header in all requests identifies this tool for server logs