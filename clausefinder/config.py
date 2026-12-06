"""Clause categories, ToS;DR case mappings, and query phrasings.

Each category maps to one ToS;DR case id. Reviewer quotations attached to approved
points of that case are the relevance judgments. Three phrasings per category let us
measure how query wording changes retrieval quality:
  - title:    the ToS;DR case title (reviewer vocabulary)
  - question: how a user would actually ask
  - keywords: a short keyword query
The regex baseline uses the case's own `docbot_regex` and ignores phrasing.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

CATEGORIES = {
    "arbitration": {
        "case_id": 339,
        "question": "Will I be forced into arbitration instead of going to court?",
        "keywords": "binding arbitration disputes",
    },
    "class_action_waiver": {
        "case_id": 117,
        "question": "Can I join a class action lawsuit against this company?",
        "keywords": "class action waiver individual basis",
    },
    "auto_renewal": {
        "case_id": 384,
        "question": "Will my subscription renew automatically and keep charging my card?",
        "keywords": "automatic renewal recurring subscription charge",
    },
    "reduced_claim_window": {
        "case_id": 151,
        "question": "How long do I have to bring a legal claim against the service?",
        "keywords": "claim must be filed within one year",
    },
    "third_party_sharing_operational": {
        "case_id": 188,
        "question": "Does this company share my personal data with other companies that help run the service?",
        "keywords": "share personal information service providers",
    },
    "third_party_sharing_nonessential": {
        "case_id": 166,
        "question": "Is my personal data shared with advertisers or business partners?",
        "keywords": "share personal information advertisers partners",
    },
    "data_from_third_parties": {
        "case_id": 382,
        "question": "Does the company collect information about me from other sources?",
        "keywords": "collect information from third party sources",
    },
    "data_transfer_on_sale": {
        "case_id": 243,
        "question": "What happens to my data if the company is acquired or goes bankrupt?",
        "keywords": "merger acquisition bankruptcy transfer personal information",
    },
}

PHRASINGS = ["title", "question", "keywords"]
KS = [1, 3, 5, 10]
