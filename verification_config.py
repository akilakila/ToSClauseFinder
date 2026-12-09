"""Editable data and settings for the manual retriever verification script."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "results" / "verification"

RETRIEVERS = ("bm25", "ql", "embedding", "regex")
RETRIEVER_LABELS = {
    "bm25": "BM25",
    "ql": "Query likelihood",
    "embedding": "Embedding",
    "regex": "Regex",
}
VERDICT_SCORES = {"wrong": 0.0, "partial": 0.5, "correct": 1.0}

CAUSES = {
    "retrieval": "No relevant passage appeared in the inspected results.",
    "ranking": "A relevant passage appeared, but was ranked below less-relevant passages.",
    "false_positive": "A returned passage matched terms but did not support the clause.",
    "irrelevant": "Returned clauses were not relevant to the initial query.",
    "annotation_gap": "The policy appears relevant, but the dataset has no matching annotated passage.",
    "other": "Another reason; explain it in the note field.",
}

MY_QUESTIONS = [
    {
        "id": "bing-100-third-party-info",
        "document_id": 100,
        "document": "Bing — Privacy Policy",
        "category": "data_from_third_parties",
        "query": "Does Microsoft obtain information about me from other companies?",
    },
    {
        "id": "bing-100-nonessential-sharing",
        "document_id": 100,
        "document": "Bing — Privacy Policy",
        "category": "third_party_sharing_nonessential",
        "query": "Does Microsoft share my information with partners to make ads more relevant?",
    },
    {
        "id": "tiktok-1085-third-party-info",
        "document_id": 1085,
        "document": "TikTok — Privacy Policy - non-EU",
        "category": "data_from_third_parties",
        "query": "If I link another service to TikTok, can TikTok receive information about my use of it?",
    },
    {
        "id": "tiktok-1085-sale-transfer",
        "document_id": 1085,
        "document": "TikTok — Privacy Policy - non-EU",
        "category": "data_transfer_on_sale",
        "query": "Can TikTok disclose information it collected during a merger, asset sale, or bankruptcy?",
    },
    {
        "id": "disney-4128-nonessential-sharing",
        "document_id": 4128,
        "document": "Disney+ — Privacy Policy",
        "category": "third_party_sharing_nonessential",
        "query": "Under what circumstances does Disney share my information with outside companies?",
    },
    {
        "id": "disney-4128-operational-sharing",
        "document_id": 4128,
        "document": "Disney+ — Privacy Policy",
        "category": "third_party_sharing_operational",
        "query": "Do service providers acting for Disney receive my personal information?",
    },
    {
        "id": "privacycom-8696-claim-window",
        "document_id": 8696,
        "document": "Privacy.com — Terms of Service",
        "category": "reduced_claim_window",
        "query": "How long do I have to bring a legal dispute?",
    },
    {
        "id": "ifunny-3287-auto-renewal",
        "document_id": 3287,
        "document": "iFunny — Terms of Service",
        "category": "auto_renewal",
        "query": "Will recurring in-app purchases keep billing until I cancel?",
    },
    {
        "id": "ifunny-3287-class-action",
        "document_id": 3287,
        "document": "iFunny — Terms of Service",
        "category": "class_action_waiver",
        "query": "Can I participate in a class action against iFunny?",
    },
]

REGEX_UNAVAILABLE_CATEGORIES = {
    "third_party_sharing_operational",
    "third_party_sharing_nonessential",
}

# Enter manual ratings here. Partial/wrong ratings need a cause key; use "note"
# to explain a cause of "other".
BASELINE_JUDGMENTS = {
    question["id"]: {
        retriever: {
            "verdict": (
                "wrong"
                if retriever == "regex"
                and question["category"] in REGEX_UNAVAILABLE_CATEGORIES
                else None
            ),
            "cause": "",
            "note": "",
        }
        for retriever in RETRIEVERS
    }
    for question in MY_QUESTIONS
}

# ~~~~~~~~~~~~~~~~~~~          RETRIEVER RESULTS          ~~~~~~~~~~~~~~~~~~~~~~~~~~~

BASELINE_JUDGMENTS["bing-100-third-party-info"]["bm25"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["bing-100-third-party-info"]["ql"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["bing-100-third-party-info"]["embedding"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["bing-100-third-party-info"]["regex"].update(
    verdict="correct",
    cause="",
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BASELINE_JUDGMENTS["bing-100-nonessential-sharing"]["bm25"].update(
    verdict="partial",
    cause="false_positive",
)

BASELINE_JUDGMENTS["bing-100-nonessential-sharing"]["ql"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["bing-100-nonessential-sharing"]["embedding"].update(
    verdict="wrong",
    cause="irrelevant",
)

BASELINE_JUDGMENTS["bing-100-nonessential-sharing"]["regex"].update(
    verdict="wrong",
    cause="retrieval",
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BASELINE_JUDGMENTS["tiktok-1085-third-party-info"]["bm25"].update(
    verdict="partial",
    cause="irrelevant",
)

BASELINE_JUDGMENTS["tiktok-1085-third-party-info"]["ql"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["tiktok-1085-third-party-info"]["embedding"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["tiktok-1085-third-party-info"]["regex"].update(
    verdict="partial",
    cause="ranking",
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BASELINE_JUDGMENTS["tiktok-1085-sale-transfer"]["bm25"].update(
    verdict="partial",
    cause="irrelevant",
)

BASELINE_JUDGMENTS["tiktok-1085-sale-transfer"]["ql"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["tiktok-1085-sale-transfer"]["embedding"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["tiktok-1085-sale-transfer"]["regex"].update(
    verdict="correct",
    cause="",
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BASELINE_JUDGMENTS["disney-4128-nonessential-sharing"]["bm25"].update(
    verdict="partial",
    cause="irrelevant",
)

BASELINE_JUDGMENTS["disney-4128-nonessential-sharing"]["ql"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["disney-4128-nonessential-sharing"]["embedding"].update(
    verdict="partial",
    cause="ranking",
)

BASELINE_JUDGMENTS["disney-4128-nonessential-sharing"]["regex"].update(
    verdict="wrong",
    cause="retrieval",
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BASELINE_JUDGMENTS["disney-4128-operational-sharing"]["bm25"].update(
    verdict="wrong",
    cause="retrieval",
)

BASELINE_JUDGMENTS["disney-4128-operational-sharing"]["ql"].update(
    verdict="partial",
    cause="irrelevant",
)

BASELINE_JUDGMENTS["disney-4128-operational-sharing"]["embedding"].update(
    verdict="partial",
    cause="irrelevant",
)

BASELINE_JUDGMENTS["disney-4128-operational-sharing"]["regex"].update(
    verdict="wrong",
    cause="retrieval",
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BASELINE_JUDGMENTS["privacycom-8696-claim-window"]["bm25"].update(
    verdict="partial",
    cause="irrelevant",
)

BASELINE_JUDGMENTS["privacycom-8696-claim-window"]["ql"].update(
    verdict="partial",
    cause="irrelevant",
)

BASELINE_JUDGMENTS["privacycom-8696-claim-window"]["embedding"].update(
    verdict="partial",
    cause="irrelevant",
)

BASELINE_JUDGMENTS["privacycom-8696-claim-window"]["regex"].update(
    verdict="wrong",
    cause="retrieval",
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BASELINE_JUDGMENTS["ifunny-3287-auto-renewal"]["bm25"].update(
    verdict="partial",
    cause="irrelevant",
)

BASELINE_JUDGMENTS["ifunny-3287-auto-renewal"]["ql"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["ifunny-3287-auto-renewal"]["embedding"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["ifunny-3287-auto-renewal"]["regex"].update(
    verdict="correct",
    cause="",
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BASELINE_JUDGMENTS["ifunny-3287-class-action"]["bm25"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["ifunny-3287-class-action"]["ql"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["ifunny-3287-class-action"]["embedding"].update(
    verdict="correct",
    cause="",
)

BASELINE_JUDGMENTS["ifunny-3287-class-action"]["regex"].update(
    verdict="correct",
    cause="",
)

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~