import re

from .chunking import RagDocument

TOKEN = re.compile(r"[^\W_]+")
STOP_WORDS = frozenset(
    [
        "ada",
        "adalah",
        "apa",
        "apakah",
        "bagaimana",
        "berapa",
        "dan",
        "dari",
        "dengan",
        "di",
        "ini",
        "itu",
        "ke",
        "mana",
        "pada",
        "saya",
        "untuk",
        "yang",
    ]
)
TERM_WEIGHT = 0.15


def rerank_documents(
    question: str,
    candidates: list[tuple[RagDocument, float]],
    limit: int = 3,
    term_weight: float = TERM_WEIGHT,
) -> list[RagDocument]:
    query_terms = set(TOKEN.findall(question.casefold())) - STOP_WORDS

    def score(candidate: tuple[RagDocument, float]) -> float:
        document, cosine_score = candidate
        terms = set(TOKEN.findall(document.text.casefold()))
        coverage = len(query_terms & terms) / max(1, len(query_terms))
        return cosine_score + term_weight * coverage

    ranked = sorted(candidates, key=score, reverse=True)
    return [document for document, _ in ranked[:limit]]
