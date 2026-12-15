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
# FAQ headings are more specific than mentions in the explanation.
ALIASES = {
    "pelunasan": "lunas",
    "melunasi": "lunas",
    "beda": "berbeda",
    "gudang": "fisik",
}
GENERIC = STOP_WORDS | {
    "cara",
    "gimana",
    "gmn",
    "kenapa",
    "mengapa",
    "membaca",
    "mencatat",
    "arti",
    "aplikasi",
}
# Wording that says how a question is asked, not what it is about. Kept apart
# from GENERIC so it does not change the ranking.
FILLER = frozenset(
    [
        "baca",
        "baru",
        "batalin",
        "bikin",
        "bisa",
        "buat",
        "caranya",
        "catat",
        "cek",
        "dicek",
        "dilakukan",
        "dong",
        "gak",
        "gimana",
        "gini",
        "harus",
        "input",
        "isi",
        "jadi",
        "jatuh",
        "jelaskan",
        "jika",
        "kak",
        "kalau",
        "kalo",
        "kapan",
        "kok",
        "lakukan",
        "langkah",
        "lihat",
        "liat",
        "maksud",
        "maksudnya",
        "masukin",
        "melakukan",
        "melihat",
        "memeriksa",
        "mengecek",
        "mengisi",
        "mohon",
        "nambah",
        "nambahin",
        "ngecek",
        "ngisi",
        "nggak",
        "nyatet",
        "pak",
        "pakai",
        "panduan",
        "perlu",
        "prosedur",
        "sama",
        "setelah",
        "sih",
        "sudah",
        "supaya",
        "tambah",
        "tidak",
        "tolong",
        "ubah",
        "udah",
        "ya",
    ]
)


def concepts(text: str) -> set[str]:
    return {
        ALIASES.get(word, word)
        for word in TOKEN.findall(text.casefold())
        if word not in GENERIC
    }


def covers_question(question: str, documents: list[RagDocument]) -> bool:
    """Whether the passages mention every subject word of the question.

    Embeddings place "bon cabe" next to "bon tertua". The unmatched word is what
    shows that the passage is about something else.
    """
    asked = concepts(question) - FILLER
    known = set().union(*(concepts(document.text) for document in documents))
    return bool(asked) and asked <= known


def rerank_documents(
    question: str,
    candidates: list[tuple[RagDocument, float]],
    limit: int = 3,
    term_weight: float = TERM_WEIGHT,
) -> list[RagDocument]:
    query_terms = set(TOKEN.findall(question.casefold())) - STOP_WORDS

    query_concepts = concepts(question)

    def score(candidate: tuple[RagDocument, float]) -> float:
        document, cosine_score = candidate
        terms = set(TOKEN.findall(document.text.casefold()))
        coverage = len(query_terms & terms) / max(1, len(query_terms))
        bonus = 0.0
        if document.text.startswith("## ") and "?" in document.text:
            heading = concepts(document.text.partition("?")[0])
            if len(query_concepts) >= 2 and query_concepts <= heading:
                bonus = 0.04
        return cosine_score + term_weight * coverage + bonus

    ranked = sorted(candidates, key=score, reverse=True)
    return [document for document, _ in ranked[:limit]]
