import re
from dataclasses import dataclass

CHUNK_SIZE = 1_200
CHUNK_OVERLAP = 150
HEADING = re.compile(r"(?m)(?=^#{1,6}[ \t]+)")


@dataclass(frozen=True)
class RagDocument:
    source: str
    text: str


def split_document(
    text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    if not 0 <= overlap < chunk_size:
        raise ValueError("Overlap harus lebih kecil dari ukuran chunk.")

    chunks = []
    for section in HEADING.split(text):
        heading, _, body = section.strip().partition("\n")
        if heading.startswith("#") and not body.strip():
            # A heading with no text under it (such as the document title) only
            # takes a search slot away from a section that answers something.
            continue
        section = " ".join(section.split())
        while len(section) > chunk_size:
            end = section.rfind(" ", 0, chunk_size + 1)
            if end <= overlap:
                end = chunk_size
            chunks.append(section[:end])

            next_start = end - overlap
            if next_start and section[next_start - 1] != " ":
                boundary = section.find(" ", next_start, end + 1)
                if boundary != -1:
                    next_start = boundary + 1
            section = section[next_start:].lstrip()
        if section:
            chunks.append(section)
    return chunks
