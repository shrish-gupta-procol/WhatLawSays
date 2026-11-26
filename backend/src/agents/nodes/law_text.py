"""Retrieved sections in a bounded form, for prompts.

Groq refuses a request larger than the account's per-minute budget (8,000
tokens on the free tier), and the reply has to fit in that minute too. So the
law put in front of the analyst and the verifier shares one character budget:
each section gets an equal share, and a short one leaves what it does not use
to the sections after it.
"""

from typing import Any, Dict, List

SECTION_CHARS = 1500
LAW_CHAR_BUDGET = 9000
FEEDBACK_CHARS = 1200


def sections_text(chunks: List[Dict[str, Any]], budget: int = LAW_CHAR_BUDGET) -> str:
    blocks, room = [], budget
    for i, doc in enumerate(chunks):
        share = min(SECTION_CHARS, room // (len(chunks) - i))
        content = str(doc.get("content", ""))[:share]
        room -= len(content)
        blocks.append(
            f"Act: {doc.get('act', '')}\n"
            f"Section: {doc.get('section_number', '')} - {doc.get('title', '')}\n"
            f"Content: {content}\n"
            f"Statutory Punishment: {doc.get('punishment') or 'N/A'}\n"
            f"Bailable: {doc.get('bailable', 'N/A')} | Cognizable: {doc.get('cognizable', 'N/A')}"
        )
    return "\n---\n".join(blocks) or "(none)"


def clipped(text: Any, limit: int = FEEDBACK_CHARS) -> str:
    text = str(text or "")
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + " …"
