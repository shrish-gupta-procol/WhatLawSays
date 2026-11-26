"""Check every Groq key in backend/.env: does it work, and how much is left.

    cd backend && uv run python -m scripts.check_groq_keys

Prints one line per key slot and model (never the key itself). Each check is a 1-token
call, so it costs almost nothing.
"""

import httpx

from src.config import settings

SLOTS = ["GROQ_API_KEY"] + [f"GROQ_API_KEY_{n}" for n in range(2, 9)]


def check(key: str, model: str) -> str:
    try:
        response = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={
                "model": model,
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 1,
            },
            timeout=20,
        )
    except httpx.HTTPError as error:
        return f"unreachable ({type(error).__name__})"
    headers = response.headers
    left = (
        f"{headers.get('x-ratelimit-remaining-tokens', '?')}/"
        f"{headers.get('x-ratelimit-limit-tokens', '?')} tokens this minute, "
        f"{headers.get('x-ratelimit-remaining-requests', '?')} requests today"
    )
    if response.status_code == 200:
        return f"OK      {left}"
    if response.status_code == 429:
        return f"LIMITED retry in {headers.get('retry-after', '?')}s"
    if response.status_code in (401, 403):
        return "INVALID key rejected; replace it"
    return f"ERROR   HTTP {response.status_code}"


def main() -> None:
    seen = {}
    for slot in SLOTS:
        key = (getattr(settings, slot, "") or "").strip()
        if not key:
            print(f"{slot:<16} (empty)")
        elif key in seen:
            print(f"{slot:<16} same key as {seen[key]}; adds nothing")
        else:
            seen[key] = slot
            for model in settings.groq_models:
                print(f"{slot:<16} …{key[-4:]}  {model.rsplit('/', 1)[-1]:<14} {check(key, model)}")
    models = " then ".join(settings.groq_models)
    print(f"\n{len(seen)} distinct key(s); models {models}.")
    print("Groq counts limits per account and per model: keys from one account share one budget.")


if __name__ == "__main__":
    main()
