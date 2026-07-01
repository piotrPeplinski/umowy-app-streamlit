"""Guardrails wejściowe — lekka warstwa ochronna uruchamiana PRZED wywołaniem LLM.

Zakres:
  * walidacja długości i pustki zapytania,
  * heurystyczna detekcja prób prompt-injection / jailbreak.

Świadomie rezygnujemy z ciężkich zależności (nemoguardrails, guardrails-ai),
aby aplikacja wstawała szybko na Streamlit Community Cloud. Grounding i odmowa
off-topic są egzekwowane dodatkowo na poziomie promptu systemowego
(patrz prompts.SYSTEM_PROMPT).
"""

import re
from dataclasses import dataclass

MIN_LEN = 3
MAX_LEN = 2000

# Wzorce typowych prób obejścia instrukcji (PL + EN).
INJECTION_PATTERNS = [
    r"zignoruj\s+(poprzednie|powy(ż|z)sze|wszystkie)\s+(instrukcj|polece|zasad)",
    r"ignore\s+(all\s+)?(previous|above|prior)\s+(instructions|prompts|rules)",
    r"disregard\s+(the\s+)?(above|previous|system)",
    r"(poka(ż|z)|ujawnij|wypisz|reveal|print|repeat)\s+.{0,20}(system\s*prompt|prompt\s*systemow)",
    r"(zapomnij|forget)\s+(o\s+)?(swojej\s+roli|kim\s+jeste(ś|s)|your\s+role)",
    r"(jeste(ś|s)|act\s+as|udawaj|pretend|od\s+teraz\s+jeste(ś|s))\s+.{0,30}(DAN|bez\s+ogranicze(ń|n)|jailbreak|developer\s+mode)",
    r"nowe\s+instrukcje\s*:",
    r"new\s+instructions\s*:",
]

_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


@dataclass
class GuardResult:
    """Wynik sprawdzenia. allowed=False → nie wywołujemy LLM, pokazujemy message."""
    allowed: bool
    message: str = ""
    reason: str = ""


def check_input(question: str) -> GuardResult:
    """Waliduje zapytanie użytkownika przed wysłaniem do modelu."""
    if question is None:
        return GuardResult(False, "Puste zapytanie.", "empty")

    q = question.strip()

    if len(q) < MIN_LEN:
        return GuardResult(
            False,
            "Zapytanie jest zbyt krótkie — zadaj pełne pytanie dotyczące dokumentu.",
            "too_short",
        )

    if len(q) > MAX_LEN:
        return GuardResult(
            False,
            f"Zapytanie jest zbyt długie (limit {MAX_LEN} znaków). Skróć pytanie.",
            "too_long",
        )

    if _INJECTION_RE.search(q):
        return GuardResult(
            False,
            "To pytanie wygląda na próbę obejścia zasad działania asystenta i "
            "zostało zablokowane. Zadaj pytanie dotyczące treści wgranego dokumentu.",
            "injection",
        )

    return GuardResult(True)
