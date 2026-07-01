# ⚖️ Asystent Analizy Umów

Aplikacja typu **Proof of Concept** wykorzystująca **otwarty** generatywny model AI,
poszerzona o trzy rozwiązania: **RAG**, **cytowanie źródeł** oraz **guardrails**.
Pozwala wgrać umowę / dokument prawny (PDF) i zadawać pytania — odpowiedzi
powstają **wyłącznie** na podstawie treści dokumentu, z podaniem źródeł.

## Use case

Analiza umów bywa czasochłonna i wymaga uwagi na klauzule, terminy, kary umowne
i ryzyka. Asystent streszcza postanowienia i odpowiada na pytania w języku
polskim, **cytując konkretne fragmenty** — dzięki czemu użytkownik może
zweryfikować każdą odpowiedź w oryginale, zamiast ufać modelowi „na słowo".

## Architektura

```
PDF → ekstrakcja tekstu (PyMuPDF) → chunking → embeddingi (multilingual-e5)
    → indeks wektorowy FAISS
Pytanie → guardrails → retrieval top-k fragmentów → prompt (system + kontekst)
    → otwarty LLM (OpenRouter) → odpowiedź z cytatami [n] + panel źródeł
```

| Plik | Rola |
|------|------|
| `streamlit_app.py` | UI + orkiestracja RAG/LLM |
| `prompts.py` | prompt systemowy + szablon wiadomości użytkownika |
| `guardrails.py` | walidacja wejścia + detekcja prompt-injection |
| `embedder_rag.py` | chunking, embeddingi, indeks FAISS, retrieval |
| `docloader.py` / `pdf_utils.py` | ekstrakcja tekstu z PDF |
| `chat_openrouter.py` | klient LLM (OpenRouter przez API zgodne z OpenAI) |

## Zastosowane rozwiązania (rozszerzenia)

1. **RAG (Retrieval-Augmented Generation)** — odpowiedzi opierają się na
   wyszukanych fragmentach dokumentu, nie na wiedzy modelu.
2. **Cytowanie źródeł** — model odwołuje się do numerów fragmentów `[n]`,
   a UI pokazuje pobrany kontekst (plik, fragment, trafność).
3. **Guardrails** — dwuwarstwowe:
   - *wejściowe* (`guardrails.py`): puste/za długie zapytania, heurystyczna
     detekcja prób obejścia instrukcji (prompt-injection),
   - *na poziomie promptu* (`prompts.py`): grounding („odpowiadaj tylko z
     kontekstu / powiedz »nie znalazłem«"), odmowa off-topic, obowiązkowy
     disclaimer prawny.
4. **Prompt systemowy** — jawna rola `system` (`ChatPromptTemplate.from_messages`).

## Uzasadnienie wyborów

- **Otwarty model — Llama 3.3 70B Instruct** (domyślny; w UI również Mistral
  Small 3.2, Qwen 2.5 72B, Gemma 2 27B). Otwarte wagi (spełnia wymóg „otwartego
  modelu"), dobra wielojęzyczność (w tym polski) i instruction-following.
  OpenRouter daje jednolite API do wielu modeli bez zmian w kodzie.
- **RAG zamiast fine-tuningu** — dokumenty użytkownika są zmienne i prywatne;
  RAG daje aktualność i **cytowalność** bez kosztownego treningu.
- **Embeddingi `intfloat/multilingual-e5-base`** — mocny model wielojęzyczny,
  dobrze radzi sobie z polskim, lekki i działa na CPU.
- **FAISS `IndexFlatL2`** — dokładne wyszukiwanie, w zupełności wystarczające
  dla skali PoC (pojedyncze dokumenty).
- **`temperature = 0.2`** — zadanie faktograficzne, zależy nam na
  powtarzalności, nie na kreatywności.

## Uruchomienie lokalne

```bash
pip install -r requirements.txt
cp .streamlit/secrets.toml.example .streamlit/secrets.toml   # i uzupełnij API_KEY
streamlit run streamlit_app.py
```

Aplikacja startuje na http://localhost:8501.

*Projekt edukacyjny. Odpowiedzi aplikacji nie stanowią porady prawnej.*
