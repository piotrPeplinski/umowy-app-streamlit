import os
import shutil

import streamlit as st
from langchain_core.prompts import ChatPromptTemplate

from chat_openrouter import ChatOpenRouter
from docloader import load_documents_from_folder
from embedder_rag import create_index, retrieve_docs
from guardrails import check_input
from prompts import SYSTEM_PROMPT, USER_TEMPLATE, NO_CONTEXT_PLACEHOLDER

# --------------------------------------------------------------------------- #
# Konfiguracja
# --------------------------------------------------------------------------- #
st.set_page_config(
    layout="wide",
    page_title="Asystent Analizy Umów",
    page_icon="⚖️",
)

UPLOAD_FOLDER = "data/uploaded_pdfs"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Wyłącznie modele o OTWARTYCH wagach (open-weight) — zgodnie z wymaganiem przedmiotu.
OPEN_MODELS = {
    "Llama 3.3 70B (Meta)": "meta-llama/llama-3.3-70b-instruct",
    "Mistral Small 3.2 24B": "mistralai/mistral-small-3.2-24b-instruct",
    "Qwen 2.5 72B (Alibaba)": "qwen/qwen-2.5-72b-instruct",
    "Gemma 2 27B (Google)": "google/gemma-2-27b-it",
}

EXAMPLE_QUESTIONS = [
    "Jakie są obowiązki stron wynikające z tej umowy?",
    "Jaki jest okres obowiązywania i warunki wypowiedzenia?",
    "Czy w umowie przewidziano kary umowne? W jakiej wysokości?",
    "Jakie ryzyka prawne dostrzegasz w tym dokumencie?",
]


# --------------------------------------------------------------------------- #
# Logika RAG + LLM
# --------------------------------------------------------------------------- #
def format_context(documents):
    """Buduje ponumerowany kontekst, do którego model odwołuje się cytatami [n]."""
    if not documents:
        return NO_CONTEXT_PLACEHOLDER
    parts = []
    for i, doc in enumerate(documents, start=1):
        parts.append(
            f"[{i}] (plik: {doc['filename']}, fragment {doc['chunk_id']})\n{doc['text']}"
        )
    return "\n\n".join(parts)


def build_chain(model):
    """Chain z JAWNYM promptem systemowym (rola 'system') + wiadomością użytkownika."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            ("human", USER_TEMPLATE),
        ]
    )
    return prompt | model


def stream_answer(chain, question, context):
    """Generator tekstu do st.write_stream — odpowiedź token po tokenie."""
    for chunk in chain.stream({"question": question, "context": context}):
        yield chunk.content


# --------------------------------------------------------------------------- #
# Stan sesji
# --------------------------------------------------------------------------- #
for key, default in {
    "clear_files": False,
    "retrieve_files": False,
    "faiss_index": None,
    "num_docs": 0,
    "num_chunks": 0,
    "pending_question": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": "Cześć! Wgraj po lewej stronie umowę (PDF), a pomogę Ci "
            "zrozumieć jej treść, klauzule i ryzyka. 👋",
            "sources": [],
        }
    ]


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚖️ Asystent Analizy Umów")
    st.caption(
        "Wgraj umowę lub dokument prawny (PDF) i zadawaj pytania. Odpowiedzi "
        "powstają **wyłącznie** na podstawie treści dokumentu, z podaniem źródeł."
    )

    uploaded_files = st.file_uploader(
        "📄 Wgraj dokument(y) PDF",
        type=["pdf"],
        accept_multiple_files=True,
        key="file_uploader",
    )

    if st.button("🗑️ Wyczyść dokumenty", use_container_width=True):
        shutil.rmtree(UPLOAD_FOLDER, ignore_errors=True)
        os.makedirs(UPLOAD_FOLDER, exist_ok=True)
        st.session_state.clear_files = True
        st.session_state.retrieve_files = False
        st.session_state.faiss_index = None
        st.session_state.num_docs = 0
        st.session_state.num_chunks = 0
        st.success("Wyczyszczono wgrane dokumenty.")

    if st.session_state.clear_files:
        uploaded_files = None
        st.session_state.clear_files = False

    # Status indeksu (grounding jest możliwy tylko, gdy coś jest zaindeksowane).
    if st.session_state.retrieve_files:
        st.success(
            f"✅ Baza wiedzy gotowa: {st.session_state.num_docs} dok. / "
            f"{st.session_state.num_chunks} fragmentów"
        )
    else:
        st.info("ℹ️ Brak wgranych dokumentów — najpierw wgraj PDF.")

    with st.expander("⚙️ Ustawienia (zaawansowane)"):
        model_label = st.selectbox(
            "Model (open-weight)",
            options=list(OPEN_MODELS.keys()),
            index=0,
            help="Do wyboru wyłącznie modele o otwartych wagach, uruchamiane przez OpenRouter.",
        )
        temperature = st.slider(
            "Temperatura", 0.0, 1.0, 0.2, 0.1,
            help="Niska = bardziej faktograficznie i przewidywalnie.",
        )

    with st.expander("❓ Jak to działa?"):
        st.markdown(
            "1. **RAG** — dokument dzielony jest na fragmenty i indeksowany "
            "wektorowo (FAISS + embeddingi `multilingual-e5`).\n"
            "2. Dla każdego pytania wyszukiwane są najtrafniejsze fragmenty.\n"
            "3. **Prompt systemowy** zmusza model, by odpowiadał tylko z kontekstu "
            "i **cytował źródła** `[n]`.\n"
            "4. **Guardrails** blokują puste pytania i próby obejścia zasad."
        )

selected_model = OPEN_MODELS[model_label]
model = ChatOpenRouter(
    model_name=selected_model,
    max_tokens=8000,
    temperature=temperature,
)


# --------------------------------------------------------------------------- #
# Indeksowanie wgranych plików
# --------------------------------------------------------------------------- #
if uploaded_files:
    for uploaded_file in uploaded_files:
        file_path = os.path.join(UPLOAD_FOLDER, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

    with st.spinner("Indeksuję dokumenty…"):
        documents = load_documents_from_folder(UPLOAD_FOLDER)
        index = create_index(documents)
        st.session_state.faiss_index = index
        st.session_state.num_docs = len(documents)
        st.session_state.num_chunks = len(index.metadata)
        st.session_state.retrieve_files = True


# --------------------------------------------------------------------------- #
# Nagłówek + disclaimer
# --------------------------------------------------------------------------- #
st.title("⚖️ Asystent Analizy Umów")
st.warning(
    "To narzędzie edukacyjne (Proof of Concept). Odpowiedzi **nie stanowią "
    "porady prawnej** — w razie wątpliwości skonsultuj się z prawnikiem.",
    icon="⚠️",
)


def render_sources(sources):
    """Wyświetla pobrany kontekst RAG — grounding i przejrzystość dla użytkownika."""
    if not sources:
        return
    with st.expander(f"📎 Źródła i pobrany kontekst ({len(sources)})"):
        for i, doc in enumerate(sources, start=1):
            st.markdown(
                f"**[{i}] {doc['filename']}** · fragment {doc['chunk_id']} · "
                f"odległość {doc.get('distance', 0):.3f} (mniej = trafniej)"
            )
            st.caption(doc["text"][:600] + ("…" if len(doc["text"]) > 600 else ""))
            if i < len(sources):
                st.divider()


# Historia rozmowy
for msg in st.session_state.messages:
    avatar = "⚖️" if msg["role"] == "assistant" else "🧑"
    with st.chat_message(msg["role"], avatar=avatar):
        st.write(msg["content"])
        render_sources(msg.get("sources", []))


# Przykładowe pytania (tylko gdy baza gotowa i rozmowa dopiero się zaczyna)
if st.session_state.retrieve_files and len(st.session_state.messages) <= 1:
    st.markdown("##### 💡 Przykładowe pytania:")
    cols = st.columns(2)
    for i, example in enumerate(EXAMPLE_QUESTIONS):
        if cols[i % 2].button(example, key=f"ex_{i}", use_container_width=True):
            st.session_state.pending_question = example
            st.rerun()


# --------------------------------------------------------------------------- #
# Obsługa pytania
# --------------------------------------------------------------------------- #
question = st.chat_input("Zadaj pytanie o wgrany dokument…")
if st.session_state.pending_question:
    question = st.session_state.pending_question
    st.session_state.pending_question = None

if question:
    # 1) Guardrail wejściowy — zanim cokolwiek trafi do modelu.
    guard = check_input(question)

    st.session_state.messages.append(
        {"role": "user", "content": question, "sources": []}
    )
    with st.chat_message("user", avatar="🧑"):
        st.write(question)

    with st.chat_message("assistant", avatar="⚖️"):
        if not guard.allowed:
            st.write(guard.message)
            st.session_state.messages.append(
                {"role": "assistant", "content": guard.message, "sources": []}
            )
        else:
            # 2) RAG — pobierz kontekst, jeśli jest zaindeksowany dokument.
            if st.session_state.retrieve_files:
                sources = retrieve_docs(question, st.session_state.faiss_index)
            else:
                sources = []

            context = format_context(sources)
            chain = build_chain(model)

            answer = st.write_stream(stream_answer(chain, question, context))
            render_sources(sources)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer, "sources": sources}
            )
