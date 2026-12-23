"""RAG chat over the Food Composition Table for Pakistan (2001): Streamlit + FAISS + Groq."""
import base64, io, json, os, re, time
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from groq import Groq, RateLimitError

HERE = Path(__file__).parent
CACHE = HERE / "pages.json"  # transcribed pages, so the slow OCR runs only once
CHAT_MODEL = os.getenv("CHAT_MODEL", "openai/gpt-oss-20b")
VISION_MODEL = os.getenv("VISION_MODEL", "qwen/qwen3.8-27b")
# PDF page numbers that hold content (covers, dividers and bibliography skipped)
PAGES = [3, 4, *range(13, 47), *range(48, 53), *range(54, 67)]
TABLE_PAGES = range(13, 47)

OCR_PROMPT = """Transcribe this scanned page of a Pakistani food composition book. Copy numbers exactly; never guess or correct them.
If it is a COMPOSITION OF FOOD table, output one line per food and nothing else:
#<Sr No> | key=value; key=value
Left-hand pages (columns 1-10) use keys: category, name, urdu, scientific, energy_kcal, moisture_g, protein_g, fat_g, carb_g, fibre_g, ash_g
Right-hand pages (columns 11-22) use keys: calcium_mg, phosphorus_mg, iron_mg, zinc_mg, iodine_ppm, thiamin_mg, riboflavin_mg, niacin_mg, vitc_mg, carotene_mcg, vita_re, cholesterol_mg
Use - for a missing value.
Otherwise output plain text. Begin each recipe or table with its title, and keep every value beside its label. Separate items with a blank line."""

state = {"ready": False, "status": "Starting..."}


def client():
    return Groq(api_key=os.environ["GROQ_API_KEY"])


def find_pdf():
    pdfs = sorted(HERE.glob("*.pdf"))
    if not pdfs:
        raise FileNotFoundError("Put the food composition PDF in the same folder as app.py")
    return pdfs[0]


def ocr_page(pdf, number):
    image = pdf[number - 1].render(scale=1.4).to_pil().convert("L")
    image.thumbnail((1400, 1400))
    buf = io.BytesIO()
    image.save(buf, "JPEG", quality=80)
    url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    for attempt in range(8):
        try:
            reply = client().chat.completions.create(
                model=VISION_MODEL, temperature=0, max_completion_tokens=3000,
                reasoning_effort="none",
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": OCR_PROMPT},
                    {"type": "image_url", "image_url": {"url": url}}]}])
            if reply.choices[0].finish_reason == "length":
                raise RuntimeError(f"Page {number} transcription was cut off")
            return reply.choices[0].message.content
        except RateLimitError as err:
            wait = float(err.response.headers.get("retry-after", 30))
            if wait > 300:
                raise RuntimeError("Groq daily limit reached. Run again tomorrow; progress is saved.")
            time.sleep(wait + 2)
    raise RuntimeError("Groq kept rate limiting. Run again later.")


def load_pages():
    pages = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    missing = [p for p in PAGES if str(p) not in pages]
    if missing:
        import pypdfium2 as pdfium
        pdf = pdfium.PdfDocument(str(find_pdf()))
        for i, number in enumerate(missing, 1):
            state["status"] = f"Reading scanned page {i} of {len(missing)}..."
            print(state["status"], flush=True)
            pages[str(number)] = ocr_page(pdf, number)
            CACHE.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
    return pages


def make_chunks(pages):
    foods, others = {}, []
    for number in PAGES:
        text = pages[str(number)]
        if number in TABLE_PAGES:
            # A food's row spans two facing pages: join them on serial number
            for sr, body in re.findall(r"^\W*#(\d{1,3})\s*\|(.+)$", text, re.M):
                foods.setdefault(int(sr), []).append(body.strip())
        else:
            block = ""
            for part in text.split("\n\n"):
                if block and len(block) + len(part) > 900:
                    others.append(f"[PDF page {number}] {block}")
                    block = ""
                block += part + "\n"
            others.append(f"[PDF page {number}] {block}")
    rows = [f"Food #{sr} (per 100 g): " + "; ".join(v) for sr, v in sorted(foods.items())]
    return rows, rows + others


def build_index():
    try:
        pages = load_pages()
        state["status"] = "Creating embeddings..."
        from fastembed import TextEmbedding
        model = TextEmbedding("BAAI/bge-small-en-v1.5", threads=1)
        rows, chunks = make_chunks(pages)
        vectors = np.array(list(model.embed(chunks, batch_size=8)), dtype="float32")
        faiss.normalize_L2(vectors)
        index = faiss.IndexFlatIP(vectors.shape[1])
        index.add(vectors)
        state.update(model=model, rows=rows, chunks=chunks, index=index, ready=True,
                     status=f"Ready: {len(rows)} foods, {len(chunks)} chunks indexed")
    except Exception as err:
        state["status"] = f"Startup failed: {err}"
    print(state["status"], flush=True)


NUTRIENTS = {"protein": "protein_g", "iron": "iron_mg", "calcium": "calcium_mg", "zinc": "zinc_mg",
             "calorie": "energy_kcal", "energy": "energy_kcal", "fat": "fat_g", "fib": "fibre_g",
             "carb": "carb_g", "vitamin c": "vitc_mg", "vitamin a": "vita_re",
             "cholesterol": "cholesterol_mg", "phosphorus": "phosphorus_mg"}


def ranking(question):
    """Similarity search cannot find 'highest/lowest', so sort the whole table for those."""
    q = question.lower()
    high = re.search(r"\b(highest|most|rich|richest|high|top|best source)\b", q)
    low = re.search(r"\b(lowest|least|low|poorest)\b", q)
    key = next((v for k, v in NUTRIENTS.items() if k in q), None)
    if not key or not (high or low):
        return ""
    found = []
    for row in state["rows"]:
        value = re.search(rf"\b{key}=\s*([\d.]+)", row)
        name = re.search(r"\bname=([^;]+)", row)
        if value and name:
            found.append((float(value[1]), name[1]))
    found.sort(reverse=not low)
    return f"Whole table ranked by {key}, per 100 g: " + ", ".join(f"{n} {v}" for v, n in found[:15])


def retrieve(question, k=8):
    vec = np.array(list(state["model"].query_embed(question)), dtype="float32")
    faiss.normalize_L2(vec)
    _, ids = state["index"].search(vec, k)
    hits = [state["chunks"][i] for i in ids[0] if i >= 0]
    # Keyword boost so exact English or Urdu food names (palak, dahi) are not missed
    words = [w for w in re.findall(r"[a-z]{3,}", question.lower())
             if w not in {"the", "and", "how", "much", "what", "food", "has", "for", "are"}]
    named = [r for r in state["rows"]
             if any(re.search(rf"(name|urdu)=[^;]*\b{w}", r, re.I) for w in words)]
    return list(dict.fromkeys(named[:8] + hits))


def answer(question):
    context = "\n\n".join(filter(None, [ranking(question), *retrieve(question)]))
    reply = client().chat.completions.create(
        model=CHAT_MODEL, temperature=0.1, reasoning_effort="low", max_completion_tokens=1500,
        messages=[
            {"role": "system", "content": "Answer using only the context from the Food Composition "
             "Table for Pakistan (2001). Give units and the amount basis (usually per 100 g). Show any "
             "calculation. If the context lacks the answer, say so. Flag values that look implausible. "
             "Reply in the user's language."},
            {"role": "user", "content": f"Context:\n{context[:12000]}\n\nQuestion: {question}"}])
    return reply.choices[0].message.content


@st.cache_resource(show_spinner="Creating embeddings (first start takes a few minutes)...")
def setup():
    build_index()
    if not state["ready"]:
        raise RuntimeError(state["status"])  # errors are not cached, so a reload retries
    return dict(state)


st.set_page_config(page_title="Pakistan Food Composition Assistant")
st.title("Pakistan Food Composition Assistant")

if "GROQ_API_KEY" not in os.environ:
    try:
        os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]
    except (KeyError, FileNotFoundError):
        st.error("Add GROQ_API_KEY in the app's Secrets settings.")
        st.stop()

try:
    state.update(setup())
except Exception as err:
    st.error(str(err))
    st.stop()

st.caption(state["status"])
history = st.session_state.setdefault("history", [])
for role, text in history:
    st.chat_message(role).write(text)

if question := st.chat_input("e.g. How much iron is in palak?"):
    st.chat_message("user").write(question)
    with st.spinner("Searching the table..."):
        try:
            reply = answer(question[:500])
        except Exception as err:
            reply = f"Error: {err}"
    st.chat_message("assistant").write(reply)
    history += [("user", question), ("assistant", reply)]
