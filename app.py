"""RAG chat over the Food Composition Table for Pakistan (2001): FastAPI + FAISS + Groq."""
import base64, io, json, os, re, sys, threading, time
from pathlib import Path

import faiss
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from groq import Groq, RateLimitError
from pydantic import BaseModel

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


PAGE = """<!doctype html><meta name=viewport content="width=device-width,initial-scale=1">
<title>Pakistan Food Composition Assistant</title>
<style>body{font:16px system-ui;max-width:720px;margin:auto;padding:16px}input{width:75%;padding:10px}
button{padding:10px}div{white-space:pre-wrap;padding:8px 0;border-bottom:1px solid #8884}</style>
<h2>Pakistan Food Composition Assistant</h2><p id=s></p><main id=log></main>
<input id=q placeholder="e.g. How much iron is in palak?"> <button onclick=ask()>Ask</button>
<script>
const add=t=>{const d=document.createElement('div');d.textContent=t;log.append(d);return d};
async function ask(){const t=q.value.trim();if(!t)return;q.value='';add('You: '+t);const d=add('...');
try{const r=await fetch('ask',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:t})});
d.textContent=(await r.json()).answer}catch(e){d.textContent='Request failed, try again.'}}
q.onkeydown=e=>{if(e.key==='Enter')ask()};
async function poll(){s.textContent=(await (await fetch('status')).json()).status;setTimeout(poll,5000)}poll();
</script>"""

app = FastAPI()


class Query(BaseModel):
    question: str


@app.on_event("startup")
def startup():
    threading.Thread(target=build_index, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


@app.get("/status")
def status():
    return {"ready": state["ready"], "status": state["status"]}


@app.post("/ask")
def ask(query: Query):
    if not state["ready"]:
        return {"answer": "Not ready yet. " + state["status"]}
    try:
        return {"answer": answer(query.question[:500])}
    except Exception as err:
        return {"answer": f"Error: {err}"}


if __name__ == "__main__":
    if "--build" in sys.argv:
        load_pages()
        rows, chunks = make_chunks(json.loads(CACHE.read_text(encoding="utf-8")))
        print(f"pages.json saved: {len(rows)} foods (expected 198), {len(chunks)} chunks")
    else:
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))