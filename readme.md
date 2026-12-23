# Pakistan Food Composition RAG

Ask questions about the Food Composition Table for Pakistan (Revised 2001).
Stack: FastAPI, FAISS, fastembed (local embeddings) and Groq.

The PDF is scanned images, so a Groq vision model reads it once and saves `pages.json`.
Embeddings are created from it on every startup.

Get a free API key at https://console.groq.com/keys

## 1. Run on Colab first (creates pages.json)

Upload `app.py`, `requirements.txt` and the PDF to Colab. Add `GROQ_API_KEY` under Secrets (key icon).

```python
!pip install -q -r requirements.txt
import os
from google.colab import userdata
os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
!python app.py --build
```

Expect roughly 20-40 minutes on the free plan. If it stops at a limit, run it again; it resumes.
Then start the app:

```python
import subprocess, time
subprocess.Popen(["python", "app.py"])
time.sleep(60)
from google.colab.output import eval_js
print(eval_js("google.colab.kernel.proxyPort(8000)"))
```

Download `pages.json` and compare some values with the book.

## 2. Upload to GitHub (web page only)

New repository > Add file > Upload files. Add `app.py`, `requirements.txt`, `readme.md`,
the PDF and `pages.json`, then Commit.

## 3. Deploy on Render

New > Web Service > connect the repository.

- Build Command: `pip install -r requirements.txt`
- Start Command: `python app.py`
- Instance Type: Free
- Environment: `GROQ_API_KEY` = your key, `PYTHON_VERSION` = `3.11.11`

## Notes

- Always commit `pages.json`. Render's free disk is wiped on restart.
- The free service sleeps when idle, so the first visit is slow.
- Model names change. Override with the `CHAT_MODEL` or `VISION_MODEL` variables.
- AI transcription can misread digits. This is not medical advice.
