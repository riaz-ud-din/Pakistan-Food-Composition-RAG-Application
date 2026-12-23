# Pakistan Food Composition RAG

**Live app:** https://pakistan-food-composition-rag-application.streamlit.app/

Ask questions about the Food Composition Table for Pakistan (Revised 2001).
Stack: Streamlit, FAISS, fastembed (local embeddings) and Groq.

The PDF is scanned images, so a Groq vision model reads it once and saves `pages.json`.
Embeddings are created from it on every startup.

Get a free API key at https://console.groq.com/keys

## Deploy on Streamlit Community Cloud

1. Keep `app.py`, `requirements.txt`, `pages.json` and the PDF together in the GitHub repository.
2. At https://share.streamlit.io, create an app from the repository with `app.py` as the main file.
3. In Advanced settings choose Python 3.11 and add the secret `GROQ_API_KEY = "your-key"`.

## Run locally

Set `GROQ_API_KEY`, then `pip install -r requirements.txt` and `streamlit run app.py`.

## Notes

- Commit a complete `pages.json`, or the app has to transcribe the scanned PDF again.
- AI transcription can misread digits. This is not medical advice.

## Author

Riaz Ud Din, [LinkedIn](https://www.linkedin.com/in/riaz-ud-din-0918a3271)
