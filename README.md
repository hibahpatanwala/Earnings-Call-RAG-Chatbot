# Earnings-Call RAG Chatbot

Question-answering over TCS, Infosys, Wipro and HCLTech earnings-call transcripts using
retrieval-augmented generation (RAG).

![Demo](images/demo.png)

**Stack:** Python (object-oriented), Gemini API (embeddings + generation), ChromaDB (vector database), Streamlit.

## How it works
1. `TranscriptLoader` reads PDF/text transcripts (via `PdfLoader` / `TextLoader`, both subclasses of `BaseLoader`) and splits them into overlapping chunks.
2. `Embedder` converts chunks to vectors with the Gemini embedding model.
3. `VectorStore` stores them in ChromaDB and finds the most similar chunks for a question (cosine similarity).
4. `RAGChatbot` sends only those chunks to the LLM with a controlled prompt: answer from the text only, be concise, cite company and quarter, and say so when the answer is not in the transcripts.

## Run locally
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-key"      # Windows PowerShell: $env:GEMINI_API_KEY="your-key"
# put files in transcripts/ named like INFY_Q2_FY25_transcript.txt (same as the sentiment-analysis repo)
streamlit run app.py
```
Click **Build / refresh index** in the sidebar once, then ask questions.

## Deploy (Streamlit Community Cloud)
Push this folder to GitHub, create an app from `app.py`, and add `GEMINI_API_KEY` under Settings -> Secrets. Do not commit your key. Commit the transcripts folder (or build the index after deploy).
