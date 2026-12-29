# PDF Question Answering with RAG

Upload a PDF, ask a question, and get an answer with the passages it came from.

## Run it (Python 3.10 or newer)
    pip install -r requirements.txt
    uvicorn app:app --reload

Open http://127.0.0.1:8000/docs, use **/upload** to add a PDF, then **/ask**.
The first run downloads the two models, so it needs internet and takes a while.

## How it works
1. pypdf extracts the text.
2. The text is split into 120-word chunks that overlap by 30 words.
3. all-MiniLM-L6-v2 turns each chunk into a vector.
4. Cosine similarity finds the 3 chunks closest to the question.
5. FLAN-T5 writes an answer from those chunks.

## Limitations
Holds one PDF at a time, in memory. Scanned PDFs are not supported.
The small model can give short or wrong answers, so check the sources.
