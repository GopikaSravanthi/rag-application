# Basic RAG (Retrieval-Augmented Generation) Pipeline

A minimal, end-to-end RAG application built with LangChain that answers questions
grounded in the content of a PDF document — instead of relying on an LLM's
pretrained knowledge alone.

## How It Works

1. **Load** — Parses a PDF document using `PyPDFLoader`.
2. **Chunk** — Splits the document into overlapping chunks (`chunk_size=1000`,
   `chunk_overlap=200`) using `RecursiveCharacterTextSplitter`, so context isn't
   lost at chunk boundaries.
3. **Embed** — Converts each chunk into a vector using Google's
   `gemini-embedding-001` model.
4. **Store & Retrieve** — Stores embeddings in a local **Chroma** vector store
   and retrieves the top-k (`k=5`) most semantically similar chunks for a given
   query.
5. **Generate** — Passes the retrieved context + the user's question into
   `gemini-2.5-flash` via a grounding prompt template, so the model answers
   strictly from the retrieved content rather than hallucinating.

## Tech Stack

- **LangChain** — orchestration (loaders, splitters, prompts, output parsing)
- **Google Generative AI** — embeddings (`gemini-embedding-001`) + chat model
  (`gemini-2.5-flash`)
- **ChromaDB** — local vector store for similarity search
- **PyPDF** — PDF parsing

## Setup

1. Clone the repo and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Create a `.env` file in the project root:
   ```
   GOOGLE_API_KEY=your_google_api_key_here
   ```

3. Place a PDF in the project folder and update the filename in the notebook
   (`loader = PyPDFLoader("your_file.pdf")`).

4. Run the notebook cells top to bottom.

## Example

**Query:** *"What does this document cover?"*
**Output:** The model answers using only the chunks retrieved from the source
PDF, with the retrieved context visible in the notebook so you can verify the
answer is grounded rather than guessed.

## Possible Next Steps

- Add a simple **Streamlit/Gradio** UI for non-technical use
- Support **multi-document** ingestion instead of a single PDF
- Add **citation tracking** — show which chunk/page an answer came from
- Build a small **evaluation set** (question + expected answer pairs) to
  measure retrieval/answer quality
- Add **chunking experiments** (different chunk sizes/overlaps) to compare
  retrieval accuracy

## Notes

This is a learning/reference implementation of core RAG mechanics — built to
understand chunking, embedding, retrieval, and grounded generation from first
principles before building production-grade RAG systems.