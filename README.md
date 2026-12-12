# From Text to Intelligence
## Semantic Search & RAG from Scratch — AIWithVasishta

Learn how retrieval-augmented generation works internally using Python, LangChain, OpenAI Embeddings and manually calculated cosine similarity, without a vector database.

### Architecture

```mermaid
flowchart TD
 A[Create documents] --> B[Split into chunks] --> C[Embed chunks] --> D[Store vectors in Python list]
 D --> E[Accept question]
 E --> F{Exit command?}
 F -->|Yes| G[Exit]
 F -->|No| H[Embed question]
 H --> I[Cosine similarity and Top-K retrieval]
 D --> I
 I --> J[Display retrieved chunks] --> K[Build context] --> L[LLM answer] --> E
```

Document preparation and model initialization happen once. Each valid question generates a query embedding, compares it with stored vectors, retrieves the top three chunks and sends their context to the LLM. The program repeats until an exit command is entered. It does not maintain conversational history.

### Project files

- [Python source](AIWithVasishta_RAG_From_Scratch.py)
- [Dependencies](requirements.txt)
- [Sample questions](sample_questions.md)
- [Professional PDF](docs/RAG_Learning_Guide.pdf)
- [Handwritten PDF](docs/RAG_Handwritten_Notes.pdf)
- [Documentation update for multiple questions](docs/multiple-questions.md)

**Documentation note:** The PDFs are earlier editions showing the single-question workflow. Use the Python source and documentation update for the current multiple-question implementation.

### Setup (Windows PowerShell)

Install Python 3.10 or newer and open PowerShell in the extracted project folder.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Set `OPENAI_API_KEY` in your system environment, or copy `.env.example` to `.env` and replace the placeholder locally. Never commit or manually upload the real `.env` file. If you already have the environment variable configured, no `.env` file is required.

```powershell
.\.venv\Scripts\python.exe AIWithVasishta_RAG_From_Scratch.py
```

On macOS/Linux, use `python3 -m venv .venv` and `.venv/bin/python` instead of the Windows executable path.

### Configuration

| Setting | Value |
| --- | --- |
| Embedding model | text-embedding-3-small |
| LLM | gpt-4o-mini |
| Chunk size / overlap | 250 / 40 characters |
| Top-K | 3 |
| Storage | In-memory Python list |
| Exit commands | quit, exit, stop, q, bye, end (case-insensitive) |

The knowledge base contains six manually created documents, with ten lines each: cricket, badminton, education, tourism, agriculture and space exploration. Source names in metadata are illustrative labels, not required external text files.

### Output

```text
Enter your question: What is drip irrigation?
======================== TOP-K SIMILAR CHUNKS ========================
MATCH 1
Chunk ID: ...
Cosine Similarity: ...
Metadata: ...
Content: ...
============================ FINAL RESULT ============================
Question: What is drip irrigation?
Answer: ...
Enter your question: quit
```

Actual results vary. OpenAI API access, internet connectivity and available API credits are required. Dependencies are unpinned; compatibility with future releases is not guaranteed. Python syntax was checked, but live API execution was not tested. The in-memory linear search is educational and not intended for large-scale production retrieval.

### Connect with AIWithVasishta

- Email: AIWithVasishta@gmail.com
- YouTube: https://www.youtube.com/@AIWithVasishta
- LinkedIn: https://www.linkedin.com/in/aiwithvasishta

Learn • Understand • Implement • Share

Copyright © 2026 AIWithVasishta. All rights reserved. No open-source license is granted by this repository.
