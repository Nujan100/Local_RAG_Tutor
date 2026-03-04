# Local Tutor with RAG and Custom GUI

## Overview

This project is a **local learning assistant** for studying **Data Science, Machine Learning, and AI** using your own materials.  
It combines a local model served by **Ollama** with a **retrieval‑augmented generation (RAG)** pipeline so answers are grounded in your PDFs (for example, the ones in `learning_materials/`).

Everything runs **locally on your machine** for privacy.

---

## Main Features

1. **Local LLM via Ollama**
   - Uses an Ollama model (e.g. `tutor`, `qwen3:8b`) configured in the code.
   - Optimized for tutoring: explanations, examples, and step‑by‑step reasoning in the answer (without exposing raw chain‑of‑thought).

2. **RAG (Retrieval‑Augmented Generation)**
   - Vector store: **Chroma** (persisted to `vector_store/`).
   - Embeddings: `nomic-embed-text` via Ollama.
   - Ingests individual PDFs or whole folders of PDFs.
   - Stores and reuses embeddings across sessions for fast follow‑up queries.

3. **Persistent Knowledge Base**
   - All ingested PDFs are stored as vectors in `vector_store/`.
   - Re‑running the app reuses the same knowledge base.

4. **Modern Chat GUI (CustomTkinter)**
   - **Left sidebar**:
     - New chat button.
     - **Response mode selector**:
       - **Short** (default): quick, concise answer.
       - **Thinking**: slower but deeper, more detailed answer.
     - Buttons to ingest a **single PDF** or a **folder of PDFs**.
     - Theme toggle (Light / Dark).
     - **Sources panel** showing citations for the last answer (file name + page).
   - **Center panel**:
     - Conversation-style chat with bubbles.
     - Streaming responses so you see the answer as it is generated.
   - **Right panel (Thinking)**:
     - Shows high‑level progress (“Retrieving documents…”, “Generating answer…”).
     - Live preview of the current answer as it streams.
   - Responsive layout and gradient background:
     - Light mode: soft bluish gradient.
     - Dark mode: deep purple gradient.

5. **Automatic Ingestion of Learning Materials**
   - On startup, the app tries to ingest PDFs from `learning_materials/` automatically (if present).
   - You can add more PDFs or folders at any time from the sidebar.

---

## Requirements

- **OS**: macOS (tested on Apple Silicon; other platforms should work with similar steps).
- **Python**: 3.10 or newer (3.13 tested).
- **Ollama** installed and running.
- Enough RAM to run your chosen Ollama model (e.g. `tutor`, `qwen3:8b`).

Python packages are listed in `requirements.txt`.

---

## Setup and Running (Developer Mode)

1. **Clone or download the project**

```bash
cd /path/to
git clone <your-repo-url> MY_ChatBot
cd MY_ChatBot
```

2. **Create and activate a virtual environment (recommended)**

```bash
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows (if you adapt for Windows)
```

3. **Install Python dependencies**

```bash
pip install -r requirements.txt
```

4. **Install Ollama models**

In a terminal where `ollama` is available:

```bash
ollama pull tutor
ollama pull nomic-embed-text
```

If you prefer another model (for example `qwen3:8b`), update the model name in `rag.py` / `app.py`.

5. **Prepare your learning materials**

- Put your PDFs into the `learning_materials/` folder at the project root.  
  Example:

```text
MY_ChatBot/
  app.py
  rag.py
  cli.py
  learning_materials/
    A Hands On Introduction to Data Science.pdf
```

The app will automatically ingest anything in `learning_materials/` on startup. You can also ingest additional PDFs/folders from the GUI sidebar at any time.

6. **Run the GUI**

From the project root:

```bash
python3 app.py
```

- Make sure **Ollama is running** in the background (start the Ollama app or run `ollama serve`).
- The main window will open with:
  - Left sidebar: controls + sources.
  - Center: chat.
  - Right: Thinking panel.

7. **(Optional) Run the CLI**

If you want to test ingestion and responses from the terminal, you can use the CLI script:

```bash
python3 cli.py
```

It will ingest `learning_materials/` (if present) and then open a simple `You:` prompt. Type questions and press Enter.

---

## Packaging as a Standalone App (macOS)

You can create a standalone macOS app bundle using **PyInstaller**.

1. **Install PyInstaller** (inside your virtual environment):

```bash
pip install pyinstaller
```

2. **Build a windowed app**

From the project root:

```bash
pyinstaller \
  --name "MyChatBot" \
  --windowed \
  --add-data "learning_materials:learning_materials" \
  app.py
```

Notes:
- `--windowed` removes the console window when launching the app.
- `--add-data` ensures the `learning_materials` folder is bundled with the app (syntax may differ slightly on Windows).
- PyInstaller will create a `dist/MyChatBot.app` bundle on macOS.

3. **Run the packaged app**

- Open `dist/MyChatBot.app` from Finder (or via `open dist/MyChatBot.app`).
- Ensure the **Ollama service** is running before launching; the app talks to Ollama on `localhost`.

If macOS blocks the app the first time (Gatekeeper), you may need to right‑click → **Open** and confirm.

---

## Usage Tips

- **Short vs Thinking mode**
  - Use **Short** for quick checks and rapid Q&A.
  - Switch to **Thinking** when you want a slower, more detailed explanation.

- **Keeping the knowledge base fresh**
  - Add new PDFs to `learning_materials/` or ingest them via the sidebar buttons.
  - The vector store is incremental: new documents are added without losing previous ones.

- **Troubleshooting**
  - If responses don’t seem to use your PDFs, delete the `vector_store/` folder and restart the app to force a fresh ingestion.
  - If you see connection errors, verify that:
    - The **Ollama app** is running.
    - The model names in `rag.py` / `app.py` match models you have pulled.