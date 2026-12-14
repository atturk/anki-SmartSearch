# Smart Search (`anki-SmartSearch`) 🩺🧠

**Smart Search** is an AI-powered Anki desktop add-on designed for medical students who study from **Italian lecture notes/transcripts** while using comprehensive English pre-made decks such as **AnKing Step Deck v12** and **Mastering Radiology**.

Paste your Italian lecture unit (or an entire Markdown document with multiple units), and the add-on automatically decomposes the clinical concepts, bridges language and eponym gaps (`NALP3` → `NLRP3 inflammasome`, `pirofosfato di calcio` → `CPPD / pseudogout`), unsuspends the relevant flashcards, and places them into a **Filtered Deck ("Review Limbo")** ready for study.

---

## ✨ Key Features

- **⚡ Motore BLAS nativo & Cache in RAM (zero dipendenze):** accelera automaticamente la ricerca vettoriale su decine di migliaia di note tramite `Accelerate` (`cblas_sgemm`) su macOS (o `numpy` se presente), mantenendo gli embedding in RAM con invalidazione automatica e salvando in cache locale le traduzioni delle keyword per evitare chiamate LLM ripetute.
- **🔎 Solo ricerca o mazzo filtrato:** di default la ricerca apre il Browser con le carte trovate ordinate per pertinenza, senza modificare nulla. Spunta "Rimuovi la sospensione e crea il mazzo filtrato" per riattivare le carte e creare il mazzo filtrato.
- **⚡ Ricerca non bloccante in background & Log di debug:** di default sia la ricerca principale sia *Trova carte simili* vengono eseguite in background lasciando Anki utilizzabile, aprendo il Browser (o un popup se 0 note) al completamento; disattivabile dalle Impostazioni insieme all'accesso al file di log rotante `smart_search.log` nella tab *Interfaccia*.
- **⚡ Modalità "Keyword" (Lite / Veloce):**
  - Cerca rapidamente inserendo una lista di keyword mediche, **una per riga**. Il popup di ricerca si apre **sempre sulla scheda "Keyword"** come predefinita.
  - **Traduzione automatica con LLM (opzionale, attiva di default):** Se hai configurato un modello chat, le keyword (anche in italiano) vengono tradotte nei termini medici standard in inglese USMLE / AnKing con una sola chiamata chat iniziale (`keyword_translate: true`). Le keyword vengono raggruppate per titolo di unità per disambiguare le sigle dal contesto (es. "PCR" = *C-reactive protein*). Se il modello chat non è configurato o la chiamata fallisce, il sistema usa in automatico le keyword originali con avviso nel riepilogo.
  - **Zero token di decomposizione:** A differenza della modalità "Testo", non c'è decomposizione di paragrafi o verifica Stage 3; le keyword vengono vettorizzate e cercate direttamente.
  - **Parsing flessibile:** Riconosce ed elimina automaticamente marcatori di elenco (`-`, `*`, `+`, `•`, `1.`, `1)`), spazi e punteggiatura finale; deduplica preservando la prima grafia; normalizza il LaTeX inline.
  - **Multi-unità Markdown:** Usa le intestazioni Markdown (`# Unità 1`, `## Sezione 2`) sopra le keyword per generare mazzi filtrati distinti in un unico passaggio batch.
  - 💡 *Calibrazione:* Con la traduzione in inglese o keyword in inglese (es. `chylomicrons`, `LDL receptor`, `PCSK9 inhibitor`), i risultati top raggiungono similarità 0.60–0.74. Soglia keyword predefinita: `0.55`.
- **🔬 3-Stage Hybrid Medical Search (Modalità "Testo"):**
  1. **Stage 1 — LLM Concept Decomposition:** Breaks down dense Italian paragraphs into atomic English USMLE claims & medical keywords (supports **LM Studio** locally and **OpenRouter** / OpenAI-compatible APIs remotely).
  2. **Stage 2 — Dense Embeddings + SQLite FTS5 BM25:** Combines vector cosine similarity with tokenized BM25 keyword ranking.
  3. **Stage 3 — Optional LLM Verification:** Reranks and filters candidate cards to remove false positives.
- **📑 Ghost Batch Mode (Markdown):** Paste a Markdown document with `#` / `##` / `###` headers to automatically generate a separate Filtered Deck for each substantive section (empty parent headers are automatically skipped as decks and used as context breadcrumbs).
- **🛡️ 100% Safe for Your Collection & AnkiHub:**
  - **Zero Note Tag Pollution:** Builds Filtered Decks using native `cid:` queries (`resched = True`), never touching Note tags or triggering unnecessary AnkiHub syncs.
  - **Active Card Protection:** Only unsuspends cards that were suspended prior to the run; cards you are already studying are never accidentally suspended.
  - **1-Click Safe Rollback:** Undo any run from the *Cronologia* tab (with an option to keep cards active if you already reviewed them), or delete just the Filtered Deck once you finish reviewing so kept cards return to their main deck.
- **⚡ Incremental Model-Scoped Indexer:**
  - Supporto per query di ricerca Browser personalizzate con cronologia e calcolo live della copertura.
  - Caches embeddings in a local WAL SQLite database scoped by `provider::model`.
  - Instant commit after every 32-note batch — pause and resume anytime with 0% progress lost.
  - Includes a **Smart Tag Cleaner** (strips `#AK_Step1_v12`, `AnKing_Image`, `AMBOSS` hashes, etc.) and per-Note-Type field selection.
- **🔍 Trova carte simili multi-criterio (`Ctrl+Alt+M` / `Ctrl+Shift+Alt+M`):**
  - **Stessa finestra vs Nuova finestra nel Browser:** Scegli istantaneamente dal menu tasto destro o da scorciatoia se cercare nella finestra corrente (`Ctrl+Alt+M`) oppure aprire una nuova finestra del Browser (`Ctrl+Shift+Alt+M`) preservando la ricerca di partenza. Disponibile anche durante la revisione (`review`).
  - **Fusione intelligente Embedding + Tag + Struttura della frase:**
    - **Embedding semantici** dai vettori indicizzati.
    - **Tag gerarchici (IDF² + filtro DF generico):** trova carte correlate anche tramite tag condivisi o nodi padre di risorsa/argomento, filtrando automaticamente i tag di rumore troppo frequenti senza hardcoding.
    - **Similarità sintattica/strutturale della frase:** individua carte con lo stesso schema espositivo/template (LCS su token e scheletro `<CLOZE>`/`<NUM>`/`<MATH>`, scheletro POS IT/EN, bigrammi e hint dei cloze) anche su note personali non ancora indicizzate con embedding.
  - Sottomenu dedicato per cercare **Solo Embedding**, **Solo Tag** o **Solo Struttura**, colonna `Smart Search: similarità` con breakdown `0.84 (E:0.81 T:0.90)` e pesi personalizzabili in `Impostazioni → Carte simili`.

---

## 📦 Installation

### Option A: Install from AnkiWeb or Release `.ankiaddon`
1. Install via **AnkiWeb** (updates are delivered natively through Anki's built-in add-on manager), or download **`SmartSearch.ankiaddon`** from the [Releases page](https://github.com/atturk/anki-SmartSearch/releases).
2. If installing manually in Anki, go to **Tools → Add-ons → Install from file...** and select `SmartSearch.ankiaddon`.
3. Restart Anki and open **Tools → Smart Search** (`Ctrl+Shift+F` / `Cmd+Shift+F`).

### Option B: Development Symlink
```bash
git clone https://github.com/atturk/anki-SmartSearch.git
ln -s "$(pwd)/anki-SmartSearch/src/ankihub_searcher" "$HOME/Library/Application Support/Anki2/addons21/ankihub_searcher"
```

---

## 🛠️ Building & Versioning

GitHub Actions automatically runs the unit test suite on every push/PR and builds + attaches **`SmartSearch.ankiaddon`** on every version tag (`v*`).

You can also use `scripts/build_addon.py` locally to run the test suite, bump versions, and build `dist/SmartSearch.ankiaddon`:

```bash
# Run tests and build current version -> dist/SmartSearch.ankiaddon
python3 scripts/build_addon.py

# Bump version and build
python3 scripts/build_addon.py --set-version 0.6.2
```
