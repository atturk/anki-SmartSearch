# Changelog

All notable changes to **Smart Search (`anki-SmartSearch`)** are documented in this file.

## [0.7.1] - 2026-12-21

### Fix
- **Fix `near "DO": syntax error` in `Importa / Unisci (.db)...`:** in `SearchDatabase.import_database` (`storage.py`) mancava la clausola `WHERE true` prima di `ON CONFLICT(...) DO UPDATE` dopo `SELECT ... FROM src_db...` sia su `notes_content` sia su `note_embeddings`, causando l'errore di sintassi SQLite durante l'importazione di un database esportato.
- **Unione cache traduzioni e protezioni di sicurezza su export/import:** `import_database` ora unisce anche `keyword_translations_cache` (in modo retrocompatibile se la tabella non è presente in un `.db` esportato da versioni precedenti), esegue `rollback()` prima di `DETACH DATABASE` in caso di errore e impedisce di sovrascrivere o importare il database attivo su sé stesso (`ValueError`).

## [0.7.0] - 2026-12-14

### Novità e Performance
- **Motore vettoriale nativo Apple Accelerate BLAS (`cblas_sgemm` via `ctypes`) + Cache matrice `float32` in RAM:** Anki su macOS esegue Python senza `numpy`; in precedenza ogni ricerca rileggeva 205+ MB da SQLite, decomprimeva tutti i vettori e calcolava i prodotti scalari in Python puro (~2,5–3,4s per concetto). Ora gli embedding vengono mantenuti in un buffer `float32` contiguo in RAM (invalidato automaticamente a ogni modifica DB) e confrontati in un'unica chiamata nativa `cblas_sgemm` su tutti i concetti (oltre ~1.000× più veloce sulla parte locale, es. 85 concetti × 52k note da ~234s a <0,2s), con fallback automatico a `numpy` o puro Python su altri OS.
- **Filtro rapido prima dell'ordinamento:** `compute_similarities_matrix_batch` filtra i candidati sotto soglia ed ordina solo i risultati sopravvissuti.
- **Cache in RAM per `Trova carte simili`:** cache dei metadati `primary_text`/tag (invalidata tramite `(COUNT, MAX(mod))`) e indice invertito DF dei tag (`_TAG_INDEX_CACHE`) per ridurre la ricerca locale da ~7,6s a <0,5s a cache calda.
- **Cache persistente per traduzioni Keyword (`keyword_translations_cache`):** memorizza per modello chat le traduzioni IT→EN già eseguite, evitando chiamate ripetute all'LLM quando si rilanciano ricerche con keyword note (traducendo solo le eventuali keyword nuove).
- **Avanzamento reale della barra durante `[Verifica Indice]`:** la fase FTS5 copre 0–2% e la vettorializzazione avanza progressivamente dal 2% al 15%.

## [0.6.3] - 2026-12-14

### Fix
- **Stop alle re-indicizzazioni inutili dopo sync AnkiHub / AnkiCollab:** in `storage.py` (`classify_notes_for_indexing`) e `indexer.py`, quando cambia il timestamp `note_mod` di una nota ma testo pulito e tag puliti hanno lo stesso `content_hash` (es. modifica di campi media non indicizzati o tag boilerplate filtrati), viene aggiornato solo `note_mod` saltando sia l'aggiornamento FTS sia il ricalcolo degli embedding.
- **Aggiornamento FTS5 1000× più veloce (`rowid = nid`):** `upsert_notes_content_batch` e `import_database` allineano `notes_fts.rowid` a `nid` (con migrazione automatica trasparente `PRAGMA user_version = 2` all'apertura del DB) evitando il full-table scan su `DELETE FROM notes_fts WHERE nid = ?`.
- **Eliminato `Errore: database is locked`:** connessioni SQLite con `timeout=30.0` e `PRAGMA busy_timeout=30000`, `PRAGMA journal_mode=WAL` spostato solo in inizializzazione DB, lock per file DB su scritture e indicizzazioni concorrenti, avviso esplicito in `IndexDialog` se un'indicizzazione è già attiva in background e avanzamento reale della barra durante la fase `[Verifica Indice]`.

## [0.6.2] - 2026-12-04

### Novità e Modifiche
- **Rimozione completa dell'updater GitHub:** eliminati `updater.py`, `test_updater.py` e la voce di menu *"Verifica aggiornamenti"*. Gli aggiornamenti dell'add-on avvengono ora tramite AnkiWeb.
- **Aggiornamento repository e build automatica via GitHub Actions:** aggiornati i riferimenti a `atturk/anki-SmartSearch`; aggiunti i workflow `.github/workflows/ci.yml` e `.github/workflows/release.yml` per eseguire i test e pubblicare nelle release un unico asset `SmartSearch.ankiaddon` (rimossi i pacchetti duplicati e i file binari `.ankiaddon` tracciati nel repository Git).
- **Pulizia di test e documentazione:** generalizzato `tests/test_live_ankiconnect.py` (rimossi porta/ID locali hardcodati), sostituito il placeholder di test tipo API key e ripuliti riferimenti ambientali/personali nella documentazione.

## [0.6.1] - 2026-11-23

### Novità
- **Ricerche non bloccanti in background (attiva di default):** sia la ricerca principale per query/keywords (`SearchDialog`) sia `Trova carte simili` (dal Browser e dalla revisione) girano ora in background senza bloccare l'interfaccia di Anki, permettendo di continuare a studiare o navigare mentre l'add-on esegue chiamate LLM, embedding e calcoli di similarità. Al termine viene aperto automaticamente il Browser con i risultati oppure mostrato un popup riepilogativo esplicito se vengono trovate `0` note (o il dialog di riepilogo in modalità mazzo filtrato).
- **Opzione in Impostazioni (`Ricerca`):** aggiunta la spunta *"Esegui le ricerche in background (non bloccante)"* (`run_search_in_background`, attiva di default) per poter disattivare il funzionamento in background e tornare alla barra di avanzamento bloccante se preferito.
- **File di log di debug dedicato (`smart_search.log`):** aggiunto un logger rotante thread-safe in `user_files/smart_search.log` (max 2 MB × 3 file) accessibile dalla tab `Interfaccia` delle Impostazioni con **Visualizza log…** (dialog integrato con *Aggiorna*, *Copia*, *Svuota log*), **Apri file di log** e **Svuota log**. Registra richieste/risposte HTTP API, embedding, indicizzazione, ricerche e timing senza mai salvare `api_key` o header `Authorization`.

### Fix
- Migliorata la gestione di finestre Browser chiuse o ricreate durante l'attesa di una ricerca in background (`browser_windows._is_alive` e guardie su `parent` eliminato).

## [0.6.0] - 2026-11-23

### Novità
- **QoL nel Browser — Ricerca nella stessa finestra vs Nuova finestra:**
  - Nel menu `Smart Search` del Browser e nel menu tasto destro sulle righe della tabella sono ora disponibili direttamente entrambe le opzioni:
    - **Trova carte simili (stessa finestra)** con scorciatoia `Ctrl+Alt+M` (`Cmd+Opt+M` su Mac) per sostituire la ricerca nella finestra Browser corrente senza moltiplicare le finestre.
    - **Trova carte simili (nuova finestra)** con scorciatoia `Ctrl+Shift+Alt+M` (`Cmd+Shift+Opt+M` su Mac) per aprire una nuova finestra nativa del Browser preservando selezione e query di partenza.
  - Nuovo sottomenu **Trova carte simili per criterio** (sia nel menu Browser che nel menu contestuale) per lanciare ricerche dedicate: *Solo Embedding*, *Solo Tag*, *Solo Struttura della frase* (ciascuna in stessa finestra o nuova finestra).
- **Ricerca intelligente tramite Tag (`Solo Tag` e modalità Combinata):**
  - Calcola la similarità sui tag gerarchici delle note con pesatura statistica **$\text{IDF}^2$** (match esatto su tag foglia + match attenuato sul nodo padre di livello superiore per recuperare carte "cugine" nella stessa sezione di risorsa/capitolo).
  - **Filtro automatico e generico del rumore tramite Document Frequency ($\text{DF}$):** tag generici o di manutenzione troppo diffusi nella collezione vengono scartati statisticamente in base alla soglia `similar_tag_max_df` (default `250`, con scala dinamica anche su mazzi piccoli), senza alcuna regola o nome di tag hardcodato.
- **Ricerca tramite similarità sintattica/strutturale della frase (`Solo Struttura` e modalità Combinata):**
  - Confronta lo scheletro sintattico-lessicale del **campo primario della nota** (escludendo `Extra`, media e campi ID nascosti) tramite una metrica composita senza dipendenze esterne: Word/Skeleton **ROUGE-L (LCS)** su token e scheletri con `<CLOZE>`, `<MATH>` e `<NUM>` mascherati, allineamento su scheletro **POS closed-class (IT/EN)**, **n-grammi di template**, prefisso iniziale e hint dei cloze.
  - Ideale per recuperare serie di carte con struttura parallela (es. *"Nello shock cardiogeno, il meccanismo centrale è..."* ↔ *"Nello shock ipovolemico, il meccanismo centrale è..."*, oppure domande parallele di Bioimmagini/Clinica) anche quando hanno argomenti o tag differenti.
- **Fusione sinergica multi-criterio e supporto a carte non ancora indicizzate:**
  - La modalità **Combinata** fonde Embedding semantici, Tag e Struttura della frase con formula sinergica (*Best-Criterion Anchor + Multi-Criterion Boost*).
  - Le ricerche per **Tag**, **Struttura** e **Combinata** leggono direttamente le note dalla collezione Anki e funzionano subito anche su carte personali appena create che non possiedono ancora un vettore embedding in `smart_search.db`.
- **Impostazioni e Colonna Browser:**
  - Nuova sezione **Criteri di Similarità (Combinata)** in `Impostazioni → Carte simili` per attivare/disattivare i singoli criteri, regolarne i pesi (`0.55` Embedding / `0.25` Tag / `0.20` Struttura) e configurare `similar_tag_max_df`.
  - La colonna `Smart Search: similarità` nel Browser mostra ora anche il breakdown dei criteri attivi (es. `0.84 (E:0.81 T:0.90)`).

---

## [0.5.3] - 2026-11-12

### Novità
- **Nuova finestra del Browser per "Trova carte simili" e risultati:** L'azione "Trova carte simili" dal Browser e dalla revisione, così come l'apertura dei risultati della ricerca senza mazzo filtrato, aprono una nuova finestra del Browser nativo di Anki se ne esiste già una aperta, preservando la ricerca e la selezione della finestra di partenza. Chiusura ordinata di tutte le finestre extra prima della sincronizzazione o del cambio profilo, con compatibilità garantita anche in presenza dell'addon "Opening the same window multiple time".

---

## [0.5.2] - 2026-11-10

### Novità
- **Ricerca senza mazzo filtrato (predefinita):** nel pannello di ricerca la spunta "Rimuovi la sospensione e crea il mazzo filtrato" è disattivata di default. Senza spunta la ricerca (Keyword o Testo) non tocca la collezione: il pannello si chiude e si apre il Browser con le carte trovate, nel loro stato originale, ordinate per pertinenza. Con la spunta attiva il flusso è quello di prima (riattivazione, mazzo filtrato, riepilogo, cronologia e annullamento).

---

## [0.5.1] - 2026-11-10

### Novità
- **Campo query nella finestra Indicizzazione:** Possibilità di specificare direttamente la query del Browser Anki da indicizzare con cronologia delle query precedenti, aggiornamento in tempo reale della copertura delle note mentre si digita (timer 250 ms) e validazione automatica della sintassi.
- **"Trova carte simili" durante la revisione:** L'azione "Trova carte simili" (`Ctrl+Alt+M`) è ora attiva e utilizzabile anche dalla finestra principale di Anki durante lo studio delle carte (`review`), aprendo direttamente il Browser ordinato per similarità decrescente rispetto alla nota della carta corrente.
- **Chiusura del pannello di ricerca prima del riepilogo:** La finestra di ricerca si chiude automaticamente prima di mostrare il riepilogo finale, garantendo fluidità e stabilità nell'apertura del Browser e permettendo a "Riprova più stretto" di riaprire una sessione pulita.
- **Uniformazione nomi di menu:** Aggiornate le voci del menu "Smart Search" in "Cronologia" e "Indicizzazione".

---

## [0.5.0] - 2026-11-09

### Novità
- **Modalità "Keyword" (lite):** Nuova modalità di ricerca veloce focalizzata sulle keyword. Inserisci direttamente le parole chiave mediche da cercare, una per riga. Il dialogo di ricerca si apre ora sempre sulla scheda "Keyword" come predefinita.
- **Traduzione contestuale delle keyword con LLM:** Se il modello chat è configurato e l'opzione è attiva (`keyword_translate: true`, default), le keyword vengono tradotte automaticamente nei termini medici inglesi standard usati su USMLE/AnKing con un'unica chiamata chat per ricerca. Le keyword sono raggruppate per titolo di unità per disambiguare le sigle dal contesto (es. "PCR" = proteina C reattiva). Durante la traduzione, un cronometro mostra il tempo trascorso; in caso di errore o assenza del modello chat, il sistema usa direttamente le keyword originali riportando un avviso nel riepilogo finale ("Traduzione non riuscita: keyword usate senza traduzione.").
- **Pannello di ricerca con due schede ("Keyword" e "Testo"):** Il dialogo principale offre due schede: "Keyword" (aperta di default ad ogni avvio) e "Testo" (ricerca estesa con decomposizione completa tramite LLM). La modalità utilizzata viene registrata per "Riprova più stretto".
- **Parsing intelligente delle keyword:** Rimozione automatica dei marcatori di elenco (`-`, `*`, `+`, `•`, `1.`, `1)`), spazi, virgole e punti e virgola finali, deduplicazione case-insensitive con ordine e grafia originale preservati, e normalizzazione automatica dei simboli e caratteri greci LaTeX inline.
- **Supporto multi-unità Markdown in modalità Keyword:** È possibile strutturare le keyword con intestazioni Markdown (`# Unità 1`, `## Sottounità 2`) per generare batch di mazzi filtrati separati per ciascuna sezione, scartando automaticamente le sezioni prive di keyword.
- **Soglia keyword calibrata (default 0.55):** Nuova impostazione `keyword_min_similarity` (default 0.55, adatta sia a keyword inglesi che a keyword tradotte con punteggi top 0.60–0.74; configurabile con `QDoubleSpinBox` 0.30–0.90 nella scheda "Ricerca" delle Impostazioni), separata dalla sensibilità della modalità Testo. Nuova checkbox "Traduci keyword in inglese". L'anteprima sull'ultima ricerca adotta automaticamente la soglia keyword per ricerche eseguite tramite keyword. Migrazione automatica a `config_version = 5`.
- **Riepilogo e copertura specifici:** Conteggio trasparente con etichetta "Copertura keyword" sia nel riepilogo finale che nella finestra dettagliata di copertura quando si cercano keyword.
- **Correzioni a "Riprova più stretto":** Risolti bug su `self.profile` e `self.txt_deck_name`. "Riprova più stretto" mantiene ora la modalità della ricerca precedente (Keyword o Testo), calcola la soglia partendo da quella della modalità + 0.03 e preserva la sorgente `source` ("keyword" o "llm") dei concetti precomputati.

---

## [0.4.0] - 2026-11-09

### Novità
- **Prompt Stage 1 atomico con citazione (`quote_it`):** Estrazione di un concetto distinto per ciascuna specifica entità medica (malattia, meccanismo, molecola, farmaco, segno clinico, valore numerico/soglia), con divieto di accorpamenti e ancoraggio testuale esplicito tramite il campo `quote_it` visualizzato nella finestra dei dettagli di copertura.
- **Budget token e schema JSON configurabile:** `chat_max_tokens` elevato a 16.384 token di default (usato anche in Stage 3) per supportare modelli con catene di ragionamento estese; nuova opzione `chat_use_json_schema` (default false) con fallback automatico senza schema se il modello restituisce 0 concetti con schema attivo.
- **Selezione focalizzata e calibrazione pesi (migrazione v4):** Punteggio basato interamente sulla similarità semantica densa (`hybrid_dense_weight: 1.0`, con salto a tempo zero della ricerca lessicale FTS), soglia minima 0.60 (sensibilità default 0.5), finestra relativa 0.05 (`relative_score_window`) e massimo 10 note per concetto (`max_notes_per_concept`). Query di embedding ottimizzata con la prima frase del claim concatenata alle parole chiave. Migrazione automatica effettiva della configurazione a `config_version = 4`.
- **Istruzione per query degli embedding:** Supporto all'opzione `embed_query_instruction` per guidare i modelli asimmetrici (come `qwen3-embedding`), applicata in modo trasparente solo alle query di ricerca e non all'indicizzazione delle note.
- **Scritture sicure sul thread principale con Undo di Anki:** Spostamento di tutte le scritture alla collezione (riattivazione carte, creazione/ricostruzione mazzi filtrati, cancellazione e rollback) sul main thread tramite `CollectionOp` con punto di ripristino nativo "Smart Search", preservando la massima reattività dell'interfaccia.
- **Risoluzione note condivise tra unità (Batch):** Assegnazione ottimale di ogni carta contesa all'unità didattica con il punteggio di similarità più alto, con registrazione della condivisione (`shared_with`) nella copertura delle altre unità.
- **Isolamento cronologia per profilo Anki:** Associazione di ogni run al profilo utente aperto (`mw.pm.name`), con filtraggio della cronologia e protezione dal rollback accidentale di ricerche create in profili differenti.
- **Riepilogo e copertura onesti:** Calcolo rigoroso della percentuale di copertura basato unicamente sui concetti coperti al 100% (con conteggio separato per parziali e scoperti), ed evidenziazione immediata in testa al riepilogo di eventuali unità con errori Stage 1.
- **Impostazioni a schede con scroll:** Riorganizzazione completa della finestra impostazioni in 5 schede scrollabili (`QTabWidget` con `QScrollArea`): "Ricerca", "Carte simili", "Modelli", "Indice", "Interfaccia", con dimensione iniziale compatta (≤ 800 px di altezza).
- **Impostazioni "Selezione carte" con anteprima a costo zero:** Slider continuo per la soglia minima effettiva (0.50 - 0.70 da "Ampio" a "Preciso"), configurazione di `max_notes_per_concept`, `relative_score_window`, `max_cards_per_unit` e switch ricerca FTS5; pulsante "Anteprima sull'ultima ricerca" per ricalcolare istantaneamente lo Stage 2 sui concetti salvati senza chiamate LLM né scritture sul database.
- **Annulla creazione e Riprova più stretto:** Nuovi pulsanti nel popup di riepilogo: "Annulla creazione" per il rollback atomico di tutte le unità del batch in un'unica CollectionOp di Anki (preservando le carte studiate), e "Riprova più stretto" per rilanciare la ricerca con soglia più selettiva (+0.03) e cap note ridotto di un terzo riusando i concetti già estratti a zero token di chat. Identificatore `search_id` comune per correlare tutti i run del batch.
- **Menu unificato (Finestra principale e Browser):** Stesso menu "Smart Search" con identico ordine di voci nella finestra principale di Anki e nel Browser: "Nuova ricerca…", "Cerca con la query corrente…", "Trova carte simili", separatore, "Cronologia & rollback", "Indice", "Impostazioni", con disabilitazione automatica delle voci dipendenti dal browser se usate fuori da esso o in assenza di selezione. Nuova opzione `menu_location` ("tools" di default sotto Strumenti, o "menubar" nella barra principale stile AnkiHub).
- **Browser, Carte simili e colonna similarità:** Colonna personalizzata "Smart Search: similarità" nel Browser di Anki con azione "Trova carte simili" (`Ctrl+Alt+M`) nel menu e nel menu contestuale delle righe. Ambito predefinito `similar_scope: "all"`.
- **Ordinamento nativo per carte simili nel Browser:** Utilizzo degli hook nativi `browser_will_search` e `browser_did_search` di Anki per ordinare i risultati della ricerca per similarità decrescente direttamente nella tabella del Browser (supporta sia la modalità Note che la modalità Carte con mappatura SQL ottimizzata), disattivando l'ordinamento predefinito del backend per quella query senza interferire con i successivi clic dell'utente sulle intestazioni delle colonne. Rimosso il pannello separato ridondante.
- **Avanzamento esplicito:** la barra avanza a blocchi per ogni unità (invio richiesta, risposta ricevuta, ricerca vettoriale, creazione mazzo) con messaggi che indicano modello e host; durante l'attesa della risposta dell'IA la barra resta ferma e un cronometro nel messaggio mostra i secondi trascorsi.
- **Funzionamento completo senza NumPy:** Ricerca per similarità vettoriale, media normalizzata e recupero ibrido implementati con percorsi matematici in puro Python standard library, garantendo compatibilità universale anche in assenza di NumPy nell'ambiente Python di Anki.

### Correzioni
- **Apertura ricerca dal menu:** Risolto l'errore `AttributeError 'bool' object has no attribute 'strip'` scatenato dal parametro booleano `checked` di Qt su `QAction.triggered`.
- **Preservazione query salvata:** Apertura del dialogo di ricerca da "Cerca con la query corrente…" non sovrascrive più la query di default di Smart Search fino all'effettiva conferma dell'utente.
- **Scorciatoia sicura per carte simili:** Assegnata la scorciatoia `Ctrl+Alt+M` evitando conflitti con le scorciatoie native del Browser Anki (`Ctrl+Shift+S` Riposiziona, `Ctrl+Alt+S` Inverti selezione).
- **Robustezza Stage 1, Troncamento & Escape LaTeX in JSON:** Normalizzazione del LaTeX inline prima dell'invio e riparazione automatica degli escape non validi o comandi greci/LaTeX (es. `\beta`, `\nu`, `\theta`) sia prima che dopo il parsing JSON, eliminando i fallback silenziosi a 0 carte. Diagnosi esplicita dell'esaurimento del budget token (`finish_reason == 'length'`) con invito ad aumentare `chat_max_tokens`.
- **FTS5 con keyword composite e trattini:** Gestione corretta dei token con trattino (es. `IL-1`, `TNF-alpha`, `heparin-induced`) come frasi quotate per evitare errori di sintassi SQLite FTS5, con scarto delle stopword (italiano/inglese) e opzione per escludere keyword italiane su mazzi inglesi.
- **Verifica Stage 3:** Invio del testo completo dell'unità e di `quote_it` al verificatore LLM, con scarto integrale del batch quando il modello restituisce una lista vuota valida.
- **Rollback basato su `revlog`:** Riconoscimento delle carte ripassate tramite timestamp di revisione (`revlog.id >= created_at * 1000`) invece del generico contatore `reps > 0`, e prevenzione del riuso/sovrascrittura di mazzi filtrati appartenenti a ricerche attive.

---

## [0.3.0] - 2026-11-08

### Added
- **Browser-Style Search Query Bar with History & Live Counter (`SearchDialog`):**
  - Replaced the deck checkbox tree with an editable `QComboBox` supporting full Anki Browser query syntax (e.g. `"deck:AnKing Step Deck"`, `"deck:AnKing Step Deck" OR "deck:Mastering Radiology"`, tag filters, etc.).
  - Automatically saves and restores the last used query and maintains a dropdown history of the last 20 queries.
  - Live debounced counter below the query bar displays the exact number of matching cards, notes, and active-model indexing coverage percentage (`Carte: X (Y note) — Indicizzate: Z%`).
- **Automatic Child Filtered Deck under Single Source Deck:**
  - When the search query targets a single source deck (or subdecks of a single parent deck, e.g. `"deck:AnKing Step Deck"`), the created Filtered Deck is automatically placed as a child subdeck of that deck (`AnKing Step Deck::Nome Mazzo Filtrato`).
- **Per-Claim Concept Coverage & `"Dettagli copertura"` Dialog:**
  - Computes zero-overhead coverage metrics for every LLM-extracted key point (`Coperto`, `Parziale`, `Scoperto`), showing overall coverage in the post-search summary popup (`Copertura punti chiave: X / Y (Z%) — K scoperti`).
  - Added `"Dettagli copertura"` button in both the post-search summary popup and the `Cronologia` window to inspect every claim, its matched note count, max similarity score, closest card preview, and a 1-click `"Copia punti scoperti / parziali"` button to create new flashcards for uncovered lecture material.

---

## [0.2.1] - 2026-11-08

### Fixed
- **Deck Tree Hierarchy & Protobuf Compatibility (`SearchDialog`):**
  - Fixed `RecursionError` during initial bottom-up tri-state checkbox computation (`_sync_subtree_check_state_bottom_up` vs `_update_ancestors_check_state`).
  - Fixed `AttributeError` when filtering dynamic decks on Anki 24+/26+ `DeckNameId` protobuf objects.

---

## [0.2.0] - 2026-11-08

### Added
- **Rebranding to "Smart Search":** Renamed add-on across menus, window titles, and `manifest.json`, removing legacy "AnkiHub" references while automatically migrating existing databases (`ankihub_searcher.db` -> `smart_search.db`) without data loss.
- **`Tools -> Smart Search` Submenu Architecture:**
  - `Cerca...` (`Ctrl+Shift+F` / `⇧⌘F`)
  - `Cronologia`
  - `Indicizzazione`
  - `Impostazioni`
  - `Verifica aggiornamenti`
- **Minimal, Native-Styled UI Redesign (4 Independent Dialogs):**
  - **Compact `SearchDialog` (`520x460`):** Features a collapsible hierarchical `QTreeWidget` showing parent decks collapsed by default (`▸`) with tri-state checkbox propagation to subdecks, optional base deck name input, lecture text box, and native `"Annulla"` / `"Cerca"` buttons.
  - **Auto-Close & Direct `"Browser"` Button:** Automatically closes the search window upon completion and shows a summary dialog with `"OK"` and `"Browser"` buttons (`Browser` opens Anki's Card Browser filtered directly to the newly created deck).
  - **Dedicated `HistoryDialog`, `IndexDialog`, and `SettingsDialog`:** Clean, emoji-free native Qt layouts.
- **GitHub Auto-Updater (`Verifica aggiornamenti`):**
  - Queries `https://api.github.com/repos/atturk/AnkiSmartSearch/releases/latest`, displays release notes, and downloads/installs `.ankiaddon` updates directly inside Anki while strictly preserving `user_files/` (local SQLite embeddings database) and `meta.json` (user settings).

---

## [0.1.1] - 2026-11-08

### Added
- **Already-Active Cards Counter & Report (Default ON):** Every search run now reports both **newly unsuspended cards** and **correlated cards that were already active (unsuspended)** in your collection — including a dedicated notification when 100% of relevant cards for a lecture are already active in your study queue, plus a new `"Già Attive"` column in the *Cronologia & Rollback* table.
- **Top-K Slot Protection for New Cards:** Already-active cards no longer consume `top_k_per_concept` or `max_cards_per_unit` slots from suspended cards when *"Inserisci nel mazzo filtrato anche le carte già attive"* is unchecked.
- **1-Click Multi-Mac Database Merger (`📥 Importa / Unisci Indice da altro .db...`):** Merge `notes_content` and `note_embeddings` across different machines/models (e.g., combining OpenAI embeddings from MacBook Air with Qwen3 embeddings from MacBook Pro) directly from the *Gestione Indice* tab.

### Performance
- **Ultra-Fast Pre-Search Incremental Check (`0.02s`):** `DeckIndexer` now compares `notes.mod` timestamps against stored metadata before running HTML/Cloze/Tag regex cleaning, cutting pre-search verification on 28,600+ notes from ~2.5s down to ~20ms while still automatically re-indexing and re-embedding any note modified by the user or AnkiHub.

---

## [0.1.0] - 2026-11-08

### Added
- **Multi-Stage AI Hybrid Search Pipeline**:
  - **Stage 1 (Cross-Lingual Concept Decomposition):** Decomposes Italian lecture transcripts/notes into atomic USMLE/AnKing-grade English claims and medical keywords via local LLMs (**LM Studio**) or cloud APIs (**OpenRouter** / OpenAI-compatible).
  - **Stage 2 (Hybrid Dense + Lexical FTS5 BM25 Retrieval):** Combines model-scoped dense cosine similarity with SQLite FTS5 BM25 keyword search and multi-concept hit boosting.
  - **Stage 3 (Optional LLM Verification):** Filters candidate flashcards via LLM verification to eliminate false positives.
- **Markdown Batch Mode:** Automatically splits multi-section Markdown notes (`#`, `##`, `###`) into separate Filtered Decks while ignoring empty parent headers and preserving breadcrumb context. Supports both `Base - Unit` (Option A) and subdeck `Base::Unit` (Option B) naming styles.
- **Safe Card Unsuspension & `cid:` Filtered Deck Engine:**
  - Unsuspends only cards that were previously suspended (`queue == -1`).
  - Excludes already-active cards from Filtered Decks by default (configurable).
  - Uses pure `cid:` search queries (`resched = True`) with zero temporary note tags (preventing AnkiHub / AnkiWeb conflicts) and normal-deck collision protection.
- **Run History & Safe Rollback ("Review Limbo" Workflow):**
  - Tracks exact `newly_unsuspended_cids` per run.
  - Supports 1-click Rollback with optional protection for cards already reviewed (`keep_reviewed`).
  - Includes a shortcut to delete only the Filtered Deck while keeping unsuspended cards active in their home decks.
- **Incremental Model-Scoped Vector Indexer:**
  - Instant-commit batch indexing (32 notes/batch) with Pause/Resume support.
  - Per-Note-Type customizable field indexing and Smart Tag Cleaner for AnKing v12 / Mastering Radiology boilerplate removal.
