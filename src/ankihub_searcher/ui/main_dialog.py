"""PyQt6 dialogs for Smart Search.

Provides 4 minimal, native-styled standalone dialogs:
1. SearchDialog (compact main search window with hierarchical deck tree and Browser integration)
2. HistoryDialog (run history, safe undo, and delete-deck-only shortcut)
3. IndexDialog (model vector status, incremental indexer, and DB export/import)
4. SettingsDialog (search parameters, LLM/embedding providers, and field indexing)

Alias AnkiHubSearcherDialog = SearchDialog is preserved for backwards compatibility.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Set

try:
    from aqt import mw  # type: ignore
    from aqt.qt import (  # type: ignore
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDoubleSpinBox,
        QFileDialog,
        QGroupBox,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QListWidget,
        QListWidgetItem,
        QMessageBox,
        QPlainTextEdit,
        QProgressBar,
        QPushButton,
        QScrollArea,
        QSlider,
        QSpinBox,
        QTableWidget,
        QTableWidgetItem,
        QTabWidget,
        QTimer,
        QTreeWidget,
        QTreeWidgetItem,
        Qt,
        QVBoxLayout,
        QWidget,
    )
except ImportError:
    try:
        from PyQt6.QtCore import Qt, QTimer  # type: ignore
        from PyQt6.QtWidgets import (  # type: ignore
            QApplication,
            QCheckBox,
            QComboBox,
            QDialog,
            QDoubleSpinBox,
            QFileDialog,
            QGroupBox,
            QHBoxLayout,
            QHeaderView,
            QLabel,
            QLineEdit,
            QListWidget,
            QListWidgetItem,
            QMessageBox,
            QPlainTextEdit,
            QProgressBar,
            QPushButton,
            QScrollArea,
            QSlider,
            QSpinBox,
            QTableWidget,
            QTableWidgetItem,
            QTabWidget,
            QTreeWidget,
            QTreeWidgetItem,
            QVBoxLayout,
            QWidget,
        )

        mw = None
    except ImportError:
        # Running headless
        class _HeadlessMeta(type):
            def __getattr__(cls, name):
                return _HeadlessWidget()

        class _HeadlessWidget(metaclass=_HeadlessMeta):
            Accepted = 1
            Rejected = 0

            def __init__(self, *args, **kwargs):
                self._val = 0.0
                self._idx = 0
                self._text = ""
                self._placeholder = ""
                self._checked = False
                self._enabled = True
                self._line_edit = None
                self._done_code = None

            def done(self, code):
                self._done_code = code

            def accept(self):
                self.done(1)

            def reject(self):
                self.done(0)

            @classmethod
            def singleShot(cls, msec, fn):
                fn()

            def setValue(self, val):
                self._val = val

            def value(self):
                return self._val if self._val is not None else 0.0

            def setCurrentIndex(self, idx):
                self._idx = idx

            def currentIndex(self):
                return self._idx

            def toPlainText(self):
                return self._text

            def setPlainText(self, text):
                self._text = text

            def isChecked(self):
                return self._checked

            def setChecked(self, val):
                self._checked = bool(val)

            def setEnabled(self, val):
                self._enabled = bool(val)

            def isEnabled(self):
                return self._enabled

            def text(self):
                return self._text

            def setText(self, val):
                self._text = val

            def currentText(self):
                return self._text

            def setCurrentText(self, val):
                self._text = val

            def currentData(self):
                return ""

            def lineEdit(self):
                if self._line_edit is None:
                    self._line_edit = _HeadlessWidget()
                return self._line_edit

            def setPlaceholderText(self, text):
                self._placeholder = text

            def placeholderText(self):
                return self._placeholder

            def __getattr__(self, name):
                return _HeadlessWidget()

            def __call__(self, *args, **kwargs):
                return _HeadlessWidget()

        QApplication = _HeadlessWidget  # type: ignore
        QCheckBox = _HeadlessWidget  # type: ignore
        QComboBox = _HeadlessWidget  # type: ignore
        QDialog = _HeadlessWidget  # type: ignore
        QDoubleSpinBox = _HeadlessWidget  # type: ignore
        QFileDialog = _HeadlessWidget  # type: ignore
        QGroupBox = _HeadlessWidget  # type: ignore
        QHBoxLayout = _HeadlessWidget  # type: ignore
        QHeaderView = _HeadlessWidget  # type: ignore
        QLabel = _HeadlessWidget  # type: ignore
        QLineEdit = _HeadlessWidget  # type: ignore
        QListWidget = _HeadlessWidget  # type: ignore
        QListWidgetItem = _HeadlessWidget  # type: ignore
        QMessageBox = _HeadlessWidget  # type: ignore
        QPlainTextEdit = _HeadlessWidget  # type: ignore
        QProgressBar = _HeadlessWidget  # type: ignore
        QPushButton = _HeadlessWidget  # type: ignore
        QScrollArea = _HeadlessWidget  # type: ignore
        QSlider = _HeadlessWidget  # type: ignore
        QSpinBox = _HeadlessWidget  # type: ignore
        QTableWidget = _HeadlessWidget  # type: ignore
        QTableWidgetItem = _HeadlessWidget  # type: ignore
        QTabWidget = _HeadlessWidget  # type: ignore
        QTreeWidget = _HeadlessWidget  # type: ignore
        QTreeWidgetItem = _HeadlessWidget  # type: ignore
        QVBoxLayout = _HeadlessWidget  # type: ignore
        QWidget = _HeadlessWidget  # type: ignore
        Qt = _HeadlessWidget  # type: ignore
        QTimer = _HeadlessWidget  # type: ignore
        mw = None


from ..ai_client import OpenAICompatibleClient
from ..config_manager import ConfigManager
from ..debug_log import (
    clear_log_file,
    get_log_file_path,
    get_log_file_size_bytes,
    log_error,
    log_info,
    read_log_text,
)
from ..deck_ops import (
    _get_op_changes,
    delete_filtered_deck_only,
    delete_filtered_deck_only_op,
    resolve_notes_to_cards,
    rollback_search_batch_op,
)
from ..indexer import DeckIndexer, collect_presearch_data, is_indexing_active
from ..search_pipeline import ExtractedConcept, SmartSearchPipeline
from ..storage import SearchDatabase
from ..text_utils import parse_markdown_units
from .worker import IndexWorker, RollbackWorker, SearchBatchWorker

CURRENT_VERSION = "0.7.0"

# Strong references to active background SearchBatchWorker instances so they are not
# garbage-collected after SearchDialog closes.
_active_background_searches: List[SearchBatchWorker] = []


def _show_nonblocking_tooltip(msg: str, parent: Optional[Any] = None) -> None:
    """Shows a non-blocking Anki tooltip when available, otherwise logs to debug log."""
    try:
        from aqt.utils import tooltip  # type: ignore

        tooltip(msg, parent=parent or mw)
        return
    except Exception:
        pass
    log_info("ui", f"Tooltip: {msg}")


def handle_browse_only_results(res: Dict[str, Any], parent: Optional[Any] = None) -> None:
    """Handles completion of a search-only run (both background and modal paths)."""
    matched = res.get("matched", []) or []
    unit_errors = res.get("unit_errors", []) or []
    warning = res.get("warning", "")
    target_parent = parent if parent is not None else (mw if mw else None)

    if not matched:
        if unit_errors:
            lines = "\n".join(f"• {e['unit_title']}: {e['error']}" for e in unit_errors)
            QMessageBox.warning(target_parent, "Ricerca non riuscita", lines)
        else:
            QMessageBox.information(
                target_parent,
                "Smart Search — Nessuna carta trovata",
                "Ricerca completata: sono state trovate 0 note.",
            )
        return

    msg = f"Trovate {len(matched)} note"
    if unit_errors:
        msg += f" — {len(unit_errors)} unità con errori"
    if warning:
        msg += f" — {warning}"
    QTimer.singleShot(0, lambda: open_browser_with_results(matched, msg))


def launch_background_search(worker: SearchBatchWorker, context: Dict[str, Any]) -> None:
    """Registers and starts a SearchBatchWorker detached from SearchDialog."""
    _active_background_searches.append(worker)
    log_info("ui", f"Launched background SearchBatchWorker (active={len(_active_background_searches)})")

    def _cleanup_worker() -> None:
        try:
            if worker in _active_background_searches:
                _active_background_searches.remove(worker)
        except Exception:
            pass
        if hasattr(worker, "deleteLater"):
            try:
                worker.deleteLater()
            except Exception:
                pass

    def _on_bg_finished(res: Dict[str, Any]) -> None:
        _cleanup_worker()
        if mw is not None and getattr(mw, "col", None) is None:
            log_info("ui", "Discarding background search result because collection is closed.")
            return
        status = res.get("status", "done")
        if status == "cancelled":
            log_info("ui", "Background search cancelled.")
            return
        if res.get("browse_only"):
            QTimer.singleShot(0, lambda: handle_browse_only_results(res, parent=mw if mw else None))
        else:
            QTimer.singleShot(0, lambda: show_search_summary(res, context))

    def _on_bg_error(err_msg: str) -> None:
        _cleanup_worker()
        log_error("ui", f"Background search error: {err_msg}")
        if mw is not None and getattr(mw, "col", None) is None:
            return
        target_parent = mw if mw else None
        QTimer.singleShot(
            0,
            lambda: QMessageBox.critical(
                target_parent,
                "Errore Ricerca",
                f"Si è verificato un errore durante la ricerca:\n\n{err_msg}",
            ),
        )

    worker.finished_sig.connect(_on_bg_finished)
    worker.error_sig.connect(_on_bg_error)
    worker.start()


def cancel_all_background_searches(*_args: Any, **_kwargs: Any) -> None:
    """Requests cancellation of any active background search workers on profile close."""
    for worker in list(_active_background_searches):
        try:
            worker.cancel()
        except Exception:
            pass


def compute_coverage_stats(coverage_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Computes honest coverage metrics:
    - 'covered', 'partial', and 'uncovered' counted separately.
    - Percentage counts ONLY fully covered concepts.
    """
    total = len(coverage_items)
    covered = sum(1 for c in coverage_items if c.get("status") == "covered")
    partial = sum(1 for c in coverage_items if c.get("status") == "partial")
    uncovered = sum(1 for c in coverage_items if c.get("status") == "uncovered")
    pct = int(round((covered / total) * 100)) if total > 0 else 0
    is_kw = any(c.get("source") == "keyword" for c in coverage_items)
    title = "Copertura keyword" if is_kw else "Copertura concetti"
    return {
        "total": total,
        "covered": covered,
        "partial": partial,
        "uncovered": uncovered,
        "pct": pct,
        "summary_label": (
            f"{title}: {covered} / {total} ({pct}%)  —  "
            f"Coperti: {covered}  |  Parziali: {partial}  |  Scoperti: {uncovered}"
        ),
        "history_str": f"{covered}/{total} ({pct}%)" if total > 0 else "-",
    }


def _get_current_profile_name() -> str:
    """Returns the current profile name from Anki if available, or empty string."""
    try:
        from aqt import mw
        if mw and hasattr(mw, "pm") and hasattr(mw.pm, "name"):
            return str(mw.pm.name or "")
    except Exception:
        pass
    return ""


# =====================================================================
# 1. SEARCH DIALOG (Compact Main Window)
# =====================================================================

class CoverageDetailDialog(QDialog):
    """Minimal dialog displaying per-concept coverage details and uncovered claims."""

    def __init__(
        self,
        coverage_items: List[Dict[str, Any]],
        title_context: str = "",
        created_deck_names: Optional[List[str]] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self.coverage_items = list(coverage_items or [])
        self.created_deck_names = list(created_deck_names or [])

        win_title = "Smart Search — Dettagli Copertura"
        if title_context:
            win_title += f" ({title_context})"
        self.setWindowTitle(win_title)
        self.resize(800, 480)

        # Sort: uncovered first, then partial, then covered (and ascending by score)
        status_order = {"uncovered": 0, "partial": 1, "covered": 2}
        self.sorted_items = sorted(
            self.coverage_items,
            key=lambda x: (status_order.get(str(x.get("status", "uncovered")), 0), float(x.get("best_score", 0.0))),
        )

        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        stats = compute_coverage_stats(self.sorted_items)
        summary_lbl = QLabel(stats["summary_label"])
        layout.addWidget(summary_lbl)

        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(
            ["Stato", "Concetto (IT)", "Citazione testo", "Claim USMLE (EN)", "Carte / Score"]
        )
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setRowCount(len(self.sorted_items))

        status_labels = {
            "uncovered": "Scoperto (0)",
            "partial": "Parziale",
            "covered": "Coperto",
        }

        for r_idx, item in enumerate(self.sorted_items):
            st_raw = str(item.get("status", "uncovered"))
            st_text = status_labels.get(st_raw, st_raw)
            if item.get("shared_with"):
                st_text += f" (con {item['shared_with']})"
            topic_it = str(item.get("topic_it", ""))
            quote_it = str(item.get("quote_it", ""))
            claim_en = str(item.get("claim_en", ""))
            notes_cnt = int(item.get("matched_notes_count", 0))
            best_score = float(item.get("best_score", 0.0))

            self.table.setItem(r_idx, 0, QTableWidgetItem(st_text))
            self.table.setItem(r_idx, 1, QTableWidgetItem(topic_it))
            self.table.setItem(r_idx, 2, QTableWidgetItem(quote_it))
            self.table.setItem(r_idx, 3, QTableWidgetItem(claim_en))
            self.table.setItem(r_idx, 4, QTableWidgetItem(f"{notes_cnt} note ({best_score:.2f})"))

        self.table.setColumnWidth(1, 150)
        self.table.setColumnWidth(2, 170)
        self.table.itemSelectionChanged.connect(self._on_row_selected)
        layout.addWidget(self.table)

        lbl_detail = QLabel("Dettaglio punto selezionato (selezionabile e copiabile):")
        layout.addWidget(lbl_detail)

        self.txt_detail = QPlainTextEdit()
        self.txt_detail.setReadOnly(True)
        self.txt_detail.setMaximumHeight(120)
        layout.addWidget(self.txt_detail)

        if self.sorted_items:
            self.table.selectRow(0)

        btn_layout = QHBoxLayout()

        btn_copy_uncovered = QPushButton("Copia punti scoperti / parziali")
        btn_copy_uncovered.clicked.connect(self._copy_uncovered_to_clipboard)
        btn_layout.addWidget(btn_copy_uncovered)

        if self.created_deck_names:
            btn_browser = QPushButton("Browser")
            btn_browser.clicked.connect(self._open_browser)
            btn_layout.addWidget(btn_browser)

        btn_layout.addStretch()

        btn_close = QPushButton("Chiudi")
        btn_close.setDefault(True)
        btn_close.clicked.connect(self.accept)
        btn_layout.addWidget(btn_close)

        layout.addLayout(btn_layout)

    def _on_row_selected(self) -> None:
        selected = self.table.selectedItems()
        if not selected:
            return
        row = selected[0].row()
        if row < 0 or row >= len(self.sorted_items):
            return
        item = self.sorted_items[row]
        st_map = {"uncovered": "SCOPERTO", "partial": "PARZIALE", "covered": "COPERTO"}
        st = st_map.get(str(item.get("status", "uncovered")), "SCOPERTO")
        kws = ", ".join(item.get("keywords_en", []))
        preview = str(item.get("best_note_preview", "")).strip() or "Nessuna nota corrispondente."
        shared_with = item.get("shared_with", "")
        shared_line = f"\nCondivisa con: {shared_with}" if shared_with else ""
        quote_it = str(item.get("quote_it", "")).strip()
        quote_line = f"Citazione testo: «{quote_it}»\n" if quote_it else ""
        text = (
            f"[{st}] {item.get('topic_it', '')}\n"
            f"{quote_line}"
            f"Claim (EN): {item.get('claim_en', '')}\n"
            f"Keywords: {kws}\n"
            f"Nota più vicina nel mazzo (score {float(item.get('best_score', 0.0)):.2f}): {preview}"
            f"{shared_line}"
        )
        self.txt_detail.setPlainText(text)

    def _copy_uncovered_to_clipboard(self) -> None:
        targets = [c for c in self.sorted_items if c.get("status") in ("uncovered", "partial")]
        if not targets:
            targets = self.sorted_items
        lines = []
        for c in targets:
            st = "SCOPERTO" if c.get("status") == "uncovered" else "PARZIALE" if c.get("status") == "partial" else "COPERTO"
            q = f" (cit: «{c.get('quote_it', '')}»)" if c.get("quote_it") else ""
            lines.append(f"- [{st}] {c.get('topic_it', '')}{q}: {c.get('claim_en', '')}")
        text = "\n".join(lines)
        try:
            cb = QApplication.clipboard()
            if cb:
                cb.setText(text)
            QMessageBox.information(
                self,
                "Copiato",
                f"Copiati {len(targets)} punti chiave negli appunti.",
            )
        except Exception as e:
            QMessageBox.warning(self, "Errore", f"Impossibile copiare negli appunti:\n{e}")

    def _open_browser(self) -> None:
        try:
            import aqt
            if aqt.mw and self.created_deck_names:
                query = " OR ".join(f'"deck:{name}"' for name in self.created_deck_names)
                browser = aqt.dialogs.open("Browser", aqt.mw)
                if browser and hasattr(browser, "search_for"):
                    browser.search_for(query)
        except Exception as e:
            print(f"[SmartSearch] Error opening browser: {e}")


# =====================================================================
# 1. SEARCH DIALOG (Compact Main Window)
# =====================================================================

class SearchDialog(QDialog):
    """Compact, minimal main search dialog with Browser-style query input and history."""

    def __init__(
        self,
        col: Optional[Any] = None,
        parent: Optional[QWidget] = None,
        initial_query: Optional[str] = None,
    ):
        super().__init__(parent)
        self.col = col or (mw.col if mw else None)
        self.initial_query = initial_query if isinstance(initial_query, str) else None
        self.config = ConfigManager.load()
        self.storage = SearchDatabase()
        self.ai_client = OpenAICompatibleClient()
        self.indexer = DeckIndexer(self.config, self.storage, self.ai_client)
        self.profile = _get_current_profile_name()
        self.last_search_mode = getattr(self.config, "search_input_mode", "keyword")
        self.last_search_text = ""

        self.setWindowTitle("Smart Search")
        self.resize(540, 410)

        self.search_worker: Optional[SearchBatchWorker] = None
        self._query_timer = QTimer(self)
        self._query_timer.setSingleShot(True)
        self._query_timer.setInterval(250)
        self._query_timer.timeout.connect(self._update_query_stats)

        self._init_ui()
        self._update_query_stats()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(8)

        # 1. Browser-style Search Query Input with History
        lbl_query = QLabel("Mazzi / Query in cui cercare (sintassi Browser Anki):")
        layout.addWidget(lbl_query)

        self.combo_query = QComboBox()
        self.combo_query.setEditable(True)
        self.combo_query.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        if self.config.search_query_history:
            self.combo_query.addItems(self.config.search_query_history)
        eff_init = (
            self.initial_query.strip()
            if (isinstance(self.initial_query, str) and self.initial_query.strip())
            else self.config.get_effective_search_query()
        )
        if eff_init and self.combo_query.findText(eff_init) == -1:
            self.combo_query.insertItem(0, eff_init)
        self.combo_query.setCurrentText(eff_init)
        if self.combo_query.lineEdit():
            self.combo_query.lineEdit().setPlaceholderText(
                'Es. "deck:AnKing Step Deck" oppure "deck:AnKing Step Deck" OR "deck:Mastering Radiology"'
            )
        self.combo_query.currentTextChanged.connect(self._on_query_text_changed)
        layout.addWidget(self.combo_query)

        self.lbl_query_stats = QLabel("Carte selezionate: calcolo in corso...")
        layout.addWidget(self.lbl_query_stats)

        # 2. Filtered Deck Name (Optional)
        lbl_deck_name = QLabel("Nome mazzo filtrato (opzionale):")
        layout.addWidget(lbl_deck_name)

        self.txt_base_deck = QLineEdit()
        self.txt_base_deck.setPlaceholderText("Es. Patologia Generale")
        layout.addWidget(self.txt_base_deck)

        # 3. Input Tabs (Keyword / Testo)
        self.input_tabs = QTabWidget()

        self.txt_keywords = QPlainTextEdit()
        self.txt_keywords.setPlaceholderText("ApoB48\nChilomicroni\nRecettore LDL")
        self.input_tabs.addTab(self.txt_keywords, "Keyword")

        self.txt_lecture = QPlainTextEdit()
        self.txt_lecture.setPlaceholderText(
            "Incolla qui il testo della lezione o appunti in Markdown..."
        )
        self.input_tabs.addTab(self.txt_lecture, "Testo")

        # Always open on the "Keyword" tab (index 0)
        self.input_tabs.setCurrentIndex(0)

        layout.addWidget(self.input_tabs)

        # Off by default: search only, results shown in the Browser by relevance
        self.chk_create_deck = QCheckBox("Rimuovi la sospensione e crea il mazzo filtrato")
        self.chk_create_deck.setChecked(False)
        layout.addWidget(self.chk_create_deck)

        # 4. Minimal Progress Bar & Status (Hidden unless running)
        self.lbl_status = QLabel("")
        self.lbl_status.setVisible(False)
        layout.addWidget(self.lbl_status)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        # 5. Bottom Action Buttons (Aligned Right)
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        self.btn_cancel = QPushButton("Annulla")
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        btn_layout.addWidget(self.btn_cancel)

        self.btn_search = QPushButton("Cerca")
        self.btn_search.setDefault(True)
        self.btn_search.clicked.connect(self._start_search)
        btn_layout.addWidget(self.btn_search)

        layout.addLayout(btn_layout)

    def _on_query_text_changed(self, _text: str) -> None:
        self._query_timer.start()

    def _update_query_stats(self) -> None:
        if not self.col:
            self.lbl_query_stats.setText("Collezione Anki non disponibile.")
            return

        query = self.combo_query.currentText().strip()
        if not query:
            self.lbl_query_stats.setText("Inserisci una query (es. \"deck:AnKing Step Deck\").")
            return

        try:
            cids = self.indexer.get_cards_for_query(self.col, query)
            nids = self.indexer.get_notes_for_query(self.col, query)
            total_cards = len(cids)
            total_notes = len(nids)

            active_model = self.config.get_active_model_id()
            indexed_notes = (
                self.storage.count_embeddings_for_notes(nids, active_model) if total_notes > 0 else 0
            )
            pct = int(round((indexed_notes / total_notes) * 100)) if total_notes > 0 else 0

            self.lbl_query_stats.setText(
                f"Carte: {total_cards:,} ({total_notes:,} note) — Indicizzate: {pct}% ({indexed_notes:,} / {total_notes:,})"
            )
        except Exception:
            self.lbl_query_stats.setText("Query incompleta o sintassi non valida.")

    def _on_cancel_clicked(self) -> None:
        if self.search_worker and self.search_worker.isRunning():
            self.lbl_status.setText("Interruzione in corso...")
            self.search_worker.cancel()
        else:
            self.reject()

    def _start_search(self) -> None:
        query = self.combo_query.currentText().strip()
        if not query:
            QMessageBox.warning(self, "Attenzione", "Inserisci una query di ricerca valida.")
            return

        current_tab_idx = self.input_tabs.currentIndex()
        if current_tab_idx == 0:
            active_mode = "keyword"
            raw_text = self.txt_keywords.toPlainText().strip()
            if not raw_text:
                QMessageBox.warning(self, "Attenzione", "Inserisci almeno una keyword.")
                return
        else:
            active_mode = "text"
            raw_text = self.txt_lecture.toPlainText().strip()
            if not raw_text:
                QMessageBox.warning(self, "Attenzione", "Inserisci il testo della lezione.")
                return

        if self.col:
            try:
                matched_nids = self.indexer.get_notes_for_query(self.col, query)
                if not matched_nids:
                    QMessageBox.warning(
                        self,
                        "Nessuna carta trovata",
                        f"La query '{query}' non restituisce alcuna nota nella tua collezione.",
                    )
                    return
            except Exception as e:
                QMessageBox.warning(self, "Query non valida", f"Errore nella query di ricerca:\n{e}")
                return

        self.config.search_query = query
        self.config.add_query_to_history(query)
        self.config.search_input_mode = active_mode
        extracted_decks = self.indexer.extract_deck_names_from_query(query)
        if extracted_decks:
            self.config.selected_decks = extracted_decks
        self.config.save()

        self.last_search_mode = active_mode
        self.last_search_text = raw_text

        # Pre-read collection notes and card mappings on the main thread before starting background thread
        presearch_data = collect_presearch_data(
            col=self.col,
            config=self.config,
            storage=self.storage,
            ai_client=self.ai_client,
            search_query=query,
        )

        run_in_bg = bool(getattr(self.config, "run_search_in_background", True))

        if run_in_bg:
            worker = SearchBatchWorker(
                col=self.col,
                config=self.config,
                storage=self.storage,
                ai_client=self.ai_client,
                raw_text=raw_text,
                base_deck_name=self.txt_base_deck.text().strip(),
                precomputed_data=presearch_data,
                profile=self.profile,
                input_mode=active_mode,
                create_deck=self.chk_create_deck.isChecked(),
                parent=None,
            )
            self.search_worker = worker
            context = self._get_search_context()

            accepted_code = getattr(
                getattr(QDialog, "DialogCode", None),
                "Accepted",
                getattr(QDialog, "Accepted", 1),
            )
            self.done(accepted_code)
            _show_nonblocking_tooltip("Smart Search: ricerca avviata in background…", parent=mw)
            launch_background_search(worker, context)
            return

        self.btn_search.setEnabled(False)
        self.btn_cancel.setText("Interrompi")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.lbl_status.setVisible(True)
        self.lbl_status.setText("Avvio elaborazione in corso...")

        self.search_worker = SearchBatchWorker(
            col=self.col,
            config=self.config,
            storage=self.storage,
            ai_client=self.ai_client,
            raw_text=raw_text,
            base_deck_name=self.txt_base_deck.text().strip(),
            precomputed_data=presearch_data,
            profile=self.profile,
            input_mode=active_mode,
            create_deck=self.chk_create_deck.isChecked(),
        )
        self.search_worker.progress_sig.connect(self._on_search_progress)
        self.search_worker.finished_sig.connect(self._on_search_finished)
        self.search_worker.error_sig.connect(self._on_search_error)
        self.search_worker.start()

    def _on_search_progress(self, current: int, total: int, msg: str) -> None:
        if total > 0:
            self.progress_bar.setMaximum(total)
            self.progress_bar.setValue(current)
        self.lbl_status.setText(msg)

    def _on_browse_results(self, res: Dict[str, Any]) -> None:
        """Search-only run: close the panel and show matches in the Browser by relevance."""
        matched = res.get("matched", []) or []
        if not matched:
            handle_browse_only_results(res, parent=self)
            return

        accepted_code = getattr(getattr(QDialog, "DialogCode", None), "Accepted", getattr(QDialog, "Accepted", 1))
        self.done(accepted_code)
        handle_browse_only_results(res, parent=mw if mw else self)

    def _get_search_context(self) -> Dict[str, Any]:
        mode = self.last_search_mode or getattr(self.config, "search_input_mode", "keyword")
        raw_text = self.last_search_text
        if not raw_text:
            if mode == "keyword":
                raw_text = self.txt_keywords.toPlainText().strip()
            else:
                raw_text = self.txt_lecture.toPlainText().strip()
        query = self.combo_query.currentText().strip()
        base_deck_name = self.txt_base_deck.text().strip()

        return {
            "mode": mode,
            "text": raw_text,
            "raw_text": raw_text,
            "query": query,
            "base_deck_name": base_deck_name,
            "col": self.col,
            "profile": self.profile,
            "config": self.config,
            "storage": self.storage,
            "ai_client": self.ai_client,
        }

    def _on_search_finished(self, res: Dict[str, Any]) -> None:
        self.btn_search.setEnabled(True)
        self.btn_cancel.setText("Annulla")
        self.progress_bar.setVisible(False)
        self.lbl_status.setVisible(False)

        status = res.get("status", "done")
        if status == "cancelled":
            QMessageBox.information(self, "Annullato", "Ricerca interrotta dall'utente.")
            return

        if res.get("browse_only"):
            self._on_browse_results(res)
            return

        context = self._get_search_context()
        self.last_search_result = res
        self.search_summary_context = context

        accepted_code = getattr(getattr(QDialog, "DialogCode", None), "Accepted", getattr(QDialog, "Accepted", 1))
        self.done(accepted_code)

        QTimer.singleShot(0, lambda: show_search_summary(res, context))

    def _do_batch_rollback(self, run_ids: List[str], on_done=None) -> None:
        _do_batch_rollback_standalone(run_ids, self._get_search_context(), on_done=on_done)

    def _do_retry_tighter(
        self,
        run_ids: List[str],
        results: List[Any],
        retry_context: Optional[Dict[str, Any]] = None,
    ) -> None:
        ctx = retry_context or self._get_search_context()
        mode = ctx.get("mode") or self.last_search_mode or getattr(self.config, "search_input_mode", "keyword")
        if mode == "keyword":
            curr_thresh = self.config.get_keyword_min_similarity_threshold()
        else:
            curr_thresh = self.config.get_min_similarity_threshold()

        new_thresh = min(0.95, round(curr_thresh + 0.03, 4))
        curr_max = getattr(self.config, "max_notes_per_concept", 10)
        new_max = max(3, int(round(curr_max * 2.0 / 3.0)))

        precomputed_concepts: Dict[str, List[ExtractedConcept]] = {}
        for r in results:
            u_title = getattr(r, "unit_title", "")
            cov = getattr(r, "concept_coverage", [])
            if cov:
                c_list = [
                    ExtractedConcept(
                        topic_it=c.get("topic_it", ""),
                        claim_en=c.get("claim_en", ""),
                        keywords_en=c.get("keywords_en", []),
                        keywords_it=c.get("keywords_it", []),
                        quote_it=c.get("quote_it", ""),
                        source=str(c.get("source", "keyword" if mode == "keyword" else "llm")),
                    )
                    for c in cov
                    if c.get("claim_en") or c.get("topic_it")
                ]
                if c_list:
                    precomputed_concepts[u_title] = c_list

        raw_text = ctx.get("raw_text") or ctx.get("text") or self.last_search_text
        if not raw_text:
            if mode == "keyword":
                raw_text = self.txt_keywords.toPlainText().strip()
            else:
                raw_text = self.txt_lecture.toPlainText().strip()

        base_deck = ctx.get("base_deck_name") if "base_deck_name" in ctx else self.txt_base_deck.text().strip()

        def _on_rollback_finished():
            self.btn_search.setEnabled(False)
            self.btn_cancel.setText("Interrompi")
            self.progress_bar.setVisible(True)
            self.progress_bar.setMaximum(0)
            self.progress_bar.setValue(0)
            self.lbl_status.setVisible(True)
            self.lbl_status.setText(
                f"Riprova più stretto: soglia {new_thresh:.2f} (+0.03), max {new_max} note/concetto..."
            )

            self.search_worker = SearchBatchWorker(
                col=self.col,
                config=self.config,
                storage=self.storage,
                ai_client=self.ai_client,
                raw_text=raw_text,
                base_deck_name=base_deck,
                parent=self,
                profile=self.profile,
                input_mode=mode,
            )
            self.search_worker.precomputed_concepts = precomputed_concepts
            self.search_worker.override_min_threshold = new_thresh
            self.search_worker.override_max_notes_per_concept = new_max
            self.search_worker.progress_sig.connect(self._on_search_progress)
            self.search_worker.finished_sig.connect(self._on_search_finished)
            self.search_worker.error_sig.connect(self._on_search_error)
            self.search_worker.start()

        self._do_batch_rollback(run_ids, on_done=_on_rollback_finished)

    def _on_search_error(self, err_msg: str) -> None:
        self.btn_search.setEnabled(True)
        self.btn_cancel.setText("Annulla")
        self.progress_bar.setVisible(False)
        self.lbl_status.setVisible(False)
        QMessageBox.critical(self, "Errore Ricerca", f"Si è verificato un errore:\n\n{err_msg}")


def open_browser_with_results(matched: List[Any], message: str = "") -> None:
    """Opens the Anki Browser showing the given (nid, score) pairs ordered by score."""
    try:
        import aqt
        from ..browser_menu import show_scored_notes_in_browser
        from ..browser_windows import get_browser_for_results

        if aqt.mw:
            browser = get_browser_for_results(aqt.mw)
            if browser:
                show_scored_notes_in_browser(browser, matched, message, parent=aqt.mw)
    except Exception as e:
        print(f"[SmartSearch] Error opening browser with results: {e}")


def _do_batch_rollback_standalone(
    run_ids: List[str], context: Dict[str, Any], on_done=None
) -> None:
    """Executes batch rollback outside SearchDialog, safe to run with mw as parent."""
    parent_widget = mw if mw else None
    col = context.get("col") or (mw.col if mw else None)
    storage = context.get("storage") or SearchDatabase()
    profile = context.get("profile", "")

    def _batch_op(col_op: Any):
        c = col_op or col
        res, changes = rollback_search_batch_op(
            col=c,
            storage=storage,
            run_ids=run_ids,
            keep_reviewed=True,
            current_profile=profile,
        )
        return _get_op_changes(changes)

    try:
        import aqt
        from aqt.operations import CollectionOp  # type: ignore
    except ImportError:
        CollectionOp = None

    if mw and CollectionOp is not None:
        op = CollectionOp(parent=mw, op=_batch_op)
        if on_done:
            op.success(lambda _: on_done())
        else:
            op.success(
                lambda _: QMessageBox.information(
                    parent_widget,
                    "Creazione Annullata",
                    "Tutti i mazzi creati sono stati rimossi e le carte ripristinate (keep_reviewed=True).",
                )
            )
        op.run_in_background()
    else:
        rollback_search_batch_op(
            col=col,
            storage=storage,
            run_ids=run_ids,
            keep_reviewed=True,
            current_profile=profile,
        )
        if on_done:
            on_done()
        else:
            QMessageBox.information(
                parent_widget,
                "Creazione Annullata",
                "Tutti i mazzi creati sono stati rimossi e le carte ripristinate.",
            )


def _launch_retry_tighter(
    run_ids: List[str], results: List[Any], context: Dict[str, Any]
) -> None:
    """Reopens a new SearchDialog with identical query, deck name, tab, and text, then runs tighter retry."""
    parent_widget = mw if mw else None
    col = context.get("col") or (mw.col if mw else None)
    query = context.get("query", "")
    mode = context.get("mode", "keyword")
    raw_text = context.get("raw_text") or context.get("text", "")
    base_deck = context.get("base_deck_name", "")

    new_dlg = SearchDialog(
        col=col,
        parent=parent_widget,
        initial_query=query,
    )
    new_dlg.txt_base_deck.setText(base_deck)
    new_dlg.combo_query.setCurrentText(query)
    if mode == "text":
        new_dlg.input_tabs.setCurrentIndex(1)
        new_dlg.txt_lecture.setPlainText(raw_text)
    else:
        new_dlg.input_tabs.setCurrentIndex(0)
        new_dlg.txt_keywords.setPlainText(raw_text)

    new_dlg.last_search_mode = mode
    new_dlg.last_search_text = raw_text

    new_dlg._do_retry_tighter(run_ids=run_ids, results=results, retry_context=context)
    new_dlg.exec()


def show_search_summary(res: Dict[str, Any], context: Dict[str, Any]) -> None:
    """Displays post-search summary popup with parent mw after SearchDialog has closed."""
    results = res.get("results", [])

    total_added = sum(r.total_cards_count for r in results)
    total_unsuspended = sum(r.newly_unsuspended_count for r in results)
    total_already_active = sum(len(r.already_active_cids) for r in results)
    decks_created = len([r for r in results if r.total_cards_count > 0])

    all_coverage: List[Dict[str, Any]] = []
    for r in results:
        if getattr(r, "concept_coverage", None):
            all_coverage.extend(r.concept_coverage)

    cov_stats = compute_coverage_stats(all_coverage)
    cov_line = ""
    if cov_stats["total"] > 0:
        mode = context.get("mode", "keyword")
        is_kw = mode == "keyword" or any(c.get("source") == "keyword" for c in all_coverage)
        label = "Copertura keyword" if is_kw else "Copertura concetti"
        cov_line = (
            f"\n\n{label}: {cov_stats['covered']} / {cov_stats['total']} ({cov_stats['pct']}% coperti al 100%)\n"
            f"• Coperti: {cov_stats['covered']}\n"
            f"• Parziali: {cov_stats['partial']}\n"
            f"• Scoperti: {cov_stats['uncovered']}"
        )

    err_units = [r for r in results if getattr(r, "unit_error", "")]
    err_section = ""
    if err_units:
        err_lines = [f"• {r.unit_title}: {r.unit_error}" for r in err_units]
        err_section = (
            "⚠️ ATTENZIONE — Errori Stage 1:\n"
            "Nessuna carta riattivata per le seguenti unità a causa di errori nel testo/parsing:\n"
            + "\n".join(err_lines)
            + "\n\n"
        )

    warning_msg = res.get("warning", "")
    warn_section = f"⚠️ {warning_msg}\n\n" if warning_msg else ""

    parent_widget = mw if mw else None
    msg_box = QMessageBox(parent_widget)
    if err_units:
        msg_box.setWindowTitle("Ricerca completata con errori")
        try:
            msg_box.setIcon(QMessageBox.Icon.Warning)
        except Exception:
            pass
    elif warning_msg:
        msg_box.setWindowTitle("Ricerca completata con avvisi")
        try:
            msg_box.setIcon(QMessageBox.Icon.Warning)
        except Exception:
            pass
    else:
        msg_box.setWindowTitle("Ricerca completata")

    if total_added == 0 and total_already_active > 0:
        msg_box.setText(
            f"{warn_section}"
            f"{err_section}"
            f"Nessuna nuova carta da riattivare.\n\n"
            f"Carte correlate già attive in studio: {total_already_active}"
            f"{cov_line}"
        )
    elif total_added == 0 and not total_already_active and err_units:
        msg_box.setText(
            f"{warn_section}"
            f"{err_section}"
            f"Nessun mazzo filtrato creato a causa degli errori sopra indicati."
            f"{cov_line}"
        )
    else:
        msg_box.setText(
            f"{warn_section}"
            f"{err_section}"
            f"Mazzi filtrati creati: {decks_created}\n"
            f"Nuove carte riattivate: {total_unsuspended}\n"
            f"Carte correlate già attive: {total_already_active}\n"
            f"Carte totali nel mazzo filtrato: {total_added}"
            f"{cov_line}"
        )

    msg_box.addButton(QMessageBox.StandardButton.Ok)
    btn_browser = None
    btn_coverage = None
    btn_undo = None
    btn_retry = None

    created_names = [r.deck_name for r in results if r.filtered_did and r.total_cards_count > 0]
    created_run_ids = [r.run_id for r in results if getattr(r, "run_id", "")]
    has_concepts = any(getattr(r, "concept_coverage", None) for r in results)

    if created_names:
        btn_browser = msg_box.addButton("Browser", QMessageBox.ButtonRole.ActionRole)
    if all_coverage:
        btn_coverage = msg_box.addButton("Dettagli copertura", QMessageBox.ButtonRole.ActionRole)
    if created_run_ids:
        btn_undo = msg_box.addButton("Annulla creazione", QMessageBox.ButtonRole.DestructiveRole)
    if created_run_ids and has_concepts:
        btn_retry = msg_box.addButton("Riprova più stretto", QMessageBox.ButtonRole.ActionRole)

    msg_box.exec()
    clicked = msg_box.clickedButton()

    if btn_undo and clicked == btn_undo:
        _do_batch_rollback_standalone(created_run_ids, context)
    elif btn_retry and clicked == btn_retry:
        _launch_retry_tighter(created_run_ids, results, context)
    elif btn_browser and clicked == btn_browser:
        try:
            import aqt
            if aqt.mw:
                query = " OR ".join(f'"deck:{name}"' for name in created_names)
                browser = aqt.dialogs.open("Browser", aqt.mw)
                if browser and hasattr(browser, "search_for"):
                    browser.search_for(query)
        except Exception as e:
            print(f"[SmartSearch] Error opening browser: {e}")
    elif btn_coverage and clicked == btn_coverage:
        cov_dlg = CoverageDetailDialog(
            coverage_items=all_coverage,
            created_deck_names=created_names,
            parent=parent_widget,
        )
        cov_dlg.exec()


# Backwards compatibility alias for imports
AnkiHubSearcherDialog = SearchDialog


# =====================================================================
# 2. HISTORY DIALOG (Cronologia)
# =====================================================================

class HistoryDialog(QDialog):
    """Minimal dialog displaying past search runs and safe rollback controls."""

    def __init__(self, col: Optional[Any] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.col = col or (mw.col if mw else None)
        self.config = ConfigManager.load()
        self.storage = SearchDatabase()
        self.current_profile = _get_current_profile_name()

        self.setWindowTitle("Smart Search — Cronologia")
        self.resize(720, 420)

        self.rollback_worker: Optional[RollbackWorker] = None
        self._init_ui()
        self._refresh_history()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)

        info_lbl = QLabel(
            "Cronologia delle ricerche eseguite. Il rollback ri-sospende esclusivamente le carte che erano "
            "sospese prima della run, senza modificare le carte già attive."
        )
        info_lbl.setWordWrap(True)
        layout.addWidget(info_lbl)

        self.history_table = QTableWidget()
        self.history_table.setColumnCount(8)
        self.history_table.setHorizontalHeaderLabels(
            ["Data", "Mazzo Filtrato", "Unità", "Nel Mazzo", "Nuove Riattivate", "Già Attive", "Copertura", "Stato"]
        )
        self.history_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.history_table.horizontalHeader().setStretchLastSection(True)
        self.history_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.history_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        layout.addWidget(self.history_table)

        self.chk_keep_reviewed = QCheckBox("Mantieni attive le carte già ripassate")
        self.chk_keep_reviewed.setChecked(self.config.rollback_keep_reviewed_default)
        layout.addWidget(self.chk_keep_reviewed)

        btn_layout = QHBoxLayout()

        self.btn_rollback = QPushButton("Annulla run selezionata")
        self.btn_rollback.clicked.connect(self._on_rollback_clicked)
        btn_layout.addWidget(self.btn_rollback)

        self.btn_delete_deck_only = QPushButton("Elimina solo mazzo filtrato")
        self.btn_delete_deck_only.setToolTip(
            "Svuota ed elimina il mazzo filtrato ma lascia le carte riattivate nei mazzi principali per il ripasso."
        )
        self.btn_delete_deck_only.clicked.connect(self._on_delete_deck_only_clicked)
        btn_layout.addWidget(self.btn_delete_deck_only)

        self.btn_coverage = QPushButton("Dettagli copertura")
        self.btn_coverage.clicked.connect(self._on_coverage_clicked)
        btn_layout.addWidget(self.btn_coverage)

        btn_layout.addStretch()

        btn_refresh = QPushButton("Aggiorna")
        btn_refresh.clicked.connect(self._refresh_history)
        btn_layout.addWidget(btn_refresh)

        btn_close = QPushButton("Chiudi")
        btn_close.clicked.connect(self.accept)
        btn_layout.addWidget(btn_close)

        layout.addLayout(btn_layout)

    def _refresh_history(self) -> None:
        runs = self.storage.get_runs(profile=self.current_profile)
        self.history_table.setRowCount(len(runs))

        for row_idx, r in enumerate(runs):
            t_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(r.created_at))
            unit_err = getattr(r, "unit_error", "")
            if unit_err:
                status_str = f"Errore: {unit_err}"
            elif r.rolled_back:
                status_str = "Annullata"
            else:
                status_str = "Attiva"

            if not r.profile:
                status_str += " [⚠️ senza profilo]"

            cov_list = getattr(r, "concept_coverage", None) or []
            if cov_list:
                stats = compute_coverage_stats(cov_list)
                cov_str = stats["history_str"]
            else:
                cov_str = "-"

            item_date = QTableWidgetItem(t_str)
            item_date.setData(Qt.ItemDataRole.UserRole, r.run_id)

            self.history_table.setItem(row_idx, 0, item_date)
            self.history_table.setItem(row_idx, 1, QTableWidgetItem(r.deck_name))
            self.history_table.setItem(row_idx, 2, QTableWidgetItem(r.unit_title))
            self.history_table.setItem(row_idx, 3, QTableWidgetItem(str(len(r.total_matched_cids))))
            self.history_table.setItem(row_idx, 4, QTableWidgetItem(str(len(r.newly_unsuspended_cids))))
            self.history_table.setItem(row_idx, 5, QTableWidgetItem(str(len(r.already_active_cids))))
            item_cov = QTableWidgetItem(cov_str)
            if cov_list:
                item_cov.setToolTip(
                    f"Coperti: {stats['covered']} | Parziali: {stats['partial']} | Scoperti: {stats['uncovered']}"
                )
            self.history_table.setItem(row_idx, 6, item_cov)
            item_status = QTableWidgetItem(status_str)
            if unit_err:
                item_status.setToolTip(unit_err)
            elif not r.profile:
                item_status.setToolTip("Run salvata senza indicazione del profilo (versione precedente).")
            self.history_table.setItem(row_idx, 7, item_status)

    def _get_selected_run_id(self) -> Optional[str]:
        selected_rows = self.history_table.selectedItems()
        if not selected_rows:
            return None
        row = selected_rows[0].row()
        item = self.history_table.item(row, 0)
        return item.data(Qt.ItemDataRole.UserRole) if item else None

    def _on_rollback_clicked(self) -> None:
        run_id = self._get_selected_run_id()
        if not run_id:
            QMessageBox.warning(self, "Attenzione", "Seleziona prima una run dalla tabella da annullare.")
            return

        run_rec = self.storage.get_run(run_id)
        if not run_rec:
            return

        if run_rec.rolled_back:
            QMessageBox.information(self, "Info", "Questa run è già stata annullata in precedenza.")
            return

        if run_rec.profile and self.current_profile and run_rec.profile != self.current_profile:
            QMessageBox.critical(
                self,
                "Rollback Rifiutato",
                f"Impossibile annullare questa run: appartiene al profilo '{run_rec.profile}', "
                f"mentre il profilo aperto è '{self.current_profile}'.",
            )
            return

        if not run_rec.profile:
            warn_reply = QMessageBox.warning(
                self,
                "Attenzione: Run Precedente",
                "Questa run è stata salvata senza indicazione del profilo (versione precedente).\n\n"
                "Vuoi procedere comunque con il rollback sul profilo aperto?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if warn_reply != QMessageBox.StandardButton.Yes:
                return

        keep_rev = self.chk_keep_reviewed.isChecked()
        reply = QMessageBox.question(
            self,
            "Conferma Rollback",
            f"Sei sicuro di voler annullare la run per il mazzo '{run_rec.deck_name}'?\n\n"
            f"Verranno ri-sospese le carte unsospese da questa run.\n"
            f"Mantieni carte già ripassate: {'Sì' if keep_rev else 'No'}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.btn_rollback.setEnabled(False)
        self.rollback_worker = RollbackWorker(
            col=self.col,
            storage=self.storage,
            run_id=run_id,
            keep_reviewed=keep_rev,
            current_profile=self.current_profile,
        )
        self.rollback_worker.finished_sig.connect(self._on_rollback_finished)
        self.rollback_worker.error_sig.connect(self._on_rollback_error)
        self.rollback_worker.start()

    def _on_rollback_finished(self, res: Any) -> None:
        self.btn_rollback.setEnabled(True)
        self._refresh_history()
        QMessageBox.information(
            self,
            "Rollback Eseguito",
            f"Rollback completato con successo.\n\n"
            f"Mazzo filtrato rimosso: {'Sì' if res.deck_removed else 'No/Già rimosso'}\n"
            f"Carte ri-sospese: {res.resuspended_count}\n"
            f"Carte mantenute attive perché ripassate: {res.kept_reviewed_count}",
        )

    def _on_rollback_error(self, err: str) -> None:
        self.btn_rollback.setEnabled(True)
        QMessageBox.critical(self, "Errore Rollback", f"Errore durante il rollback:\n{err}")

    def _on_delete_deck_only_clicked(self) -> None:
        run_id = self._get_selected_run_id()
        if not run_id:
            QMessageBox.warning(self, "Attenzione", "Seleziona prima una run dalla tabella.")
            return

        run_rec = self.storage.get_run(run_id)
        if not run_rec:
            return

        if run_rec.profile and self.current_profile and run_rec.profile != self.current_profile:
            QMessageBox.critical(
                self,
                "Azione Rifiutata",
                f"Impossibile modificare questa run: appartiene al profilo '{run_rec.profile}', "
                f"mentre il profilo aperto è '{self.current_profile}'.",
            )
            return

        reply = QMessageBox.question(
            self,
            "Elimina Solo Mazzo",
            f"Vuoi eliminare il mazzo filtrato '{run_rec.deck_name}' mantenendo tutte le carte attive nella tua collezione?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            try:
                from aqt.operations import CollectionOp  # type: ignore
            except ImportError:
                CollectionOp = None

            if mw is not None and CollectionOp is not None:

                def _del_op(col: Any):
                    ok, changes = delete_filtered_deck_only_op(col, self.storage, run_id)
                    return _get_op_changes(changes)

                def _on_del_success(changes: Any):
                    self._refresh_history()
                    QMessageBox.information(self, "Fatto", "Mazzo filtrato eliminato. Le carte restano attive.")

                CollectionOp(parent=self, op=_del_op).success(_on_del_success).run_in_background()
            else:
                success = delete_filtered_deck_only(self.col, self.storage, run_id)
                self._refresh_history()
                if success:
                    QMessageBox.information(self, "Fatto", "Mazzo filtrato eliminato. Le carte restano attive.")
                else:
                    QMessageBox.warning(self, "Avviso", "Il mazzo filtrato non esiste più.")

    def _on_coverage_clicked(self) -> None:
        run_id = self._get_selected_run_id()
        if not run_id:
            QMessageBox.warning(self, "Attenzione", "Seleziona prima una run dalla tabella.")
            return
        run_rec = self.storage.get_run(run_id)
        if not run_rec or not getattr(run_rec, "concept_coverage", None):
            QMessageBox.information(
                self,
                "Dettagli Copertura",
                "Nessun dettaglio di copertura salvato per questa run (eseguita con una versione precedente).",
            )
            return
        dlg = CoverageDetailDialog(
            coverage_items=run_rec.concept_coverage,
            title_context=run_rec.unit_title,
            created_deck_names=[run_rec.deck_name] if run_rec.filtered_did and not run_rec.rolled_back else None,
            parent=self,
        )
        dlg.exec()


# =====================================================================
# 3. INDEX DIALOG (Indicizzazione)
# =====================================================================

class IndexDialog(QDialog):
    """Minimal dialog managing vector index coverage, updates, and DB import/export."""

    def __init__(self, col: Optional[Any] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.col = col or (mw.col if mw else None)
        self.config = ConfigManager.load()
        self.storage = SearchDatabase()
        self.ai_client = OpenAICompatibleClient()
        self.indexer = DeckIndexer(self.config, self.storage, self.ai_client)

        self.setWindowTitle("Smart Search — Indicizzazione")
        self.resize(620, 420)

        self.index_worker: Optional[IndexWorker] = None
        self._query_timer = QTimer(self)
        self._query_timer.setSingleShot(True)
        self._query_timer.setInterval(250)
        self._query_timer.timeout.connect(self._update_query_stats)

        self._init_ui()
        self._refresh_status()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)

        # Status Box
        status_group = QGroupBox("Stato Modello Attivo")
        status_layout = QVBoxLayout(status_group)

        lbl_query = QLabel("Mazzi / Query da indicizzare (sintassi Browser Anki):")
        status_layout.addWidget(lbl_query)

        self.combo_query = QComboBox()
        self.combo_query.setEditable(True)
        self.combo_query.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        if self.config.search_query_history:
            self.combo_query.addItems(self.config.search_query_history)
        eff_init = self.config.get_effective_search_query()
        if eff_init and self.combo_query.findText(eff_init) == -1:
            self.combo_query.insertItem(0, eff_init)
        self.combo_query.setCurrentText(eff_init)
        if self.combo_query.lineEdit():
            self.combo_query.lineEdit().setPlaceholderText(
                'Es. "deck:AnKing Step Deck" oppure "deck:AnKing Step Deck" OR "deck:Mastering Radiology"'
            )
        self.combo_query.currentTextChanged.connect(self._on_query_text_changed)
        status_layout.addWidget(self.combo_query)

        self.lbl_active_model = QLabel("Modello Attivo: -")
        status_layout.addWidget(self.lbl_active_model)

        self.lbl_coverage = QLabel("Indicizzate: -")
        status_layout.addWidget(self.lbl_coverage)

        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        status_layout.addWidget(self.progress_bar)

        self.lbl_progress_msg = QLabel("")
        self.lbl_progress_msg.setVisible(False)
        status_layout.addWidget(self.lbl_progress_msg)

        btn_box = QHBoxLayout()
        self.btn_run = QPushButton("Indicizza / Aggiorna")
        self.btn_run.clicked.connect(self._start_indexing)
        btn_box.addWidget(self.btn_run)

        self.btn_cancel = QPushButton("Interrompi")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel_indexing)
        btn_box.addWidget(self.btn_cancel)
        status_layout.addLayout(btn_box)

        layout.addWidget(status_group)

        # Cached models table
        models_group = QGroupBox("Cache Modelli nel Database")
        models_layout = QVBoxLayout(models_group)

        self.models_table = QTableWidget()
        self.models_table.setColumnCount(3)
        self.models_table.setHorizontalHeaderLabels(["Modello", "Note indicizzate", "Dimensione (MB)"])
        self.models_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        models_layout.addWidget(self.models_table)

        layout.addWidget(models_group)

        # Bottom actions
        bottom_layout = QHBoxLayout()

        btn_export = QPushButton("Esporta indice (.db)...")
        btn_export.clicked.connect(self._export_database)
        bottom_layout.addWidget(btn_export)

        btn_import = QPushButton("Importa / Unisci (.db)...")
        btn_import.clicked.connect(self._import_database)
        bottom_layout.addWidget(btn_import)

        btn_purge = QPushButton("Elimina cache modelli inattivi")
        btn_purge.clicked.connect(self._purge_inactive_models)
        bottom_layout.addWidget(btn_purge)

        bottom_layout.addStretch()

        btn_close = QPushButton("Chiudi")
        btn_close.clicked.connect(self.accept)
        bottom_layout.addWidget(btn_close)

        layout.addLayout(bottom_layout)

    def _on_query_text_changed(self, _text: str) -> None:
        self._query_timer.start()

    def _update_query_stats(self) -> None:
        if not self.col:
            self.lbl_coverage.setText("0 note")
            return

        query = self.combo_query.currentText().strip()
        if not query:
            self.lbl_coverage.setText("0 note")
            return

        try:
            target_nids = self.indexer.get_notes_for_query(self.col, query)
        except Exception:
            self.lbl_coverage.setText("Query incompleta o sintassi non valida.")
            return

        total_notes = len(target_nids)
        if total_notes == 0:
            self.lbl_coverage.setText("0 note")
            return

        active_id = self.config.get_active_model_id()
        indexed_count = self.storage.count_embeddings_for_notes(target_nids, active_id)
        pct = int(round((indexed_count / total_notes) * 100)) if total_notes > 0 else 0
        self.lbl_coverage.setText(f"Indicizzate: {indexed_count} / {total_notes} note ({pct}%)")

    def _refresh_status(self) -> None:
        active_id = self.config.get_active_model_id()
        self.lbl_active_model.setText(f"Modello Attivo: {active_id}")

        stats = self.storage.get_indexed_models_stats()
        self.models_table.setRowCount(len(stats))
        active_count = 0
        for r_idx, s in enumerate(stats):
            self.models_table.setItem(r_idx, 0, QTableWidgetItem(s["model_id"]))
            self.models_table.setItem(r_idx, 1, QTableWidgetItem(str(s["note_count"])))
            self.models_table.setItem(r_idx, 2, QTableWidgetItem(f"{s['size_mb']} MB"))
            if s["model_id"] == active_id:
                active_count = s["note_count"]

        self._update_query_stats()

    def _start_indexing(self) -> None:
        if not self.col:
            return

        if is_indexing_active(self.storage.db_path):
            QMessageBox.information(
                self,
                "Indicizzazione già in corso",
                "È già attiva un'indicizzazione in background (ad esempio da una ricerca). "
                "Attendi il completamento prima di avviarne un'altra.",
            )
            return

        query = self.combo_query.currentText().strip()
        if not query:
            QMessageBox.warning(self, "Attenzione", "Inserisci una query valida.")
            return

        try:
            target_nids = self.indexer.get_notes_for_query(self.col, query)
            if not target_nids:
                QMessageBox.warning(
                    self,
                    "Nessuna nota trovata",
                    f"La query '{query}' non restituisce alcuna nota nella tua collezione.",
                )
                return
        except Exception as e:
            QMessageBox.warning(self, "Query non valida", f"Errore nella query:\n{e}")
            return

        self.config.search_query = query
        self.config.add_query_to_history(query)
        extracted_decks = self.indexer.extract_deck_names_from_query(query)
        if extracted_decks:
            self.config.selected_decks = extracted_decks
        self.config.save()

        self.combo_query.setEnabled(False)
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        self.lbl_progress_msg.setVisible(True)
        self.lbl_progress_msg.setText("Avvio indicizzazione...")

        # Scan note metadata on the main thread before launching background embedding worker
        precomputed_notes = self.indexer.scan_notes_metadata(self.col, target_nids)

        self.index_worker = IndexWorker(
            col=self.col,
            config=self.config,
            storage=self.storage,
            ai_client=self.ai_client,
            selected_decks=None,
            precomputed_notes_data=precomputed_notes,
            search_query=query,
        )
        self.index_worker.progress_sig.connect(self._on_progress)
        self.index_worker.finished_sig.connect(self._on_finished)
        self.index_worker.error_sig.connect(self._on_error)
        self.index_worker.start()

    def _cancel_indexing(self) -> None:
        if self.index_worker:
            self.lbl_progress_msg.setText("Interruzione in corso...")
            self.index_worker.cancel()

    def _on_progress(self, cur: int, total: int, msg: str) -> None:
        if total > 0:
            self.progress_bar.setMaximum(total)
            self.progress_bar.setValue(cur)
        self.lbl_progress_msg.setText(msg)

    def _on_finished(self, res: Dict[str, Any]) -> None:
        self.combo_query.setEnabled(True)
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.lbl_progress_msg.setVisible(False)
        self._refresh_status()

        QMessageBox.information(
            self,
            "Indicizzazione",
            f"Operazione completata.\n\n"
            f"Note con testo indicizzato: {res.get('text_indexed', 0)}\n"
            f"Nuovi vettori calcolati: {res.get('embeddings_indexed', 0)}\n"
            f"Stato: {'Interrotta' if res.get('cancelled') else 'Completata'}",
        )

    def _on_error(self, err: str) -> None:
        self.combo_query.setEnabled(True)
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress_bar.setVisible(False)
        self.lbl_progress_msg.setVisible(False)
        self._refresh_status()
        self.progress_bar.setVisible(False)
        self.lbl_progress_msg.setVisible(False)
        QMessageBox.critical(self, "Errore Indicizzazione", f"Errore:\n{err}")

    def _export_database(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Esporta Indice Smart Search (.db)",
            os.path.expanduser("~/Desktop/smart_search.db"),
            "Database SQLite (*.db);;Tutti i file (*.*)",
        )
        if not path:
            return
        try:
            self.storage.export_database(path)
            QMessageBox.information(self, "Esportazione Completata", f"Indice esportato con successo in:\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "Errore Esportazione", f"Impossibile esportare l'indice:\n{e}")

    def _import_database(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Importa / Unisci Indice (.db)",
            os.path.expanduser("~/Desktop"),
            "Database SQLite (*.db);;Tutti i file (*.*)",
        )
        if not path:
            return
        try:
            res = self.storage.import_database(path)
            self._refresh_status()
            QMessageBox.information(
                self,
                "Importazione Completata",
                f"Importazione e unione completate con successo!\n\n"
                f"Note importate/aggiornate: {res.get('notes_imported', 0)}\n"
                f"Embeddings importati/aggiornati: {res.get('embeddings_imported', 0)}",
            )
        except Exception as e:
            QMessageBox.critical(self, "Errore Importazione", f"Impossibile importare l'indice:\n{e}")

    def _purge_inactive_models(self) -> None:
        active_id = self.config.get_active_model_id()
        reply = QMessageBox.question(
            self,
            "Conferma Pulizia",
            f"Vuoi davvero eliminare tutti i vettori di modelli diversi da '{active_id}'?\nQuesta operazione libererà spazio su disco.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            deleted = self.storage.delete_inactive_models(active_id)
            self._refresh_status()
            QMessageBox.information(self, "Pulizia Completata", f"Eliminati {deleted} vettori inattivi.")


# =====================================================================
# 4. SETTINGS DIALOG & LOG VIEWER
# =====================================================================


class LogViewerDialog(QDialog):
    """Minimal read-only dialog displaying the Smart Search debug log file."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("Smart Search — Log di debug")
        self.resize(780, 500)
        self._init_ui()
        self._reload_log()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)

        path_lbl = QLabel(f"File: {get_log_file_path()}")
        path_lbl.setWordWrap(True)
        path_lbl.setStyleSheet("color: gray;")
        layout.addWidget(path_lbl)

        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setStyleSheet("font-family: Menlo, Consolas, monospace; font-size: 11px;")
        layout.addWidget(self.txt_log)

        btn_row = QHBoxLayout()
        btn_refresh = QPushButton("Aggiorna")
        btn_refresh.clicked.connect(self._reload_log)
        btn_row.addWidget(btn_refresh)

        btn_copy = QPushButton("Copia")
        btn_copy.clicked.connect(self._copy_log)
        btn_row.addWidget(btn_copy)

        btn_clear = QPushButton("Svuota log")
        btn_clear.clicked.connect(self._clear_log)
        btn_row.addWidget(btn_clear)

        btn_row.addStretch()

        btn_close = QPushButton("Chiudi")
        btn_close.setDefault(True)
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)

        layout.addLayout(btn_row)

    def _reload_log(self) -> None:
        content = read_log_text()
        self.txt_log.setPlainText(content if content else "(Il file di log è attualmente vuoto)")
        try:
            sb = self.txt_log.verticalScrollBar()
            if sb:
                sb.setValue(sb.maximum())
        except Exception:
            pass

    def _copy_log(self) -> None:
        try:
            cb = QApplication.clipboard()
            if cb:
                cb.setText(self.txt_log.toPlainText())
        except Exception as e:
            QMessageBox.warning(self, "Errore", f"Impossibile copiare negli appunti:\n{e}")

    def _clear_log(self) -> None:
        clear_log_file()
        self._reload_log()


class SettingsDialog(QDialog):
    """Minimal dialog for configuring search sensitivity, AI endpoints, and note fields."""

    def __init__(self, col: Optional[Any] = None, parent: Optional[QWidget] = None, config: Optional[ConfigManager] = None):
        super().__init__(parent)
        self.col = col or (mw.col if mw else None)
        self.config = config or ConfigManager.load()
        self.ai_client = OpenAICompatibleClient()

        self.setWindowTitle("Smart Search — Impostazioni")
        self.resize(620, 680)

        self._init_ui()
        self._load_config_to_ui()

    def _wrap_scroll(self, widget: QWidget) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        try:
            if hasattr(QScrollArea, "Shape") and hasattr(QScrollArea.Shape, "NoFrame"):
                scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        except Exception:
            pass
        scroll.setWidget(widget)
        return scroll

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)

        self.tab_widget = QTabWidget()

        # =================================================================
        # TAB 1: Ricerca (Selezione carte + anteprima + verifica + opzioni)
        # =================================================================
        tab_search = QWidget()
        tab_search_layout = QVBoxLayout(tab_search)

        select_group = QGroupBox("Selezione carte")
        select_layout = QVBoxLayout(select_group)

        # Slider soglia: "Ampio" ↔ "Preciso", con valore effettivo
        thresh_header = QHBoxLayout()
        thresh_header.addWidget(QLabel("Soglia minima di similarità:"))
        self.lbl_thresh_val = QLabel("0.60")
        thresh_header.addStretch()
        thresh_header.addWidget(self.lbl_thresh_val)
        select_layout.addLayout(thresh_header)

        thresh_row = QHBoxLayout()
        thresh_row.addWidget(QLabel("Ampio"))
        self.slider_thresh = QSlider(Qt.Orientation.Horizontal)
        self.slider_thresh.setRange(50, 70)
        self.slider_thresh.setValue(60)
        self.slider_thresh.valueChanged.connect(self._on_thresh_slider_changed)
        thresh_row.addWidget(self.slider_thresh)
        thresh_row.addWidget(QLabel("Preciso"))
        select_layout.addLayout(thresh_row)

        row_kw_thresh = QHBoxLayout()
        row_kw_thresh.addWidget(QLabel("Soglia keyword:"))
        self.spin_kw_thresh = QDoubleSpinBox()
        self.spin_kw_thresh.setRange(0.30, 0.90)
        self.spin_kw_thresh.setSingleStep(0.01)
        self.spin_kw_thresh.setDecimals(2)
        self.spin_kw_thresh.setValue(getattr(self.config, "keyword_min_similarity", 0.55))
        row_kw_thresh.addWidget(self.spin_kw_thresh)
        row_kw_thresh.addSpacing(15)
        self.chk_keyword_translate = QCheckBox("Traduci keyword in inglese")
        self.chk_keyword_translate.setChecked(bool(getattr(self.config, "keyword_translate", True)))
        row_kw_thresh.addWidget(self.chk_keyword_translate)
        row_kw_thresh.addStretch()
        select_layout.addLayout(row_kw_thresh)

        # max_notes_per_concept & relative_score_window
        row_params = QHBoxLayout()
        row_params.addWidget(QLabel("Max note per concetto:"))
        self.spin_max_notes = QSpinBox()
        self.spin_max_notes.setRange(1, 50)
        self.spin_max_notes.setValue(getattr(self.config, "max_notes_per_concept", 10))
        row_params.addWidget(self.spin_max_notes)

        row_params.addSpacing(15)
        row_params.addWidget(QLabel("Finestra punteggio relativo:"))
        self.spin_rel_window = QDoubleSpinBox()
        self.spin_rel_window.setRange(0.01, 0.30)
        self.spin_rel_window.setSingleStep(0.01)
        self.spin_rel_window.setDecimals(2)
        self.spin_rel_window.setValue(getattr(self.config, "relative_score_window", 0.05))
        row_params.addWidget(self.spin_rel_window)
        select_layout.addLayout(row_params)

        # max_cards_per_unit & fts sì/no
        row_params2 = QHBoxLayout()
        row_params2.addWidget(QLabel("Max carte per unità:"))
        self.spin_max_cards = QSpinBox()
        self.spin_max_cards.setRange(10, 500)
        self.spin_max_cards.setSingleStep(10)
        self.spin_max_cards.setValue(getattr(self.config, "max_cards_per_unit", 150))
        row_params2.addWidget(self.spin_max_cards)

        row_params2.addSpacing(15)
        self.chk_fts = QCheckBox("Includi ricerca lessicale FTS5")
        self.chk_fts.setChecked(self.config.hybrid_dense_weight < 1.0)
        row_params2.addWidget(self.chk_fts)
        select_layout.addLayout(row_params2)

        # Anteprima sull'ultima ricerca
        row_preview = QHBoxLayout()
        self.btn_preview = QPushButton("Anteprima sull'ultima ricerca")
        self.btn_preview.clicked.connect(self._on_preview_last_search)
        row_preview.addWidget(self.btn_preview)
        row_preview.addStretch()
        select_layout.addLayout(row_preview)

        tab_search_layout.addWidget(select_group)

        # Additional search & deck options
        deck_opts_group = QGroupBox("Opzioni mazzi e verifica")
        deck_opts_layout = QVBoxLayout(deck_opts_group)

        self.chk_llm_verify = QCheckBox("Verifica finale dei risultati con LLM (più accurato, più lento)")
        self.chk_llm_verify.setChecked(self.config.enable_llm_verification)
        deck_opts_layout.addWidget(self.chk_llm_verify)

        self.chk_include_active = QCheckBox("Inserisci nel mazzo filtrato anche le carte già attive in studio")
        self.chk_include_active.setChecked(self.config.include_active_cards_in_filtered_deck)
        deck_opts_layout.addWidget(self.chk_include_active)

        self.chk_background_search = QCheckBox("Esegui le ricerche in background (non blocca Anki)")
        self.chk_background_search.setToolTip(
            "Quando attivo, sia la ricerca da finestra (Keyword/Testo) sia 'Trova carte simili' "
            "lavorano in background lasciando Anki utilizzabile fino al completamento."
        )
        self.chk_background_search.setChecked(bool(getattr(self.config, "run_search_in_background", True)))
        deck_opts_layout.addWidget(self.chk_background_search)

        naming_row = QHBoxLayout()
        naming_row.addWidget(QLabel("Stile nomi mazzi multi-unità:"))
        self.combo_naming = QComboBox()
        self.combo_naming.addItem("Nome Base - Titolo Sezione", "dash")
        self.combo_naming.addItem("Nome Base::Titolo Sezione (Sottomazzo)", "subdeck")
        naming_row.addWidget(self.combo_naming)
        deck_opts_layout.addLayout(naming_row)

        tab_search_layout.addWidget(deck_opts_group)
        tab_search_layout.addStretch()

        self.tab_widget.addTab(self._wrap_scroll(tab_search), "Ricerca")

        # =================================================================
        # TAB 2: Carte simili
        # =================================================================
        tab_similar = QWidget()
        tab_similar_layout = QVBoxLayout(tab_similar)

        similar_group = QGroupBox("Ricerca per Similarità (Browser)")
        similar_layout = QVBoxLayout(similar_group)

        row_similar_scope = QHBoxLayout()
        row_similar_scope.addWidget(QLabel("Ambito di ricerca:"))
        self.combo_similar_scope = QComboBox()
        self.combo_similar_scope.addItem("Query Smart Search salvata", "query")
        self.combo_similar_scope.addItem("Tutte le note (collezione / indicizzate)", "all")
        self.combo_similar_scope.addItem("Query personalizzata", "custom")
        self.combo_similar_scope.currentIndexChanged.connect(self._on_similar_scope_changed)
        row_similar_scope.addWidget(self.combo_similar_scope)
        similar_layout.addLayout(row_similar_scope)

        row_similar_custom = QHBoxLayout()
        row_similar_custom.addWidget(QLabel("Query personalizzata:"))
        self.txt_similar_custom = QLineEdit()
        self.txt_similar_custom.setPlaceholderText('Es. "deck:AnKing Step Deck" -is:suspended')
        row_similar_custom.addWidget(self.txt_similar_custom)
        similar_layout.addLayout(row_similar_custom)

        row_similar_params = QHBoxLayout()
        row_similar_params.addWidget(QLabel("Similarità minima (0.40 - 0.95):"))
        self.spin_similar_score = QDoubleSpinBox()
        self.spin_similar_score.setRange(0.40, 0.95)
        self.spin_similar_score.setSingleStep(0.01)
        self.spin_similar_score.setDecimals(2)
        self.spin_similar_score.setValue(getattr(self.config, "similar_min_score", 0.70))
        row_similar_params.addWidget(self.spin_similar_score)

        row_similar_params.addSpacing(15)
        row_similar_params.addWidget(QLabel("Max note simili:"))
        self.spin_similar_max_notes = QSpinBox()
        self.spin_similar_max_notes.setRange(1, 200)
        self.spin_similar_max_notes.setValue(getattr(self.config, "similar_max_notes", 20))
        row_similar_params.addWidget(self.spin_similar_max_notes)
        similar_layout.addLayout(row_similar_params)

        tab_similar_layout.addWidget(similar_group)

        criteria_group = QGroupBox("Criteri di Similarità (Combinata)")
        criteria_layout = QVBoxLayout(criteria_group)

        row_crit_emb = QHBoxLayout()
        self.chk_sim_use_emb = QCheckBox("Usa Embedding (similarità semantica)")
        self.chk_sim_use_emb.setChecked(bool(getattr(self.config, "similar_use_embeddings", True)))
        row_crit_emb.addWidget(self.chk_sim_use_emb)
        row_crit_emb.addStretch()
        row_crit_emb.addWidget(QLabel("Peso:"))
        self.spin_sim_weight_emb = QDoubleSpinBox()
        self.spin_sim_weight_emb.setRange(0.05, 1.00)
        self.spin_sim_weight_emb.setSingleStep(0.05)
        self.spin_sim_weight_emb.setDecimals(2)
        self.spin_sim_weight_emb.setValue(float(getattr(self.config, "similar_weight_embedding", 0.55)))
        row_crit_emb.addWidget(self.spin_sim_weight_emb)
        criteria_layout.addLayout(row_crit_emb)

        row_crit_tags = QHBoxLayout()
        self.chk_sim_use_tags = QCheckBox("Usa Tag (gerarchia e IDF statistico)")
        self.chk_sim_use_tags.setChecked(bool(getattr(self.config, "similar_use_tags", True)))
        row_crit_tags.addWidget(self.chk_sim_use_tags)
        row_crit_tags.addStretch()
        row_crit_tags.addWidget(QLabel("Peso:"))
        self.spin_sim_weight_tags = QDoubleSpinBox()
        self.spin_sim_weight_tags.setRange(0.05, 1.00)
        self.spin_sim_weight_tags.setSingleStep(0.05)
        self.spin_sim_weight_tags.setDecimals(2)
        self.spin_sim_weight_tags.setValue(float(getattr(self.config, "similar_weight_tags", 0.25)))
        row_crit_tags.addWidget(self.spin_sim_weight_tags)
        criteria_layout.addLayout(row_crit_tags)

        row_crit_struct = QHBoxLayout()
        self.chk_sim_use_struct = QCheckBox("Usa Struttura della frase (template sintattico/lessicale)")
        self.chk_sim_use_struct.setChecked(bool(getattr(self.config, "similar_use_structure", True)))
        row_crit_struct.addWidget(self.chk_sim_use_struct)
        row_crit_struct.addStretch()
        row_crit_struct.addWidget(QLabel("Peso:"))
        self.spin_sim_weight_struct = QDoubleSpinBox()
        self.spin_sim_weight_struct.setRange(0.05, 1.00)
        self.spin_sim_weight_struct.setSingleStep(0.05)
        self.spin_sim_weight_struct.setDecimals(2)
        self.spin_sim_weight_struct.setValue(float(getattr(self.config, "similar_weight_structure", 0.20)))
        row_crit_struct.addWidget(self.spin_sim_weight_struct)
        criteria_layout.addLayout(row_crit_struct)

        row_tag_df = QHBoxLayout()
        row_tag_df.addWidget(QLabel("Max note per tag informativo (filtro rumore DF):"))
        self.spin_sim_tag_max_df = QSpinBox()
        self.spin_sim_tag_max_df.setRange(10, 2000)
        self.spin_sim_tag_max_df.setSingleStep(10)
        self.spin_sim_tag_max_df.setValue(int(getattr(self.config, "similar_tag_max_df", 250)))
        row_tag_df.addWidget(self.spin_sim_tag_max_df)
        row_tag_df.addStretch()
        criteria_layout.addLayout(row_tag_df)

        tab_similar_layout.addWidget(criteria_group)
        tab_similar_layout.addStretch()

        self.tab_widget.addTab(self._wrap_scroll(tab_similar), "Carte simili")

        # =================================================================
        # TAB 3: Modelli (Chat ed Embedding)
        # =================================================================
        tab_models = QWidget()
        tab_models_layout = QVBoxLayout(tab_models)

        chat_group = QGroupBox("Modello Chat (Decomposizione Concettuale)")
        chat_layout = QVBoxLayout(chat_group)

        row_chat_preset = QHBoxLayout()
        row_chat_preset.addWidget(QLabel("Preset:"))
        self.combo_chat_preset = QComboBox()
        self.combo_chat_preset.addItems(["LM Studio Locale (http://127.0.0.1:1234/v1)", "OpenRouter", "Custom"])
        self.combo_chat_preset.currentIndexChanged.connect(self._on_chat_preset_changed)
        row_chat_preset.addWidget(self.combo_chat_preset)
        chat_layout.addLayout(row_chat_preset)

        row_chat_url = QHBoxLayout()
        row_chat_url.addWidget(QLabel("Base URL:"))
        self.txt_chat_url = QLineEdit()
        row_chat_url.addWidget(self.txt_chat_url)
        chat_layout.addLayout(row_chat_url)

        row_chat_key = QHBoxLayout()
        row_chat_key.addWidget(QLabel("API Key:"))
        self.txt_chat_key = QLineEdit()
        self.txt_chat_key.setEchoMode(QLineEdit.EchoMode.Password)
        row_chat_key.addWidget(self.txt_chat_key)
        chat_layout.addLayout(row_chat_key)

        row_chat_model = QHBoxLayout()
        row_chat_model.addWidget(QLabel("Modello:"))
        self.combo_chat_model = QComboBox()
        self.combo_chat_model.setEditable(True)
        if hasattr(self.combo_chat_model, "setMinimumContentsLength"):
            self.combo_chat_model.setMinimumContentsLength(24)
        if hasattr(QComboBox, "SizeAdjustPolicy") and hasattr(self.combo_chat_model, "setSizeAdjustPolicy"):
            self.combo_chat_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row_chat_model.addWidget(self.combo_chat_model, 1)

        btn_fetch_chat = QPushButton("Carica modelli")
        btn_fetch_chat.clicked.connect(self._fetch_chat_models)
        row_chat_model.addWidget(btn_fetch_chat)

        btn_test_chat = QPushButton("Test")
        btn_test_chat.clicked.connect(self._test_chat_connection)
        row_chat_model.addWidget(btn_test_chat)
        chat_layout.addLayout(row_chat_model)

        self.chk_chat_schema = QCheckBox("Forza output JSON strutturato via schema (sperimentale, disattivato di default)")
        chat_layout.addWidget(self.chk_chat_schema)

        tab_models_layout.addWidget(chat_group)

        embed_group = QGroupBox("Modello Embedding (Indice Vettoriale)")
        embed_layout = QVBoxLayout(embed_group)

        row_embed_preset = QHBoxLayout()
        row_embed_preset.addWidget(QLabel("Preset:"))
        self.combo_embed_preset = QComboBox()
        self.combo_embed_preset.addItems(["LM Studio Locale (http://127.0.0.1:1234/v1)", "OpenRouter", "Custom"])
        self.combo_embed_preset.currentIndexChanged.connect(self._on_embed_preset_changed)
        row_embed_preset.addWidget(self.combo_embed_preset)
        embed_layout.addLayout(row_embed_preset)

        row_embed_url = QHBoxLayout()
        row_embed_url.addWidget(QLabel("Base URL:"))
        self.txt_embed_url = QLineEdit()
        row_embed_url.addWidget(self.txt_embed_url)
        embed_layout.addLayout(row_embed_url)

        row_embed_key = QHBoxLayout()
        row_embed_key.addWidget(QLabel("API Key:"))
        self.txt_embed_key = QLineEdit()
        self.txt_embed_key.setEchoMode(QLineEdit.EchoMode.Password)
        row_embed_key.addWidget(self.txt_embed_key)
        embed_layout.addLayout(row_embed_key)

        row_embed_model = QHBoxLayout()
        row_embed_model.addWidget(QLabel("Modello:"))
        self.combo_embed_model = QComboBox()
        self.combo_embed_model.setEditable(True)
        if hasattr(self.combo_embed_model, "setMinimumContentsLength"):
            self.combo_embed_model.setMinimumContentsLength(24)
        if hasattr(QComboBox, "SizeAdjustPolicy") and hasattr(self.combo_embed_model, "setSizeAdjustPolicy"):
            self.combo_embed_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row_embed_model.addWidget(self.combo_embed_model, 1)

        btn_fetch_embed = QPushButton("Carica modelli")
        btn_fetch_embed.clicked.connect(self._fetch_embed_models)
        row_embed_model.addWidget(btn_fetch_embed)

        btn_test_embed = QPushButton("Test")
        btn_test_embed.clicked.connect(self._test_embed_connection)
        row_embed_model.addWidget(btn_test_embed)
        embed_layout.addLayout(row_embed_model)

        row_strategy = QHBoxLayout()
        row_strategy.addWidget(QLabel("Strategia linguistica:"))
        self.combo_strategy = QComboBox()
        self.combo_strategy.addItem("Traduzione concettuale in inglese (consigliato)", "translate_to_en")
        self.combo_strategy.addItem("Multilingua diretto", "multilingual_direct")
        row_strategy.addWidget(self.combo_strategy)
        embed_layout.addLayout(row_strategy)

        tab_models_layout.addWidget(embed_group)
        tab_models_layout.addStretch()

        self.tab_widget.addTab(self._wrap_scroll(tab_models), "Modelli")

        # =================================================================
        # TAB 4: Indice (Campi per tipo di nota e tag)
        # =================================================================
        tab_index = QWidget()
        tab_index_layout = QVBoxLayout(tab_index)

        fields_group = QGroupBox("Campi Indicizzati per Tipo di Nota")
        fields_layout = QVBoxLayout(fields_group)

        model_select_row = QHBoxLayout()
        model_select_row.addWidget(QLabel("Tipo di Nota:"))
        self.combo_note_models = QComboBox()
        self.combo_note_models.currentIndexChanged.connect(self._on_note_model_selected)
        model_select_row.addWidget(self.combo_note_models)
        fields_layout.addLayout(model_select_row)

        self.list_fields = QListWidget()
        self.list_fields.setMaximumHeight(100)
        fields_layout.addWidget(self.list_fields)

        self.chk_index_tags = QCheckBox("Indicizza anche i tag delle note")
        self.chk_index_tags.setChecked(self.config.index_tags)
        fields_layout.addWidget(self.chk_index_tags)

        tab_index_layout.addWidget(fields_group)
        tab_index_layout.addStretch()

        self.tab_widget.addTab(self._wrap_scroll(tab_index), "Indice")

        # =================================================================
        # TAB 5: Interfaccia (Posizione del menu)
        # =================================================================
        tab_ui = QWidget()
        tab_ui_layout = QVBoxLayout(tab_ui)

        ui_group = QGroupBox("Posizione del Menu Smart Search")
        ui_layout = QVBoxLayout(ui_group)

        row_menu = QHBoxLayout()
        row_menu.addWidget(QLabel("Posizione del menu:"))
        self.combo_menu_location = QComboBox()
        self.combo_menu_location.addItem("Menu Strumenti (default)", "tools")
        self.combo_menu_location.addItem("Barra principale dei menu (Smart Search)", "menubar")
        row_menu.addWidget(self.combo_menu_location)
        ui_layout.addLayout(row_menu)

        lbl_menu_hint = QLabel("La modifica della posizione del menu sarà effettiva al prossimo riavvio di Anki.")
        lbl_menu_hint.setWordWrap(True)
        lbl_menu_hint.setStyleSheet("color: gray; font-style: italic;")
        ui_layout.addWidget(lbl_menu_hint)

        tab_ui_layout.addWidget(ui_group)

        log_group = QGroupBox("Log di debug")
        log_layout = QVBoxLayout(log_group)

        self.lbl_log_info = QLabel("")
        self.lbl_log_info.setWordWrap(True)
        self.lbl_log_info.setStyleSheet("color: gray;")
        log_layout.addWidget(self.lbl_log_info)

        log_btn_row = QHBoxLayout()
        btn_view_log = QPushButton("Visualizza log…")
        btn_view_log.clicked.connect(self._open_log_viewer)
        log_btn_row.addWidget(btn_view_log)

        btn_open_log_ext = QPushButton("Apri file di log")
        btn_open_log_ext.clicked.connect(self._open_log_file_external)
        log_btn_row.addWidget(btn_open_log_ext)

        btn_clear_log = QPushButton("Svuota log")
        btn_clear_log.clicked.connect(self._clear_debug_log)
        log_btn_row.addWidget(btn_clear_log)
        log_btn_row.addStretch()
        log_layout.addLayout(log_btn_row)

        tab_ui_layout.addWidget(log_group)
        tab_ui_layout.addStretch()

        self._refresh_log_status_label()

        self.tab_widget.addTab(self._wrap_scroll(tab_ui), "Interfaccia")

        # Add TabWidget to main layout
        layout.addWidget(self.tab_widget)

        # Bottom Buttons
        btn_layout = QHBoxLayout()
        btn_layout.addStretch()

        btn_cancel = QPushButton("Annulla")
        btn_cancel.clicked.connect(self.reject)
        btn_layout.addWidget(btn_cancel)

        btn_save = QPushButton("Salva")
        btn_save.setDefault(True)
        btn_save.clicked.connect(self._save_settings)
        btn_layout.addWidget(btn_save)

        layout.addLayout(btn_layout)

        self._populate_note_models()

    def _load_config_to_ui(self) -> None:
        current_thresh = self.config.get_min_similarity_threshold()
        self.slider_thresh.setValue(int(round(current_thresh * 100)))
        self.lbl_thresh_val.setText(f"{current_thresh:.2f}")
        self.spin_kw_thresh.setValue(float(getattr(self.config, "keyword_min_similarity", 0.55)))
        self.chk_keyword_translate.setChecked(bool(getattr(self.config, "keyword_translate", True)))

        self.spin_max_notes.setValue(getattr(self.config, "max_notes_per_concept", 10))
        self.spin_rel_window.setValue(getattr(self.config, "relative_score_window", 0.05))
        self.spin_max_cards.setValue(getattr(self.config, "max_cards_per_unit", 150))
        self.chk_fts.setChecked(self.config.hybrid_dense_weight < 1.0)

        self.chk_llm_verify.setChecked(self.config.enable_llm_verification)
        self.chk_include_active.setChecked(self.config.include_active_cards_in_filtered_deck)
        self.chk_background_search.setChecked(bool(getattr(self.config, "run_search_in_background", True)))

        idx_naming = self.combo_naming.findData(self.config.batch_deck_naming_style)
        if idx_naming != -1:
            self.combo_naming.setCurrentIndex(idx_naming)

        self.txt_chat_url.setText(self.config.chat_base_url)
        self.txt_chat_key.setText(self.config.chat_api_key)
        self.combo_chat_model.setCurrentText(self.config.chat_model)
        self.chk_chat_schema.setChecked(getattr(self.config, "chat_use_json_schema", False))

        self.txt_embed_url.setText(self.config.embed_base_url)
        self.txt_embed_key.setText(self.config.embed_api_key)
        self.combo_embed_model.setCurrentText(self.config.embed_model)

        # Preset selection
        if "127.0.0.1" in self.config.chat_base_url:
            self.combo_chat_preset.setCurrentIndex(0)
        elif "openrouter" in self.config.chat_base_url:
            self.combo_chat_preset.setCurrentIndex(1)
        else:
            self.combo_chat_preset.setCurrentIndex(2)

        if "127.0.0.1" in self.config.embed_base_url:
            self.combo_embed_preset.setCurrentIndex(0)
        elif "openrouter" in self.config.embed_base_url:
            self.combo_embed_preset.setCurrentIndex(1)
        else:
            self.combo_embed_preset.setCurrentIndex(2)

        idx_strat = self.combo_strategy.findData(self.config.embed_language_strategy)
        if idx_strat != -1:
            self.combo_strategy.setCurrentIndex(idx_strat)

        idx_scope = self.combo_similar_scope.findData(getattr(self.config, "similar_scope", "query"))
        if idx_scope != -1:
            self.combo_similar_scope.setCurrentIndex(idx_scope)
        self.txt_similar_custom.setText(getattr(self.config, "similar_custom_query", ""))
        self.txt_similar_custom.setEnabled(getattr(self.config, "similar_scope", "query") == "custom")
        self.spin_similar_score.setValue(getattr(self.config, "similar_min_score", 0.70))
        self.spin_similar_max_notes.setValue(getattr(self.config, "similar_max_notes", 20))

        self.chk_sim_use_emb.setChecked(bool(getattr(self.config, "similar_use_embeddings", True)))
        self.chk_sim_use_tags.setChecked(bool(getattr(self.config, "similar_use_tags", True)))
        self.chk_sim_use_struct.setChecked(bool(getattr(self.config, "similar_use_structure", True)))
        self.spin_sim_weight_emb.setValue(float(getattr(self.config, "similar_weight_embedding", 0.55)))
        self.spin_sim_weight_tags.setValue(float(getattr(self.config, "similar_weight_tags", 0.25)))
        self.spin_sim_weight_struct.setValue(float(getattr(self.config, "similar_weight_structure", 0.20)))
        self.spin_sim_tag_max_df.setValue(int(getattr(self.config, "similar_tag_max_df", 250)))

        idx_menu = self.combo_menu_location.findData(getattr(self.config, "menu_location", "tools"))
        if idx_menu != -1:
            self.combo_menu_location.setCurrentIndex(idx_menu)

    def _on_similar_scope_changed(self, _index: int = 0) -> None:
        is_custom = self.combo_similar_scope.currentData() == "custom"
        self.txt_similar_custom.setEnabled(is_custom)

    def _on_thresh_slider_changed(self, val: int) -> None:
        thresh = val / 100.0
        self.lbl_thresh_val.setText(f"{thresh:.2f}")

    def _on_preview_last_search(self) -> None:
        storage = SearchDatabase()
        profile = ""
        try:
            if mw and hasattr(mw, "pm") and mw.pm and hasattr(mw.pm, "name"):
                profile = mw.pm.name or ""
        except Exception:
            profile = ""

        latest_runs = storage.get_latest_search_runs(profile=profile)
        valid_runs = [r for r in latest_runs if r.concept_coverage and not r.unit_error]
        if not valid_runs:
            QMessageBox.information(
                self,
                "Anteprima Ricerca",
                "Nessuna ricerca precedente con concetti estratti trovata nel profilo corrente.",
            )
            return

        thresh = self.slider_thresh.value() / 100.0
        kw_thresh = self.spin_kw_thresh.value()
        rel_window = self.spin_rel_window.value()
        max_notes_concept = self.spin_max_notes.value()
        max_cards_unit = self.spin_max_cards.value()
        alpha = 0.78 if self.chk_fts.isChecked() else 1.0

        active_mid = self.config.get_active_model_id()
        pipeline = SmartSearchPipeline(self.config, storage, self.ai_client)

        candidate_nids = None
        if self.col and hasattr(self.col, "find_notes"):
            try:
                candidate_nids = set(self.col.find_notes(self.config.get_effective_search_query()))
            except Exception:
                candidate_nids = None

        unit_summaries = []
        total_notes = 0
        total_cards = 0

        for run in valid_runs:
            concepts = [
                ExtractedConcept(
                    topic_it=c.get("topic_it", ""),
                    claim_en=c.get("claim_en", ""),
                    keywords_en=c.get("keywords_en", []),
                    keywords_it=c.get("keywords_it", []),
                    quote_it=c.get("quote_it", ""),
                    source=str(c.get("source", "llm")),
                )
                for c in run.concept_coverage
                if c.get("claim_en") or c.get("topic_it")
            ]
            if not concepts:
                continue

            eff_thresh = kw_thresh if any(c.source == "keyword" for c in concepts) else thresh

            try:
                candidates = pipeline.retrieve_for_concepts(
                    concepts=concepts,
                    active_model_id=active_mid,
                    candidate_nids=candidate_nids,
                    min_threshold=eff_thresh,
                    relative_score_window=rel_window,
                    max_notes_per_concept=max_notes_concept,
                    max_cards_per_unit=max_cards_unit,
                    hybrid_dense_weight=alpha,
                )
            except Exception as e:
                unit_summaries.append(f"• {run.unit_title}: Errore calcolo ({e})")
                continue

            n_notes = len(candidates)
            cids_count = n_notes
            if self.col and candidates:
                try:
                    cand_nids = [c.nid for c in candidates]
                    susp_cids, act_cids = resolve_notes_to_cards(self.col, cand_nids, self.config.selected_decks)
                    cids_count = len(susp_cids) + len(act_cids)
                except Exception:
                    cids_count = n_notes

            cov_items = pipeline.last_concept_coverage
            cov_full = sum(1 for cov in cov_items if cov.status == "covered")
            cov_tot = len(cov_items)
            pct = int(round((cov_full / cov_tot) * 100)) if cov_tot > 0 else 0

            unit_summaries.append(
                f"• {run.unit_title}:\n"
                f"   Note: {n_notes} ({cids_count} carte) — Copertura: {cov_full}/{cov_tot} ({pct}%)"
            )
            total_notes += n_notes
            total_cards += cids_count

        msg = (
            f"Parametri anteprima:\n"
            f"Soglia: {thresh:.2f} | Finestra: {rel_window:.2f} | Max note/concetto: {max_notes_concept}\n"
            f"Max carte/unità: {max_cards_unit} | FTS: {'Attivo (0.78)' if alpha < 1.0 else 'Solo denso (1.0)'}\n\n"
            + "\n\n".join(unit_summaries)
            + f"\n\nTotale stimato: {total_notes} note ({total_cards} carte)"
        )

        QMessageBox.information(self, "Anteprima Risultati", msg)

    def _on_chat_preset_changed(self, idx: int) -> None:
        if idx == 0:
            self.txt_chat_url.setText("http://127.0.0.1:1234/v1")
        elif idx == 1:
            self.txt_chat_url.setText("https://openrouter.ai/api/v1")

    def _on_embed_preset_changed(self, idx: int) -> None:
        if idx == 0:
            self.txt_embed_url.setText("http://127.0.0.1:1234/v1")
        elif idx == 1:
            self.txt_embed_url.setText("https://openrouter.ai/api/v1")

    def _fetch_chat_models(self) -> None:
        url = self.txt_chat_url.text().strip()
        key = self.txt_chat_key.text().strip()
        try:
            models = self.ai_client.list_models(url, key)
            self.combo_chat_model.clear()
            self.combo_chat_model.addItems(models)
            QMessageBox.information(self, "Modelli Caricati", f"Trovati {len(models)} modelli disponibili.")
        except Exception as e:
            QMessageBox.critical(self, "Errore", f"Impossibile caricare i modelli:\n{e}")

    def _fetch_embed_models(self) -> None:
        url = self.txt_embed_url.text().strip()
        key = self.txt_embed_key.text().strip()
        try:
            models = self.ai_client.list_models(url, key)
            self.combo_embed_model.clear()
            self.combo_embed_model.addItems(models)
            QMessageBox.information(self, "Modelli Caricati", f"Trovati {len(models)} modelli disponibili.")
        except Exception as e:
            QMessageBox.critical(self, "Errore", f"Impossibile caricare i modelli:\n{e}")

    def _test_chat_connection(self) -> None:
        url = self.txt_chat_url.text().strip()
        key = self.txt_chat_key.text().strip()
        ok = self.ai_client.test_connection(url, key)
        if ok:
            QMessageBox.information(self, "Connessione", "Connessione riuscita all'endpoint Chat LLM.")
        else:
            QMessageBox.critical(self, "Connessione", "Impossibile connettersi all'endpoint specificato.")

    def _test_embed_connection(self) -> None:
        url = self.txt_embed_url.text().strip()
        key = self.txt_embed_key.text().strip()
        ok = self.ai_client.test_connection(url, key)
        if ok:
            QMessageBox.information(self, "Connessione", "Connessione riuscita all'endpoint Embedding Model.")
        else:
            QMessageBox.critical(self, "Connessione", "Impossibile connettersi all'endpoint specificato.")

    def _populate_note_models(self) -> None:
        self.combo_note_models.clear()
        if not self.col:
            return
        for m in sorted(self.col.models.all(), key=lambda x: x.get("name", "")):
            self.combo_note_models.addItem(m.get("name", ""), m.get("id"))
        self._on_note_model_selected(0)

    def _on_note_model_selected(self, index: int) -> None:
        self.list_fields.clear()
        if not self.col or index < 0:
            return
        m_name = self.combo_note_models.currentText()
        mid = self.combo_note_models.currentData()
        model = self.col.models.get(mid)
        if not model:
            return

        available_fields = [f["name"] for f in model.get("flds", [])]
        configured_fields = set(self.config.get_indexed_fields_for_model(m_name, available_fields))

        for fld in available_fields:
            item = QListWidgetItem(fld)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if fld in configured_fields else Qt.CheckState.Unchecked)
            self.list_fields.addItem(item)

    def _save_settings(self) -> None:
        thresh = self.slider_thresh.value() / 100.0
        self.config.sensitivity = max(0.0, min(1.0, round((0.70 - thresh) / 0.20, 2)))
        self.config.keyword_min_similarity = round(self.spin_kw_thresh.value(), 2)
        self.config.keyword_translate = self.chk_keyword_translate.isChecked()
        self.config.max_notes_per_concept = self.spin_max_notes.value()
        self.config.relative_score_window = round(self.spin_rel_window.value(), 4)
        self.config.max_cards_per_unit = self.spin_max_cards.value()
        self.config.hybrid_dense_weight = 0.78 if self.chk_fts.isChecked() else 1.0

        self.config.enable_llm_verification = self.chk_llm_verify.isChecked()
        self.config.include_active_cards_in_filtered_deck = self.chk_include_active.isChecked()
        self.config.run_search_in_background = self.chk_background_search.isChecked()
        self.config.batch_deck_naming_style = self.combo_naming.currentData() or "dash"

        self.config.chat_base_url = self.txt_chat_url.text().strip()
        self.config.chat_api_key = self.txt_chat_key.text().strip()
        self.config.chat_model = self.combo_chat_model.currentText().strip()
        self.config.chat_use_json_schema = self.chk_chat_schema.isChecked()

        self.config.embed_base_url = self.txt_embed_url.text().strip()
        self.config.embed_api_key = self.txt_embed_key.text().strip()
        self.config.embed_model = self.combo_embed_model.currentText().strip()
        self.config.embed_language_strategy = self.combo_strategy.currentData() or "translate_to_en"
        self.config.index_tags = self.chk_index_tags.isChecked()

        self.config.similar_scope = self.combo_similar_scope.currentData() or "query"
        self.config.similar_custom_query = self.txt_similar_custom.text().strip()
        self.config.similar_min_score = round(self.spin_similar_score.value(), 2)
        self.config.similar_max_notes = self.spin_similar_max_notes.value()
        self.config.similar_use_embeddings = self.chk_sim_use_emb.isChecked()
        self.config.similar_use_tags = self.chk_sim_use_tags.isChecked()
        self.config.similar_use_structure = self.chk_sim_use_struct.isChecked()
        self.config.similar_weight_embedding = round(self.spin_sim_weight_emb.value(), 2)
        self.config.similar_weight_tags = round(self.spin_sim_weight_tags.value(), 2)
        self.config.similar_weight_structure = round(self.spin_sim_weight_struct.value(), 2)
        self.config.similar_tag_max_df = self.spin_sim_tag_max_df.value()
        self.config.menu_location = self.combo_menu_location.currentData() or "tools"

        # Save selected fields for active model
        m_name = self.combo_note_models.currentText()
        if m_name:
            checked_fields = []
            for i in range(self.list_fields.count()):
                it = self.list_fields.item(i)
                if it.checkState() == Qt.CheckState.Checked:
                    checked_fields.append(it.text())
            if checked_fields:
                self.config.indexed_fields_by_model[m_name] = checked_fields

        self.config.save()
        self.accept()

    def _refresh_log_status_label(self) -> None:
        path = get_log_file_path()
        size_kb = round(get_log_file_size_bytes() / 1024.0, 1)
        self.lbl_log_info.setText(f"Percorso: {path} ({size_kb} KB)")

    def _open_log_viewer(self) -> None:
        dlg = LogViewerDialog(parent=self)
        dlg.exec()
        self._refresh_log_status_label()

    def _open_log_file_external(self) -> None:
        path = get_log_file_path()
        if not os.path.exists(path):
            with open(path, "a", encoding="utf-8"):
                pass
        try:
            try:
                from aqt.qt import QDesktopServices, QUrl  # type: ignore
            except ImportError:
                from PyQt6.QtCore import QUrl  # type: ignore
                from PyQt6.QtGui import QDesktopServices  # type: ignore

            if QDesktopServices.openUrl(QUrl.fromLocalFile(path)):
                return
        except Exception:
            pass

        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", path])
            elif os.name == "nt":
                os.startfile(path)  # type: ignore[attr-defined]
            else:
                subprocess.Popen(["xdg-open", path])
        except Exception as e:
            QMessageBox.warning(self, "Errore", f"Impossibile aprire il file di log:\n{e}")

    def _clear_debug_log(self) -> None:
        clear_log_file()
        self._refresh_log_status_label()
        QMessageBox.information(self, "Log svuotato", "Il file di log di debug è stato svuotato.")
