"""Read-only integration test against real Anki notes via AnkiConnect.

Strictly read-only: only calls version, notesInfo, and findNotes.
Skips gracefully if AnkiConnect is not running (defaults to ANKICONNECT_URL or http://127.0.0.1:8765).
"""

import json
import os
import sys
import tempfile
import unittest
import urllib.request

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ankihub_searcher.storage import SearchDatabase
from ankihub_searcher.text_utils import clean_html_and_cloze, clean_tags


def _ac_url() -> str:
    return os.environ.get("ANKICONNECT_URL", "http://127.0.0.1:8765")


def _ac_readonly(action: str, **params):
    assert action in {"version", "notesInfo", "findNotes"}, f"Forbidden non-readonly action: {action}"
    req = urllib.request.Request(
        _ac_url(),
        json.dumps({"action": action, "version": 6, "params": params}).encode("utf-8"),
    )
    with urllib.request.urlopen(req, timeout=2) as resp:
        return json.loads(resp.read().decode("utf-8"))


class TestLiveAnkiConnectReadOnly(unittest.TestCase):
    def test_real_anking_notes_cleaning_and_fts_matching(self):
        try:
            ver = _ac_readonly("version")
            if not ver or ver.get("error"):
                self.skipTest("AnkiConnect not available")
        except Exception:
            self.skipTest(f"AnkiConnect not reachable on {_ac_url()}")

        nids = (_ac_readonly("findNotes", query="deck:*").get("result") or [])[:5]
        if not nids:
            self.skipTest("No notes found in AnkiConnect collection")

        info = _ac_readonly("notesInfo", notes=nids).get("result") or []
        self.assertGreaterEqual(len(info), 1)

        with tempfile.TemporaryDirectory() as tmpdir:
            db = SearchDatabase(os.path.join(tmpdir, "live_readonly_test.db"))
            try:
                batch = []
                search_token = None
                expected_nid = None
                for n in info:
                    nid = int(n["noteId"])
                    mid = int(n.get("modelId") or 1)
                    fields = n.get("fields") or {}
                    field_texts = [
                        clean_html_and_cloze(str(fobj.get("value", "")))
                        for fobj in fields.values()
                        if isinstance(fobj, dict)
                    ]
                    combined_text = "\n".join(t for t in field_texts if t).strip()
                    tags_clean = clean_tags(n.get("tags") or [])
                    batch.append((nid, mid, 1, "hash", combined_text, tags_clean))

                    self.assertNotIn("{{c1::", combined_text)
                    self.assertNotIn("<img", combined_text)

                    if search_token is None:
                        for raw_tok in combined_text.split():
                            tok = "".join(ch for ch in raw_tok if ch.isalnum())
                            if len(tok) >= 5:
                                search_token = tok
                                expected_nid = nid
                                break

                db.upsert_notes_content_batch(batch)
                if search_token and expected_nid is not None:
                    hits = db.search_fts([search_token])
                    self.assertTrue(any(nid == expected_nid for nid, _ in hits))
            finally:
                db.conn.close()


if __name__ == "__main__":
    unittest.main()
