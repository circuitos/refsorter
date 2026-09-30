import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

from artists import ensure_artists, load_artists
from browser_session import BrowserSession, SessionStopped, parse_reply, validate_shape
from catalog_refs import discover_images, load_catalog
from catalog_sessions import catalogue_sessions, recover_pending, session_artists, session_rebuild
from record_schema import RECORD_TOOL
from sorter import apply_plan, run_sort, undo_sort


def artwork():
    data = {key: "" for key in RECORD_TOOL["input_schema"]["properties"]}
    data.update(artist="Sorolla", artist_confidence="given", attribution_source="folder",
                title=None, title_confidence="unknown", movement="Impressionism",
                tags=["sunlight"], needs_review=False)
    return data


def painter(raw="Sorolla"):
    return dict(raw=raw, canonical="Joaquin Sorolla", born=1863, died=1923,
                living=False, confident=True, nationality="Spanish", movement="Impressionism",
                bio="Painter of light.", wiki="Joaquin_Sorolla")


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()

    def tearDown(self):
        self.temp.cleanup()

    def image(self, name="! PAINTERS/Sorolla/Mar y luz.jpg"):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (20, 30), "blue").save(path)
        return path

    def test_fenced_json_and_invalid_responses(self):
        schema = RECORD_TOOL["input_schema"]
        reply = json.dumps({"request_id": "abc", "data": artwork()})
        self.assertEqual(parse_reply("Here:\n```json\n" + reply + "\n```", "abc", schema), artwork())
        for bad in (reply[:-2], reply.replace('"abc"', '"other"'), "usage limit reached"):
            with self.assertRaises(ValueError):
                parse_reply(bad, "abc", schema)
        for key, value in [("artist_confidence", "certain"), ("tags", "one,two"),
                           ("artist", {"nested": 1}), ("needs_review", "false")]:
            invalid = artwork()
            invalid[key] = value
            with self.assertRaises(ValueError):
                validate_shape(invalid, schema)

    def test_progress_survives_failure_and_originals_unchanged(self):
        paths = [self.image(), self.image("! PAINTERS/Sorolla/Second.jpg")]
        originals = [p.read_bytes() for p in paths]
        session = Mock(provider="chatgpt")
        first = artwork()
        first["path"] = "../untrusted.jpg"
        session.request.side_effect = [first, SessionStopped("quota")]
        catalog = {}
        with self.assertRaises(SessionStopped):
            catalogue_sessions(self.root, paths, catalog, session, limit=0)
        saved = load_catalog(self.root)
        rel = str(paths[0].relative_to(self.root))
        self.assertEqual(list(saved), [rel])
        self.assertEqual(saved[rel]["path"], rel)
        self.assertIn("chatgpt web session", saved[rel]["catalogued_by"])
        self.assertEqual([p.read_bytes() for p in paths], originals)
        session.acknowledge.assert_called_once()
        session.request.side_effect = [artwork()]
        catalogue_sessions(self.root, paths, saved, session, limit=0)
        self.assertEqual(len(saved), 2)
        wiki = session_rebuild(self.root, saved)
        self.assertTrue(wiki.exists())
        self.assertTrue((self.root / "_database" / "catalog.csv").exists())

    def test_missing_artists_remain_retryable_and_user_edits_win(self):
        lookup = Mock(return_value=[])
        with patch("artists._artist_call", side_effect=AssertionError("API used")):
            ensure_artists(self.root, ["Sorolla"], [], lookup_fn=lookup)
            self.assertFalse(load_artists(self.root)["artists"])
            lookup.return_value = [painter()]
            ensure_artists(self.root, ["Sorolla"], [], lookup_fn=lookup)
            db_path = self.root / "_database" / "artists.json"
            db = load_artists(self.root)
            db["artists"]["Joaquin Sorolla"]["bio"] = "My edited biography"
            db_path.write_text(json.dumps(db), encoding="utf-8")
            ensure_artists(self.root, ["J. Sorolla"], [], lookup_fn=lambda *a: [painter("J. Sorolla")])
        self.assertEqual(load_artists(self.root)["artists"]["Joaquin Sorolla"]["bio"], "My edited biography")

    def test_artist_workflow_never_uses_api(self):
        session = Mock(provider="claude")
        session.request.return_value = {"painters": [painter()]}
        with patch("artists._artist_call", side_effect=AssertionError("API used")):
            session_artists(session, self.root, ["Sorolla"])
        self.assertIn("Joaquin Sorolla", load_artists(self.root)["artists"])
        session.request.return_value = {"painters": [painter("wrong")]}
        with self.assertRaises(SessionStopped):
            session_artists(session, self.root, ["Other painter"])

    def test_saved_response_recovers_without_browser_or_second_send(self):
        session = BrowserSession("chatgpt", self.root / "state.json", self.root / "profile")
        payload, schema = {"path": "work.jpg"}, RECORD_TOOL["input_schema"]
        import hashlib
        signature = hashlib.sha256(json.dumps(["instruction", payload, schema], sort_keys=True).encode()).hexdigest()
        session.pending = {"signature": signature, "request_id": "abc",
                           "response": json.dumps({"request_id": "abc", "data": artwork()})}
        session._save()
        restored = BrowserSession("chatgpt", session.state_path, self.root / "profile")
        self.assertEqual(restored.request("instruction", payload, schema), artwork())
        with self.assertRaises(SessionStopped):
            restored.request("different", payload, schema)
        restored.acknowledge()
        self.assertIsNone(json.loads(session.state_path.read_text()))

    def test_ambiguous_pending_request_is_not_resent(self):
        import hashlib
        payload, schema = {}, {"type": "object"}
        signature = hashlib.sha256(json.dumps(["x", payload, schema], sort_keys=True).encode()).hexdigest()
        session = BrowserSession("claude", self.root / "state.json", self.root / "profile", ask=lambda _: "")
        session.pending = {"signature": signature, "url": "https://claude.ai/new"}
        with self.assertRaises(SessionStopped):
            session.request("x", payload, schema)
        self.assertFalse(session._conversation_url("https://claude.ai.evil.example/chat/123"))
        self.assertTrue(session._conversation_url("https://claude.ai/chat/123"))

    def test_recovery_after_commit_does_not_resubmit(self):
        path = self.image()
        rel = str(path.relative_to(self.root))
        session = Mock(pending={"job": {"kind": "image", "path": rel}})
        recover_pending(session, self.root, {rel: artwork()})
        session.acknowledge.assert_called_once()
        session.request.assert_not_called()

    def test_database_images_are_never_scanned(self):
        path = self.image()
        self.image("_database/session/reference.jpg")
        self.assertEqual(discover_images(self.root), [path])

    def test_sort_preview_apply_and_undo_with_browser_lookup(self):
        path = self.image("loose.jpg")
        original = path.read_bytes()
        catalog = {"loose.jpg": dict(artwork(), path="loose.jpg")}
        rebuild = lambda cat: session_rebuild(self.root, cat)
        with patch("artists._artist_call", side_effect=AssertionError("API used")), \
                patch("sorter._ask", side_effect=["n", "e"]):
            run_sort(self.root, self.root, catalog, True, rebuild,
                     lookup_fn=lambda *args: [painter()])
        self.assertTrue(path.exists(), "Preview moved the original")
        apply_plan(self.root, catalog, rebuild)
        self.assertFalse(path.exists())
        self.assertEqual(len(catalog), 1)
        undo_sort(self.root, catalog, rebuild)
        self.assertEqual(path.read_bytes(), original)
        self.assertIn("loose.jpg", catalog)


if __name__ == "__main__":
    unittest.main()
