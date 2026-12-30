"""Run from the project folder: python -m unittest discover tests"""
import io
import os
import sys
import tempfile
import types
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def read_file(path):
    if not os.path.splitext(path)[1]:
        raise ValueError("Unsupported file format: ")
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text == "broken":
        raise ValueError("broken file")
    return text, {"method": "text"}


# app.py only needs these names from rag.py, whose models are too heavy for a test
rag = types.ModuleType("rag")
for name in ("load_document", "load_index", "embed_texts", "search_external_index", "search_document_chunks",
             "ask_gemini_enhanced", "run_document_verifier", "run_brief_mode", "run_full_verification",
             "SentenceTransformer", "torch"):
    setattr(rag, name, None)
rag.load_document_with_info = read_file
rag.chunk_text = lambda text: [text]
rag.FULL_DOC_ANSWER_CHARS = 24000


class AppTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.before, cls.folder = os.getcwd(), tempfile.TemporaryDirectory()
        os.chdir(cls.folder.name)                     # app.py creates uploads/ in the current folder
        real, sys.modules["rag"] = sys.modules.get("rag"), rag
        try:
            import app
        finally:
            sys.modules.pop("rag")
            if real:
                sys.modules["rag"] = real
        app.model_loaded = True
        cls.client = app.app.test_client()

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.before)
        cls.folder.cleanup()

    def upload(self, name="contract.txt", text="The rent is 100."):
        return self.client.post("/api/upload", data={"file": (io.BytesIO(text.encode()), name)})

    def test_the_page_is_served(self):
        with self.client.get("/") as page:
            self.assertEqual(page.status_code, 200)
            self.assertIn(b"<html", page.data)

    def test_no_other_file_of_the_project_is_served(self):
        for path in ("/rag.py", "/app.py", "/README.md", "/.env", "/uploads/", "/tests/test_app.py", "/../app.py"):
            with self.client.get(path) as answer:
                self.assertEqual(answer.status_code, 404, path)

    def test_ids_cannot_be_guessed_and_never_collide(self):
        ids = [self.upload().get_json()["file_id"] for _ in range(20)]      # all within a second or two
        self.assertEqual(len(set(ids)), 20)
        self.assertTrue(all(len(i) == 32 for i in ids))

    def test_the_uploaded_file_does_not_stay_on_disk(self):
        self.assertEqual(self.upload().status_code, 200)
        self.assertEqual(os.listdir("uploads"), [])
        self.assertEqual(self.upload(text="broken").status_code, 500)
        self.assertEqual(os.listdir("uploads"), [])

    def test_an_upload_works_when_the_file_cannot_be_deleted(self):
        with mock.patch("os.remove", side_effect=PermissionError("in use")):
            self.assertEqual(self.upload().status_code, 200)
        for name in os.listdir("uploads"):
            os.remove(os.path.join("uploads", name))

    def test_a_name_in_hindi_keeps_its_type(self):
        answer = self.upload("अनुबंध.txt")
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(answer.get_json()["filename"], "अनुबंध.txt")

    def test_the_documents_of_others_are_not_listed(self):
        self.upload()
        self.assertEqual(self.client.get("/api/documents").status_code, 404)

    def test_a_cleared_document_is_gone(self):
        file_id = self.upload().get_json()["file_id"]
        self.assertEqual(self.client.get(f"/api/document/{file_id}").status_code, 200)
        self.assertEqual(self.client.delete(f"/api/clear/{file_id}").status_code, 200)
        self.assertEqual(self.client.get(f"/api/document/{file_id}").status_code, 404)


if __name__ == "__main__":
    unittest.main()
