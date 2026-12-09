import io
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from main import main


class CliTests(unittest.TestCase):
    def setUp(self):
        self.settings = SimpleNamespace(
            db_path=Mock(spec=Path),
            data_dir=Path("custom-pdfs"),
            chunk_size=1000,
            chunk_overlap=150,
            embedding_model_id="test-embeddings",
            llm_model_id="test-generation",
            retriever_k=3,
        )
        self.loader = Mock()
        self.manager = Mock()
        self.build_chain = Mock()
        modules = patch.dict(sys.modules, {
            "config": SimpleNamespace(settings=self.settings),
            "ingestion": SimpleNamespace(load_and_chunk_documents=self.loader),
            "rag_chain": SimpleNamespace(build_rag_chain=self.build_chain),
            "vector_store": SimpleNamespace(VectorStoreManager=self.manager),
        })
        modules.start()
        self.addCleanup(modules.stop)

    def test_help_works_without_site_packages(self):
        script = Path(__file__).resolve().parents[1] / "main.py"
        result = subprocess.run(
            [sys.executable, "-S", str(script), "--help"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--ingest", result.stdout)
        self.assertIn("--chat", result.stdout)

    def test_ingest_with_no_chunks_does_not_initialize_embeddings(self):
        self.loader.return_value = []

        with self.assertLogs("main", level="ERROR") as logs:
            self.assertEqual(main(["--ingest"]), 1)

        self.assertIn(str(self.settings.data_dir), logs.output[0])
        self.manager.assert_not_called()

    def test_ingest_saves_chunks(self):
        chunks = [object()]
        self.loader.return_value = chunks

        self.assertEqual(main(["--ingest"]), 0)

        self.manager.return_value.build_and_save_index.assert_called_once_with(
            chunks, self.settings.db_path
        )

    def test_chat_without_index_does_not_initialize_models(self):
        self.settings.db_path.exists.return_value = False

        with self.assertLogs("main", level="ERROR") as logs:
            self.assertEqual(main(["--chat"]), 1)

        self.assertIn("--ingest", logs.output[0])
        self.manager.assert_not_called()
        self.build_chain.assert_not_called()

    def test_chat_stops_at_eof(self):
        with patch("builtins.input", side_effect=[EOFError, "quit"]) as read:
            with patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(main(["--chat"]), 0)

        read.assert_called_once()
        self.build_chain.return_value.invoke.assert_not_called()

    def test_chat_can_answer_then_exit(self):
        self.build_chain.return_value.invoke.return_value = {"answer": "local answer"}

        with patch("builtins.input", side_effect=["Question?", " EXIT "]):
            with patch("sys.stdout", new_callable=io.StringIO) as output:
                self.assertEqual(main(["--chat"]), 0)

        self.build_chain.return_value.invoke.assert_called_once_with({"input": "Question?"})
        self.assertIn("local answer", output.getvalue())
