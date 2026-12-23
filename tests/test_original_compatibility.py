"""Regression fixtures use only the original tables and three-column attributes."""
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.config import Config
from modules.database import GseSqliteManager
from modules.retrieval import RetrievalOptions, search_datasets
from modules import llm


class OriginalSchemaTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "geo.db"
        writer = sqlite3.connect(self.path)
        writer.executescript("""
            CREATE TABLE gse_metadata (gse_id TEXT PRIMARY KEY,title TEXT,summary TEXT,
                overall_design TEXT,pubmed_id TEXT);
            CREATE TABLE gsm_metadata (gsm_id TEXT PRIMARY KEY,title TEXT,source_name TEXT,
                library_strategy TEXT,organism TEXT,description TEXT,treatment_protocol TEXT,
                growth_protocol TEXT,extract_protocol TEXT,data_processing TEXT);
            CREATE TABLE gse_gsm_map (gse_id TEXT,gsm_id TEXT,PRIMARY KEY(gse_id,gsm_id));
            CREATE TABLE gsm_attributes (gsm_id TEXT,key TEXT,value TEXT);
            CREATE VIRTUAL TABLE gse_fts USING fts5(title,summary,overall_design,
                content='gse_metadata',content_rowid='rowid');
            CREATE VIRTUAL TABLE gsm_fts USING fts5(title,source_name,description,treatment_protocol,
                growth_protocol,extract_protocol,data_processing,content='gsm_metadata',content_rowid='rowid');
        """)
        writer.executemany("INSERT INTO gse_metadata VALUES(?,?,?,?,?)", [
            ("GSE1", "liver", "", "", ""), ("GSE2", "liver", "", "", ""),
            ("GSE3", "brain", "", "", "")])
        writer.executemany("INSERT INTO gsm_metadata VALUES(?,?,?,?,?,?,?,?,?,?)", [
            (f"GSM{i}", "liver", "tissue", "RNA-Seq", "Homo sapiens", "", "", "", "protocol", "processing")
            for i in range(1, 2206)])
        writer.executemany("INSERT INTO gse_gsm_map VALUES(?,?)", [("GSE3", f"GSM{i}") for i in range(1, 2206)])
        writer.executemany("INSERT INTO gsm_attributes VALUES(?,?,?)", [
            ("GSM1", "tissue", "brain"), ("GSM1", "tissue", "liver"), ("GSM1", "tissue", "brain"),
            ("GSM1", "characteristics_ch2", "reference: pooled"),
            ("GSM1", "organism_ch2", "Mus musculus"),
            ("GSM1", "relation", "BioSample: SAMN1"),
            ("GSM2", "relation", "SRA: https://example.invalid/SRX2"),
            ("GSM2", "relation", "SRA: https://example.invalid/SRX3"),
            ("GSM2205", "tissue", "last-sample")])
        writer.execute("INSERT INTO gse_fts(gse_fts) VALUES('rebuild')")
        writer.execute("INSERT INTO gsm_fts(gsm_fts) VALUES('rebuild')")
        writer.commit()
        writer.close()
        self.db = GseSqliteManager(str(self.path))
        self.addCleanup(self.db.close)

    def test_original_sql_order_limits_and_gsm_mappings_are_preserved(self):
        trace = {}
        rows = self.db.search_integrated_smart({"error": "no key"}, "liver", 1, trace=trace)
        self.assertEqual([row["gse_id"] for row in rows], ["GSE1", "GSE3"])
        self.assertEqual(trace["counts"], {"gse_rows": 1, "gsm_rows": 10})
        self.assertEqual(len(rows[1]["matched_gsms"]), 10)
        self.assertEqual(trace["evidence_by_gse"]["GSE1"][0]["score"], rows[0]["score"])
        # Tracing does not change the original result or introduce a new GSE cap.
        self.assertEqual(rows, self.db.search_integrated_smart({"error": "no key"}, "liver", 1))

    def test_explicit_gsm_limit_is_optional_and_not_a_new_gse_limit(self):
        trace = {}
        self.db.search_integrated_smart({"search_string": '"liver"*'}, "ignored", 2,
                                       sample_limit=3, trace=trace)
        self.assertEqual(trace["counts"], {"gse_rows": 2, "gsm_rows": 3})

    def test_over_2000_samples_and_all_protocol_ids_survive(self):
        samples = self.db.get_gse_details("GSE3")["samples"]
        self.assertEqual(len(samples), 2205)
        ids = [row["gsm_id"] for row in samples]
        if hasattr(self.db.conn, "setlimit"):
            self.db.conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)
        attrs = self.db.get_batch_gsm_details(ids)
        groups = self.db.get_representative_gsm_metadata(ids, ["extract_protocol", "data_processing"])
        self.assertEqual(set(attrs), set(ids))
        self.assertEqual(attrs["GSM2205"]["tissue"], "last-sample")
        self.assertEqual(set(groups["unique_metadata"][0]["representative_gsm_ids"]), set(ids))
        self.assertEqual(groups["unique_metadata"][0]["count"], 2205)

    def test_multivalues_ch2_and_relation_without_srx_do_not_drop_following_samples(self):
        attrs = self.db.get_batch_gsm_details(["GSM1", "GSM2", "GSM2205"])
        self.assertEqual(attrs["GSM1"]["tissue"].splitlines(), ["brain", "liver"])
        self.assertEqual(attrs["GSM1"]["characteristics_ch2"], "reference: pooled")
        self.assertEqual(attrs["GSM1"]["organism_ch2"], "Mus musculus")
        self.assertEqual(attrs["GSM1"]["relation"], "BioSample: SAMN1")
        self.assertIn("SRX2", attrs["GSM2"]["relation"])
        self.assertIn("SRX3", attrs["GSM2"]["relation"])
        self.assertEqual(attrs["GSM2205"]["relation"], "No Raw Data")
        self.assertEqual([r["name"] for r in self.db._execute("PRAGMA table_info(gsm_attributes)")], ["gsm_id", "key", "value"])

    def test_sample_description_is_separate_and_matches_selected_ids(self):
        from components import ui_widgets as ui
        description = "library A\n" + "x" * 600 + " tail"
        with sqlite3.connect(self.path) as writer:
            writer.execute("UPDATE gsm_metadata SET description=? WHERE gsm_id='GSM2205'", (description,))
            writer.execute("UPDATE gsm_metadata SET description=NULL WHERE gsm_id='GSM2'")
            writer.execute("INSERT INTO gsm_attributes VALUES('GSM2205','description','submitter attribute')")
        with patch.object(ui.cfg, "DB_PATH", str(self.path)):
            data = ui.get_full_samples_data.__wrapped__("GSE3")
        self.assertEqual(len(data["sample_descriptions"]), 2205)
        self.assertNotIn("description", data["details"]["samples"][0])
        frame = data["full_df"].set_index("gsm_id", drop=False).loc[["GSM2205", "GSM2", "GSM1"]]
        named = ui.sample_naming_frame(frame, data["sample_descriptions"])
        self.assertEqual(list(named["gsm_metadata.description"]), [description, "", ""])
        self.assertEqual(named.loc["GSM2205", "description"], "submitter attribute")
        self.assertNotIn("gsm_metadata.description", frame)
        missing_only = frame.loc[["GSM2", "GSM1"]]
        self.assertIs(ui.sample_naming_frame(missing_only, data["sample_descriptions"]), missing_only)

    def test_legacy_database_without_description_can_provide_naming_input(self):
        from components import ui_widgets as ui
        with sqlite3.connect(self.path) as writer:
            writer.execute("ALTER TABLE gsm_metadata RENAME COLUMN description TO legacy_description")
        with patch.object(ui.cfg, "DB_PATH", str(self.path)):
            data = ui.get_full_samples_data.__wrapped__("GSE3")
        self.assertEqual(data["sample_descriptions"], {})
        self.assertEqual(len(data["full_df"]), 2205)
        self.assertIs(ui.sample_naming_frame(data["full_df"], data["sample_descriptions"]), data["full_df"])

    def test_fts_failure_is_not_a_confirmed_empty_search(self):
        result = search_datasets('"', RetrievalOptions(use_vector=False, use_reranker=False,
            use_intent=True, use_verification=False), api_key="mock-only",
            services={"sql": self.db, "intent": lambda *args: {"search_string": '"'}})
        self.assertEqual(result["status"], "error")
        self.assertEqual(result["errors"][0]["stage"], "sql")


class OriginalPromptTests(unittest.TestCase):
    def test_name_and_omics_keep_table_formats_not_json(self):
        import pandas as pd
        df = pd.DataFrame([{"gsm_id": "GSM1", "title": "A" * 400 + "TAIL", "relation": "unused", "gsm_link": "public-url"}])
        reply = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='{"gsm_map":{"GSM1":"RNA-seq"}}'))])
        with patch.object(llm, "_chat_completion", return_value=reply) as call:
            llm.generate_sample_names(df, "mock", "", "")
            name_prompt = call.call_args.kwargs["messages"][0]["content"]
            llm.identify_gsm_omics(df, {}, "protocol", "mock", "", "")
            omics_prompt = call.call_args.kwargs["messages"][0]["content"]
        self.assertIn("TAIL", name_prompt)
        self.assertNotIn('[{"gsm_id"', name_prompt)
        self.assertIn("| gsm_id", omics_prompt)
        self.assertIn("public-url", omics_prompt)

    def test_original_reranker_character_limits_remain(self):
        from modules.reranker import BioReranker
        model = BioReranker(Config())
        text = model._format_record({"title": "A" * 1500 + "HIDDEN", "summary": "B" * 1500 + "HIDDEN"})
        self.assertNotIn("HIDDEN", text)
        self.assertIn("A" * 1500, text)
        self.assertNotIn("TAIL", model._format_record({"other": "X" * 500 + "TAIL"}))


if __name__ == "__main__":
    unittest.main()
