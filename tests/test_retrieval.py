"""Offline contract tests. No real models, API credentials, or databases used."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config.config import Config
from modules.retrieval import RetrievalOptions, search_datasets
from modules.database import GseVectorManager
from modules import llm
import pandas as pd


class SQL:
    def __init__(self, ids=("GSE2", "GSE1")):
        self.ids, self.closed = ids, False
        self.calls = []
        self.last_search_counts = {}

    def search_integrated_smart(self, intent, query, limit, *, sample_limit=None, trace=None):
        self.calls.append((limit, sample_limit))
        if trace is not None:
            trace.update(counts={"gse_rows": len(self.ids), "gsm_rows": 0},
                         evidence_by_gse={gid: [{"source": "sql", "score": -2.0}] for gid in self.ids})
        return [{"gse_id": gid} for gid in self.ids]

    def get_gse_details_batch(self, ids):
        return [{"gse_id": gid, "title": "Title " + gid} for gid in reversed(ids)]

    def get_gse_by_id(self, gid):
        return {"gse_id": gid, "title": "Existing"} if gid in self.ids else None

    def close(self):
        self.closed = True


class Vector:
    last_search_counts = {"queried_chunks": 3}

    def __init__(self):
        self.calls = []

    def search_semantic_gse_ids(self, query, k=15, *, trace=None):
        self.calls.append(k)
        if trace is not None:
            trace.update(gse_order=["GSE2", "GSE3"], evidence_by_gse={gid: [
                {"source": "vector", "chunk_id": gid + "-chunk", "distance": 0.1}]
                for gid in ("GSE2", "GSE3")})
        return {"GSE2", "GSE3"}


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.sql = SQL()
        self.services = {"sql": self.sql, "vector": Vector()}
        guard = patch.object(llm.openai, "OpenAI", side_effect=AssertionError("Paid calls forbidden"))
        guard.start()
        self.addCleanup(guard.stop)

    def run_search(self, **overrides):
        config = dict(use_intent=False, use_verification=False, use_reranker=False)
        config.update(overrides)
        return search_datasets("liver", RetrievalOptions(**config), services=self.services)

    def test_original_stable_union_and_evidence_survive_database_order(self):
        result = self.run_search()
        self.assertEqual([x["gse_id"] for x in result["results"]], ["GSE2", "GSE1", "GSE3"])
        self.assertEqual(len(result["results"][0]["evidence"]), 2)
        json.dumps(result)

    def test_defaults_keep_original_L_10L_L_units(self):
        result = self.run_search(final_top_k=2)
        self.assertEqual(self.sql.calls[-1], (2, 20))
        self.assertEqual(self.services["vector"].calls[-1], 2)
        self.assertEqual(result["resolved_budgets"], {"sql_gse_rows": 2, "sql_gsm_rows": 20,
                                                    "vector_chunks": 2, "final_gses": 2})

    def test_explicit_budgets_are_independent_of_final_k(self):
        independent = dict(sql_gse_limit=3, sql_gsm_limit=40, vector_chunk_limit=8)
        first = self.run_search(final_top_k=1, **independent)
        second = self.run_search(final_top_k=3, **independent)
        self.assertEqual(first["candidates"], second["candidates"])
        self.assertEqual(self.sql.calls, [(3, 40), (3, 40)])
        self.assertEqual(self.services["vector"].calls, [8, 8])

    def test_duplicate_gses_keep_first_order_without_fusion(self):
        self.sql.ids = ("GSE2", "GSE2", "GSE1")
        result = self.run_search(use_vector=False)
        self.assertEqual([row["gse_id"] for row in result["results"]], ["GSE2", "GSE1"])
        self.assertNotIn("fusion_score", result["results"][0])

    def test_union_has_no_new_30_gse_cap(self):
        self.sql.ids = tuple(f"GSE{i}" for i in range(1, 42))
        result = self.run_search(use_vector=False, final_top_k=2)
        self.assertEqual(result["counts"]["merged_gse_candidates"], 41)
        self.assertEqual(len(result["results"]), 2)

    def test_vector_failure_is_degraded_not_empty_success(self):
        self.services["vector"] = lambda: (_ for _ in ()).throw(RuntimeError("secret-key"))
        result = self.run_search()
        self.assertEqual(result["status"], "degraded")
        self.assertEqual(len(result["results"]), 2)
        self.assertNotIn("secret-key", json.dumps(result))

    def test_empty_and_failed_are_distinct(self):
        self.sql.ids = ()
        self.assertEqual(self.run_search(use_vector=False)["status"], "empty")
        self.sql.search_integrated_smart = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError())
        self.assertEqual(self.run_search(use_vector=False)["status"], "error")

    def test_no_key_cannot_be_reported_as_full_method(self):
        result = self.run_search(use_verification=True, use_intent=True)
        self.assertEqual(result["status"], "degraded")
        self.assertEqual(result["effective_components"]["verification"], "disabled_no_key")

    def test_malformed_verification_falls_back_explicitly(self):
        for malformed in (None, [], ([{}], True), ([{"gse_id": "GSE999"}], True), ([], "yes")):
            with self.subTest(malformed=malformed):
                self.services["verifier"] = lambda *args: malformed
                result = search_datasets("liver", RetrievalOptions(use_intent=False, use_reranker=False),
                                         api_key="fake", services=self.services)
                self.assertEqual(result["status"], "degraded")
                self.assertEqual(len(result["results"]), 3)
                self.assertTrue(all(r["verification"] == "unavailable" for r in result["candidates"]))

    def test_verification_rejection_retains_all_candidate_evidence(self):
        self.services["verifier"] = lambda *args: ([{"gse_id": "GSE3"}], True)
        result = search_datasets("liver", RetrievalOptions(use_intent=False, use_reranker=False),
                                 api_key="fake", services=self.services)
        self.assertEqual([r["gse_id"] for r in result["results"]], ["GSE3"])
        self.assertEqual(len(result["candidates"]), 3)
        self.assertEqual(result["candidates"][0]["verification"], "rejected")

    def test_reranker_failure_keeps_candidate_order_and_null_scores(self):
        self.services["reranker"] = SimpleNamespace(rerank=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError()))
        result = self.run_search(use_reranker=True)
        self.assertEqual(result["status"], "degraded")
        self.assertTrue(all(r["rerank_score"] is None for r in result["results"]))

    def test_all_reranker_scores_survive_final_top_k(self):
        self.services["reranker"] = SimpleNamespace(rerank=lambda q, rows, top_n:
            [{**row, "rerank_score": float(i)} for i, row in enumerate(rows)])
        result = self.run_search(use_reranker=True, final_top_k=1)
        self.assertEqual(result["results"][0]["gse_id"], "GSE3")
        self.assertTrue(all(r["rerank_score"] is not None for r in result["candidates"]))

    def test_reranker_receives_original_metadata_not_trace_fields(self):
        calls = []
        def rerank(query, rows, top_n):
            calls.extend(rows)
            return [{**row, "rerank_score": 0.5} for row in rows]
        self.services["reranker"] = SimpleNamespace(rerank=rerank)
        result = self.run_search(use_reranker=True)
        self.assertTrue(all(set(row) == {"gse_id", "title", "summary", "overall_design"} for row in calls))
        self.assertTrue(result["results"][0]["evidence"])

    def test_factory_connection_closes_but_supplied_instance_does_not(self):
        self.run_search()
        self.assertFalse(self.sql.closed)
        self.services["sql"] = lambda: self.sql
        self.run_search()
        self.assertTrue(self.sql.closed)

    def test_exact_accession_never_loads_models(self):
        result = search_datasets("gse1", services={"sql": self.sql}, api_key="fake")
        self.assertEqual(result["ranking_policy"], "exact accession lookup")
        self.assertEqual(result["results"][0]["gse_id"], "GSE1")

    def test_invalid_budget_rejected(self):
        for value in (0, -1, 2.5, True):
            with self.assertRaises(ValueError):
                RetrievalOptions(final_top_k=value)


class ModelBoundaryTests(unittest.TestCase):
    def test_one_pubmed_chunk_can_link_more_than_30_gses(self):
        manager = GseVectorManager.__new__(GseVectorManager)
        manager.query_prefix, manager.embed_model = "", "local-test"
        manager.query_client = MagicMock()
        manager.query_client.embed.return_value = {"embeddings": [[0.1]]}
        collection = MagicMock()
        collection.count.return_value = 1
        ids = {f"GSE{i}" for i in range(1, 42)}
        collection.query.return_value = {"ids": [["pubmed-1"]], "documents": [["shared publication"]],
            "metadatas": [[{"linked_gses": ",".join(sorted(ids))}]], "distances": [[0.1]]}
        manager.vectorstore = SimpleNamespace(_collection=collection)
        self.assertEqual(manager.search_semantic_gse_ids("q", k=1), ids)
        self.assertEqual(collection.query.call_args.kwargs["n_results"], 1)

    def test_chromadb_distance_sort_and_linked_pubmed(self):
        manager = GseVectorManager.__new__(GseVectorManager)
        manager.query_prefix = "search_query: "
        manager.embed_model = "local-test"
        manager.query_client = MagicMock()
        manager.query_client.embed.return_value = {"embeddings": [[0.1, 0.2]], "model": "local-test", "prompt_eval_count": 3}
        collection = MagicMock()
        manager.vectorstore = SimpleNamespace(_collection=collection)
        collection.count.return_value = 3
        collection.query.return_value = {"ids": [["b", "a", "c"]], "documents": [["B", "A", "C"]],
            "metadatas": [[{"gse_id": "GSE2"}, {"linked_gses": "GSE1,GSE3"}, {"gse_id": "GSE1"}]],
            "distances": [[0.2, 0.1, 0.3]]}
        trace = {}
        result = manager.search_semantic_gse_ids("q", k=8, trace=trace)
        self.assertEqual(result, {"GSE1", "GSE2", "GSE3"})
        self.assertEqual(trace["gse_order"], ["GSE1", "GSE3", "GSE2"])
        self.assertEqual(len(trace["evidence_by_gse"]["GSE1"]), 2)
        self.assertIs(manager.query_client.embed.call_args.kwargs["truncate"], False)
        self.assertEqual(collection.query.call_args.kwargs["n_results"], 3)

    def test_complete_chip_prompt_and_unknown_relation_rejected(self):
        df = pd.DataFrame([{"gsm_id": f"GSM{i}", "title": "x" * 1000 + f"TAIL{i}"} for i in range(100)])
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=
            json.dumps({"design": [{"gsm_id": f"GSM{i}", "control_id": "GSM999"} for i in range(100)]})))])
        with patch.object(llm, "_chat_completion", return_value=response) as call:
            result = llm.analyze_chipseq_design(df, "fake", "", "model")
        prompt = call.call_args.kwargs["messages"][0]["content"]
        self.assertIn("TAIL99", prompt)
        self.assertIn("GSM50", prompt)
        self.assertIn("error", result)

    def test_llm_telemetry_has_usage_failure_and_no_key(self):
        response = SimpleNamespace(model="returned", id="request1", usage=SimpleNamespace(model_dump=lambda: {"total_tokens": 7}),
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"search_string":"liver"}'))])
        client = MagicMock()
        client.chat.completions.create.return_value = response
        events = []
        with patch.object(llm.openai, "OpenAI", return_value=client), llm.capture_model_calls(events):
            llm.expand_search_intent("liver", "SECRET", "https://example.invalid/v1", "asked")
            client.chat.completions.create.side_effect = RuntimeError("SECRET")
            llm.expand_search_intent("liver", "SECRET", "https://example.invalid/v1", "asked")
        self.assertEqual(events[0]["usage"]["total_tokens"], 7)
        self.assertEqual(events[1]["status"], "failed")
        self.assertNotIn("SECRET", json.dumps(events))


if __name__ == "__main__":
    unittest.main()
