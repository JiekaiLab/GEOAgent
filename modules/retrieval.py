"""Thin UI/headless wrapper around GEOAgent's original retrieval functions.

Defaults retain SQL GSE L / GSM 10L / vector L chunks / final L datasets. Explicit
row/chunk overrides support controlled experiments without changing UI defaults.
The candidate pool is a stable union, followed by the original verification and
cross-encoder. No reciprocal-rank fusion or additional GSE cap is applied.
"""
from dataclasses import asdict, dataclass
from time import perf_counter
from pathlib import Path
from typing import Optional
import re


@dataclass(frozen=True)
class RetrievalOptions:
    final_top_k: int = 10
    sql_gse_limit: Optional[int] = None
    sql_gsm_limit: Optional[int] = None
    vector_chunk_limit: Optional[int] = None
    use_sql: bool = True
    use_vector: bool = True
    use_verification: bool = True
    use_reranker: bool = True
    use_intent: bool = True

    def __post_init__(self):
        for name in ("final_top_k", "sql_gse_limit", "sql_gsm_limit", "vector_chunk_limit"):
            value = getattr(self, name)
            if name != "final_top_k" and value is None:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

    def resolved_budgets(self):
        return {"sql_gse_rows": self.sql_gse_limit or self.final_top_k,
                "sql_gsm_rows": self.sql_gsm_limit or self.final_top_k * 10,
                "vector_chunks": self.vector_chunk_limit or self.final_top_k,
                "final_gses": self.final_top_k}


def search_datasets(query, options=None, *, config=None, api_key="", base_url="",
                    model_name="", services=None, progress=None):
    """Search for GEO datasets.

    Args:
        query: Search text.
        options: Retrieval limits and enabled stages.
        config: Database paths and model settings.
        api_key, base_url, model_name: Settings for LLM calls.
        services: Optional SQLite, vector, and reranker objects or zero-argument
            functions that create them. May also supply intent and verifier
            functions. The caller closes any SQLite object it passes directly.
        progress: Optional function that receives each stage event.

    Returns:
        A dictionary with the following keys.

        schema_version: Format identifier, geoagent-retrieval-v1.
        query: Search text after stripping surrounding whitespace.
        status: Overall outcome (ok, empty, degraded, or error).
        config: Retrieval options supplied to this call.
        resolved_budgets: Actual limits for SQL, vector search, and final results.
        effective_components: Latest status other than running for each stage.
        results: Final ranked GSE records, limited to final_top_k.
        candidates: GSE records before filtering, with sources, evidence,
            and verification or reranking outcomes when available.
        data_paths: SQLite path, Chroma path, and collection name.
        model_config: Model settings used by the retrieval pipeline.
        stage_events: Ordered stage transitions and their timings.
        model_calls: Recorded model calls and their outcomes.
        errors: Recorded stage failures and error types.
        counts: Counts for retrieval stages, candidates, and final results.
        ranking_policy: Description of how results are ordered.
        elapsed_seconds: Runtime after the response is initialized.
    """
    from config.config import Config
    from modules.database import GseSqliteManager, GseVectorManager
    from modules.llm import expand_search_intent, filter_candidates_by_gse_id, capture_model_calls

    cfg, opts, services = config or Config(), options or RetrievalOptions(), services or {}
    query = query.strip()
    result = {
        "schema_version": "geoagent-retrieval-v1", "query": query, "status": "empty",
        "config": asdict(opts), "resolved_budgets": opts.resolved_budgets(), "effective_components": {}, "results": [], "candidates": [],
        "data_paths": {"sqlite": str(Path(cfg.DB_PATH).resolve()),
                       "chroma": str(Path(cfg.CHROMA_PERSIST_DIR).resolve()),
                       "collection": cfg.COLLECTION_NAME},
        "model_config": {"llm_requested": model_name, "embedding": cfg.EMBED_MODEL,
                         "embedding_query_prefix": cfg.EMBED_QUERY_PREFIX,
                         "reranker_path": str(cfg.RERANKER_MODEL_PATH),
                         "reranker_max_length": cfg.RERANKER_MAX_LENGTH},
        "stage_events": [], "model_calls": [], "errors": [], "counts": {},
        "ranking_policy": "original-compatible stable SQL/vector union; cross-encoder final; no reranker uses candidate order",
    }
    started = perf_counter()

    def event(stage, status, elapsed=0.0, **extra):
        row = {"stage": stage, "status": status, "seconds": elapsed, **extra}
        result["stage_events"].append(row)
        if status != "running":
            result["effective_components"][stage] = status
        if progress:
            progress(row)

    def failure(stage, exc):
        # Never serialize exception messages containing credentials or request URLs.
        row = {"stage": stage, "type": type(exc).__name__}
        result["errors"].append(row)
        return row

    def resource(name, default):
        value = services.get(name)
        return value() if callable(value) else value if value is not None else default()

    def run_stage(name, fn):
        event(name, "running")
        t = perf_counter()
        try:
            value = fn()
        except Exception as exc:
            error = failure(name, exc)
            event(name, "failed", perf_counter() - t, error=error)
            return None
        event(name, "ok", perf_counter() - t)
        return value

    if not query:
        result["elapsed_seconds"] = perf_counter() - started
        return result
    sql = run_stage("metadata", lambda: resource("sql", lambda: GseSqliteManager(cfg.DB_PATH)))
    if sql is None:
        result["status"] = "error"
        result["elapsed_seconds"] = perf_counter() - started
        return result
    try:
        if opts.use_sql and re.fullmatch(r"GSE\d+", query, re.I):
            row = run_stage("sql", lambda: sql.get_gse_by_id(query.upper()))
            if row:
                candidate = {**row, "rank": 1, "candidate_rank": 1,
                             "rerank_score": None, "verification": "accession_lookup",
                             "sources": [{"source": "sql", "rank": 1}],
                             "evidence": [{"source": "sql", "index": "accession",
                                           "record_id": row["gse_id"], "source_rank": 1}]}
                result["results"] = [candidate]
                result["candidates"] = [candidate]
            for stage in ("intent", "vector", "verification", "reranker"):
                event(stage, "skipped_accession_lookup")
            result["ranking_policy"] = "exact accession lookup"
            result["status"] = "error" if result["errors"] else "ok" if row else "empty"
            result["counts"] = {"returned": len(result["results"]), "merged_gse_candidates": len(result["results"])}
            return result
        # Interpret the question first. SQLite uses the original query as a fallback.
        intent = {"error": "disabled"}
        with capture_model_calls(result["model_calls"]):
            if opts.use_intent and api_key:
                intent = run_stage("intent", lambda: services.get("intent", expand_search_intent)(
                    query, api_key, base_url, model_name))
                if not isinstance(intent, dict) or "error" in intent:
                    failure("intent", ValueError())
                    event("intent", "failed")
                    intent = {"error": "unavailable"}
            else:
                event("intent", "disabled_no_key" if opts.use_intent else "disabled")

            # Recall GSEs through the enabled search branches.
            branches = {}
            limits = opts.resolved_budgets()
            sql_trace = {}
            if opts.use_sql:
                def sql_search():
                    rows = sql.search_integrated_smart(intent, query, limits["sql_gse_rows"],
                        sample_limit=limits["sql_gsm_rows"], trace=sql_trace)
                    return [{**row, "evidence": sql_trace.get("evidence_by_gse", {}).get(row["gse_id"], [])}
                            for row in rows]
                branches["sql"] = run_stage("sql", sql_search) or []
            else:
                event("sql", "disabled")
            if opts.use_vector:
                def vector_search():
                    manager = resource("vector", lambda: GseVectorManager(cfg))
                    trace = {}
                    try:
                        ids = manager.search_semantic_gse_ids(query, k=limits["vector_chunks"], trace=trace)
                    finally:
                        result["model_calls"].extend(trace.get("model_calls", getattr(manager, "last_run_events", [])))
                    result["counts"]["vector_work"] = trace.get("counts", getattr(manager, "last_search_counts", {}))
                    order = trace.get("gse_order", sorted(ids))
                    return [{"gse_id": gid, "evidence": trace.get("evidence_by_gse", {}).get(gid, [])}
                            for gid in order]
                branches["vector"] = run_stage("vector", vector_search) or []
            else:
                event("vector", "disabled")

            # Merge the two sources and fetch dataset metadata once.
            merged, branch_counts = _merge_candidates(branches)
            result["counts"].update(branch_counts)
            result["counts"]["sql_rows_examined"] = sql_trace.get("counts", {})
            details = run_stage("metadata_join", lambda: sql.get_gse_details_batch(list(merged))) or []
            candidates, missing = _attach_metadata(merged, details)
            if missing:
                result["errors"].append({"stage": "metadata_join", "type": "MissingGSE", "gse_ids": missing})
            result["candidates"] = candidates
            result["counts"].update(unmatched_vector_gses=len(missing), merged_gse_candidates=len(candidates))

            # Verify relevance, then rerank the candidates that remain.
            selected = candidates
            if opts.use_verification and api_key and candidates:
                def verify():
                    value = services.get("verifier", filter_candidates_by_gse_id)(
                        query, candidates, api_key, base_url, model_name)
                    return _validate_verification(value, merged)
                checked = run_stage("verification", verify)
                if checked is not None and checked[1]:
                    approved = {row["gse_id"] for row in checked[0]}
                    for row in candidates:
                        row["verification"] = "accepted" if row["gse_id"] in approved else "rejected"
                    selected = [row for row in candidates if row["gse_id"] in approved]
                else:
                    failure("verification", ValueError())
                    event("verification", "failed")
                    for row in candidates:
                        row["verification"] = "unavailable"
            else:
                reason = "no_candidates" if not candidates else "disabled_no_key" if opts.use_verification else "disabled"
                event("verification", reason)
                for row in candidates:
                    row["verification"] = reason
            if opts.use_reranker and selected:
                def rerank():
                    from modules.reranker import BioReranker
                    model = resource("reranker", lambda: BioReranker(cfg))
                    return _rerank_candidates(model, query, selected, result["model_calls"])
                selected = run_stage("reranker", rerank) or selected
                all_by_id = {row["gse_id"]: row for row in candidates}
                for rank, row in enumerate(selected, 1):
                    if row.get("rerank_score") is not None:
                        row["rerank_rank"] = rank
                        all_by_id[row["gse_id"]].update(rerank_score=row["rerank_score"], rerank_rank=rank)
            else:
                event("reranker", "disabled" if not opts.use_reranker else "no_candidates")
            # Apply the final limit after verification and reranking.
            result["results"] = [{**row, "rank": rank} for rank, row in enumerate(selected[:opts.final_top_k], 1)]
            result["counts"]["returned"] = len(result["results"])
            unavailable = any(v == "disabled_no_key" for v in result["effective_components"].values())
            if result["errors"] or unavailable:
                result["status"] = "degraded" if candidates else "error"
            else:
                result["status"] = "ok" if result["results"] else "empty"
    finally:
        if "sql" not in services or callable(services["sql"]):
            sql.close()
        result["elapsed_seconds"] = perf_counter() - started
    return result


def _merge_candidates(branches):
    """Keep first-hit order and collect the evidence from each branch."""
    merged = {}
    counts = {}
    for branch, rows in branches.items():
        seen = set()
        for row in rows:
            gid = row["gse_id"]
            if not re.fullmatch(r"GSE\d+", gid) or gid in seen:
                continue
            seen.add(gid)
            candidate = merged.setdefault(
                gid, {"gse_id": gid, "sources": [], "evidence": [], "rerank_score": None}
            )
            candidate["sources"].append({"source": branch, "rank": len(seen)})
            candidate["evidence"].extend(row.get("evidence", []))
        counts[f"{branch}_gse_candidates"] = len(seen)
    return merged, counts


def _attach_metadata(merged, details):
    by_id = {row["gse_id"]: row for row in details}
    missing = sorted(set(merged) - set(by_id))
    candidates = [{**by_id[gid], **row} for gid, row in merged.items() if gid in by_id]
    for rank, candidate in enumerate(candidates, 1):
        candidate["candidate_rank"] = rank
        candidate["verification"] = "not_requested"
    return candidates, missing


def _validate_verification(value, merged):
    if not isinstance(value, (tuple, list)) or len(value) != 2 or type(value[1]) is not bool:
        raise ValueError("Malformed verification result")
    if not isinstance(value[0], list) or any(
        not isinstance(row, dict) or row.get("gse_id") not in merged for row in value[0]
    ):
        raise ValueError("Unknown verification candidate")
    return value


def _rerank_candidates(model, query, candidates, model_calls):
    # Pass only the core metadata fields the reranker expects.
    fields = ("gse_id", "title", "summary", "overall_design")
    metadata = [{key: row.get(key) for key in fields} for row in candidates]
    ranked = model.rerank(query, metadata, top_n=len(candidates))
    if {row["gse_id"] for row in ranked} != {row["gse_id"] for row in candidates} or len(ranked) != len(candidates):
        raise ValueError("Reranker changed the candidate set")
    model_calls.extend(getattr(model, "last_run_events", []))
    by_id = {row["gse_id"]: row for row in candidates}
    rows = [{**by_id[row["gse_id"]], "rerank_score": row["rerank_score"]} for row in ranked]
    return sorted(rows, key=lambda row: (-row["rerank_score"], row["candidate_rank"]))
