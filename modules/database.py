import sqlite3
import pandas as pd
from typing import List, Dict, Any, Optional
import re
import unicodedata
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from pathlib import Path
#import streamlit as st
from config.config import Config

config = Config()

class GseVectorManager:
    def __init__(self, config: Config) -> None:
        self.embeddings = OllamaEmbeddings(
            model=config.EMBED_MODEL,
            base_url=config.OLLAMA_BASE_URL
        )
        self.vectorstore = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=config.CHROMA_PERSIST_DIR,
        )

    def search_semantic_gse_ids(self, query: str, k: int = 15) -> set:
        """Semantic search, returns deduplicated GSE IDs"""
        docs = self.vectorstore.similarity_search(query, k=k)
        gse_ids: set = set()
        for doc in docs:
            meta = doc.metadata
            if 'gse_id' in meta:
                gse_ids.add(meta['gse_id'])
            elif 'linked_gses' in meta and meta['linked_gses']:
                gse_ids.update([i.strip() for i in meta['linked_gses'].split(',')])
        return gse_ids


class GseSqliteManager:
    def __init__(self, db_path: str) -> None:
        """Initialize database manager"""
        self.db_path = db_path
        # Establish connection in read-only mode for security
        self.conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=10)
        self.conn.row_factory = sqlite3.Row

    def _execute(self, sql: str, params: tuple = ()) -> List[sqlite3.Row]:
        """Internal execution function"""
        cursor = self.conn.cursor()
        cursor.execute(sql, params)
        return cursor.fetchall()

    def close(self) -> None:
        self.conn.close()

    # ==========================================================
    # 1. Intelligent search functionality (based on FTS5 + Porter Stemming)
    # ==========================================================
    def _clean_row_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        """
        Enhanced cleaning logic:
        1. Fix encoding errors causing garbled text (e.g., â€¯ Narrow No-Break Space)
        2. Normalize special whitespace and special characters
        """
        d = dict(row)
        for field in ['summary', 'title', 'overall_design']:
            if field in d and d[field]:
                text = d[field]

                # --- Core fix steps ---
                try:
                    # Specific fix for garbled text like â€¯:
                    # Its essence is that byte stream was misread, try converting back to original bytes then decoding with utf-8
                    if 'â' in text:
                        text = text.encode('latin-1').decode('utf-8')
                except (UnicodeEncodeError, UnicodeDecodeError):
                    # If error occurs, it's not this specific encoding issue, skip
                    pass

                # --- Regular cleaning steps ---
                # 1. Uniformly convert various special whitespace (\xa0,  , etc.) to standard spaces
                text = text.replace('\xa0', ' ').replace(' ', ' ')

                # 2. Remove residual Latin-1 fragments like Â
                text = text.replace('Â', '')

                # 3. Use NFKC normalization
                text = unicodedata.normalize('NFKC', text)

                d[field] = text.strip()
        return d

    def get_gse_by_id(self, gse_id: str) -> Optional[Dict[str, Any]]:
        """Precisely retrieve single GSE information"""
        sql = "SELECT gse_id, title, summary, overall_design FROM gse_metadata WHERE gse_id = ?"
        rows = self._execute(sql, (gse_id.upper(),))
        return self._clean_row_dict(rows[0]) if rows else None

    def search_gse(self, keyword: str, limit: int = 5, is_complex: bool = False) -> List[Dict[str, Any]]:
        """
        Search GSE Series including title, abstract, and experimental design.
        is_complex: True means keyword is already a constructed FTS expression, execute directly
                   False means keyword is raw text, needs preprocessing
        """
        if is_complex:
            query = keyword
        else:
            # If regular string, use original preprocessing logic
            clean_keyword = re.sub(r'[^\w\s]', ' ', keyword)
            search_terms = clean_keyword.split()
            if not search_terms:
                return []
            # Use AND connection for higher precision
            query = " AND ".join([f'"{term}"*' for term in search_terms])

        sql = """
            SELECT
                m.gse_id,
                m.title,
                m.summary,
                m.overall_design,
                bm25(gse_fts) as score
            FROM gse_metadata m
            JOIN gse_fts f ON m.rowid = f.rowid
            WHERE f.gse_fts MATCH ?
            ORDER BY score
            LIMIT ?
        """

        try:
            rows = self._execute(sql, (query, limit))
            # _clean_row_dict here will clean all garbled characters like Â
            return [self._clean_row_dict(row) for row in rows]
        except Exception as e:
            print(f"[Error] GSE deep search failed: {e}")
            return []

    def search_gsm(self, keyword: str, limit: int = 10, is_complex: bool = False) -> List[Dict[str, Any]]:
        """
        Full search for single sample (GSM) including all experimental detail fields.
        is_complex: True means keyword is already a constructed FTS expression, execute directly
                   False means keyword is raw text, needs preprocessing
        """
        if is_complex:
            query = keyword
        else:
            # If regular string, use original preprocessing logic
            clean_keyword = re.sub(r'[^\w\s]', ' ', keyword)
            search_terms = clean_keyword.split()
            if not search_terms:
                return []
            # Use AND connection for higher precision
            query = " AND ".join([f'"{term}"*' for term in search_terms])

        sql = """
            SELECT
                m.gsm_id,
                m.title,
                m.source_name,
                m.description,
                m.treatment_protocol,
                m.growth_protocol,    -- Culture protocol, this is included now!
                m.extract_protocol,
                m.data_processing,    -- Data processing pipeline also included
                bm25(gsm_fts) as score
            FROM gsm_metadata m
            JOIN gsm_fts f ON m.rowid = f.rowid
            WHERE f.gsm_fts MATCH ?
            ORDER BY score
            LIMIT ?
        """

        try:
            rows = self._execute(sql, (query, limit))
            # _clean_row_dict here will clean all garbled characters like Â
            return [self._clean_row_dict(row) for row in rows]
        except Exception as e:
            print(f"[Error] GSM deep search failed: {e}")
            return []

    def search_integrated(self, keyword: str, limit: int = 5, is_complex: bool = False) -> List[Dict[str, Any]]:
        """
        Comprehensive integrated search:
        1. Search GSE index
        2. Search GSM index and reverse lookup GSE_ID
        3. Aggregate results: based on GSE, containing matched GSE details and matched GSM list
        """

        # Container for final aggregated results {gse_id: {metadata, matched_gsms: []}}
        integrated_results = {}

        # --- Step 1: Directly search GSE index ---
        gse_rows = self.search_gse(keyword, limit=limit, is_complex=is_complex)
        for gse in gse_rows:
            gid = gse['gse_id']
            integrated_results[gid] = gse
            integrated_results[gid]['matched_gsms'] = [] # Initialize sample list

        # --- Step 2: Search GSM index and reverse align ---
        # Set limit slightly higher here to increase coverage
        gsm_rows = self.search_gsm(keyword, limit=limit * 10, is_complex=is_complex)

        for gsm in gsm_rows:
            gsm_id = gsm['gsm_id']
            # Reverse lookup which GSE this GSM belongs to
            mappings = self._execute("SELECT gse_id FROM gse_gsm_map WHERE gsm_id = ?", (gsm_id,))

            for m in mappings:
                gid = m['gse_id']

                # If this GSE is not already in result set (i.e., GSE title didn't match but GSM did), fill in GSE info
                if gid not in integrated_results:
                    gse_info = self._execute("SELECT gse_id, title, summary, overall_design FROM gse_metadata WHERE gse_id = ?", (gid,))
                    if gse_info:
                        # Remember to clean garbled text
                        integrated_results[gid] = self._clean_row_dict(gse_info[0])
                        integrated_results[gid]['matched_gsms'] = []

                # Mount matched GSM to corresponding GSE (avoid duplicate mounting)
                if gid in integrated_results:
                    # Check if already added (prevent logic duplication when one GSM corresponds to multiple GSEs)
                    existing_ids = [x for x in integrated_results[gid]['matched_gsms']]
                    if gsm_id not in integrated_results[gid]['matched_gsms']:
                        integrated_results[gid]['matched_gsms'].append(gsm_id)

        # Convert to list and return sorted by GSE match degree (or simple sorting)
        return list(integrated_results.values())

    def search_integrated_smart(
        self,
        ai_intent: Dict[str, Any],
        raw_query: str,
        limit: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Smart routing search:
        ai_intent: JSON dictionary parsed by LLM
        raw_query: Raw string input by user (used as fallback when AI fails)
        """
        # --- Case 0: If LLM parsing error, degrade to basic search ---
        if "error" in ai_intent or not ai_intent.get("search_string"):
            #st.info("💡 **Note**: Currently using basic search mode. Configure valid API Key and select LLM model to enable 'Intelligent Semantic Expansion' for more precise search results.", icon="ℹ️")
            return self.search_integrated(raw_query, limit=limit)

        integrated_results = {}

        # --- Case A: Precision match (GSE ID) ---
        # E.g., user directly searches "GSE135222"
        target_gse_id = ai_intent.get("suggested_filters", {}).get("gse_id")
        if target_gse_id:
            gse_info = self.get_gse_by_id(target_gse_id)
            if gse_info:
                gse_info['matched_gsms'] = []
                gse_info['search_type'] = 'precision'
                # If ID search hits, this is usually what user wants, return directly
                return [gse_info]

        # --- Case B: Full-text search using AI-expanded search_string ---
        fts_query = ai_intent.get("search_string")

        # Note: Call existing search_integrated method here
        # At this point, pass the AI-expanded complex logical string
        return self.search_integrated(fts_query, limit=limit, is_complex=True)

    def get_gse_details_batch(self, gse_ids: List[str]) -> List[Dict[str, Any]]:
        """
        Batch retrieve detailed metadata for a set of gse_ids.
        """
        if not gse_ids:
            return []

        # Construct SQL IN clause placeholders, e.g., (?, ?, ?)
        placeholders = ', '.join(['?'] * len(gse_ids))
        sql = f"""
            SELECT
                gse_id,
                title,
                summary,
                overall_design
            FROM gse_metadata
            WHERE gse_id IN ({placeholders})
        """

        try:
            # Execute query
            rows = self._execute(sql, tuple(gse_ids))
            # Also use the garbled text cleaning logic
            return [self._clean_row_dict(row) for row in rows]
        except Exception as e:
            print(f"[Error] Batch retrieve GSE details failed: {e}")
            return []


    # ==========================================================
    # 2. Details retrieval function (when user selects a GSE_ID to view)
    # ==========================================================
    def get_gse_details(self, gse_id: str) -> Dict[str, Any]:
        """
        Get complete profile of one GSE:
        1. Basic information (Title, Summary, etc.)
        2. Included GSM list (with gsm_id, title, source_name, library_strategy, organism)
        3. Sample statistics distribution
        """
        # A. Query GSE basic information
        gse = self._execute("SELECT * FROM gse_metadata WHERE gse_id = ?", (gse_id,))
        if not gse:
            return {"error": f"GSE ID {gse_id} not found"}

        # Convert sqlite3.Row to dict
        #result = dict(gse[0])
        result = self._clean_row_dict(gse[0])

        # --- New: Integrate PubMed literature details ---
        pmid_str = result.get('pubmed_id')
        # Only do secondary query when containing pmid
        if pmid_str:
            # Directly call in-class function, result stored in result['publications']
            result['publications'] = self.get_pubmed_details(pmid_str)
        else:
            result['publications'] = []

        # B. Query associated GSM detailed metadata
        # Explicitly query the 5 core fields you need
        sql_samples = """
            SELECT
                g.gsm_id,
                g.title,
                g.source_name,
                g.library_strategy,
                g.organism
            FROM gse_gsm_map map
            JOIN gsm_metadata g ON map.gsm_id = g.gsm_id
            WHERE map.gse_id = ?
            LIMIT 2000  -- Slightly increase limit, bioinformatics datasets usually have a few hundred to a thousand samples
        """

        # Get results and ensure each row converts to dict, so result['samples'] has 5 keys for each element
        raw_samples = self._execute(sql_samples, (gse_id,))
        #samples = [dict(r) for r in raw_samples]
        samples = [self._clean_row_dict(r)  for r in raw_samples]
        # Store to result dict
        result['samples'] = samples
        result['sample_count'] = len(samples)

        # C. Statistical analysis: for frontend display of distribution charts
        if samples:
            df = pd.DataFrame(samples)
            # Statistics for source_name distribution (e.g., Tumor vs Normal)
            if 'source_name' in df.columns:
                # Take top 10 highest distribution categories, ensure clear overview
                result['source_name_distribution'] = df['source_name'].value_counts().head(10).to_dict()

            # Statistics for library_strategy distribution (ensure consistent technology type, e.g., all ATAC-seq)
            if 'library_strategy' in df.columns:
                result['strategy_distribution'] = df['library_strategy'].value_counts().to_dict()

        return result

    def get_batch_gsm_details(self, gsm_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """
        Batch query method supporting IN clause, merging N queries into 1.
        Return format: { 'GSM1': {'tissue': 'liver', ...}, 'GSM2': {...} }
        """
        if not gsm_ids:
            return {}

        # 1. Construct SQL placeholders (?, ?, ...)
        placeholders = ', '.join(['?'] * len(gsm_ids))

        # 2. Batch query attribute table (sample_attributes)
        # Note: Ensure table name matches that in get_gse_details (sample_attributes in your code)
        sql = f"SELECT gsm_id, key, value FROM gsm_attributes WHERE gsm_id IN ({placeholders})"
        attrs_rows = self._execute(sql, gsm_ids)

        # 3. Define blacklist filtering logic
        black_keys_fixed  = {
        'attributes', 'channel_count', 'contact_name', 'contact_email', 'contact_phone','label_protocol_ch1',#'relation',
        'contact_institute', 'contact_address', 'contact_city', 'contact_state', 'contact_fax','contact_web_link',
        'contact_zip/postal_code', 'contact_country','hyb_protocol', 'label_ch1','biomaterial_provider_ch1',
        'data_row_count', 'contact_laboratory','contact_department','scan_protocol','characteristics_ch2',
        'extract_protocol_ch2','label_protocol_ch2','source_name_ch2','organism_ch2','taxid_ch2','molecule_ch2',
        'label_ch2','growth_protocol_ch2','treatment_protocol_ch2','barcode','biomaterial_provider_ch2',
        #'supplementary_file_1','supplementary_file_2','supplementary_file_3',
        }

        # 4. Assemble results
        batch_results = {}
        for row in attrs_rows:
            gid, key, val = row['gsm_id'], row['key'], row['value']

            if gid not in batch_results:
                batch_results[gid] = {}

            # Filter blacklist
            if key not in black_keys_fixed and not key.startswith('supplementary_file_'):
                batch_results[gid][key] = val

        for gid in list(batch_results.keys()):
            relation_str = batch_results[gid].get('relation')

            if not relation_str:
                print(f"[Warning] {gid}: No raw data download relation information found (No 'relation' field).")
                batch_results[gid]['relation'] = "No Raw Data"
                continue

            match = re.search(r'(SRX\d+)', relation_str)
            if not match:
                print(f"[Warning] Could not find SRX ID in relation: {relation_str}")
                return batch_results
            batch_results[gid]['relation'] =  match.group(1)

        return batch_results

    def get_pubmed_details(self, pmid_string: str) -> List[Dict[str, str]]:
        """
        Input semicolon-separated PMID string, return corresponding title and abstract list.

        Args:
            pmid_string: e.g., '31792411; 37597510' or '35191375'
        """
        if not pmid_string or str(pmid_string).lower() == 'nan':
            return []

        # 1. Format cleaning: remove spaces and split by semicolon
        pmid_list = [p.strip() for p in str(pmid_string).split(';') if p.strip()]

        if not pmid_list:
            return []

        # 2. Dynamically construct SQL IN clause
        placeholders = ', '.join(['?'] * len(pmid_list))
        query = f"SELECT pmid, title, abstract FROM pubmed_metadata WHERE pmid IN ({placeholders})"

        try:
            results = {}
            rows = self._execute(query, pmid_list)
            for row in rows:
                # Use pmid as key
                pmid = str(row["pmid"])
                results[pmid] = {
                    "title": row["title"],
                    "abstract": row["abstract"]
                }
            return results

        except Exception as e:
            print(f"[Error] Query PubMed metadata failed: {e}")
            return {}

    def get_representative_gsm_metadata(
        self,
        gsm_ids: List[str],
        fields: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Flexibly retrieve GSM metadata and deduplicate.

        :param gsm_ids: GSM ID list
        :param fields: List of fields to extract and deduplicate based on, e.g., ["extract_protocol"] or ["extract_protocol", "data_processing"]
        :return: Dict containing unique metadata combinations and corresponding GSM lists
        """
        if not gsm_ids or not fields:
            return {"unique_metadata": []}

        # Dynamically construct SQL statement
        fields_str = ", ".join(fields)
        placeholders = ', '.join(['?'] * len(gsm_ids))
        sql = f"SELECT gsm_id, {fields_str} FROM gsm_metadata WHERE gsm_id IN ({placeholders})"

        rows = self._execute(sql, tuple(gsm_ids))

        # Core deduplication logic
        metadata_groups = {}

        for r in rows:
            # Build "feature fingerprint" for this sample based on input fields list
            # Use tuple to ensure key is hashable
            current_values = []
            for f in fields:
                val = r[f]
                processed_val = fix_encoding(val) if val else ""
                current_values.append(processed_val)

            fingerprint = tuple(current_values)

            if fingerprint not in metadata_groups:
                metadata_groups[fingerprint] = []

            metadata_groups[fingerprint].append(r['gsm_id'])

        # Format output
        results = []
        for values_tuple, ids in metadata_groups.items():
            # Associate field names with values for easy LLM reading
            metadata_detail = dict(zip(fields, values_tuple))
            results.append({
                "metadata": metadata_detail,
                "count": len(ids),
                "representative_gsm_ids": ids # Only return first 5 example IDs to avoid long list wasting tokens
            })

        return {"unique_metadata": results}

    # ==========================================================
    # 3. Advanced filtering functionality
    # ==========================================================
    def filter_samples_in_gse(self, gse_id: str, keyword: str) -> List[Dict[str, Any]]:
        """
        [Agent-exclusive] Intelligent sample filtering.
        Instead of letting Agent write SQL, directly pass keywords (e.g., 'control', 'treated').
        Function will automatically search in title, source_name, description.
        """
        # Construct a broad search condition
        search_term = f"%{keyword}%"

        sql = """
            SELECT g.gsm_id, g.title, g.source_name, g.description, sa.value as characteristics
            FROM gse_gsm_map map
            JOIN gsm_metadata g ON map.gsm_id = g.gsm_id
            -- Try joining attribute table to enhance search (optional, slightly slower but more accurate)
            LEFT JOIN gsm_attributes sa ON g.gsm_id = sa.gsm_id

            WHERE map.gse_id = ?
            AND (
                g.title LIKE ?
                OR g.source_name LIKE ?
                OR g.description LIKE ?
                OR sa.value LIKE ?  -- Also search in attributes (e.g., group: control)
            )
            GROUP BY g.gsm_id  -- Deduplicate
            LIMIT 50
        """
        try:
            # Pass search_term 4 times for 4 question marks
            rows = self._execute(sql, (gse_id, search_term, search_term, search_term, search_term))
            return [dict(r) for r in rows]
        except sqlite3.Error as e:
            return [{"error": str(e)}]

def fix_encoding(text: str) -> str:
    """Fix Latin-1 misread as UTF-8 encoding issue"""
    if not text: return ""
    try:
        return text.encode('latin-1').decode('utf-8')
    except:
        return text