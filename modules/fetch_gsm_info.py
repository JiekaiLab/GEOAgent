import requests
import xml.etree.ElementTree as ET
import sys
import csv
import os
import pandas as pd
import time
from typing import Optional, List, Dict, Any
from io import StringIO

# ==========================================
# 1. Core XML parsing function (SRR -> Metadata) - [保持不变]
# ==========================================
def fetch_sra_xml_string(
    srr_id: str,
    max_retries: int = 3,
    backoff_factor: int = 2
) -> Optional[str]:
    """
    Fetch SRR XML metadata from NCBI with retry mechanism.
    """
    url = f"https://trace.ncbi.nlm.nih.gov/Traces/sra-db-be/run_new?acc={srr_id}"
    for i in range(max_retries + 1):
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            return response.text
        except (requests.exceptions.RequestException, Exception) as e:
            if i < max_retries:
                wait_time = backoff_factor ** (i + 1)
                print(f"[Warning] Access to {srr_id} failed (attempt {i+1}/{max_retries}). "
                      f"Reason: {e}. Retrying in {wait_time}s...", file=sys.stderr)
                time.sleep(wait_time)
            else:
                print(f"[Error] Complete failure! Fetching {srr_id} XML exceeded maximum retries: {e}", file=sys.stderr)
                return None

def parse_srr_metadata(
    xml_data: str,
    srr_id: str
) -> List[Dict[str, Any]]:
    """
    Parse XML with priority: .bam/.fastq.gz > srr_id > srr_id.lite
    """
    try:
        root = ET.fromstring(xml_data)
    except ET.ParseError:
        return []

    tier1, tier2, tier3 = [], [], []
    for sra_file in root.findall(".//SRAFile"):
        filename = sra_file.get("filename")
        if not filename: continue

        target_url, target_org = None, None
        for alt in sra_file.findall("Alternatives"):
            if alt.get("free_egress") == "worldwide":
                target_url = alt.get("url")
                target_org = alt.get("org")
                break
        if not target_url: continue

        raw_size = sra_file.get("size", "0")
        try:
            size_gb = int(raw_size) / (1024 * 1024 * 1024)
            size_str = f"{size_gb:.1f}G"
        except ValueError:
            size_str = "0.0G"

        metadata = {
            'filename': filename, 'url': target_url, 'size': size_str,
            'raw_size': raw_size, 'md5': sra_file.get("md5"),
            'date': sra_file.get("date"), 'semantic_name': sra_file.get("semantic_name"),
            'supertype': sra_file.get("supertype"), 'location': target_org
        }

        if filename.endswith(".bam") or filename.endswith(".fastq.gz"):
            tier1.append(metadata)
        elif filename == srr_id:
            tier2.append(metadata)
        elif filename == f"{srr_id}.lite":
            tier3.append(metadata)

    if tier1:
        bams = [f for f in tier1 if f['filename'].endswith('.bam')]
        if bams: return bams
        tier1.sort(key=lambda x: x['filename'])
        return tier1
    if tier2: return tier2
    return tier3

# ==========================================
# 2. SRX parsing function (SRX -> SRR list) - [已改用 runinfo]
# ==========================================
def fetch_srr_ids_from_srx(srx_id: str) -> List[str]:
    """Use NCBI E-utilities efetch (runinfo) to get SRR IDs for a given SRX."""
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    params = {
        "db": "sra",
        "id": srx_id,
        "rettype": "runinfo",
        "retmode": "text"
    }
    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        srr_ids = []
        reader = csv.DictReader(StringIO(response.text))
        for row in reader:
            srr = row.get('Run')
            if srr and srr.startswith('SRR'):
                srr_ids.append(srr)
        return list(set(srr_ids))
    except Exception as e:
        print(f"[Error] E-utilities fetch for SRX {srx_id} failed: {e}", file=sys.stderr)
        return []

# ==========================================
# 3. GSM parsing function (GSM -> SRX ID) - [核心修改：改用 runinfo]
# ==========================================
def fetch_gsm_info(gsm_id: str) -> Optional[str]:
#    使用 NCBI E-utilities 的 runinfo 格式，直接从 GSM 获取 SRX ID。
#    流程：esearch 找到 SRA UID -> efetch (runinfo) 解析 Experiment 列。
    # 第一步：在 SRA 数据库中搜索 GSM，获取 UID
    esearch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
    esearch_params = {
        "db": "sra",
        "term": f"{gsm_id}[GEO Accession]",
        "retmode": "json"
    }
    try:
        esearch_resp = requests.get(esearch_url, params=esearch_params, timeout=30)
        esearch_resp.raise_for_status()
        esearch_data = esearch_resp.json()
        id_list = esearch_data.get("esearchresult", {}).get("idlist", [])
        if not id_list:
            print(f"[Error] No SRA UIDs found for {gsm_id}.", file=sys.stderr)
            return None
    except Exception as e:
        print(f"[Error] E-utilities esearch for {gsm_id} failed: {e}", file=sys.stderr)
        return None

    # 第二步：用 UID 通过 efetch 获取 runinfo CSV，从中解析 SRX
    sra_uid = id_list[0]
    efetch_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
    efetch_params = {
        "db": "sra",
        "id": sra_uid,
        "rettype": "runinfo",
        "retmode": "text"
    }
    try:
        efetch_resp = requests.get(efetch_url, params=efetch_params, timeout=30)
        efetch_resp.raise_for_status()
        reader = csv.DictReader(StringIO(efetch_resp.text))
        for row in reader:
            srx = row.get('Experiment')
            if srx and srx.startswith('SRX'):
                return srx
        print(f"[Error] No SRX found in runinfo output for {gsm_id}.", file=sys.stderr)
        return None
    except Exception as e:
        print(f"[Error] E-utilities efetch (runinfo) for {gsm_id} failed: {e}", file=sys.stderr)
        return None

def get_gsm_info(gsm_id: str, save_csv: bool = False) -> pd.DataFrame:
    """
    Process single GSM to retrieve its associated SRR detailed information.
    """
    print(f"--- Processing {gsm_id} ---")
    srx_id = fetch_gsm_info(gsm_id)
    if not srx_id:
        print(f"[Error] Could not find SRX ID for {gsm_id}. Exiting.")
        return pd.DataFrame()
    print(f"[Info] Found SRX ID: {srx_id}")

    srr_ids = fetch_srr_ids_from_srx(srx_id)
    if not srr_ids:
        print(f"[Error] No SRR IDs found for {srx_id}.")
        return pd.DataFrame()
    print(f"[Info] Found {len(srr_ids)} SRR(s): {', '.join(srr_ids)}")

    csv_rows = []
    for srr_id in srr_ids:
        print(f"[Info] Fetching metadata for {srr_id}...")
        xml_data = fetch_sra_xml_string(srr_id)
        if xml_data:
            meta_list = parse_srr_metadata(xml_data, srr_id)
            if meta_list and isinstance(meta_list, list):
                for file_info in meta_list:
                    row = {
                        'GSM_ID': gsm_id, 'SRX_ID': srx_id, 'SRR_ID': srr_id,
                        'semantic_name': file_info.get('semantic_name'),
                        'filename': file_info.get('filename'),
                        'url': file_info.get('url'), 'md5': file_info.get('md5'),
                        'size': file_info.get('size'), 'raw_size': file_info.get('raw_size'),
                        'date': file_info.get('date'), 'supertype': file_info.get('supertype'),
                        'location': file_info.get('location')
                    }
                    csv_rows.append(row)

    df_result = pd.DataFrame(csv_rows)
    if save_csv and not df_result.empty:
        csv_filename = f"{gsm_id}_metadata.csv"
        file_exists = os.path.isfile(csv_filename)
        df_result.to_csv(csv_filename, mode='a', index=False, header=not file_exists, encoding='utf-8')
        print(f"[Success] Data appended to {csv_filename}")
    return df_result

# ==========================================
# Main Logic
# ==========================================
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Fetch Data from GSM -> SRX -> SRR.")
    parser.add_argument("gsm_id", type=str, help="The GSM ID (e.g., GSM5430000)")
    args = parser.parse_args()

    gsm_id = args.gsm_id
    df = get_gsm_info(gsm_id, save_csv=False)

    if not df.empty:
        csv_filename = f"{gsm_id}.csv"
        df.to_csv(csv_filename, index=False, encoding='utf-8')
        print(f"[Success] Data saved to {csv_filename}")
    else:
        print("[Warning] No valid data found to write to CSV.")

if __name__ == "__main__":
    main()