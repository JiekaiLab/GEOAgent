import requests
from bs4 import BeautifulSoup
import argparse
import xml.etree.ElementTree as ET
import sys
import csv
import re
import os
import pandas as pd
import time
from typing import Optional, List, Dict, Any

# ==========================================
# 1. Core XML parsing function (SRR -> Metadata)
# ==========================================
def fetch_sra_xml_string(
    srr_id: str,
    max_retries: int = 3,
    backoff_factor: int = 2
) -> Optional[str]:
    """
    Fetch SRR XML metadata from NCBI with retry mechanism.
    :param max_retries: Maximum number of retries
    :param backoff_factor: Backoff factor, wait time doubles on each retry
    """
    url = f"https://trace.ncbi.nlm.nih.gov/Traces/sra-db-be/run_new?acc={srr_id}"

    for i in range(max_retries + 1):
        try:
            response = requests.get(url, timeout=20)
            response.raise_for_status()
            return response.text

        except (requests.exceptions.RequestException, Exception) as e:
            if i < max_retries:
                # Calculate wait time: 2s, 4s, 8s...
                wait_time = backoff_factor ** (i + 1)
                print(f"[Warning] Access to {srr_id} failed (attempt {i+1}/{max_retries}). "
                      f"Reason: {e}. Retrying in {wait_time}s...", file=sys.stderr)
                time.sleep(wait_time)
            else:
                # Max retries reached
                print(f"[Error] Complete failure! Fetching {srr_id} XML exceeded maximum retries: {e}", file=sys.stderr)
                return None

def parse_srr_metadata(
    xml_data: str,
    srr_id: str
) -> List[Dict[str, Any]]:
    """
    Parse XML with the following logic:
    1. Priority: .bam = .fastq.gz > srr_id > srr_id.lite
    2. Must contain free_egress="worldwide"
    3. Extract location, supertype, size(GB), etc.
    """
    try:
        root = ET.fromstring(xml_data)
    except ET.ParseError as e:
        return []

    # Define priority tiers
    # Tier 1: High-quality raw/aligned data
    tier1 = [] # .bam or .fastq.gz
    # Tier 2: SRA raw package
    tier2 = [] # Only files with filename equal to srr_id
    # Tier 3: Lite package
    tier3 = [] # srr_id.lite

    for sra_file in root.findall(".//SRAFile"):
        filename = sra_file.get("filename")
        if not filename: continue

        # Extract worldwide link logic (encapsulated for cleanliness)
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

        # Construct metadata dict
        metadata = {
            'filename': filename,
            'url': target_url,
            'size': size_str,
            'raw_size': raw_size,
            'md5': sra_file.get("md5"),
            'date': sra_file.get("date"),
            'semantic_name': sra_file.get("semantic_name"),
            'supertype': sra_file.get("supertype"),
            'location': target_org
        }

        # --- Core: Categorize by tier ---
        if filename.endswith(".bam") or filename.endswith(".fastq.gz"):
            tier1.append(metadata)
        elif filename == srr_id:
            tier2.append(metadata)
        elif filename == f"{srr_id}.lite":
            tier3.append(metadata)

    # --- Core: Return by priority ---
    # 1. If tier1 exists (BAM/Fastq), this is what bioinformatics analysis wants most
    if tier1:
        # If tier1 has both BAM and Fastq, usually prefer BAM (saves alignment)
        bams = [f for f in tier1 if f['filename'].endswith('.bam')]
        if bams: return bams
        # Otherwise return all Fastqs (R1, R2, R3, I1, etc.)
        tier1.sort(key=lambda x: x['filename'])
        return tier1

    # 2. If no tier1, check if raw SRA package exists
    if tier2: return tier2

    # 3. Consider .lite last
    return tier3

# ==========================================
# 2. SRX parsing function (SRX -> SRR list)
# ==========================================
def fetch_srr_ids_from_srx(srx_id: str) -> List[str]:
    """Crawl SRX page to retrieve all associated SRR IDs"""
    url = f"https://www.ncbi.nlm.nih.gov/sra/{srx_id}"
    try:
        response = requests.get(url, timeout=20)
        if response.status_code != 200:
            print(f"[Error] Failed to fetch SRX page {srx_id}: {response.status_code}")
            return []

        soup = BeautifulSoup(response.text, 'html.parser')
        srr_runs = []

        # Find table containing Run information
        # Usually the main table on the page, or the one containing Run links
        # More robust method: find all links containing /sra/SRR...
        for link in soup.find_all('a'):
            href = link.get('href', '')
            text = link.text.strip()
            # Match ID starting with SRR (SRA Run Accession)
            if text.startswith('SRR') and (f"/sra/{text}" in href or f"run={text}" in href):
                if text not in srr_runs:
                    srr_runs.append(text)

        # If above method didn't find any, try original table parsing as backup
        if not srr_runs:
            run_table = soup.find('table')
            if run_table:
                for row in run_table.find_all('tr')[1:]:
                    cols = row.find_all('td')
                    if len(cols) > 0:
                        srr_run_link = cols[0].find('a')
                        if srr_run_link:
                            srr_text = srr_run_link.text.strip()
                            if srr_text.startswith("SRR"):
                                srr_runs.append(srr_text)

        return list(set(srr_runs)) # Deduplicate

    except Exception as e:
        print(f"[Error] Processing SRX {srx_id}: {e}")
        return []

# ==========================================
# 3. GSM parsing function (GSM -> Info Dict & SRX ID)
# ==========================================
def fetch_gsm_info(gsm_id: str) -> Optional[str]:
    """
    Crawl GSM page:
    1. Save information to GSMxxx.txt
    2. Return SRX ID
    """
    url = f"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={gsm_id}&targ=self&form=full"
    response = requests.get(url, timeout=20)

    srx_id = None
    sample_info = {}

    if response.status_code == 200:
        soup = BeautifulSoup(response.text, 'html.parser')
        information_table = soup.find('table', {'width': '600'})

        if information_table:
            for row in information_table.find_all('tr'):
                cells = row.find_all('td')
                if len(cells) == 2:
                    key = cells[0].text.strip()
                    value = cells[1].text.strip()
                    sample_info[key] = value

                    # Try to extract SRX ID from "SRA" row or "Relation" row
                    # Usually in format "SRX123456"
                    if "SRA" in key or "Relation" in key:
                        # Use regex to extract string starting with SRX
                        match = re.search(r'(SRX\d+)', value)
                        if match:
                            srx_id = match.group(1)

        # Save GSM info to txt
        #txt_filename = f"{gsm_id}.txt"
        #with open(txt_filename, "w", encoding='utf-8') as f:
        #    for key, value in sample_info.items():
        #        f.write(f"{key}: {value}\n")
        #print(f"[Info] GSM metadata saved to {txt_filename}")

        return srx_id
    else:
        print(f"[Error] Failed to fetch GSM {gsm_id}: {response.status_code}")
        return None

def get_gsm_info(gsm_id: str, save_csv: bool = False) -> pd.DataFrame:
    """
    Process single GSM to retrieve its associated SRR detailed information.
    :param gsm_id: GSM ID
    :param save_csv: Whether to save as local CSV file
    :return: pandas.DataFrame containing all SRR information
    """
    print(f"--- Processing {gsm_id} ---")

    srx_id = fetch_gsm_info(gsm_id)
    print(f"[Info] Found SRX ID: {srx_id}")

    # 2. Get SRR list (assuming fetch_srr_ids_from_srx is defined externally)
    srr_ids = fetch_srr_ids_from_srx(srx_id)
    if not srr_ids:
        print(f"[Error] No SRR IDs found for {srx_id}.")
        return pd.DataFrame()

    print(f"[Info] Found {len(srr_ids)} SRR(s): {', '.join(srr_ids)}")

    # 3. Iterate through each SRR to get detailed information
    csv_rows = []
    for srr_id in srr_ids:
        print(f"[Info] Fetching metadata for {srr_id}...")
        # Assume the following parsing functions are defined externally
        xml_data = fetch_sra_xml_string(srr_id)
        if xml_data:
            meta_list = parse_srr_metadata(xml_data, srr_id)

            if meta_list and isinstance(meta_list, list):
                for file_info in meta_list:
                    row = {'GSM_ID': gsm_id,
                           'SRX_ID': srx_id,
                            'SRR_ID': srr_id,
                            'semantic_name': file_info.get('semantic_name'),
                            'filename': file_info.get('filename'),
                            'url': file_info.get('url'),
                            'md5': file_info.get('md5'),
                            'size': file_info.get('size'),
                            'raw_size': file_info.get('raw_size'),
                            'date': file_info.get('date'),
                            'supertype': file_info.get('supertype'),
                            'location': file_info.get('location')
                            }
                    csv_rows.append(row)

    # 4. Convert to DataFrame
    df_result = pd.DataFrame(csv_rows)

    # 5. Optional: Save local CSV
    if save_csv and not df_result.empty:
        csv_filename = f"{gsm_id}_metadata.csv"
        # Check if file exists to decide whether to write header
        file_exists = os.path.isfile(csv_filename)
        df_result.to_csv(csv_filename, mode='a', index=False, header=not file_exists, encoding='utf-8')
        print(f"[Success] Data appended to {csv_filename}")

    return df_result



# ==========================================
# Main Logic
# ==========================================
def main():
    parser = argparse.ArgumentParser(description="Fetch Data from GSM -> SRX -> SRR.")
    parser.add_argument("gsm_id", type=str, help="The GSM ID (e.g., GSM5430000)")
    args = parser.parse_args()

    gsm_id = args.gsm_id
    print(f"--- Processing {gsm_id} ---")

    # 1. Get GSM information and find SRX
    srx_id = fetch_gsm_info(gsm_id)

    if not srx_id:
        print(f"[Error] Could not find SRX ID for {gsm_id}. Exiting.")
        return

    print(f"[Info] Found SRX ID: {srx_id}")

    # 2. Get SRR list
    srr_ids = fetch_srr_ids_from_srx(srx_id)
    if not srr_ids:
        print(f"[Error] No SRR IDs found for {srx_id}.")
        return

    print(f"[Info] Found {len(srr_ids)} SRR(s): {', '.join(srr_ids)}")

    # 3. Iterate through each SRR to get detailed information
    csv_rows = []

    for srr_id in srr_ids:
        print(f"  > Fetching metadata for {srr_id}...")
        xml_data = fetch_sra_xml_string(srr_id)
        if xml_data:
            meta_list = parse_srr_metadata(xml_data, srr_id)

            if meta_list and isinstance(meta_list, list):
                for file_info in meta_list:
                    row = {'GSM_ID': gsm_id,
                           'SRX_ID': srx_id,
                            'SRR_ID': srr_id,
                            'semantic_name': file_info.get('semantic_name'),
                            'filename': file_info.get('filename'),
                            'url': file_info.get('url'),
                            'md5': file_info.get('md5'),
                            'size': file_info.get('size'),
                            'raw_size': file_info.get('raw_size'),
                            'date': file_info.get('date'),
                            'supertype': file_info.get('supertype'),
                            'location': file_info.get('location')
                            }
                    csv_rows.append(row)

    # 4. Save CSV
    if csv_rows:
        csv_filename = f"{gsm_id}.csv"
        # Define column order
        headers = ['GSM_ID', 'SRX_ID', 'SRR_ID', 'semantic_name', 'filename',
                   'url', 'md5', 'size', 'raw_size', 'date', 'supertype', 'location']

        # Check if file exists to decide whether to write header (implement append mode, or overwrite each time)
        # Set to append if file exists, create new if not
        file_exists = os.path.isfile(csv_filename)

        with open(csv_filename, 'a', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            if not file_exists:
                writer.writeheader()
            writer.writerows(csv_rows)

        print(f"[Success] Data appended to {csv_filename}")
    else:
        print("[Warning] No valid data found to write to CSV.")

if __name__ == "__main__":
    main()