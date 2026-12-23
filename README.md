<img src="fig/logo.png" alt="GEOAgent" width="760">

# GEOAgent

[![Web app](https://img.shields.io/badge/Web_app-GEOAgent-20735c)](https://geoagent.ccla.ac.cn/)
[![Source](https://img.shields.io/badge/Source-v1.1.0-374151)](https://github.com/JiekaiLab/GEOAgent/tree/v1.1.0)
[![VS Code](https://img.shields.io/badge/VS_Code-v1.0.0-2874a6)](https://github.com/JiekaiLab/GEOAgent/releases/tag/1.0.0)
[![Benchmark](https://img.shields.io/badge/Benchmark-Zenodo-e58221)](https://doi.org/10.5281/zenodo.25219590)
[![BioCode](https://img.shields.io/badge/BioCode-BT008398-166b83)](https://ngdc.cncb.ac.cn/biocode/tool/8398)
[![Preprint](https://img.shields.io/badge/bioRxiv-preprint-b31b1b)](https://www.biorxiv.org/content/10.64898/2026.06.06.730646v1.full)

GEOAgent helps researchers find sequencing studies in the [Gene Expression Omnibus (GEO)](https://www.ncbi.nlm.nih.gov/geo/), review sample metadata and prepare run tables for downloading raw data. For supported assays, it also prepares inputs for [bioStream](https://github.com/JiekaiLab/bioStream).

[Try the web app](https://geoagent.ccla.ac.cn/) · [Install locally](#installation-and-setup) · [Use VS Code](#vs-code-extension) · [Reproduce the benchmark](#benchmark) · [Cite GEOAgent](#citation)

![GEOAgent workflow from study discovery to sample curation and preprocessing](fig/GEOAgent.png)

## Key features

- **Study discovery.** Search series and sample metadata with SQLite FTS5 and a Chroma vector index. A BGE cross-encoder ranks the candidate studies. An optional language model interprets the query and checks candidates against its requirements before ranking.
- **Study review.** Inspect the experimental design, sample attributes and linked PubMed abstracts together. Enter a GEO Series accession (GSE) to go directly to a study.
- **Sample curation.** Identify assays, standardize sample names, pair RNA and ATAC libraries from 10x Multiome experiments and match ChIP-seq samples to controls.
- **Data reuse.** Prepare a table linking GEO Samples (GSMs) to sequencing runs (SRRs), with download URLs and MD5 checksums when available.

## Quick start

Try this example in the [web app](https://geoagent.ccla.ac.cn/).

> Find bulk RNA-seq datasets from colon biopsies of human patients with ulcerative colitis.

Click **Search**, expand a result and click **Select** next to its GSE accession. Review the summary, study design and sample table. If you already know the accession, enter it alone, for example `GSE136846`.

| Task | Needs an API key? |
| --- | --- |
| Look up a GSE in SQLite and view its samples | No |
| Search by free text using keyword and vector retrieval with reranking | No |
| Interpret the question and verify candidate studies with a language model | Yes |
| Identify assays, name samples and infer sample pairs or controls | Yes |

An exact GSE lookup skips query interpretation, vector search, verification and reranking. The **Generate Download Links** button requires an API key because it also runs sample naming and, where applicable, pairing. GEOAgent retrieves the run URLs directly from NCBI.

To enable language model features, select a provider in the sidebar, enter your **API Key** and check the **Base URL** and **Model Name**. The provider must support OpenAI-compatible Chat Completions with JSON output (`response_format={"type":"json_object"}`). It receives the relevant query or metadata and may charge for requests.

### From a study to a run table

1. Click **Identify Omics Technology** and review the assay assigned to each sample.
2. Use **Filter by Omics Type** and **Filter by GSM ID** to select samples. For paired analyses, include both libraries or the corresponding controls.
3. Click **Generate Download Links**. GEOAgent queries NCBI for run information. Check the proposed sample names, library pairs and controls against the study design before using the table.
4. For a supported assay, click **Run bioStream for Automated Download and Preprocessing**. Download the CSV, adjust the reference paths in the Nextflow command and run it on your own computer or cluster.

Sample metadata can be viewed for any study in the local database. The bioStream export covers RNA-seq, ATAC-seq, ChIP-seq, 10x scRNA-seq, 10x scATAC-seq and 10x Multiome RNA–ATAC. The command templates use human GRCh38 or mouse mm10. See the [bioStream instructions](https://github.com/JiekaiLab/bioStream) for reference preparation and other species.

### VS Code extension

The [VS Code extension v1.0.0](https://github.com/JiekaiLab/GEOAgent/releases/tag/1.0.0) connects to a GEOAgent API server. The local Streamlit app below provides the web interface only.

1. Download [geo-agent-1.0.0.vsix](https://github.com/JiekaiLab/GEOAgent/releases/download/1.0.0/geo-agent-1.0.0.vsix). In the Extensions view, open **…** and choose **Install from VSIX…**.
2. Search for `GEOAgent` in Settings and set **Server URL** to the API endpoint supplied by your server administrator.
3. Open the Command Palette (`Ctrl+Shift+P` or `Cmd+Shift+P` on macOS) and run `GEO-Agent: Interactive GEO Dataset Discovery`.

## Installation and setup

Clone the v1.1.0 source or open the extracted source directory. Run the setup commands from the directory containing `app.py`.

```sh
git clone --branch v1.1.0 https://github.com/JiekaiLab/GEOAgent.git
cd GEOAgent
```

### Data and models

For a local installation, download the [12 May 2026 database from Zenodo](https://zenodo.org/records/20138122). Save `geoAgent_database_20260512.tar.gz` in the repository root and extract it in a fresh checkout.

```sh
mkdir database &&
tar -xzf geoAgent_database_20260512.tar.gz -C database
```

<details>
<summary>November 2026 database used for the benchmark</summary>

The revised benchmark used **GEOAgent database v2.0.0**, frozen on **4 November 2026**. It covers 199,079 GEO series and 5,865,299 samples, with 89,197 linked PubMed records. The archive includes the SQLite database, the Chroma index (1,344,212 text chunks) and the BGE reranker.

The November snapshot has been deposited in ScienceDB. A public download link is pending. You can [reproduce the benchmark results](#benchmark) from the archived search results and sample annotations without either database.

If you have the November archive, place `geoAgent_database_20261104.tar.gz` (13.74 GB) and `geoAgent_database_20261104.tar.gz.sha256` in a fresh checkout. Allow another 57.3 GB for extraction. On macOS, replace `sha256sum` with `shasum -a 256` in both commands.

```sh
sha256sum -c geoAgent_database_20261104.tar.gz.sha256 &&
mkdir database &&
tar -xzf geoAgent_database_20261104.tar.gz -C database &&
(cd database && sha256sum -c SHA256SUMS.txt)
```

</details>

The application reads these paths from the extracted archive.

```text
database/
├── sqlite_db/geo_sequencing.db
├── vector_db/chroma_db/
└── bge-reranker/BAAI/bge-reranker-v2-m3/
```

Keep the SQLite database and Chroma index from the same release. Use a clean, writable directory for each release. If `vector_db/runtime/chroma_db/` exists, GEOAgent uses it first.

To store the data elsewhere, set `GEOAGENT_DATABASE_DIR` before starting the app. For individual paths, use `GEOAGENT_DB_PATH`, `GEOAGENT_CHROMA_PERSIST_DIR` or `GEOAGENT_RERANKER_MODEL_PATH`. See [config.py](config/config.py) for all settings.

### Local installation with Python 3.12

Install [Ollama](https://ollama.com/download) separately. If it is not already running, start `ollama serve` in another terminal.

GEOAgent expects Ollama at `http://localhost:11434` and uses the Chroma collection `geo_rag`. The embedding model must match the one used to build the index. Check `ollama list` and run `ollama pull nomic-embed-text-v2-moe` if the default model is missing. For v2.0.0, check the model ID against the embedding digest in `database/release.json`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

### Docker on Linux x86-64

The [Docker build file](dockerfile) installs the [Conda environment](environment.yml) and downloads the embedding model. The build uses just these two files. Mount the repository and its `database/` directory at runtime.

```sh
tar -cf - dockerfile environment.yml | docker build -f dockerfile -t geoagent -
docker run --rm -it -p 127.0.0.1:8501:8501 -v "$PWD:/workspace" geoagent
```

The container starts Ollama and opens a shell. Start Streamlit **inside the container**.

```sh
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

### Open the app

For either setup, open [http://localhost:8501](http://localhost:8501). If GEOAgent runs on a remote server, start an SSH tunnel on your own computer and open [http://localhost:8080](http://localhost:8080).

```sh
ssh -N -L 8080:127.0.0.1:8501 user@your-server
```

## Repository guide

| File or directory | Purpose |
| --- | --- |
| [app.py](app.py) and [components/](components/) | Streamlit interface, study review and export |
| [modules/retrieval.py](modules/retrieval.py) | Query routing, candidate selection and ranking |
| [modules/database.py](modules/database.py) and [modules/reranker.py](modules/reranker.py) | SQLite and vector search, BGE reranking |
| [modules/llm.py](modules/llm.py) and [modules/fetch_gsm_info.py](modules/fetch_gsm_info.py) | Language model prompts, sample curation and run metadata |
| [config/config.py](config/config.py) | Paths, search limits and model settings |
| [tests/](tests/) | Offline tests for retrieval, compatibility and bioStream export |

Run the tests from the repository root with `python -m unittest discover -s tests`.

## Benchmark

The [benchmark archive on Zenodo](https://doi.org/10.5281/zenodo.25219590) contains 50 search queries, relevance judgments, ranked results and reference annotations for three sample curation tasks. To recalculate the metrics and redraw Figure 6, extract `GEOAgent_benchmark_20261215.zip` and follow the instructions in `benchmark/README.md`. The analysis runs offline using the archived predictions.

The application source is also archived in [BioCode (BT008398)](https://ngdc.cncb.ac.cn/biocode/tool/8398).

## Citation

Please cite the GEOAgent preprint and the resources you used.

Zhao Y, Cai Q, Chen D, Chen J. [GEOAgent: An AI-driven Autonomous Framework for Intelligent GEO Data Retrieval and Standardized Preprocessing](https://www.biorxiv.org/content/10.64898/2026.06.06.730646v1.full). *bioRxiv* (2026). [doi:10.64898/2026.06.06.730646](https://doi.org/10.64898/2026.06.06.730646).

<details>
<summary>BibTeX</summary>

```bibtex
@article{Zhao2026GEOAgent,
  author  = {Zhao, Yingying and Cai, Quanyou and Chen, Dongzhu and Chen, Jiekai},
  title   = {{GEOAgent}: An {AI}-driven Autonomous Framework for Intelligent {GEO} Data Retrieval and Standardized Preprocessing},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.06.06.730646},
  url     = {https://www.biorxiv.org/content/10.64898/2026.06.06.730646v1.full}
}
```

</details>

- Zhao Y. [GEOAgent benchmark for study retrieval and sample metadata curation](https://doi.org/10.5281/zenodo.25219590). Zenodo (2026).
- Zhao Y. [GEOAgent Knowledge Base, May 2026 snapshot](https://doi.org/10.5281/zenodo.20138122). Zenodo (2026).

## License and contact

GEOAgent is distributed under the [MIT License](LICENSE) © 2026 Yingying Zhao. GEO records, PubMed content, third-party software and pretrained models retain their respective terms.

For questions, bug reports or suggestions, open a [GitHub issue](https://github.com/JiekaiLab/GEOAgent/issues).
