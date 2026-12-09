# notes_embed_pkg
This pipeline:
1. Cleans clinical notes text by removing RTF/XML formatting, non-ASCII characters, and normalizing whitespace.
2. Summarizes clinical notes using a locally hosted GGUF version of Qwen2.5-7B.
3. Generates embeddings from the resulting summaries using:
   - Qwen2.5-7B-Instruct
   - S-PubMedBERT-MS-MARCO
   - Bio_ClinicalBERT

Use the embeddings for downstream machine learning tasks.
## Setup
Requires Python 3.10 or newer.
```bash
git clone https://github.com/hassanpourmahlega-commits/notes_embed_pkg.git
cd notes_embed_pkg
pip install -r requirements.txt
```
For GPU support (NVIDIA only), rebuild llama-cpp-python with CUDA:
```bash
CMAKE_ARGS="-DGGML_CUDA=on" pip install --force-reinstall --no-cache-dir llama-cpp-python==0.3.34
```
Without a GPU the script runs on CPU, but the 7B summarizer will be slow and
needs a lot of RAM.
## Configure
Edit `config.yaml` with your model and data paths, column names and settings.
Models are not included in this repo. You need to download them separately:
- Summarizer and Embedder 1: Qwen2.5-7B-Instruct medical summary (GGUF file)
- Embedder 2: S-PubMedBert-MS-MARCO
- Embedder 3: Bio_ClinicalBERT
## Run
```bash
python notes_embed.py 10                    # processes input part 10
python notes_embed.py 10 my_config.yaml     # optional custom config
```
Only the file number comes from the command. The input and output file names
are built from the `io:` section of `config.yaml`.
## Notes
- Models and data are NOT in this repo.
- Never commit patient notes or CSV files.
- Make sure your institution allows hosting this code on GitHub. A private repo is safer.
