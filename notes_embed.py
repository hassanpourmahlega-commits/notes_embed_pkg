import os
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml
import re
import math
import time
from tqdm import tqdm
import json

from llama_cpp import Llama, LLAMA_POOLING_TYPE_LAST
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModel


file_number = int(sys.argv[1]) 

# ============================================================
# Get defaults 
# ============================================================
config_path = sys.argv[2] if len(sys.argv) > 2 else "config.yaml"
cfg = yaml.safe_load(Path(config_path).read_text())

# Environment (set before any model is loaded)
os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["cuda_visible_devices"])
os.environ["HF_HOME"] = cfg["hf_home"]

# Models
MODEL_PATH = cfg["models"]["summarizer_gguf"]
MODEL_PATH_2 = cfg["models"]["embedder_2"]
MODEL_PATH_3 = cfg["models"]["embedder_3"]

# Columns
TEXT_COL = cfg["columns"]["text"]
PATIENT_COL = cfg["columns"]["patient_ID"]
DROP_FUTURE_COL = cfg["columns"]["drop_future"]

# Files
INPUT_CSV = Path(cfg["io"]["input_dir"]) / cfg["io"]["input_name"].format(file_number=file_number, **cfg["io"])
OUTPUT_CSV = Path(cfg["io"]["output_dir"]) / cfg["io"]["output_name"].format(file_number=file_number, **cfg["io"])

# Model / context settings
MAX_CONTEXT_TOKENS = cfg["llm"]["max_context_tokens"]
RESERVED_PROMPT_TOKENS = cfg["llm"]["reserved_prompt_tokens"]
RESERVED_OUTPUT_TOKENS = cfg["llm"]["reserved_output_tokens"]
CHUNK_OVERLAP_TOKENS = cfg["llm"]["chunk_overlap_tokens"]
TEMPERATURE = cfg["llm"]["temperature"]
TOP_P = cfg["llm"]["top_p"]
N_GPU_LAYERS = cfg["llm"]["n_gpu_layers"]
VERBOSE = cfg["llm"]["verbose"]

'''
# ============================================================
# Check inputs from config
# ============================================================
print("file_number:", file_number)
print("INPUT_CSV  :", INPUT_CSV)
print("OUTPUT_CSV :", OUTPUT_CSV)
print("MODEL_PATH :", MODEL_PATH)
print("MODEL_PATH_2:", MODEL_PATH_2)
print("MODEL_PATH_3:", MODEL_PATH_3)
print("Columns    :", TEXT_COL, PATIENT_COL, DROP_FUTURE_COL)
print("Input exists:", INPUT_CSV.exists())

'''
# ============================================================
# Load notes
# ============================================================
df_raw = pd.read_csv(INPUT_CSV)
#df_raw = df_raw.head(3)

# ============================================================
#  Define functions for cleaning text
# ============================================================
# regex pattern 
def create_patterns():
    patterns = [
        (re.compile(r'   '), '\n'),
        (re.compile(r'</paragraph><paragraph>'),'\n'),
        (re.compile(r'</paragraph>'), '\n'),
        (re.compile(r'<paragraph>'),'\n'),
        (re.compile(r'\\par\\b0|\\b0\\par'),'\n'),
        (re.compile(r'\\b0'),' '),
        (re.compile(r'\\par'),'\n'),
        (re.compile(r'\\[a-z]{1,32}(-?\d{1,10})?[ ]?'),''),
        (re.compile(r"\\\'([0-9a-f]{2})'"),''),
        (re.compile(r'[{}]'),''),
        (re.compile(r'\\\n'),''),
        (re.compile(r'<\?xml[^>]*\?>'),''),
        (re.compile(r'<[^>]+>'),''),
        (re.compile (r'[^\x00-\x7f]'),' '),
        (re.compile( r'\n+\s*([A-Z][A-Z\s\/&]{2,}\s*)'), r'\n\1')
    ]
    return patterns

# clean text
def clean_text_pattern ( rtf_text, patterns):
    if pd.isna(rtf_text):
        return None
    if not isinstance(rtf_text, str):
        return None
    text = str(rtf_text)
    for pattern , replacement in patterns:
        text = pattern.sub(replacement, text)
    return text.strip()


# ============================================================
# Clean notes
# ============================================================
print (f"Cleaning Text in {TEXT_COL}")
patterns = create_patterns()
df['cleaned_text'] = df[TEXT_COL].apply(clean_text_pattern, patterns = patterns)
TEXT_COL = 'cleaned_text' 

# ============================================================
# Load LLMs
# ============================================================
#  Load Summerizer 
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=MAX_CONTEXT_TOKENS,
    n_gpu_layers=-1,
    verbose=True,
    embedding = True,
    pooling_type  = LLAMA_POOLING_TYPE_LAST,
    
)
# Load second model 
llm2 = SentenceTransformer(MODEL_PATH_2)
max_token_length = llm2.max_seq_length

# Load third model 
llm3_tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH_3)
llm3 = AutoModel.from_pretrained(MODEL_PATH_3)
llm3.eval()  # inference mode, disables dropout

# ============================================================
#  Define functions for embedding extraction
# ============================================================

def extract_embeddings(summary_text:str):
    if not summary_text or not str(summary_text):
        return []
    try:
        emb = llm.create_embedding(summary_text)
        emb_vector = emb["data"][0]["embedding"]
        return emb_vector
    except Exception as e:
        print(f"Error Extracting Embedding: {e}")
        return []


# Extract embeddings from sentence trasformer 
def extract_embedding_from_setence_encoder(summary_text: str) -> list:
   """
   Returns a 768-dim embedding for the summary text using
   S-PubMedBert-MS-MARCO's trained mean-pooling over its last layer.
   """
   if not summary_text or not str(summary_text).strip():
       return []
   try:
       emb = llm2.encode(summary_text)
       emb_vector = emb.tolist()
       return emb_vector
   except Exception as e:
       print(f"[Sentence Encoder Embedding Extraction Error] {type(e).__name__}: {str(e)[:200]}")
       return []


# Extract embeddings by mean pooling 
def extract_embedding_from_mean_pooling(summary_text: str) -> list:

    if not summary_text or not str(summary_text).strip():
        return []
    try:
        inputs = llm3_tokenizer(
            summary_text, padding=True, truncation=True, max_length=512, return_tensors="pt"
        ) # here padding is not necessary when there is only one row in summary_text and padding only happens when summary_text has multiple summaries with different token length

        with torch.no_grad():
            output = llm3(**inputs)
        pooled = mean_pooling(output, inputs["attention_mask"])
        emb_vector = pooled[0].tolist()
        return emb_vector

    except Exception as e:
        print(f"[clinicalbert embedding error] {type(e).__name__}: {str(e)[:200]}")
        return []
 
# Function for mean pooling 
def mean_pooling(model_output, attention_mask):
   token_embeddings = model_output.last_hidden_state  # last layer, per-token
   mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
   return torch.sum(token_embeddings * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)

# ============================================================
#  Define helper functions 
# ============================================================
#  Helpers to keep complete sentences / normalize 
_ABBR_SET = {"mr", "mrs", "ms", "dr", "prof", "st", "vs", "no", "fig", "ref", "e.g", "i.e"}
_MULTIWORD_ABBR = {"et al"}
_SECTIONS_TO_DROP = [
    "ASSESSMENT / PLAN",
    #"PLAN", 
    "OUTPATIENT FOLLOWUP",
    "DISCHARGE DISPOSITION",
    "ADVANCE DIRECTIVES",
]


# Helper functions 
def _ends_with_abbrev(prefix: str) -> bool:
    tail = re.sub(r"\s+", " ", prefix[-30:].strip())
    tokens = tail.split(" ")
    if not tokens:
        return False
    last = tokens[-1].rstrip(".").lower()
    if last in _ABBR_SET:
        return True
    if len(tokens) >= 2:
        last2 = (tokens[-2] + " " + tokens[-1].rstrip(".")).lower()
        if last2 in _MULTIWORD_ABBR:
            return True
    return False


def clip_to_last_full_sentence(text: str) -> str:
    if not isinstance(text, str):
        return text
    t = re.sub(r"\s+", " ", text).strip()
    last_end = -1
    for i, ch in enumerate(t):
        if ch in ".!?":
            if not _ends_with_abbrev(t[:i]):
                last_end = i
    if last_end != -1:
        return t[: last_end + 1].strip()
    t = re.sub(r"\W*\w?$", "", t).strip()
    return (t + ".") if t else t


def normalize_model_output(text: str) -> str:
    if not isinstance(text, str):
        return ""
    full_to_half = str.maketrans(
        {
            "０": "0",
            "１": "1",
            "２": "2",
            "３": "3",
            "４": "4",
            "５": "5",
            "６": "6",
            "７": "7",
            "８": "8",
            "９": "9",
        }
    )
    text = text.translate(full_to_half)
    text = re.sub(r"(\d)\s+", r"\1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def split_into_sentences(text: str) -> list[str]:
    if not isinstance(text, str):
        return []
    text = normalize_model_output(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [clip_to_last_full_sentence(part).strip() for part in parts if part and part.strip()]


def sentence_signature(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


def concat_and_dedup_chunk_summaries(chunk_summaries: list[str]) -> str:
    unique_sentences = []
    seen = set()

    for summary in chunk_summaries:
        for sentence in split_into_sentences(summary):
            signature = sentence_signature(sentence)
            if not signature or signature in seen:
                continue
            seen.add(signature)
            unique_sentences.append(sentence)

    combined = " ".join(unique_sentences).strip()
    combined = normalize_model_output(combined)
    combined = clip_to_last_full_sentence(combined)
    return combined


def remove_future_event_sections(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return ""

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    target_heading_pattern = "|".join(re.escape(section) for section in _SECTIONS_TO_DROP)
    target_heading_re = re.compile(rf"(?i)\b({target_heading_pattern})(?::)?\b")
    next_heading_re = re.compile(
        r"(?:(?<=^)|(?<=\n)|(?<=[.!?]\s)|(?<=  ))"
        r"([A-Z][A-Z0-9/&,\-]*(?: [A-Z0-9/&,\-]+){0,8})(?::)?(?=(?:\n|  |$))"
    )

    while True:
        match = target_heading_re.search(cleaned)
        if not match:
            break

        next_match = next_heading_re.search(cleaned, match.end())
        end_idx = next_match.start() if next_match else len(cleaned)
        cleaned = (cleaned[:match.start()] + " " + cleaned[end_idx:]).strip()

    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r" *\n *", "\n", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r" {2,}", " ", cleaned).strip()
    return cleaned


def require_columns(df: pd.DataFrame, columns: list[str], source_name: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{source_name} is missing required columns: {missing}")


def load_notes() -> pd.DataFrame:
    try:
        df = pd.read_csv(INPUT_CSV)
    except ImportError as e:
        if "openpyxl" not in str(e):
            raise
        if not os.path.isfile(INPUT_CSV_FALLBACK):
            raise FileNotFoundError(
                "openpyxl is not installed in this Python environment and the CSV fallback "
                f"does not exist: {INPUT_CSV_FALLBACK}"
            ) from e
        print(f"openpyxl is unavailable; reading CSV fallback: {INPUT_CSV_FALLBACK}")
        df = pd.read_csv(INPUT_CSV_FALLBACK, low_memory=False)
    require_columns(df, [PATIENT_COL, TEXT_COL], INPUT_CSV)
    df = df[df[TEXT_COL].fillna("").astype(str).str.strip().ne("")].copy()
    #df = df [:3]
    print(f"Input rows with clinical note text: {len(df)}")
    print(f"Input patients: {df[PATIENT_COL].nunique(dropna=True)}")
    return df


# ========== Token utilities ==========
def _tok(text: str) -> list[int]:
    return llm.tokenize(text.encode("utf-8", errors="ignore"))


def _detok(tokens: list[int]) -> str:
    return llm.detokenize(tokens).decode("utf-8", errors="ignore")


def truncate_text_by_tokens(text: str, max_tokens: int) -> str:
    ids = _tok(text)
    if len(ids) <= max_tokens:
        return text
    return _detok(ids[:max_tokens])


def chunk_text_by_tokens(
    text: str,
    max_ctx_tokens: int = MAX_CONTEXT_TOKENS,
    reserved_prompt_tokens: int = RESERVED_PROMPT_TOKENS,
    reserved_output_tokens: int = RESERVED_OUTPUT_TOKENS,
    overlap_tokens: int = CHUNK_OVERLAP_TOKENS,
) -> list[str]:
    """
    Split a long text into token-sized chunks so that:
      len(system+user prompt) + len(chunk) + reserved_output_tokens <= max_ctx_tokens
    We conservatively reserve `reserved_prompt_tokens` for chat template overhead.
    """
    if not text or not str(text).strip():
        return []

    max_user_tokens = max_ctx_tokens - reserved_prompt_tokens - reserved_output_tokens
    if max_user_tokens <= 512:
        max_user_tokens = max_ctx_tokens // 2

    ids = _tok(str(text))
    n = len(ids)
    if n <= max_user_tokens:
        return [text]

    chunks = []
    start = 0
    while start < n:
        end = min(start + max_user_tokens, n)
        chunk_ids = ids[start:end]
        chunks.append(_detok(chunk_ids))
        if end == n:
            break
        start = end - overlap_tokens
    return chunks

# ============================================================
#  Create prompt
# ============================================================

_SYSTEM_PROMPT = ("""
You are a medical assistant supporting a headache specialist by summarizing clinical notes. Your summary must cover only information relevant to 8 information categories below, if present in the note: 
1. Headache/migraine characteristics: e.g., headache frequency, type, location, and quality of headache, headache intensity, duration of episodes
2. Associated symptoms: e.g., nausea, vomiting, photophobia, phonophobia, aura, motor or sensory symptoms, difficulty speaking or thinking
3. Preceding event: any specific incident described as occurring before headache onset (e.g., illness, injury, viral infection, concussion, surgery, pregnancy, hospitalization, accident. These are distinct from triggers below)
4. Triggers: recurring factors that provoke or worsen headache episodes (e.g., stress, hormonal changes, menstruation, foods, alcohol, dehydration, fasting, sleep disruption, weather changes, odors, temperature changes, exertion)
5. Prior and current headache treatment types and their effectiveness, including acute medications, preventive medications, neuromodulation devices, behavioral therapies, lifestyle interventions, and whether they helped, failed, worsened symptoms, or caused side effects
6. Relevant past medical and psychological/psychiatric history: e.g., prior neurological diagnoses, cardiovascular disease, anxiety, depression, PTSD, sleep disorders, or other relevant medical history
7. Family history of migraine or headache
8. Relevant headache-related diagnostic testing pertaining to headache workup: e.g., neurologic examination findings, MRI results, CT findings, vascular imaging, lumbar puncture results, laboratory findings, EEG findings

If a preceding event, trigger, or any other element above is mentioned anywhere in the note, it must be reflected in the summary — do not omit it even if space is limited. Prioritize completeness of these elements over stylistic brevity.

Note: Headache frequency is typically documented as the number of headache days during the previous four weeks. However, it may sometimes be reported as the number of headache days per week or per month. The summary should explicitly state the number of headache days and the corresponding reporting period to clearly indicate whether headache frequency is reported per four weeks, per week, or per month.

Additional Instructions for Notes Formatted as Question-and-Answer:
- If the note is formatted using questions ("Q:") and answers ("A:"), use the question only to understand the meaning of the answer.
- Do not treat the question text itself as a clinical fact.
- Summarize only the clinical content contained in the answers.

Output requirements:
- Use only English.
- Do not include bullet points, lists, or headings.
- Summarize in roughly 1-2 sentences per applicable category above (up to 16 sentences total). Only include sentences for categories that have relevant information in the note — do not pad categories that are absent.
- Do not omit any headache-relevant information because of length restrictions. Completeness is more important than brevity.
- If no headache- or migraine-related information is present in the note, output exactly: "No relevant headache or migraine information present."
- Do not add interpretations, diagnoses, conclusions, or information not explicitly stated in the note. 
- Do not include the patient's name or any other patient identifiers (e.g., MRN, date of birth, address) in the summary. Refer to the patient only as "the patient."
"""
)
# ========== LLM calls with retries ==========
def _safe_chat_completion(
    messages,
    max_tokens=RESERVED_OUTPUT_TOKENS,
    temperature=TEMPERATURE,
    top_p=TOP_P,
    max_retries=3,
):
    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            return resp["choices"][0]["message"]["content"].strip()
        except ValueError as e:
            last_err = e
            if "exceed context window" in str(e) or "Requested tokens" in str(e):
                raise
            time.sleep(0.5 * attempt)
        except Exception as e:
            last_err = e
            time.sleep(0.5 * attempt)
    raise last_err


def summarize_chunk(chunk_text: str) -> str:
    user_prompt = f"Summarize the following note in English only:\n\n{chunk_text.strip()}"
    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    try:
        return _safe_chat_completion(messages)
    except ValueError:
        shrunk = chunk_text
        for _ in range(3):
            ids = _tok(shrunk)
            if len(ids) < 256:
                break
            new_len = int(math.floor(len(ids) * 0.8))
            shrunk = _detok(ids[:new_len])
            messages[1]["content"] = f"Summarize the following note in English only:\n\n{shrunk.strip()}"
            try:
                return _safe_chat_completion(messages)
            except ValueError:
                continue
        return ""


def summarize_text(text: str) -> str:
    """
    High-level pipeline:
      1) chunk the note by tokens
      2) summarize each chunk
      3) concatenate unique chunk-summary sentences without a second summarization pass
    """
    if pd.isna(text) or not str(text).strip():
        return ""

    #text = remove_future_event_sections(str(text))
    if not text.strip():
        return ""

    chunks = chunk_text_by_tokens(
        text,
        max_ctx_tokens=MAX_CONTEXT_TOKENS,
        reserved_prompt_tokens=RESERVED_PROMPT_TOKENS,
        reserved_output_tokens=RESERVED_OUTPUT_TOKENS,
        overlap_tokens=CHUNK_OVERLAP_TOKENS,
    )

    chunk_summaries = []
    for ch in chunks:
        summary = summarize_chunk(ch)
        summary = normalize_model_output(summary)
        summary = clip_to_last_full_sentence(summary)
        if summary:
            chunk_summaries.append(summary)

    if not chunk_summaries:
        return ""

    return concat_and_dedup_chunk_summaries(chunk_summaries)


if __name__ == "__main__":
    df = load_notes()

    print(f"New dataset len: {len(df)}")

    def _safe_row_summarize(text):
        try:
            return summarize_text(text)
        except Exception as e:
            return f"[error] {type(e).__name__}: {str(e)[:200]}"

    Path(OUTPUT_CSV).parent.mkdir(parents=True, exist_ok=True)
    output_exists = os.path.isfile(OUTPUT_CSV)

    print(f"Starting processing. Saving incrementally to: {OUTPUT_CSV}")

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Summarizing and Extracting Embedding"):
        cleaned_text = remove_future_event_sections(row[TEXT_COL])
        summary_result = _safe_row_summarize(cleaned_text)

        current_row_df = pd.DataFrame([row])
        current_row_df[DROP_FUTURE_COL] = cleaned_text
        current_row_df["summary"] = summary_result
        
        embedding_vector = extract_embeddings (summary_result)
        embedding_vector_sentence = extract_embedding_from_setence_encoder (summary_result)
        embedding_vector_sentence_mean_pooling = extract_embedding_from_mean_pooling(summary_result)
        
        summary_token_length = current_row_df["summary"].apply(lambda t: len(llm2.tokenizer(t)["input_ids"]))
        
        current_row_df["Qwen2pt5_7B_Inst_Med_Embedding"] = json.dumps(embedding_vector)
        
        current_row_df["S-PubMedBert-MS-MARCO_Embedding"] = json.dumps(embedding_vector_sentence)
        current_row_df["S-PubMedBert-MS-MARCO_Summary_Token_Length"] =summary_token_length
        current_row_df["S-PubMedBert-MS-MARCO_Summary_Token_Truncated"] =summary_token_length> max_token_length  
        
        current_row_df["Bio_ClinicalBERT_Embedding"] = json.dumps(embedding_vector_sentence_mean_pooling)
        
        current_row_df.to_csv(
            OUTPUT_CSV,
            mode="a",
            header=not output_exists,
            index=False,
            encoding="utf-8-sig",
        )

        output_exists = True

    print(f"✅ Finished! All rows saved to: {OUTPUT_CSV}")
