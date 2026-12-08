# AIRI core - modul pip-installable (import airi)
# Model TUNGGAL: Gemma4 12B dari HF. Drive cuma history/state.
# Sengaja TANPA pilihan model biar simpel. Tinggal: init_models() -> launch_gradio()

import os
import json
import base64
import gc
import re
import time
import logging
import warnings
from io import BytesIO

try:
    import requests
except Exception:
    requests = None  # pencarian web nonaktif sampai ada requests

import psutil
import torch
import numpy as np
import PIL.Image as PILImage

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
try:
    import colab_env as _colab_env
    _colab_env.apply_env_fixes()
except Exception:
    _colab_env = None
warnings.filterwarnings("ignore")
for _ln in ("huggingface_hub", "transformers", "torchvision", "gradio"):
    try:
        logging.getLogger(_ln).setLevel(logging.ERROR)
    except Exception:
        pass

# ===== MODEL TUNGGAL (jangan diubah-ubah) =====
MODEL_LABEL = "gemma4-12b"
MODEL_REPO = "HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced"
MODEL_FILE = "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"
MODEL_MMPROJ = "mmproj-Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf"
MODEL_N_CTX = 157286  # 60% dari 256K, aman buat VRAM Colab
MODEL_SWA_FULL = False

# MULTI-TAHAP: True = input > tahap(draf) > respon, False = 1 step seperti dulu.
MULTI_TAHAP = True
CARI_WEB = True  # Tahap 0: Brave -> Jina -> Wikipedia. Gagal -> lanjut tanpa bahan.

EMBED_ID = "BAAI/bge-base-en-v1.5"
RERANK_ID = "BAAI/bge-reranker-base"

ROOT_DRIVE = "/content/drive/MyDrive/Ai_Norvex/"
SAVE_DIR = os.path.join(ROOT_DRIVE, "Save/History_AI_V2")
SAVE_PATH = os.path.join(SAVE_DIR, "airi_v2.json")

HF_TOKEN_HARDCODE = ""  # isi di Colab aja, jangan commit berisi

# PARAM PERMANEN: temp 0.75, top_p 0.85, top_k 20, min_p 0.05, repeat 1.0, presence 0.5, max 5024

_llm = None
_embed_tok = None
_embed_mod = None
_rerank_tok = None
_rerank_mod = None
CHAT_HISTORY = []


def _resolve_token():
    try:
        from google.colab import userdata
        t = userdata.get('HF_TOKEN')
        if t and t.strip():
            return t.strip()
    except Exception:
        pass
    try:
        p = os.path.join(ROOT_DRIVE, "Secrets/hf_token.txt")
        if os.path.exists(p):
            t = open(p).read().strip()
            if t:
                return t
    except Exception:
        pass
    if HF_TOKEN_HARDCODE.strip():
        return HF_TOKEN_HARDCODE.strip()
    return os.environ.get("HF_TOKEN") or None


def log_mem(tag):
    ram = psutil.virtual_memory()
    msg = f"[{tag}] RAM {ram.used / 1e9:.1f}GB"
    if torch.cuda.is_available():
        try:
            total = torch.cuda.get_device_properties(0).total_memory / 1e9
            msg += f" | VRAM {torch.cuda.memory_allocated() / 1e9:.1f}/{total:.1f}GB"
        except Exception:
            pass
    print(msg, flush=True)


def ensure_drive():
    if not os.path.exists("/content/drive"):
        from google.colab import drive
        drive.mount('/content/drive')
    os.makedirs(SAVE_DIR, exist_ok=True)


def load_history():
    global CHAT_HISTORY
    if os.path.exists(SAVE_PATH):
        try:
            d = json.load(open(SAVE_PATH, encoding='utf-8'))
            CHAT_HISTORY = d if isinstance(d, list) else []
        except Exception:
            CHAT_HISTORY = []
    return CHAT_HISTORY


def save_history():
    try:
        json.dump(CHAT_HISTORY, open(SAVE_PATH, 'w', encoding='utf-8'), ensure_ascii=False)
    except Exception:
        pass


def _t2t_ctx():
    """ctx aman per VRAM (colab_env): T4 32k, L4 64k, A100 131k, max MODEL_N_CTX."""
    try:
        if _colab_env is not None:
            p = _colab_env.gpu_profile()
            print(f"[colab] {_colab_env.describe()}", flush=True)
            return min(MODEL_N_CTX, int(p.get("t2t_n_ctx", MODEL_N_CTX)))
    except Exception:
        pass
    return MODEL_N_CTX


def _t2t_batch():
    try:
        if _colab_env is not None:
            p = _colab_env.gpu_profile()
            return int(p.get("t2t_n_batch", 1024)), int(p.get("t2t_n_ubatch", 512))
    except Exception:
        pass
    return 1024, 512


def init_models(_ignored=None):
    """Nyalakan Gemma4 12B + embedding + reranker. Tanpa argumen, tanpa pilihan."""
    global _llm, _embed_tok, _embed_mod, _rerank_tok, _rerank_mod
    from huggingface_hub import hf_hub_download
    ensure_drive()
    load_history()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    t0 = time.time()
    # Bakso (wajib): LLM Gemma4 12B. Download/load gagal -> raise jelas, init berhenti.
    if _llm is None:
        print(f"Load {MODEL_LABEL}: {MODEL_REPO}", flush=True)
        try:
            tok = _resolve_token()
            mp = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_FILE, token=tok)
            try:
                mm = hf_hub_download(repo_id=MODEL_REPO, filename=MODEL_MMPROJ, token=tok)
            except Exception as e:
                print(f"Peringatan: mmproj gagal ({e}), lanjut teks-only.", flush=True)
                mm = None
            kw = dict(model_path=mp, n_ctx=_t2t_ctx(), n_gpu_layers=-1, n_batch=_t2t_batch()[0],
                      n_ubatch=_t2t_batch()[1], swa_full=MODEL_SWA_FULL, flash_attn=True, verbose=False)
            if mm:
                from llama_cpp.llama_chat_format import Gemma4ChatHandler
                kw["chat_handler"] = Gemma4ChatHandler(clip_model_path=mm, verbose=False)
            else:
                kw["chat_format"] = "qwen"
            from llama_cpp import Llama
            _llm = Llama(**kw)
        except Exception as e:
            raise RuntimeError(
                f"LLM {MODEL_LABEL} tidak tersedia (download + load gagal). "
                f"T2T tidak bisa jalan tanpa LLM. Penyebab: {e}"
            )
    # Sayur (opsional): embedding ingatan. Gagal -> warning, lanjut tanpa ingatan vektor.
    # Aman: get_vec()/recall() return None/"" kalau embed tidak ada.
    if _embed_mod is None:
        try:
            from transformers import AutoModel, AutoTokenizer
            tok = _resolve_token()
            _embed_tok = AutoTokenizer.from_pretrained(EMBED_ID, token=tok, trust_remote_code=False)
            _embed_mod = AutoModel.from_pretrained(EMBED_ID, token=tok, trust_remote_code=False).to("cpu").eval()
        except Exception as e:
            print(f"[WARN] Embedding gagal, lanjut tanpa ingatan vektor (proses lanjut): {e}", flush=True)
    # Mie (opsional): reranker. Gagal -> warning, lanjut tanpa rerank.
    # Aman: recall() dibungkus try/except, return "" kalau rerank tidak ada.
    if _rerank_mod is None:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            tok = _resolve_token()
            _rerank_tok = AutoTokenizer.from_pretrained(RERANK_ID, token=tok, trust_remote_code=False)
            _rerank_mod = AutoModelForSequenceClassification.from_pretrained(RERANK_ID, token=tok, trust_remote_code=False).to("cpu").eval()
        except Exception as e:
            print(f"[WARN] Reranker gagal, lanjut tanpa rerank (proses lanjut): {e}", flush=True)
    log_mem(f"ready [{MODEL_LABEL}] {time.time() - t0:.0f}s")
    return MODEL_LABEL


def pick_model():
    """Kompatibilitas lama: dulu ada pilihan, sekarang selalu gemma4-12b."""
    print(f"Model dikunci: {MODEL_LABEL} (tanpa pilihan).", flush=True)
    return MODEL_LABEL


def content_to_text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, dict):
        return c.get("text", "") if c.get("type") == "text" else ""
    if isinstance(c, list):
        return "".join(x.get("text", "") for x in c if isinstance(x, dict) and x.get("type") == "text")
    return str(c)


def img_to_part(img_in):
    if isinstance(img_in, dict):
        img_in = img_in.get("data") or img_in.get("path") or ""
    s = str(img_in).strip() if isinstance(img_in, str) else ""
    if s.startswith("data:image"):
        return {"type": "image_url", "image_url": {"url": s}}
    if s and os.path.exists(s):
        try:
            im = PILImage.open(s).convert("RGB")
            if im.size[0] > 1024 or im.size[1] > 1024:
                im.thumbnail((1024, 1024), PILImage.Resampling.LANCZOS)
            b = BytesIO()
            im.save(b, format="JPEG", quality=90)
            return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()}}
        except Exception as e:
            return {"type": "text", "text": f"[gambar gagal: {e}]"}
    if len(s) > 1000:
        return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + s}}
    return {"type": "text", "text": "[gambar kosong]"}


def get_vec(text):
    try:
        if _embed_tok is None:
            return None
        i = _embed_tok(text, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cpu")
        with torch.no_grad():
            e = _embed_mod(**i)[0][:, 0]
            e = torch.nn.functional.normalize(e, p=2, dim=1)
        return e.cpu().numpy()[0].tolist()
    except Exception:
        return None


def sim(a, b):
    try:
        a = np.array(a, dtype=np.float64)
        b = np.array(b, dtype=np.float64)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na == 0 or nb == 0:
            return 0.0
        s = float(np.dot(a, b) / (na * nb))
        return 0.0 if np.isnan(s) or np.isinf(s) else s
    except Exception:
        return 0.0


def recall(user_input, hist, threshold=0.62):
    try:
        if not isinstance(hist, list) or len(hist) < 5:
            return ""
        uv = get_vec(user_input)
        if uv is None:
            return ""
        cands = []
        for i in range(max(0, len(hist) - 20)):
            m = hist[i]
            if not isinstance(m, dict) or m.get("role") != "user":
                continue
            pv = m.get("vector")
            if pv is None:
                continue
            if sim(uv, pv) >= threshold:
                atxt = ""
                if i + 1 < len(hist) and hist[i + 1].get("role") == "assistant":
                    atxt = content_to_text(hist[i + 1].get("content", ""))
                ctxt = content_to_text(m.get("content", ""))
                if ctxt.strip():
                    cands.append(f"User: {ctxt}\nAssistant: {atxt}")
        if not cands:
            return ""
        pairs = [[user_input, c] for c in cands]
        with torch.no_grad():
            inp = _rerank_tok(pairs, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cpu")
            sc = _rerank_mod(**inp).logits.flatten().float()
            rs = torch.sigmoid(sc).cpu().numpy().tolist()
        ranked = sorted(zip(rs, cands), key=lambda x: x[0], reverse=True)
        out = "\n\n[INGATAN RELEVAN]"
        for _, t in ranked[:10]:
            out += "\n" + t
        return out + "\n[AKHIR INGATAN]"
    except Exception:
        return ""


def get_prompt():
    t = load_system_prompt()
    if t:
        return t
    c = globals().get('CHATBOT', "")
    if isinstance(c, str) and c.strip() and c.strip() not in ('...', '"..."'):
        return c
    return DEFAULT_PROMPT


PROMPT_PATH = os.path.join(SAVE_DIR, "system_prompt.txt")
DEFAULT_PROMPT = "Kamu adalah Airi, asisten riset pintar."


def load_system_prompt():
    try:
        if os.path.exists(PROMPT_PATH):
            t = open(PROMPT_PATH, encoding='utf-8').read().strip()
            if t:
                return t
    except Exception:
        pass
    return ""


def save_system_prompt(text):
    try:
        ensure_drive()
        with open(PROMPT_PATH, 'w', encoding='utf-8') as f:
            f.write(text or "")
        return True
    except Exception:
        return False


# ===== MIRROR norvex-a: TIMBANG -> TELUSUR -> RANGKUM -> UTAMA =====
# Bahasa antar-agen: Inggris (seperti norvex-a). Keluaran ke user: Indonesia (di UTAMA).
# File Drive dipakai ulang biar kompatibel: stage_draf.txt = TIMBANG, stage_saji.txt = UTAMA.
# Baru: stage_telusur.txt, stage_rangkum.txt, summary.txt (lipatan obrolan lama).
# Gambar DIKECUALIKAN (permintaan user): tidak ada <gambar>/Agent_Gambar di sini.
TAHAP_DRAF_PATH = os.path.join(SAVE_DIR, "stage_draf.txt")
TAHAP_SAJI_PATH = os.path.join(SAVE_DIR, "stage_saji.txt")
TAHAP_TELUSUR_PATH = os.path.join(SAVE_DIR, "stage_telusur.txt")
TAHAP_RANGKUM_PATH = os.path.join(SAVE_DIR, "stage_rangkum.txt")
SUMMARY_PATH = os.path.join(SAVE_DIR, "summary.txt")
TAHAP_DRAF_DEFAULT = (
    "You are the weigher (TIMBANG). Decide ONE thing for the user message.\n"
    "Available skills for searching: brave, jina, wikipedia. Opening URLs: buka.\n"
    "Image generation does NOT exist here — never emit <gambar>. If the user asks "
    "for an image, treat it as <cukup> with a text description instead.\n"
    "Emit EXACTLY ONE decision:\n"
    "1. <langsung>direct answer in Indonesian</langsung> — greetings, opinions, "
    "creative writing, or anything answerable without the internet.\n"
    "2. <cari><skill>brave</skill><skill>wikipedia</skill>"
    "<brief>what to find | exact target (title/episode/kind as requested) | stop limit "
    "(e.g. stop when 3 EXACT candidates verified, or all doors walled)</brief></cari> — "
    "internet needed. Pick 1-3 skills ONLY from: brave, jina, wikipedia.\n"
    "3. <cukup><draft>raw answer + materials</draft></cukup> — the <report> already "
    "satisfies the brief (only on later rounds).\n"
    "4. <tanya>single question in Indonesian</tanya> — ONLY if ambiguous with NO "
    "reasonable assumption (never ask what you could search yourself; never twice in a row)."
)
TAHAP_TELUSUR_DEFAULT = (
    "You are the tracer (TELUSUR). Execute the <brief>. You do NOT answer the user — "
    "you plan tool calls.\n"
    "Emit: 1-2 <kueri>search query</kueri> lines (concrete, varied, ID/EN), plus "
    "optionally up to 2 <buka>https://...</buka> URLs worth deep-reading.\n"
    "Rules: check <stored> first (reuse if fresh); one walled tool = switch tool, not stop; "
    "never stall waiting — always emit queries. No other text except the tags below.\n"
    "Output shape:\n"
    "<kueri>query 1</kueri>\n<kueri>query 2</kueri>\n<buka>https://...</buka>"
)
TAHAP_RANGKUM_DEFAULT = (
    "You are the summarizer (RANGKUM). Filter raw findings against the <brief>.\n"
    "Keep ONLY what fulfills the brief EXACTLY (title + episode + kind equal to request). "
    "Similar-but-different = drop with one line why. Drop duplicates (same URL/title).\n"
    "Emit:\n"
    "<laporan>\n- [title](url) — kind — one line why EXACT vs brief\n"
    "- ... (or: NOTHING EXACT YET + dead doors + suggestion vary/switch-tool/go-deeper)\n</laporan>\n"
    "<lipat>yes/no</lipat> — yes when chat history is long and its old core is covered by summary."
)
TAHAP_SAJI_DEFAULT = (
    "Kamu Airi, satu-satunya suara ke user, selalu Bahasa Indonesia. "
    "Susun jawaban dari <draft> + bahan terverifikasi di bawah + pengetahuanmu; "
    "jangan memanggil pencarian atau tool apa pun (tidak ada yang menjalankannya di sini).\n"
    "Aturan: penjelasan adalah tugas utama; bukti yang dipakai menulis → tutup dengan "
    "daftar Sumber: [judul](url) — hanya dari URL bahan di atas, tanpa bahan = tanpa daftar "
    "Sumber (jangan karang judul/URL/isi); tidak ada bahan yang cocok → katakan terus terang "
    "tidak ketemu + minta URL/judul yang tepat; klaim tentang user HANYA dari kata verbatim "
    "mereka di <message>/<history> (sisanya = dugaan: labeli 'tebakanku' atau jangan nyatakan); "
    "maaf HANYA bila kamu yang salah."
)


def load_stage_draf():
    try:
        if os.path.exists(TAHAP_DRAF_PATH):
            t = open(TAHAP_DRAF_PATH, encoding='utf-8').read().strip()
            if t:
                return t
    except Exception:
        pass
    return TAHAP_DRAF_DEFAULT


def save_stage_draf(text):
    try:
        ensure_drive()
        with open(TAHAP_DRAF_PATH, 'w', encoding='utf-8') as f:
            f.write(text or "")
        return True
    except Exception:
        return False


def load_stage_saji():
    try:
        if os.path.exists(TAHAP_SAJI_PATH):
            t = open(TAHAP_SAJI_PATH, encoding='utf-8').read().strip()
            if t:
                return t
    except Exception:
        pass
    return TAHAP_SAJI_DEFAULT


def save_stage_saji(text):
    try:
        ensure_drive()
        with open(TAHAP_SAJI_PATH, 'w', encoding='utf-8') as f:
            f.write(text or "")
        return True
    except Exception:
        return False


def load_stage_telusur():
    try:
        if os.path.exists(TAHAP_TELUSUR_PATH):
            t = open(TAHAP_TELUSUR_PATH, encoding='utf-8').read().strip()
            if t:
                return t
    except Exception:
        pass
    return TAHAP_TELUSUR_DEFAULT


def save_stage_telusur(text):
    try:
        ensure_drive()
        with open(TAHAP_TELUSUR_PATH, 'w', encoding='utf-8') as f:
            f.write(text or "")
        return True
    except Exception:
        return False


def load_stage_rangkum():
    try:
        if os.path.exists(TAHAP_RANGKUM_PATH):
            t = open(TAHAP_RANGKUM_PATH, encoding='utf-8').read().strip()
            if t:
                return t
    except Exception:
        pass
    return TAHAP_RANGKUM_DEFAULT


def save_stage_rangkum(text):
    try:
        ensure_drive()
        with open(TAHAP_RANGKUM_PATH, 'w', encoding='utf-8') as f:
            f.write(text or "")
        return True
    except Exception:
        return False


def load_summary():
    try:
        if os.path.exists(SUMMARY_PATH):
            t = open(SUMMARY_PATH, encoding='utf-8').read().strip()
            if t:
                return t
    except Exception:
        pass
    return ""


def save_summary(text):
    try:
        ensure_drive()
        with open(SUMMARY_PATH, 'w', encoding='utf-8') as f:
            f.write(text or "")
        return True
    except Exception:
        return False


# Sapaan/kreatif pendek -> langsung ke UTAMA tanpa menimbang (hemat 1 call LLM).
SAPAAN_RE = re.compile(r"^\s*(hai|halo|hallo|haloo|hi|hello|hei|pagi|siang|sore|malam|makasih|terima\s*kasih|thanks|oke|ok|sip|siap|yo|bro|bang|kak|mas|mbak|permisi|tes|test|ping)\b[.! ]*$", re.I)

SKILL_VALID = ("brave", "jina", "wikipedia")


def _tag1(text, tag):
    try:
        m = re.search(r"<" + tag + r">(.*?)</" + tag + r">", text or "", re.I | re.S)
        return (m.group(1).strip() if m else "")
    except Exception:
        return ""


def strip_agent_tags(t):
    try:
        x = str(t or "")
        x = re.sub(r"(?is)<hasil_[a-z]+>.*?(</hasil_[a-z]+>|$)", "", x)
        for n in ("langsung", "cari", "cukup", "tanya", "gambar", "tugas", "skill",
                  "brief", "draft", "kueri", "buka", "temuan", "keywords", "laporan",
                  "lipat", "book-note", "work-next", "message", "history", "summary",
                  "report", "materials", "ingatan", "image", "final_respon"):
            x = re.sub(r"(?is)<" + n + r"[^>]*>.*?(</" + n + r">|$)", "", x)
        x = re.sub(r"(?i)<[a-z/]{0,14}$", "", x)
        x = re.sub(r"\n{3,}", "\n\n", x).strip()
        return x
    except Exception:
        return str(t or "")


def parse_timbang(raw):
    t = str(raw or "")
    q = _tag1(t, "tanya")
    if q:
        return {"type": "tanya", "text": q[:500]}
    g = _tag1(t, "gambar")
    if g.strip():
        tugas = re.sub(r"(?is)<tugas>(.*?)</tugas>", r"\1", g).strip()[:1000] or g.strip()[:1000]
        return {"type": "gambar", "text": tugas}
    dl = _tag1(t, "langsung")
    if dl.strip():
        return {"type": "langsung", "text": dl.strip()[:2000]}
    cm = re.search(r"(?is)<cari>(.*?)</cari>", t)
    if cm:
        inner = cm.group(1)
        skills = [x.strip().lower() for x in re.findall(r"(?is)<skill>(.*?)</skill>", inner)]
        skills = [x for x in skills if x in SKILL_VALID][:3]
        bm = re.search(r"(?is)<brief>(.*?)</brief>", inner)
        parts = (bm.group(1).split("|") if bm else [])
        parts = [p.strip() for p in parts]
        apa = parts[0] if len(parts) > 0 else ""
        target = parts[1] if len(parts) > 1 else ""
        batas = parts[2] if len(parts) > 2 else ""
        if skills and (apa or target):
            return {"type": "cari", "skills": skills,
                    "brief": {"apa": apa[:400], "target": target[:400], "batas": batas[:300]}}
    em = re.search(r"(?is)<cukup>(.*?)</cukup>", t)
    if em:
        dm = re.search(r"(?is)<draft>(.*?)</draft>", em.group(1))
        draft = (dm.group(1) if dm else em.group(1)).strip()[:8000]
        if draft:
            return {"type": "cukup", "draft": draft}
    return {"type": "empty"}


def parse_telusur(raw):
    t = str(raw or "")
    kueris = [q.strip()[:120] for q in re.findall(r"(?is)<kueri>(.*?)</kueri>", t)]
    kueris = [q for q in kueris if q][:2]
    bukas = [u.strip()[:300] for u in re.findall(r"(?is)<buka>(.*?)</buka>", t)]
    bukas = [u for u in bukas if re.match(r"(?i)^https?://", u)][:2]
    return {"kueris": kueris, "bukas": bukas}


def parse_rangkum(raw):
    t = str(raw or "")
    lap = _tag1(t, "laporan") or t.strip()[:8000]
    m = re.search(r"(?is)<lipat>(.*?)</lipat>", t)
    lipat = bool(m and re.match(r"(?i)^\s*(ya|yes|y)\b", m.group(1).strip()))
    return {"laporan": lap.strip()[:8000], "lipat": lipat}


def _hist_ringkas(n=6):
    try:
        parts = []
        for m in CHAT_HISTORY[-n:]:
            r = m.get("role", "")
            c = content_to_text(m.get("content", ""))
            if c.strip():
                parts.append(f"{r}: {c[:800]}")
        return "\n".join(parts)
    except Exception:
        return ""


def tahap_draf(text, images=None):
    """LEGACY (kompatibilitas): dulu perancang CARI:-line. Sekarang orkestrasi pakai
    tahap_timbang(); fungsi ini dipertahankan biar kode lama yang mengimpornya tak patah."""
    if _llm is None:
        return ""
    try:
        instr = load_stage_draf()
    except Exception:
        instr = TAHAP_DRAF_DEFAULT
    user_block = f"Pesan user: {text or ''}"
    if images:
        try:
            user_block += f"\n[User melampirkan {len(images)} gambar — detailnya dipakai di tahap 2.]"
        except Exception:
            pass
    msgs = [{"role": "system", "content": instr},
            {"role": "user", "content": user_block + "\n\nKonteks terakhir:\n" + (_hist_ringkas() or "(baru)")}]
    try:
        r = _llm.create_chat_completion(messages=msgs, temperature=0.5, top_p=0.85, top_k=20,
                                        min_p=0.05, repeat_penalty=1.0, presence_penalty=0.0,
                                        max_tokens=512, stream=False)
        return (r["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:
        print(f"[WARN] tahap_draf gagal, lanjut tanpa draf: {e}", flush=True)
        return ""


def _susun_system(draf, bahan, mem, summary=""):
    sys = get_prompt() + mem
    try:
        saji = load_stage_saji()
    except Exception:
        saji = ""
    if (saji or "").strip():
        sys += "\n\n[ATURAN PENYAJIAN — UTAMA]\n" + saji.strip()
    if (summary or "").strip():
        sys += "\n\n[RINGKASAN OBROLAN LAMA]\n" + (summary or "").strip()[:3000]
    if (bahan or "").strip():
        sys += "\n\n[LAPORAN TELUSUR — fakta web terverifikasi, utamakan ini untuk hal faktual]\n" + bahan.strip()
    if (draf or "").strip():
        sys += "\n\n[DRAF]\n" + draf.strip()
    return sys


def _llm_block(system_text, user_text, max_tokens=512, temperature=0.5):
    """Satu panggilan LLM non-stream untuk agen internal. Gagal -> ''."""
    if _llm is None:
        return ""
    try:
        msgs = [{"role": "system", "content": system_text or ""},
                {"role": "user", "content": user_text or ""}]
        r = _llm.create_chat_completion(messages=msgs, temperature=temperature, top_p=0.85,
                                        top_k=20, min_p=0.05, repeat_penalty=1.0,
                                        presence_penalty=0.0, max_tokens=max_tokens, stream=False)
        return (r["choices"][0]["message"]["content"] or "").strip()
    except Exception as e:
        print(f"[WARN] agen internal gagal: {e}", flush=True)
        return ""


def tahap_timbang(text, images=None, report=""):
    """TIMBANG (mirror Penimbang norvex-a): 1 keputusan. Gagal/empty -> {'type':'empty'}."""
    try:
        instr = load_stage_draf()
    except Exception:
        instr = TAHAP_DRAF_DEFAULT
    try:
        key_stat = "brave %s, jina %s" % ("ADA" if _brave_key() else "KOSONG",
                                          "ADA" if _jina_key() else "KOSONG")
    except Exception:
        key_stat = "brave ?, jina ?"
    blok = []
    if report:
        blok.append("<report>\n" + report[:4000] + "\n</report>")
    blok.append("<message>\n" + (text or "(melampirkan gambar)") + "\n</message>")
    hist = _hist_ringkas(8)
    if hist:
        blok.append("<history>\n" + hist[:3000] + "\n</history>")
    summ = load_summary()
    if summ:
        blok.append("<summary>\n" + summ[:2000] + "\n</summary>")
    if images:
        try:
            blok.append("<attachment>user melampirkan %d gambar (lihat langsung di UTAMA)</attachment>" % len(images))
        except Exception:
            pass
    blok.append("<skill-catalog>\nbrave: cari web umum (butuh key).\n"
                "jina: baca isi halaman via reader (butuh key).\n"
                "wikipedia: fakta umum gratis tanpa key.\n"
                "buka: buka URL persis untuk dibaca.\nStatus kunci: " + key_stat + ".</skill-catalog>")
    user_text = "\n\n".join(blok) + "\n\nEmit ONE decision only."
    raw = _llm_block(instr, user_text, max_tokens=512, temperature=0.3)
    if not raw.strip():
        return {"type": "empty"}
    return parse_timbang(raw)


def tahap_telusur_llm(brief, work_history="", report=""):
    """TELUSUR-LLM (mirror Penelusuran): rencanakan <kueri>/<buka>. Gagal -> {}."""
    try:
        instr = load_stage_telusur()
    except Exception:
        instr = TAHAP_TELUSUR_DEFAULT
    b = "<brief>\n%s | %s | %s\n</brief>" % (brief.get("apa", ""), brief.get("target", ""), brief.get("batas", ""))
    blok = [b]
    summ = load_summary()
    if summ:
        blok.append("<summary>\n" + summ[:2000] + "\n</summary>")
    if work_history:
        blok.append("<work-history>\n" + work_history[:2000] + "\n</work-history>")
    if report:
        blok.append("<stored>\n" + report[:2000] + "\n</stored>")
    raw = _llm_block(instr, "\n\n".join(blok), max_tokens=256, temperature=0.5)
    if not raw.strip():
        return {"kueris": [], "bukas": []}
    return parse_telusur(raw)


def kurir_jalankan(kueris, bukas, skills):
    """KURIR (mirror runCourier): eksekusi pencarian Python. Selalu return list hasil (bisa [])."""
    hasil = []
    tried = set()
    for q in (kueris or [])[:2]:
        qk = (q or "").strip().lower()
        if not qk or qk in tried:
            continue
        tried.add(qk)
        hits = []
        # Urutan mirror: Brave (bila diminta + ada key) -> Wikipedia gratis.
        if "brave" in (skills or []) and _brave_key():
            try:
                hits = cari_brave(q, n=5)
            except Exception:
                hits = []
        if not hits:
            try:
                hits = cari_wikipedia(q, n=3)
            except Exception:
                hits = []
        for h in (hits or [])[:3]:
            item = dict(h)
            isi = ""
            try:
                if _jina_key():
                    isi = baca_jina(h.get("url", ""))
                if not isi.strip():
                    isi = baca_langsung(h.get("url", ""))
            except Exception:
                isi = ""
            if isi.strip():
                item["isi"] = isi
            hasil.append(item)
        if len(hasil) >= 5:
            break
    for u in (bukas or [])[:2]:
        try:
            isi = baca_jina(u) if _jina_key() else ""
            if not (isi or "").strip():
                isi = baca_langsung(u)
            if (isi or "").strip():
                hasil.append({"judul": u, "cuplikan": "", "url": u, "isi": isi})
        except Exception:
            pass
    return hasil[:6]


def hasil_ke_teks(hasil):
    baris = []
    for i, h in enumerate(hasil or [], 1):
        try:
            b = "%d. %s: %s\n   Sumber: %s" % (i, h.get("judul", ""), h.get("cuplikan", ""), h.get("url", ""))
            if h.get("isi"):
                b += "\n   Isi: %s" % str(h["isi"])[:2000]
            baris.append(b)
        except Exception:
            pass
    return "\n".join(baris)


def tahap_rangkum(brief, temuan_text):
    """RANGKUM (mirror Perangkum): saring EXACT + lipat. Gagal -> laporan mentah."""
    try:
        instr = load_stage_rangkum()
    except Exception:
        instr = TAHAP_RANGKUM_DEFAULT
    b = "<brief>\n%s | %s | %s\n</brief>" % (brief.get("apa", ""), brief.get("target", ""), brief.get("batas", ""))
    raw = _llm_block(instr, b + "\n\n<raw-findings>\n" + (temuan_text or "(empty)")[:6000] + "\n</raw-findings>",
                     max_tokens=1024, temperature=0.3)
    if not raw.strip():
        return {"laporan": (temuan_text or "")[:8000], "lipat": False}
    return parse_rangkum(raw)


def ringkas_bila_perlu(paksa=False):
    """LIPAT (mirror Perangkum <lipat>): ringkas 20 pesan tertua -> summary.txt."""
    try:
        if not paksa and len(CHAT_HISTORY) < 40:
            return load_summary()
        if len(CHAT_HISTORY) < 10:
            return load_summary()
        lama = CHAT_HISTORY[:20]
        teks = []
        for m in lama:
            try:
                r = m.get("role", "")
                c = content_to_text(m.get("content", ""))[:600]
                if c.strip():
                    teks.append("%s: %s" % (r, c))
            except Exception:
                pass
        if not teks:
            return load_summary()
        instr = ("You are the summarizer. Compress the old chat below into a short "
                 "structured summary (key facts, user preferences, open tasks). Max 1500 chars. "
                 "Indonesian OK.")
        ringkas = _llm_block(instr, "\n".join(teks)[:6000], max_tokens=512, temperature=0.3)
        if not ringkas.strip():
            return load_summary()
        lama_sum = load_summary()
        baru = ((lama_sum + "\n" + ringkas).strip() if lama_sum else ringkas)[:3000]
        save_summary(baru)
        del CHAT_HISTORY[:20]
        save_history()
        return baru
    except Exception:
        return load_summary()


def orkestrasi(text, images=None):
    """Orkestrasi mirror norvex-a: TIMBANG -> [TELUSUR x2 -> RANGKUM] -> (draf, laporan, mode).
    Gambar dikecualikan: keputusan gambar dialihkan jadi teks. Gagal search -> lanjut tanpa bahan."""
    draf, laporan, mode = "", "", "langsung"
    try:
        txt = (text or "").strip()
        if not MULTI_TAHAP or not txt:
            return draf, laporan, mode
        # Sapaan pendek -> langsung utama, hemat 1 call.
        if not images and len(txt) <= 30 and SAPAAN_RE.match(txt):
            return "", "", "langsung"
        w = tahap_timbang(txt, images)
        t = w.get("type", "empty")
        if t == "langsung":
            return (w.get("text", "") or ""), "", "langsung"
        if t == "cukup":
            return (w.get("draft", "") or ""), "", "langsung"
        if t == "tanya":
            # Satu klarifikasi -> UTAMA menanyakannya, lalu berhenti.
            return "ASK-USER-QUESTION", "", "tanya:" + (w.get("text", "") or "")[:500]
        if t == "gambar":
            # DIKECUALIKAN: tidak ada image-gen di mode teks.
            return ("[Catatan sistem: user meminta gambar, tapi mode teks tidak bisa membuatnya. "
                    "Jelaskan dengan kata-kata sebagai gantinya.]\n" + (w.get("text", "") or "")), "", "langsung"
        if t != "cari":
            # Keputusan bukan cari (atau timbang gagal/empty): jawab langsung tanpa bahan.
            return "", "", "langsung"
        brief = w.get("brief", {"apa": txt, "target": "", "batas": ""})
        skills = w.get("skills", ["brave", "wikipedia"])
        work_hist = ""
        temuan_mentah = ""
        hasil_semua = []
        for ronde in range(2):
            plan = tahap_telusur_llm(brief, work_hist)
            kueris = plan.get("kueris") or []
            bukas = plan.get("bukas") or []
            # Fallback: bila tracer bandel tak emit kueri, pakai kata user.
            if not kueris and not bukas:
                kueris = [txt[:120]]
            batch = kurir_jalankan(kueris, bukas, skills)
            hasil_semua.extend(batch)
            teks_batch = hasil_ke_teks(batch)
            temuan_mentah = (temuan_mentah + "\n" + teks_batch).strip() if teks_batch else temuan_mentah
            work_hist = (work_hist + "\nRonde %d: kueri=%s buka=%d hasil=%d" % (
                ronde + 1, "|".join(kueris)[:200], len(bukas), len(batch)))[:2000]
            if not CARI_WEB:
                break
            # Timbang-lanjut: cukup atau cari lagi?
            try:
                w2 = tahap_timbang(txt, images, report=temuan_mentah[:4000])
                if w2.get("type") == "cukup":
                    draf2 = w2.get("draft", "") or ""
                    rk = tahap_rangkum(brief, temuan_mentah)
                    try:
                        if rk.get("lipat"):
                            ringkas_bila_perlu(paksa=True)
                    except Exception:
                        pass
                    return draf2, rk.get("laporan", temuan_mentah), "cari"
                if w2.get("type") == "cari" and ronde == 0:
                    nb = w2.get("brief") or brief
                    if (nb.get("apa") or nb.get("target")):
                        brief = nb
                        skills = w2.get("skills", skills)
                        continue
            except Exception:
                pass
            break
        if not temuan_mentah and not hasil_semua:
            # Semua pintu tembok / tanpa key -> jujur lanjut tanpa bahan.
            return "", "", "langsung"
        rk = tahap_rangkum(brief, temuan_mentah)
        try:
            if rk.get("lipat"):
                ringkas_bila_perlu(paksa=True)
        except Exception:
            pass
        return "", rk.get("laporan", temuan_mentah), "cari"
    except Exception as e:
        print(f"[WARN] orkestrasi gagal, lanjut langsung: {e}", flush=True)
        return "", "", "langsung"


# ===== TAHAP 0 (PENCARIAN): Brave -> Jina -> Wikipedia -> fetch langsung =====
# Semua rantai mirror: tiap backend punya fallback, gagal -> lanjut tanpa bahan.
# Key ala HF_TOKEN: Colab Secrets -> file Drive (Secrets/brave_api_key.txt,
# Secrets/jina_api_key.txt) -> env. Tanpa key = backend itu dilewati diam-diam.

def _resolve_key(secret_name, drive_name, env_name):
    try:
        from google.colab import userdata
        t = userdata.get(secret_name)
        if t and t.strip():
            return t.strip()
    except Exception:
        pass
    try:
        p = os.path.join(ROOT_DRIVE, "Secrets", drive_name)
        if os.path.exists(p):
            t = open(p, encoding="utf-8").read().strip()
            if t:
                return t
    except Exception:
        pass
    try:
        v = os.environ.get(env_name, "")
        return v.strip() if v else ""
    except Exception:
        return ""


def _brave_key():
    return _resolve_key("BRAVE_API_KEY", "brave_api_key.txt", "BRAVE_API_KEY")


def _jina_key():
    return _resolve_key("JINA_API_KEY", "jina_api_key.txt", "JINA_API_KEY")


def cari_brave(kueri, n=5):
    """Mirror 1: Brave web search (butuh BRAVE_API_KEY). Return [{judul, cuplikan, url}]."""
    key = _brave_key()
    if not key or requests is None:
        return []
    try:
        r = requests.get("https://api.search.brave.com/res/v1/web/search",
                         params={"q": kueri, "count": max(1, min(n, 10)), "safesearch": "moderate"},
                         headers={"X-Subscription-Token": key, "User-Agent": "Airi-Colab/1.0"},
                         timeout=25)
        r.raise_for_status()
        out = []
        for it in (r.json().get("web", {}).get("results") or [])[:n]:
            if it.get("url"):
                out.append({"judul": it.get("title", ""), "cuplikan": it.get("description", ""),
                            "url": it.get("url", "")})
        return out
    except Exception as e:
        print(f"[WARN] brave gagal: {e}", flush=True)
        return []


def baca_jina(url, max_chars=6000):
    """Mirror 2: baca isi halaman via Jina reader (butuh JINA_API_KEY). Return teks (bisa '')."""
    key = _jina_key()
    if not key or requests is None or not (url or "").strip():
        return ""
    for base in ("https://localhost:8080", "https://localhost:8080"):
        if base != "https://localhost:8080":
            continue  # slot mirror cadangan bila domain primer diblokir
        try:
            r = requests.get(base + url.strip(),
                             headers={"Authorization": "Bearer " + key,
                                      "User-Agent": "Airi-Colab/1.0",
                                      "X-Return-Format": "markdown"},
                             timeout=40)
            r.raise_for_status()
            t = (r.text or "").strip()
            if t:
                return t[:max_chars]
        except Exception as e:
            print(f"[WARN] jina gagal ({url[:60]}): {e}", flush=True)
    return ""


def baca_langsung(url, max_chars=4000):
    """Mirror 3: fetch halaman mentah + kupas tag (tanpa key). Cadangan bila Jina mati."""
    if requests is None or not (url or "").strip():
        return ""
    try:
        r = requests.get(url.strip(), timeout=25,
                         headers={"User-Agent": "Mozilla/5.0 (Airi-Colab/1.0)"})
        r.raise_for_status()
        t = r.text or ""
        t = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", t)
        t = re.sub(r"(?is)<[^>]+>", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return t[:max_chars]
    except Exception as e:
        print(f"[WARN] fetch langsung gagal ({url[:60]}): {e}", flush=True)
        return ""


def cari_wikipedia(kueri, n=3):
    """Mirror 4: Wikipedia ID -> EN (gratis, tanpa key). Return [{judul, cuplikan, url}]."""
    if requests is None:
        return []
    for lang in ("id", "en"):
        try:
            r = requests.get(f"https://{lang}.wikipedia.org/w/api.php",
                             params={"action": "query", "list": "search", "srsearch": kueri,
                                     "srlimit": n, "format": "json", "srprop": "snippet"},
                             timeout=20, headers={"User-Agent": "Airi-Colab/1.0"})
            r.raise_for_status()
            out = []
            for it in (r.json().get("query", {}).get("search") or [])[:n]:
                judul = it.get("title", "")
                cuplikan = re.sub(r"<[^>]+>", "", it.get("snippet", "")).strip()
                url = f"https://{lang}.wikipedia.org/wiki/" + judul.replace(" ", "_")
                if judul:
                    out.append({"judul": judul, "cuplikan": cuplikan, "url": url})
            if out:
                return out
        except Exception as e:
            print(f"[WARN] wikipedia-{lang} gagal: {e}", flush=True)
    return []


def _kueri_dari_draf(draf):
    """Ambil baris CARI: dari draf tahap 1. Return [kueri] (maks 2) atau []."""
    try:
        for line in (draf or "").splitlines():
            s = line.strip()
            if s.upper().startswith("CARI:"):
                isi = s[5:].strip()
                if not isi or isi == "-":
                    return []
                return [q.strip() for q in isi.split("|") if q.strip()][:2]
    except Exception:
        pass
    return []


def tahap_cari(draf, text=""):
    """Tahap 0: Brave -> (Jina | fetch langsung) -> Wikipedia. Gagal -> '' (lanjut tanpa bahan)."""
    if not CARI_WEB or _llm is None:
        return ""
    queries = _kueri_dari_draf(draf)
    if not queries:
        return ""
    hasil = []
    for q in queries[:2]:
        hits = cari_brave(q, n=5)
        if not hits:
            hits = cari_wikipedia(q, n=3)
        for h in hits[:3]:
            item = dict(h)
            isi = ""
            if _jina_key():
                isi = baca_jina(h.get("url", ""))
            if not isi.strip():
                isi = baca_langsung(h.get("url", ""))
            if isi.strip():
                item["isi"] = isi
            hasil.append(item)
        if len(hasil) >= 5:
            break
    if not hasil:
        return ""
    baris = []
    for i, h in enumerate(hasil[:5], 1):
        b = f"{i}. {h.get('judul', '')}: {h.get('cuplikan', '')}\n   Sumber: {h.get('url', '')}"
        if h.get("isi"):
            b += f"\n   Isi: {h['isi'][:2000]}"
        baris.append(b)
    return "\n".join(baris)


def _clean_path(f):
    if isinstance(f, dict):
        return f.get("path") or f.get("name") or ""
    if hasattr(f, "path"):
        try:
            return f.path
        except Exception:
            return ""
    return f if isinstance(f, str) else ""


def build_msgs(hist, txt, imgs, sys):
    base = [{"role": "system", "content": sys}]
    win = hist[-20:] if len(hist) > 20 else hist
    for m in win:
        if m.get("role") == "user":
            parts = []
            cc = m.get("content", "")
            if isinstance(cc, list):
                for x in cc:
                    if not isinstance(x, dict):
                        continue
                    t = x.get("type")
                    if t == "text":
                        parts.append({"type": "text", "text": x.get("text", "")})
                    elif t == "file":
                        parts.append(img_to_part(_clean_path(x.get("file", {}))))
                    elif t == "image_url":
                        parts.append(x)
            else:
                parts.append({"type": "text", "text": content_to_text(cc)})
            base.append({"role": "user", "content": parts})
        elif m.get("role") == "assistant":
            base.append({"role": "assistant", "content": content_to_text(m.get("content", ""))})
    cur = []
    if txt:
        cur.append({"type": "text", "text": txt})
    for im in (imgs or []):
        cur.append(img_to_part(im))
    base.append({"role": "user", "content": cur})
    return base


def _user_content(text, images):
    out = []
    if text:
        out.append({"type": "text", "text": text})
    for im in (images or []):
        p = _clean_path(im)
        if isinstance(p, str) and p.startswith("data:image"):
            out.append({"type": "image_url", "image_url": {"url": p}})
        elif p and os.path.exists(p):
            out.append({"type": "file", "file": {"path": p}})
    return out


def airi(text, images=None):
    global CHAT_HISTORY
    if _llm is None:
        raise RuntimeError("LLM Gemma4 12B tidak tersedia (jalankan init_models() dulu). T2T tidak bisa jalan tanpa LLM.")
    mem = recall(text or "", CHAT_HISTORY) if (text or "").strip() else ""
    summ = load_summary()
    draf, bahan, mode = "", "", "langsung"
    if MULTI_TAHAP and (text or "").strip():
        draf, bahan, mode = orkestrasi(text, images)
    if mode.startswith("tanya:"):
        q = mode[len("tanya:"):].strip() or "Bisa jelaskan maksudmu lebih spesifik?"
        CHAT_HISTORY.append({"role": "user", "content": _user_content(text, images)})
        v = get_vec(text) if text else None
        if v is not None:
            CHAT_HISTORY[-1]["vector"] = v
        CHAT_HISTORY.append({"role": "assistant", "content": [{"type": "text", "text": q}]})
        save_history()
        return q
    msgs = build_msgs(CHAT_HISTORY, text or "", images or [], _susun_system(draf, bahan, mem, summ))
    try:
        r = _llm.create_chat_completion(messages=msgs, temperature=0.75, top_p=0.85, top_k=20,
                                        min_p=0.05, repeat_penalty=1.0, presence_penalty=0.5,
                                        max_tokens=5024, stream=False)
        out = strip_agent_tags(r["choices"][0]["message"]["content"] or "")
    except Exception as e:
        raise RuntimeError(f"LLM gagal menjawab: {e}")
    CHAT_HISTORY.append({"role": "user", "content": _user_content(text, images)})
    v = get_vec(text) if text else None
    if v is not None:
        CHAT_HISTORY[-1]["vector"] = v
    CHAT_HISTORY.append({"role": "assistant", "content": [{"type": "text", "text": out}]})
    save_history()
    return out


def airi_stream_final(text=None, images=None, draf="", bahan="", mode="langsung"):
    """UTAMA (mirror Agent_Utama norvex-a): sajikan jawaban final streaming. Satu-satunya suara ke user."""
    if _llm is None:
        raise RuntimeError("LLM Gemma4 12B tidak tersedia (jalankan init_models() dulu). T2T tidak bisa jalan tanpa LLM.")
    if mode.startswith("tanya:"):
        q = mode[len("tanya:"):].strip() or "Bisa jelaskan maksudmu lebih spesifik?"
        yield q
        CHAT_HISTORY.append({"role": "user", "content": _user_content(text, images)})
        v = get_vec(text) if text else None
        if v is not None:
            CHAT_HISTORY[-1]["vector"] = v
        CHAT_HISTORY.append({"role": "assistant", "content": [{"type": "text", "text": q}]})
        save_history()
        return
    mem = recall(text or "", CHAT_HISTORY) if (text or "").strip() else ""
    summ = load_summary()
    msgs = build_msgs(CHAT_HISTORY, text or "", images or [], _susun_system(draf, bahan, mem, summ))
    try:
        full = ""
        for chunk in _llm.create_chat_completion(messages=msgs, temperature=0.75, top_p=0.85, top_k=20,
                                                min_p=0.05, repeat_penalty=1.0, presence_penalty=0.5,
                                                max_tokens=5024, stream=True):
            d = chunk["choices"][0].get("delta", {}).get("content", "")
            if d:
                full += d
                yield strip_agent_tags(full)
        CHAT_HISTORY.append({"role": "user", "content": _user_content(text, images)})
        v = get_vec(text) if text else None
        if v is not None:
            CHAT_HISTORY[-1]["vector"] = v
        full = strip_agent_tags(full)
        CHAT_HISTORY.append({"role": "assistant", "content": [{"type": "text", "text": full}]})
        save_history()
        try:
            if len(CHAT_HISTORY) >= 60:
                ringkas_bila_perlu(paksa=False)
        except Exception:
            pass
    except Exception as e:
        yield f"[❌ {e}]"


def airi_stream(text=None, images=None):
    """Kompatibel lama: orkestrasi TIMBANG -> [TELUSUR -> RANGKUM] -> UTAMA (streaming)."""
    draf, bahan, mode = "", "", "langsung"
    if MULTI_TAHAP and (text or "").strip():
        try:
            draf, bahan, mode = orkestrasi(text, images)
        except Exception as e:
            print(f"[WARN] orkestrasi gagal di stream: {e}", flush=True)
            draf, bahan, mode = "", "", "langsung"
    yield from airi_stream_final(text, images, draf, bahan, mode)


def get_history():
    return CHAT_HISTORY


def clear_history():
    global CHAT_HISTORY
    CHAT_HISTORY = []
    save_history()
    return []


def _gradio_history():
    out = []
    for m in CHAT_HISTORY:
        if not isinstance(m, dict):
            continue
        role = m.get("role", "")
        if role not in ("user", "assistant"):
            continue
        out.append({"role": role, "content": m.get("content", "")})
    return out


def launch_gradio(share=True):
    """Wajah Gradio. Kirim HANYA via tombol (Enter = baris baru). Setting = laci system prompt."""
    import gradio as gr
    with gr.Blocks(title="Airi") as demo:
        gr.Markdown(f"# Airi ({MODEL_LABEL})")
        with gr.Row():
            setting_btn = gr.Button("⚙ Setting", scale=1)
            clear_btn = gr.Button("Hapus riwayat", variant="stop", scale=1)
        settings = gr.Group(visible=False)
        with settings:
            prompt_box = gr.Textbox(value=load_system_prompt() or DEFAULT_PROMPT,
                                    label="System prompt", lines=6, max_lines=12)
            timbang_box = gr.Textbox(value=load_stage_draf(), label="TIMBANG (penimbang: langsung/cari/cukup/tanya)", lines=8, max_lines=16)
            telusur_box = gr.Textbox(value=load_stage_telusur(), label="TELUSUR (perencana kueri <kueri>/<buka>)", lines=6, max_lines=12)
            rangkum_box = gr.Textbox(value=load_stage_rangkum(), label="RANGKUM (filter EXACT + lipat)", lines=6, max_lines=12)
            saji_box = gr.Textbox(value=load_stage_saji(), label="UTAMA (penyaji final, Bahasa Indonesia)", lines=8, max_lines=16)
            cari_chk = gr.Checkbox(value=bool(CARI_WEB), label="CARI_WEB (Brave -> Jina/fetch -> Wikipedia, gagal lanjut tanpa bahan)")
            save_btn = gr.Button("Simpan prompt", variant="primary")
            save_status = gr.Markdown("")
        chat = gr.Chatbot(value=_gradio_history(), label="Chat", height=500, render_markdown=True)
        with gr.Row():
            msg = gr.MultimodalTextbox(placeholder="Ketik pesan... (Enter = baris baru)",
                                       file_count="multiple", file_types=["image"],
                                       scale=7, elem_id="airi-msg")
            send_btn = gr.Button("Kirim", variant="primary", scale=1)
        gr.HTML("""<script>
(function(){
  function bind(){
    var ta = document.querySelector('#airi-msg textarea');
    if(!ta || ta._airiBound){ return; }
    ta._airiBound = true;
    ta.addEventListener('keydown', function(e){
      if(e.key === 'Enter' && !e.shiftKey){
        e.preventDefault();
        e.stopPropagation();
        var s = ta.selectionStart, en = ta.selectionEnd;
        ta.value = ta.value.slice(0, s) + '\\n' + ta.value.slice(en);
        ta.selectionStart = ta.selectionEnd = s + 1;
        ta.dispatchEvent(new Event('input', {bubbles: true}));
      }
    }, true);
  }
  new MutationObserver(bind).observe(document.body, {childList: true, subtree: true});
  bind();
})();
</script>""")

        def _respond(data, hist):
            txt = ""
            files = []
            if isinstance(data, dict):
                txt = data.get("text", "") or ""
                files = data.get("files", []) or []
            else:
                txt = str(data or "")
            if not txt and not files:
                yield data, hist or []
                return
            hist = (hist or []) + [{"role": "user", "content": txt or "(gambar)"}]
            # Tahap internal (timbang/telusur/rangkum) jalan diam-diam seperti norvex-a:
            # user hanya lihat satu status berpikir lalu jawaban final. Tanpa label tahap.
            hist.append({"role": "assistant", "content": "⏳ Airi sedang berpikir..."})
            yield {"text": "", "files": []}, hist
            try:
                for partial in airi_stream(txt, list(files)):
                    hist[-1]["content"] = partial
                    yield {"text": "", "files": []}, hist
            except RuntimeError as e:
                hist[-1]["content"] = f"[gagal: {e}]"
                yield {"text": "", "files": []}, hist
            except Exception as e:
                hist[-1]["content"] = f"[gagal: {e}]"
                yield {"text": "", "files": []}, hist

        def _clear():
            clear_history()
            return []

        def _toggle(opened):
            opened = not opened
            return opened, gr.update(visible=opened)

        def _save_prompt(t, timbang, telusur, rangkum, saji, cari):
            global CARI_WEB
            ok1 = save_system_prompt(t or "")
            ok2 = save_stage_draf(timbang or "")
            ok3 = save_stage_telusur(telusur or "")
            ok4 = save_stage_rangkum(rangkum or "")
            ok5 = save_stage_saji(saji or "")
            try:
                CARI_WEB = bool(cari)
            except Exception:
                pass
            ok = ok1 and ok2 and ok3 and ok4 and ok5
            return "tersimpan ✓ (5 prompt + CARI_WEB=%s)" % ("ON" if CARI_WEB else "OFF") if ok else "[gagal simpan]"

        send_btn.click(fn=_respond, inputs=[msg, chat], outputs=[msg, chat])
        clear_btn.click(fn=_clear, outputs=chat)
        set_state = gr.State(False)
        setting_btn.click(fn=_toggle, inputs=set_state, outputs=[set_state, settings])
        save_btn.click(fn=_save_prompt, inputs=[prompt_box, timbang_box, telusur_box, rangkum_box, saji_box, cari_chk], outputs=save_status)
        demo.queue()
    demo.launch(share=share)
    return demo
