[![Buka di Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/VB-7/Ai-text2text-colab/blob/main/Airi.ipynb)

# Airi — chatbot + image Colab (pilih mode di Cell 2)

Satu Colab untuk dua kebutuhan. Model ngambil dari HuggingFace, Drive cuma buat history/state + backup gambar.

- **Generate Text** = chat AI pake Gemma4 12B uncensored (modul `airi`).
- **Generate Image** = SDXL Illustrious + LoRA + LLM E4B prompt-enhancer (modul `airi_image`).

Gak ada pilihan model. Sengaja dikunci biar simpel.

## Cara pakai (2 cell)

**Cell 1 — install (cukup sekali per runtime):**

```python
from google.colab import drive
drive.mount('/content/drive')
# Deteksi CUDA torch Colab -> pilih wheel llama-cpp yang cocok (tahan update Colab)
# Support terbaru: coba cu terdeteksi, lalu fallback berlapis cu130/cu125/cu124/cu121
import subprocess, torch
_cu = (torch.version.cuda or "12.1").replace(".", "")
print("torch", torch.__version__, "| cuda", torch.version.cuda, "-> coba wheel cu" + _cu)
_candidates = ["cu" + _cu, "cu130", "cu125", "cu124", "cu121"]
_seen = set()
_cands = []
for _c in _candidates:
    if _c not in _seen:
        _seen.add(_c)
        _cands.append(_c)
_ok = False
for _c in _cands:
    _url = f"https://abetlen.github.io/llama-cpp-python/whl/{_c}/"
    print("coba", _url)
    if subprocess.run(["pip", "install", "-q", "llama-cpp-python",
                        "--extra-index-url", _url]).returncode == 0:
        print("ok:", _c)
        _ok = True
        break
    print("gagal:", _c)
if not _ok:
    raise SystemExit("semua wheel llama-cpp gagal (cu130/cu125/cu124/cu121)")
!pip install -U --upgrade -q transformers huggingface_hub gradio Pillow diffusers psutil
!pip install -q -U --no-deps git+https://github.com/VB-7/Ai-text2text-colab.git
```

> Habis Cell 1, **wajib restart runtime** (Runtime > Restart session), baru run Cell 2.

**Cell 2 — pilih mode di dropdown, run (boleh di-run ulang kapan aja):**

```python
MODE = "Generate Text"  #@param ["Generate Text", "Generate Image"]
try:
    import colab_env
    print("[colab]", colab_env.describe())
except Exception:
    print("[colab] paket airi belum ter-install.")
    print(">>> Run CELL 1 dulu sampai STEP 4/4 selesai, lalu Restart runtime, baru run CELL 2 lagi.")
try:
    import airi  # cek paket + restart sudah beres
except Exception:
    raise SystemExit("STOP: paket 'airi' tidak ketemu. Run CELL 1 sampai STEP 4/4 selesai, lalu RESTART runtime, baru run CELL 2 lagi.")

if MODE == "Generate Text":
    from airi import init_models, launch_gradio
    init_models()  # langsung Gemma4 12B
    launch_gradio()
else:
    !pip install -q -U xformers diffusers compel peft sentencepiece accelerate torchao
    from airi_image import launch_gradio as launch_image_gradio
    launch_image_gradio()
```

Mode Text langsung jalan (deps sudah di Cell 1). Mode Image nambah install sekali (`xformers/diffusers/compel/peft/sentencepiece/accelerate/torchao`). Wheel `llama-cpp` dipilih otomatis mengikuti CUDA torch yang kepasang di Colab (fallback berlapis cu130/cu125/cu124/cu121) — `llama-cpp` harus dari wheel CUDA, kalau dari source nunggunya lama + jadinya CPU-only.

**Update (hanya kalau `.py` di GitHub berubah):**

```python
!pip install -q --no-cache-dir --no-deps --force-reinstall git+https://github.com/VB-7/Ai-text2text-colab.git
```

Habis itu run ulang Cell 2. Cell 1 gak perlu diulang.

## Model

Text (modul `airi`, file `airi.py` — jangan ditimpa, beda fungsi dengan image):
- Repo: `HauhauCS/Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced`
- File: `Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf`
- mmproj: `mmproj-Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-BF16.gguf`
- n_ctx: `157286`, `swa_full=False`, `flash_attn=True`
- Arsitektur mirror `norvex-a` (kecuali gambar + kecuali model, tetap Gemma4):
  TIMBANG (langsung/cari/cukup/tanya) → TELUSUR (kueri + buka, maks 2 ronde)
  → RANGKUM (filter EXACT + lipat) → UTAMA (satu-satunya suara, Bahasa Indonesia).
  Image-gen DIKECUALIKAN: keputusan gambar dialihkan jadi teks.
  Search WAJIB: Brave → Jina/fetch → Wikipedia; LLM = bakso (gagal = raise),
  search/embed/rerank = sayur/mie (gagal = warning + lanjut).

Image (modul `airi_image`, file `airi_image.py`):
- SDXL: mirror `BoRnno0b/mirror` (sub `OLD`), file `Dvine-v8.0.-Illustrious.safetensors`
  (nama file di Drive versi CivitAI beda kapital — sudah di-mapping di kode)
- LLM enhancer: `HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive` (E4B cukup, hemat VRAM bareng SDXL)
- LoRA: 1 dari HF + 3 dari Civitai (Drive cuma fallback darurat, lihat `LORAS` di `airi_image.py`)

## Catatan

- Token HF cuma perlu kalau modelnya gated. Repo yang dipake sekarang publik, jadi kosong pun jalan.
- Param LLM dikunci di kode, gak ada slider.
- History chat kesimpen di Drive (`Save/History_AI_V2/`), hasil gambar bisa auto-backup ke Drive dari UI.
- Kalau nanti nama repo diganti, ganti juga semua URL `git+https://github.com/VB-7/Ai-text2text-colab.git` di file ini dan `colab_bootstrap.py`.
