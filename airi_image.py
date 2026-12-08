import os
import gc
import re
import sys
import uuid
import torch
import shutil
import random
import threading
import base64
import warnings
import diffusers
from io import BytesIO
try:
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Gemma4ChatHandler
except Exception:
    # T2I murni (LLM OFF) tidak butuh llama-cpp — import opsional.
    Llama = None
    Gemma4ChatHandler = None
from tqdm.notebook import tqdm
from google.colab import drive
from compel import CompelForSDXL
from PIL import Image as PILImage
from safetensors.torch import load_file
from IPython.display import display, Image
from huggingface_hub import hf_hub_download, login
from diffusers.utils import convert_all_state_dict_to_peft
from diffusers import StableDiffusionXLPipeline, EulerAncestralDiscreteScheduler

# ----- SETTING (spesialisasi Colab: GPU/VRAM/CUDA auto-adaptasi) ----- #
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["PYTORCH_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"
try:
    import colab_env as _colab_env
    _colab_env.apply_env_fixes()
    print(f"[colab] {_colab_env.describe()}")
except Exception:
    _colab_env = None
warnings.filterwarnings("ignore")

# ----- LOGIN HF (ala GitHub: Secrets -> file Drive -> env) ----- #
# JANGAN taruh token asli di file ini — file ini ikut ke-publish.
def _resolve_hf_token():
    try:
        from google.colab import userdata
        t = userdata.get('HF_TOKEN')
        if t and t.strip():
            return t.strip()
    except Exception:
        pass
    try:
        p = "/content/drive/MyDrive/Ai_Norvex/Secrets/hf_token.txt"
        if os.path.exists(p):
            t = open(p).read().strip()
            if t:
                return t
    except Exception:
        pass
    return os.environ.get("HF_TOKEN", "")

HF_TOKEN = _resolve_hf_token()
if HF_TOKEN.strip():
    os.environ['HF_TOKEN'] = HF_TOKEN
    try:
        login(token=HF_TOKEN)
    except Exception as e:
        print(f"[WARN] HF login gagal (lanjut tanpa login): {e}")

# ----- GOOGLE DRIVE (malas: cuma mount kalau kepakai) ----- #
# Drive BUKAN sumber model lagi (model dari HF -> local, ala GitHub).
# Drive cuma dipakai untuk: (1) LoRA yang cuma ada di Drive, (2) backup hasil gambar.
def ensure_drive():
    if not os.path.exists("/content/drive"):
        print(" Requesting Google Drive access...")
        drive.mount("/content/drive")
        print(" Google Drive access obtained successfully.")
    return "/content/drive/MyDrive/Ai_Norvex"

# ------- PATHS: local dulu, yang di-load selalu dari local (ala GitHub) ------- #
BASE_LOCAL = "/content/Ai_Norvex"
LOCAL_SDXL_DIR = os.path.join(BASE_LOCAL, "SDXL")
LOCAL_LLM_DIR = os.path.join(BASE_LOCAL, "LLM")
LOCAL_LORA_DIR = os.path.join(BASE_LOCAL, "LoRA")
local_lora_dir = LOCAL_LORA_DIR  # nama lama, biar fungsi bawah tetap jalan

# SDXL: nama file SENGAJA beda tiap sumber (pembuat sama, boornob, tapi nulisnya beda).
# - HF    = mirror boornob: "Dvine-v8.0.-Illustrious.safetensors" (repo BoRnno0b/mirror, sub OLD)
# - Local = nama kanonis : "dvine-v8.0-illustrious.safetensors"
SDXL_HF_REPO = "BoRnno0b/mirror"
SDXL_HF_SUB = "OLD"
SDXL_HF_FILE = "Dvine-v8.0.-Illustrious.safetensors"
SDXL_LOCAL_FILE = "dvine-v8.0-illustrious.safetensors"
local_file_sdxl = os.path.join(LOCAL_SDXL_DIR, SDXL_LOCAL_FILE)

# LLM prompt-enhancer: E4B cukup (hemat VRAM bareng SDXL).
LLM_HF_REPO = "HauhauCS/Gemma-4-E4B-Uncensored-HauhauCS-Aggressive"
LLM_GGUF_FILE = "Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-Q4_K_P.gguf"
LLM_MMPROJ_FILE = "mmproj-Gemma-4-E4B-Uncensored-HauhauCS-Aggressive-f16.gguf"
local_file_llm = os.path.join(LOCAL_LLM_DIR, LLM_GGUF_FILE)
local_file_vision = os.path.join(LOCAL_LLM_DIR, LLM_MMPROJ_FILE)

# LoRA: HF dulu -> Civitai -> Drive (fallback terakhir, cuma kalau download gagal).
# Drive TIDAK dipakai di operasi normal (bebas beban Drive).
LORAS = [
    {"file": "Louise Zero no Tsukaima Illustrious E11 v1.safetensors",
     "weight": 0.40, "trigger": "louise francoise le blanc de la valliere",
     "civit_version": 1311671,
     "civit_file": "Louise Zero no Tsukaima Illustrious E11 v1.safetensors",
     "drive_file": "Louise Zero no Tsukaima Illustrious E11 v1.safetensors"},
    {"file": "Niji_Semi_realism_F_N_R_epoch_10.safetensors",
     "weight": 0.65, "trigger": "SemiRrealism",
     "civit_version": 2854725,
     "civit_file": "Niji_Semi_realism_F_N_R_epoch_10.safetensors",
     "drive_file": "Niji_Semi_realism_F_N_R_epoch_10.safetensors"},
    {"file": "detailed hand focus style illustriousXL v1.1.safetensors",
     "weight": 0.50, "trigger": "",
     "civit_version": 2212079,
     "civit_file": "detailed hand focus style illustriousXL v1.1.safetensors"},
    {"file": "Fat_pussy_under_panties-v1.0.safetensors",
     "weight": 0.30, "trigger": "",
     "hf_repo": "BoRnno0b/mirror", "hf_sub": "Lora",
     "hf_file": "Fat_pussy_under_panties-v1.0.safetensors"},
]
LORA_DRIVE_DIR = "Model_AI/AI_Image/Lora_XL"  # relatif ke Ai_Norvex di Drive

# Pilihan per-LoRA (UI checkbox + manual). True = dipakai + trigger auto-sisip.
# Sejajar LORAS. Kalau LORAS diedit (tambah/hapus), disinkron otomatis.
LORA_ENABLED = [True for _ in LORAS]

def _sync_lora_enabled():
    global LORA_ENABLED
    try:
        if len(LORA_ENABLED) != len(LORAS):
            old = list(LORA_ENABLED)
            LORA_ENABLED = [(old[i] if i < len(old) else True) for i in range(len(LORAS))]
    except Exception:
        LORA_ENABLED = [True for _ in LORAS]

def get_active_lora_items():
    """List (idx, item) LoRA yang aktif: master ON + checkbox ON."""
    _sync_lora_enabled()
    if not use_lora:
        return []
    out = []
    for i, it in enumerate(LORAS):
        try:
            if not LORA_ENABLED[i]:
                continue
        except Exception:
            continue
        out.append((i, it))
    return out

# -------- OUTPUT (local utama, Drive cuma backup) -------- #
local_results_image = os.path.join(BASE_LOCAL, "Outputs")

# ----- LOGIC FUNCTIONS ----- #
def clearing_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

def copy_file_with_progress(src, dst, description):
    if not os.path.exists(src):
        raise FileNotFoundError(f"{src} tidak ditemukan.")
    file_size = os.path.getsize(src)
    chunk_size = 4096 * 1024
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        with tqdm(total=file_size, unit="B", unit_scale=True, desc=description) as pbar:
            while True:
                buf = fsrc.read(chunk_size)
                if not buf:
                    break
                fdst.write(buf)
                pbar.update(len(buf))

def download_hf_to_local(repo, sub, hf_file, target_local):
    """Download dari HF kalau belum ada di local. Kembalikan path local."""
    if os.path.exists(target_local) and os.path.getsize(target_local) > 1000:
        return target_local
    print(f"[INFO] Download HF: {hf_file}", flush=True)
    got = hf_hub_download(
        repo_id=repo,
        filename=hf_file,
        subfolder=sub if sub else None,
        local_dir=os.path.dirname(target_local),
        local_dir_use_symlinks=False,
        token=HF_TOKEN or None,
    )
    if os.path.abspath(got) != os.path.abspath(target_local):
        os.makedirs(os.path.dirname(target_local), exist_ok=True)
        os.replace(got, target_local)
    return target_local

def download_civit_to_local(version_id, target_local, expected_file=""):
    """Download LoRA dari Civitai (by model version id) kalau belum ada di local.
    Coba civitai.com dulu, fallback civitai.red. Kembalikan path local."""
    if os.path.exists(target_local) and os.path.getsize(target_local) > 1000:
        return target_local
    import requests
    urls = [f"https://civitai.com/api/download/models/{version_id}",
            f"https://civitai.red/api/download/models/{version_id}"]
    last_err = None
    for url in urls:
        try:
            host = url.split("/")[2]
            print(f"[INFO] Download Civitai ({host}): {expected_file or version_id}", flush=True)
            with requests.get(url, stream=True, timeout=120,
                              headers={"User-Agent": "Mozilla/5.0"},
                              allow_redirects=True) as r:
                r.raise_for_status()
                os.makedirs(os.path.dirname(target_local), exist_ok=True)
                try:
                    total = int(r.headers.get("content-length") or 0)
                except Exception:
                    total = 0
                prog = tqdm(total=total if total > 0 else None, unit="B",
                            unit_scale=True, desc=f"Civitai: {expected_file or version_id}")
                with open(target_local, "wb") as f:
                    for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            prog.update(len(chunk))
                prog.close()
            if os.path.getsize(target_local) > 1000:
                return target_local
        except Exception as e:
            last_err = e
            print(f"[WARN] Civitai gagal via {url.split('/')[2]}: {e}")
            try:
                if os.path.exists(target_local):
                    os.remove(target_local)
            except Exception:
                pass
    raise RuntimeError(f"Civitai download gagal ({version_id}): {last_err}")

def ensure_model_on_local(model_type):
    """Alur ala GitHub: local dulu, kalau gak ada download HF. Load selalu dari local."""
    os.makedirs(LOCAL_LORA_DIR, exist_ok=True)

    if model_type == "sdxl":
        os.makedirs(LOCAL_SDXL_DIR, exist_ok=True)
        try:
            p = download_hf_to_local(SDXL_HF_REPO, SDXL_HF_SUB, SDXL_HF_FILE, local_file_sdxl)
        except Exception as e:
            print(f"[ERROR] Download SDXL gagal: {e} (proses lanjut tanpa SDXL, tidak berhenti)")
            return False
        print(f"[INFO] SDXL model is ready at: {p}")
        return True

    if model_type in ("llm", "vision"):
        os.makedirs(LOCAL_LLM_DIR, exist_ok=True)
        try:
            download_hf_to_local(LLM_HF_REPO, "", LLM_GGUF_FILE, local_file_llm)
            if model_type == "vision" or use_vision:
                download_hf_to_local(LLM_HF_REPO, "", LLM_MMPROJ_FILE, local_file_vision)
        except Exception as e:
            print(f"[ERROR] Download LLM gagal: {e} (proses lanjut tanpa LLM, tidak berhenti)")
            return False
        print(f"[INFO] LLM model is ready at: {local_file_llm}")
        return True

    if model_type == "lora":
        print("[INFO] Checking & Preparing LoRA AKTIF saja on local storage...")
        # Cuma download yang dicentang (hemat waktu/bandwidth). Master OFF = skip semua.
        _sync_lora_enabled()
        _targets = []
        for i, item in enumerate(LORAS):
            try:
                if use_lora and LORA_ENABLED[i]:
                    _targets.append(item)
            except Exception:
                pass
        if not _targets:
            print("[INFO] Tidak ada LoRA aktif — skip download.")
            return True
        for item in _targets:
            loc_path = os.path.join(LOCAL_LORA_DIR, item["file"])
            if os.path.exists(loc_path) and os.path.getsize(loc_path) > 1000:
                continue
            done = False
            if item.get("hf_repo"):
                try:
                    download_hf_to_local(item["hf_repo"], item.get("hf_sub", ""),
                                         item.get("hf_file", item["file"]), loc_path)
                    done = True
                except Exception as e:
                    print(f"[WARN] HF gagal untuk {item['file']}: {e}")
            if not done and item.get("civit_version"):
                try:
                    download_civit_to_local(item["civit_version"], loc_path,
                                            item.get("civit_file", item["file"]))
                    done = True
                except Exception as e:
                    print(f"[WARN] Civitai gagal untuk {item['file']}: {e}")
            if not done and item.get("drive_file"):
                # Fallback TERAKHIR: copy sekali dari Drive (cuma kalau download gagal).
                # Operasi normal tidak menyentuh Drive sama sekali.
                try:
                    root = ensure_drive()
                    d_path = os.path.join(root, LORA_DRIVE_DIR, item["drive_file"])
                    if os.path.exists(d_path) and os.path.getsize(d_path) > 1000:
                        copy_file_with_progress(d_path, loc_path, f"Copy LoRA: {item['file']}")
                        done = True
                except Exception as e:
                    print(f"[WARN] Drive fallback gagal untuk {item['file']}: {e}")
            if not done:
                print(f"[WARN] LoRA tidak ada di local/HF/Civitai/Drive, dilewati: {item['file']}")
        return True

    raise ValueError("Invalid model_type provided.")

# ----- DEFAULT SYSTEM PROMPT (Level 1 bila user kosong) ----- #
DEFAULT_LLM_SYSTEM = (
    "Kamu adalah prompt-enhancer untuk SDXL Illustrious. "
    "Kembangkan ide user menjadi prompt gambar yang detail: subjek, pakaian, "
    "pose, ekspresi, latar, pencahayaan, gaya. "
    "Output HANYA comma-separated tags, tanpa kalimat pembuka."
)

# ----- LEVEL 2 TERKUNCI (selalu ditempel paling akhir system prompt) ----- #
LEVEL2_LOCKED = (
    "Kamu adalah AI arsitek pembuat prompt untuk SDXL. "
    "Respon HANYA berupa prompt — sangat dilarang merespon apapun selain prompt, "
    "tanpa pembuka, penutup, atau penjelasan. "
    "Tugasmu MENYEMPURNAKAN prompt user, bukan merombak: perbaiki tatabahasa dan detail, "
    "tetap vivid dan kreatif, tapi JANGAN ubah visi/misi ide aslinya. "
    "Penyempurnaan bukan merombak total. "
    "Minimal 1 paragraf berisi elemen penting prompt. "
    "Jangan sisipkan style (anime, realistis, dll) kecuali diminta; "
    "tapi WAJIB sisipkan prompt booster/quality (masterpiece, best quality, realistic_depth, dll)."
)

TRIGGER_RULE = (
    "Aturan trigger LoRA (wajib dipatuhi mentah): gunakan dan salin PERSIS tatabahasa, kata, "
    "kalimat, dan cara penulisan trigger di bawah ini ke dalam prompt. "
    "Jangan ubah ejaan atau kapitalisasinya."
)

def _active_lora_triggers(raw_prompt):
    """Trigger LoRA AKTIF (dicentang) yang disebut di prompt user (case-insensitive)."""
    _sync_lora_enabled()
    found = []
    low = str(raw_prompt or "").lower()
    for i, item in enumerate(LORAS):
        trig = (item.get("trigger") or "").strip()
        if not trig:
            continue
        try:
            if not LORA_ENABLED[i]:
                continue
        except Exception:
            continue
        _lp = os.path.join(LOCAL_LORA_DIR, item["file"])
        if not (use_lora and os.path.exists(_lp)):
            continue
        if trig.lower() in low:
            found.append(item)
    return found

def _all_active_lora_triggers():
    """Semua trigger LoRA yang dicentang + file-nya ada + use_lora ON (buat auto-sisip)."""
    _sync_lora_enabled()
    out = []
    if not use_lora:
        return out
    for i, item in enumerate(LORAS):
        trig = (item.get("trigger") or "").strip()
        if not trig:
            continue
        try:
            if not LORA_ENABLED[i]:
                continue
        except Exception:
            continue
        try:
            if not os.path.exists(os.path.join(LOCAL_LORA_DIR, item["file"])):
                continue
        except Exception:
            continue
        out.append(item)
    return out

def auto_append_lora_triggers(prompt):
    """Sisip otomatis trigger LoRA aktif yang belum ada di prompt.
    Biar user gak perlu tulis ulang trigger. Kembalikan (new_prompt, inserted_list)."""
    base = str(prompt or "")
    low = base.lower()
    inserted = []
    if not use_lora:
        return base, inserted
    for item in _all_active_lora_triggers():
        trig = (item.get("trigger") or "").strip()
        if not trig:
            continue
        if trig.lower() in low:
            continue
        if base.strip():
            base = base.rstrip().rstrip(",") + ", " + trig
        else:
            base = trig
        low = base.lower()
        inserted.append(trig)
    return base, inserted

def build_system_prompt(level1, raw_prompt):
    """Level1 (user/default) + Level2 terkunci + blok trigger LoRA aktif.
    Pakai SEMUA trigger aktif (bukan cuma yang diketik user) biar LLM
    tidak menghilangkan trigger yang auto-disisipkan."""
    lvl1 = (level1 or "").strip() or DEFAULT_LLM_SYSTEM
    parts = [lvl1, LEVEL2_LOCKED]
    hits = _all_active_lora_triggers()
    if hits:
        lines = [TRIGGER_RULE, "Daftar trigger LoRA aktif (WAJIB ada di prompt final):"]
        for i, it in enumerate(hits, 1):
            lines.append(f'{i}. {it["file"]}:\n   - "{it["trigger"]}"')
        parts.append("\n".join(lines))
    return "\n\n".join(parts)

def normalize_drive_dir(user_in, default="Ai_Norvex/Outputs"):
    """Normalisasi input lokasi Drive user -> path absolut di bawah MyDrive."""
    s = str(user_in or "").strip().replace("\\", "/")
    low = s.lower()
    for p in ("/content/drive/mydrive/", "content/drive/mydrive/",
              "/content/drive/", "content/drive/", "mydrive/"):
        if low.startswith(p):
            s = s[len(p):]
            break
    s = re.sub(r"/+", "/", s).strip().strip("/")
    if not s:
        s = default.strip().strip("/")
    ensure_drive()
    return os.path.join("/content/drive/MyDrive", s)

# ----- CONFIGURATION ----- #
pipe_sdxl = None
pipe_llm = None
pipe_vision = None
compel_engine = None

# ----- REMOVER HELPERS ----- #
def safe_remove_adapter(pipeline, adapter_name):
    try:
        if hasattr(pipeline, "delete_adapter"):
            pipeline.delete_adapter(adapter_name)
    except Exception:
        pass

def purge_all_adapters(pipeline):
    try:
        if hasattr(pipeline, "unload_lora_weights"):
            pipeline.unload_lora_weights()
    except Exception:
        pass

    for module in [pipeline.unet, getattr(pipeline, "text_encoder", None), getattr(pipeline, "text_encoder_2", None)]:
        if module is None: continue
        if hasattr(module, "peft_config") and isinstance(module.peft_config, dict):
            for adapter_name in list(module.peft_config.keys()):
                safe_remove_adapter(module, adapter_name)
            module.peft_config = {}
        if hasattr(module, "active_adapters"):
            if isinstance(module.active_adapters, list): module.active_adapters.clear()
            else: module.active_adapters = None

# ----- ENGINES LOADERS ----- #
def load_sdxl():
    global pipe_sdxl, compel_engine

    if pipe_sdxl is not None:
        del pipe_sdxl
        if compel_engine is not None:
            del compel_engine
            compel_engine = None
        clearing_cuda()

    filename_sdxl = os.path.basename(local_file_sdxl)
    pipe_sdxl = StableDiffusionXLPipeline.from_single_file(
        local_file_sdxl,
        torch_dtype=torch.float16,
        use_safetensors=True,
        safety_checker=None
    ).to("cuda")

    pipe_sdxl.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe_sdxl.scheduler.config)
    pipe_sdxl.enable_vae_slicing()
    pipe_sdxl.enable_vae_tiling()
    compel_engine = CompelForSDXL(pipe_sdxl)
    clearing_cuda()
    print("[INFO] Successfully loaded Base SDXL Engine!")

def load_llm():
    global pipe_llm, pipe_vision

    if Llama is None:
        raise RuntimeError("llama-cpp tidak terinstall. T2I murni tidak butuh ini — nyalakan LLM hanya kalau sudah install llama-cpp.")
    if pipe_llm is not None:
        del pipe_llm
        pipe_llm = None
        clearing_cuda()

    if use_vision:
        if pipe_vision is None:
            try:
                pipe_vision = Gemma4ChatHandler(
                    clip_model_path=local_file_vision,
                    verbose=False
                )
            except Exception:
                pipe_vision = None
    else:
        if pipe_vision is not None:
            del pipe_vision
            pipe_vision = None
            clearing_cuda()

    pipe_llm = Llama(
        model_path=local_file_llm,
        chat_handler=pipe_vision,
        n_ctx=5049,
        n_gpu_layers=10,
        n_batch=512,
        flash_attn=True,
        swa_full=False,
        verbose=False
    )
    filename_llm = os.path.basename(local_file_llm)
    print(f"[INFO] Successfully loaded LLM: {filename_llm}")

def load_lora():
    global pipe_sdxl

    if pipe_sdxl is None:
        load_sdxl()

    print("\n[LoRA Control] Injecting LoRAs AKTIF saja into SDXL Pipeline...")
    purge_all_adapters(pipe_sdxl)

    active_adapter_names = []
    active_adapter_weights = []

    _sync_lora_enabled()
    for idx, item in enumerate(LORAS):
        try:
            if not LORA_ENABLED[idx]:
                print(f"  ├─ ⏭️ Skip (OFF): '{item.get('file')}'")
                continue
        except Exception:
            pass
        lora_path = os.path.join(local_lora_dir, item["file"])

        if not os.path.exists(lora_path):
            continue

        lora_filename = os.path.basename(lora_path)
        lora_dir = os.path.dirname(lora_path)

        success = False

        # ======================================================
        # METHOD 1 : Native Loader
        # ======================================================
        adapter_name = f"{uuid.uuid4().hex[:8]}_lora_{idx}"
        safe_remove_adapter(pipe_sdxl, adapter_name)

        try:
            pipe_sdxl.load_lora_weights(
                lora_dir,
                weight_name=lora_filename,
                adapter_name=adapter_name
            )
            print(f"  ├─ ✅ [Native Loader] Success '{lora_filename}' -> ({adapter_name})")
            success = True

        except Exception:
            safe_remove_adapter(pipe_sdxl, adapter_name)

        # ======================================================
        # METHOD 2 : PEFT Conversion
        # ======================================================
        if not success:
            adapter_name = f"{uuid.uuid4().hex[:8]}_lora_{idx}"
            safe_remove_adapter(pipe_sdxl, adapter_name)

            try:
                raw_dict = load_file(lora_path)
                peft_dict = convert_all_state_dict_to_peft(raw_dict)

                clean_peft_dict = {
                    k: v
                    for k, v in peft_dict.items()
                    if not any(
                        te in k.lower()
                        for te in [
                            "text_encoder",
                            "text_model",
                            "te1",
                            "te2",
                            "conditioner",
                        ]
                    )
                }

                pipe_sdxl.load_lora_weights(
                    clean_peft_dict,
                    adapter_name=adapter_name
                )

                print(f"  ├─ 🛡️ [PEFT Convert] Success '{lora_filename}' -> ({adapter_name})")
                success = True

            except Exception:
                safe_remove_adapter(pipe_sdxl, adapter_name)

        # ======================================================
        # METHOD 3 : Strict U-Net
        # ======================================================
        if not success:
            adapter_name = f"{uuid.uuid4().hex[:8]}_lora_{idx}"
            safe_remove_adapter(pipe_sdxl, adapter_name)

            try:
                raw_dict = load_file(lora_path)

                unet_dict = {
                    k: v
                    for k, v in raw_dict.items()
                    if "lora" in k.lower()
                    and not any(
                        te in k.lower()
                        for te in [
                            "text_encoder",
                            "te_",
                            "encoder",
                        ]
                    )
                }

                if unet_dict:
                    pipe_sdxl.load_lora_weights(
                        unet_dict,
                        adapter_name=adapter_name
                    )

                    print(f"  ├─ 🛡️ [Strict U-Net] Success '{lora_filename}' -> ({adapter_name})")
                    success = True

            except Exception:
                safe_remove_adapter(pipe_sdxl, adapter_name)

        # ======================================================
        # RESULT
        # ======================================================
        if success:
            active_adapter_names.append(adapter_name)
            active_adapter_weights.append(item.get("weight", 1.0))
        else:
            print(f"  ├─ ❌ [LoRA Error Final] File '{lora_filename}' gagal dimuat!")

    if active_adapter_names:
        pipe_sdxl.set_adapters(
            active_adapter_names,
            adapter_weights=active_adapter_weights
        )
        print(f"✨ [LoRA Engine] Successfully Activated {len(active_adapter_names)} LoRAs!")

# ----- CONFIGURATION MACHINE AND INITIAL STATUS ----- #
# T2I murni: SDXL + LoRA aja, LLM mati default (hemat VRAM, no download LLM).
use_llm = False
use_sdxl = True
use_lora = True
use_vision = False

del_llm = False
del_lora = False

# ----- HELPER LOGIC FUNCTION ----- #
def sanitize_prompt(prompt_string):
    cleaned = re.sub(r',(\s*,)+', ',', prompt_string)
    tags = [p.strip() for p in cleaned.split(',') if p.strip()]
    unique_tags = []
    seen = set()
    for tag in tags:
        clean_tag_for_check = re.sub(r'[()\[\]\s\d.:+--]', '', tag).lower()
        if clean_tag_for_check:
            if clean_tag_for_check not in seen:
                unique_tags.append(tag)
                seen.add(clean_tag_for_check)
        else:
            unique_tags.append(tag)
    return ', '.join(unique_tags)

def _convert_file_to_base64_llm_format(file_path):
    try:
        img = PILImage.open(file_path).convert("RGB")
        MAX_VISION_RESOLUTION = 1024
        orig_width, orig_height = img.size
        if orig_width > MAX_VISION_RESOLUTION or orig_height > MAX_VISION_RESOLUTION:
            img.thumbnail((MAX_VISION_RESOLUTION, MAX_VISION_RESOLUTION), PILImage.Resampling.LANCZOS)
        buffered = BytesIO()
        img.save(buffered, format="JPEG", quality=90)
        img_str = base64.b64encode(buffered.getvalue()).decode("utf-8")
        return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_str}"}}
    except Exception as e:
        return {"type": "text", "text": f"[Gagal memuat visual: {str(e)}]"}

# ----- MAIN ENGINE FUNCTION SDXL ---- #
def execute_SDXL_generation(final_prompt, negative_prompt, steps, cfg, width, height, seed, batch_count, save_dir=None):
    global pipe_sdxl, compel_engine
    if pipe_sdxl is None or compel_engine is None:
        raise RuntimeError("Pipeline SDXL atau Compel Engine belum siap/loaded!")

    print(f" ℹ️ [Debug Info] Python Version: {sys.version.split(' ')[0]}")
    print(f" ℹ️ [Debug Info] Diffusers Version: {diffusers.__version__}")
    clearing_cuda()

    os.makedirs(local_results_image, exist_ok=True)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    complete_prompt_txt = sanitize_prompt(final_prompt)
    pipe_sdxl.to(torch_dtype=torch.float16)

    # 1. Compel Handling
    conditioning = compel_engine(complete_prompt_txt, negative_prompt=negative_prompt if negative_prompt else "")
    prompt_embeds = conditioning.embeds.to("cuda")
    negative_prompt_embeds = conditioning.negative_embeds.to("cuda")
    pooled_prompt_embeds = conditioning.pooled_embeds.to("cuda")
    negative_pooled_prompt_embeds = conditioning.negative_pooled_embeds.to("cuda")

    output_images = []

    # 2. Inference Mode
    with torch.inference_mode():
        for i in range(int(batch_count)):
            current_seed = seed + i
            generator = torch.Generator("cuda").manual_seed(current_seed)

            print(f"[Render] Gambar {i+1}/{batch_count} [Seed: {current_seed}]...")
            if _stop_event.is_set():
                print("  └─ [STOP] Dihentikan user.")
                break
            try:
                _pipe_kw = dict(
                    prompt_embeds=prompt_embeds,
                    negative_prompt_embeds=negative_prompt_embeds,
                    pooled_prompt_embeds=pooled_prompt_embeds,
                    negative_pooled_prompt_embeds=negative_pooled_prompt_embeds,
                    num_inference_steps=int(steps),
                    guidance_scale=float(cfg),
                    width=int(width),
                    height=int(height),
                    generator=generator
                )
                try:
                    image = pipe_sdxl(
                        callback_on_step_end=_sd_callback,
                        callback_on_step_end_tensor_inputs=["latents"],
                        **_pipe_kw
                    ).images[0]
                except TypeError:
                    try:
                        image = pipe_sdxl(callback_on_step_end=_sd_callback, **_pipe_kw).images[0]
                    except TypeError:
                        image = pipe_sdxl(**_pipe_kw).images[0]

                fname = f"aegis_{current_seed}.png"
                path_local = os.path.join(local_results_image, fname)

                image.save(path_local)
                if save_dir:
                    try:
                        shutil.copy(path_local, os.path.join(save_dir, fname))
                    except Exception as e:
                        print(f"  └─ [WARN] Backup Drive gagal: {e}")
                output_images.append(path_local)

                del image

            except _StopGeneration:
                print("  └─ [STOP] Dihentikan user.")
                break
            except Exception as e:
                print(f"  └─ [Error] Gagal render gambar {i+1}: {e}")

    del prompt_embeds, negative_prompt_embeds, pooled_prompt_embeds, negative_pooled_prompt_embeds, conditioning
    clearing_cuda()

    print("="*65)
    print("Rendering selesai! Gambar siap ditampilkan!")
    print("="*65)
    return output_images

# ----- HELPER FUNCTION LLM ----- #
def execute_LLM_generation(system_prompt, raw_combined_prompt):
    global pipe_llm
    if pipe_llm is None:
        if ensure_model_on_local("llm"):
            load_llm()
            clearing_cuda()

    messages = [
        {"role": "system", "content": system_prompt or DEFAULT_LLM_SYSTEM},
        {"role": "user", "content": raw_combined_prompt}
    ]

    completion = pipe_llm.create_chat_completion(
        messages=messages,
        temperature=0.75,
        top_p=0.95,
        top_k=64,
        min_p=0.05,
        repeat_penalty=1.08,
        presence_penalty=0.4,
        frequency_penalty=0.0,
        max_tokens=512
    )

    final_prompt_txt = completion["choices"][0]["message"]["content"].strip()
    clearing_cuda()
    return final_prompt_txt

def execute_LLM_VISION_generation(system_prompt, raw_combined_prompt, user_file_image):
    global pipe_llm, pipe_vision

    if pipe_llm is None:
        if ensure_model_on_local("llm"):
            if use_vision:
                ensure_model_on_local("vision")
            load_llm()
            clearing_cuda()

    image_payload = _convert_file_to_base64_llm_format(user_file_image)

    messages = [
        {"role": "system", "content": system_prompt or DEFAULT_LLM_SYSTEM},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": raw_combined_prompt},
                image_payload
            ]
        }
    ]

    completion = pipe_llm.create_chat_completion(
        messages=messages,
        temperature=0.7,
        max_tokens=512
    )

    final_prompt_txt = completion["choices"][0]["message"]["content"].strip()
    clearing_cuda()
    return final_prompt_txt

# ----- DECISION MAKING FUNCTION ----- #
def decision_making_function(raw_combined_prompt, negative_prompt, system_prompt, steps, cfg, width, height, seed, batch_count, auto_save_gd=True, location_save_gd="Ai_Norvex/Outputs", lora_select=None, lora_weights=None):
    global use_llm, use_lora, pipe_llm, pipe_vision, pipe_sdxl, del_llm, del_lora, LORA_ENABLED
    # Per-LoRA manual: lora_select = [True/False...] sejajar LORAS, lora_weights = [0.4, 0.65...]
    # Contoh: decision_making_function(..., lora_select=[True, False, True, False])
    try:
        _sync_lora_enabled()
        if lora_select is not None:
            for i in range(min(len(LORAS), len(list(lora_select)))):
                LORA_ENABLED[i] = bool(list(lora_select)[i])
        if lora_weights is not None:
            for i in range(min(len(LORAS), len(list(lora_weights)))):
                try:
                    LORAS[i]["weight"] = float(list(lora_weights)[i])
                except Exception:
                    pass
    except Exception as e:
        print(f"[WARN] lora_select/weights diabaikan: {e}")

    # 0. Seed: -1 = acak 1..9999999, <=0 selain itu = peringatan + acak
    try:
        seed = int(seed)
    except Exception:
        seed = -1
    if seed == -1:
        seed = random.randint(1, 9999999)
        print(f"[INFO] Seed auto: {seed}")
    elif seed <= 0:
        print("[WARN] Set seed -1 atau >0. Pakai seed acak.")
        seed = random.randint(1, 9999999)
        print(f"[INFO] Seed auto: {seed}")
    try:
        batch_count = max(1, int(batch_count))
    except Exception:
        batch_count = 1

    # 1. LoRA siap dulu (biar deteksi trigger akurat), kecuali dimatikan
    if use_lora:
        ensure_model_on_local("lora")

    # 2. LLM enhance — sekali, bukan per batch. False = pakai mentah tanpa unload.
    if use_llm:
        if pipe_llm is None:
            if ensure_model_on_local("llm"):
                try:
                    load_llm()
                except Exception as e:
                    print(f"[ERROR] Load LLM gagal, pakai prompt mentah (proses lanjut): {e}")
                clearing_cuda()
        if pipe_llm is None:
            print("[WARN] LLM gagal load, pakai prompt mentah.")
            final_prompt = raw_combined_prompt
        else:
            full_system = build_system_prompt(system_prompt, raw_combined_prompt)
            try:
                final_prompt = execute_LLM_generation(full_system, raw_combined_prompt)
            except Exception as e:
                print(f"[ERROR] LLM enhance gagal, pakai prompt mentah (proses lanjut): {e}")
                final_prompt = raw_combined_prompt
            print("[INFO] Prompt final dari LLM:")
            print(final_prompt)
    else:
        final_prompt = raw_combined_prompt

    # 2b. Auto-sisip trigger LoRA aktif (biar user gak perlu tulis manual).
    # Sudah ada di prompt -> dilewati (no duplikat).
    try:
        final_prompt, _inserted = auto_append_lora_triggers(final_prompt)
        if _inserted:
            print(f"[INFO] Auto-trigger LoRA disisipkan: {', '.join(_inserted)}")
    except Exception as e:
        print(f"[WARN] Auto-trigger LoRA gagal: {e}")

    # 3. Cleanup LLM bila diminta (Del_LLM)
    if del_llm and (pipe_llm is not None or pipe_vision is not None):
        print("🧹 [LLM Cleanup] Hapus LLM dari RAM/VRAM...")
        pipe_llm = None
        pipe_vision = None
        clearing_cuda()

    # 4. Handling SDXL & LoRA (mati = bersihkan sebersih-bersihnya)
    if pipe_sdxl is None:
        if ensure_model_on_local("sdxl"):
            try:
                load_sdxl()
            except Exception as e:
                print(f"[ERROR] Load SDXL gagal: {e}")

    if use_lora:
        try:
            load_lora()
        except Exception as e:
            print(f"[ERROR] Load LoRA gagal, lanjut tanpa LoRA (proses lanjut): {e}")
    elif pipe_sdxl is not None:
        print("🧹 [LoRA Cleanup] Melepas semua LoRA adapter dari SDXL...")
        purge_all_adapters(pipe_sdxl)
        clearing_cuda()

    # 4b. SDXL = baksonya. LLM/LoRA (sayur/mie) boleh absen, tapi tanpa SDXL = raise.
    # Semua fallback sudah dicoba (HF) dan tetap gagal -> jangan diam-diam return kosong.
    if pipe_sdxl is None:
        raise RuntimeError(
            "SDXL tidak tersedia (download HF + load gagal semua). "
            "T2I tidak bisa jalan tanpa model SDXL. Cek log [ERROR] di atas."
        )

    # 5. Lokasi simpan Drive (dinormalisasi, anti nyasar/duplikat)
    save_dir = None
    if auto_save_gd:
        try:
            save_dir = normalize_drive_dir(location_save_gd)
            os.makedirs(save_dir, exist_ok=True)
            print(f"[INFO] Auto-save Drive: {save_dir}")
        except Exception as e:
            print(f"[WARN] Backup Drive nonaktif: {e}")
            save_dir = None

    print("🎨 [Pipeline] Memulai eksekusi render SDXL Engine...")
    generated_images = execute_SDXL_generation(
        final_prompt=final_prompt,
        negative_prompt=negative_prompt,
        steps=int(steps),
        cfg=float(cfg),
        width=int(int(width) // 8 * 8),
        height=int(int(height) // 8 * 8),
        seed=seed,
        batch_count=batch_count,
        save_dir=save_dir
    )

    return generated_images


# ----- STOP FLAG + DEBUG LOG + GRADIO UI (mobile-friendly) ----- #
import collections as _coll
import datetime as _dt
import traceback as _tb

_stop_event = threading.Event()
_running = threading.Event()

class _StopGeneration(Exception):
    pass

# ===== LOG TERPUSAT: menangkap SEMUA proses (print/stdout/stderr + pesan tahap) ===== #
# Semua print() di modul ini otomatis masuk buffer (via Tee) + tetap tampil di
# console Colab. UI tinggal menampilkan snapshot buffer — jadi ketahuan:
# lagi apa (tahap), di mana (lokasi/path), kenapa (alasan), error atau tidak.
_LOG_LINES = _coll.deque(maxlen=500)
_LOG_LOCK = threading.Lock()
_ORIG_STDOUT = sys.stdout
_ORIG_STDERR = sys.stderr
_TEE_INSTALLED = False

def _ts_now():
    try:
        return _dt.datetime.now().strftime("%H:%M:%S")
    except Exception:
        return "--:--:--"

def dlog(msg="", level="INFO"):
    """Tulis satu baris ke buffer log + console. Level: INFO/WARN/ERR/STOP/JOB/STEP/OK."""
    try:
        text = str(msg)
    except Exception:
        text = "?"
    line = f"[{_ts_now()}] {level} {text}" if text else f"[{_ts_now()}] {level}"
    with _LOG_LOCK:
        for part in line.splitlines() or [""]:
            _LOG_LINES.append(part.rstrip())
    try:
        _ORIG_STDOUT.write(line + "\n")
        _ORIG_STDOUT.flush()
    except Exception:
        pass
    return line

def _log_snapshot(n=250):
    with _LOG_LOCK:
        lines = list(_LOG_LINES)[-n:]
    return "\n".join(lines)

class _TeeWriter:
    """Menangkap print()/stderr ke buffer log, tetap teruskan ke console asli."""
    def __init__(self, orig, level="INFO"):
        self._orig = orig
        self._level = level
        self._buf = ""

    def write(self, s):
        try:
            self._orig.write(s)
        except Exception:
            pass
        try:
            self._buf += str(s)
            while "\n" in self._buf:
                one, self._buf = self._buf.split("\n", 1)
                if one.strip():
                    with _LOG_LOCK:
                        _LOG_LINES.append(f"[{_ts_now()}] {self._level} {one.rstrip()}")
        except Exception:
            pass
        return len(s) if isinstance(s, str) else 0

    def flush(self):
        try:
            self._orig.flush()
        except Exception:
            pass
        try:
            if self._buf.strip():
                with _LOG_LOCK:
                    _LOG_LINES.append(f"[{_ts_now()}] {self._level} {self._buf.strip()}")
                self._buf = ""
        except Exception:
            pass

    def isatty(self):
        return False

def _install_log_tee():
    global _TEE_INSTALLED
    if _TEE_INSTALLED:
        return
    try:
        sys.stdout = _TeeWriter(_ORIG_STDOUT, "INFO")
        sys.stderr = _TeeWriter(_ORIG_STDERR, "ERR")
        _TEE_INSTALLED = True
    except Exception:
        pass

def _vram_info():
    try:
        if torch.cuda.is_available():
            a = torch.cuda.memory_allocated() / 1e9
            r = torch.cuda.memory_reserved() / 1e9
            return f"VRAM {a:.2f}/{r:.2f} GB"
    except Exception:
        pass
    return ""

def clear_log():
    with _LOG_LOCK:
        _LOG_LINES.clear()
    dlog("Log dibersihkan oleh user.", "INFO")
    return _log_snapshot()

def request_stop():
    """Tombol Stop — menghentikan generate berikutnya & mid-diffusion."""
    _stop_event.set()
    dlog("Stop diminta user — berhenti di checkpoint terdekat.", "STOP")
    return "⏹ Sinyal stop dikirim — berhenti di checkpoint terdekat...", _log_snapshot()

def _sd_callback(pipe, step_idx, timestep, callback_kwargs):
    if _stop_event.is_set():
        raise _StopGeneration()
    return callback_kwargs

# CSS: susun vertikal, tombol besar, checkbox tidak kepotong di layar HP.
_MOBILE_CSS = """
.gradio-container{max-width:960px !important;margin-left:auto !important;margin-right:auto !important}
#action-row{display:flex !important;flex-wrap:wrap !important;gap:10px !important}
#clear-row{display:flex !important;flex-wrap:wrap !important;gap:10px !important}
#action-row > *, #clear-row > *{flex:1 1 200px !important}
#action-row button, #clear-row button{min-height:52px !important;font-size:16px !important;font-weight:700 !important}
#img-box label span, #adv-box label span{white-space:normal !important;overflow:visible !important;text-overflow:clip !important;word-break:break-word !important}
#log-box textarea{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace !important;font-size:12px !important;line-height:1.45 !important;background:#0d1117 !important;color:#c9e8c9 !important}
"""

def launch_gradio(share=True, debug=True):
    """UI Gradio T2I (mobile-friendly): prompt + Generate/Stop, galeri, status,
    pengaturan (accordion), prompt final, dan panel Debug/Log yang mencatat
    semua tahap: lagi apa, di mana, kenapa, error atau tidak."""
    try:
        import gradio as gr
    except ImportError:
        print("Gradio belum ada. Jalankan dulu di Colab:  !pip install -q gradio")
        return None

    _install_log_tee()
    try:
        import gradio as _gr_check
        dlog(f"Gradio {_gr_check.__version__} | torch {torch.__version__} | cuda={torch.cuda.is_available()} {_vram_info()}", "INFO")
    except Exception:
        pass

    def _ui_generate(prompt, sys_prompt, n_prompt, steps, cfg, width, height,
                     seed, batch, use_llm_in, del_llm_in, use_lora_in,
                     auto_gd, loc_gd, *lora_vals, progress=gr.Progress()):
        global use_llm, use_lora, del_llm, LORA_ENABLED
        _install_log_tee()
        if _running.is_set():
            dlog("Generate ditolak: job sebelumnya masih jalan.", "BUSY")
            yield [], "⏳ Masih jalan — tekan Stop dulu kalau mau batalkan.", "", _log_snapshot()
            return
        _running.set()
        _stop_event.clear()
        outs, final_txt, status = [], "", "Mulai..."
        try:
            use_llm, use_lora, del_llm = bool(use_llm_in), bool(use_lora_in), bool(del_llm_in)
            # Per-LoRA on/off + weight dari UI (urutan: [enable...] + [weight...]).
            try:
                _sync_lora_enabled()
                n_lora = len(LORAS)
                if lora_vals and len(lora_vals) >= 2 * n_lora and n_lora > 0:
                    _en = list(lora_vals[:n_lora])
                    _wt = list(lora_vals[n_lora:2 * n_lora])
                    for i in range(n_lora):
                        LORA_ENABLED[i] = bool(_en[i])
                        try:
                            LORAS[i]["weight"] = float(_wt[i])
                        except Exception:
                            pass
                    dlog(f"LoRA pilih: {[LORAS[i]['file'] + '@' + str(LORAS[i].get('weight')) for i in range(n_lora) if LORA_ENABLED[i]] or ['(semua OFF)']}", "INFO")
                elif lora_vals and len(lora_vals) >= n_lora and n_lora > 0:
                    for i in range(min(n_lora, len(lora_vals))):
                        LORA_ENABLED[i] = bool(lora_vals[i])
            except Exception as e:
                dlog(f"Parse LoRA UI gagal: {e}", "WARN")
            try:
                seed = int(seed)
            except Exception:
                seed = -1
            if seed == -1:
                seed = random.randint(1, 9999999)
                dlog(f"Seed acak: {seed}", "INFO")
            elif seed <= 0:
                dlog(f"Seed {seed} tidak valid — pakai acak.", "WARN")
                seed = random.randint(1, 9999999)
                dlog(f"Seed acak: {seed}", "INFO")
            try:
                batch = max(1, int(batch))
            except Exception:
                batch = 1
            dlog(f"JOB mulai: llm={use_llm} lora={use_lora} del_llm={del_llm} "
                 f"steps={steps} cfg={cfg} {width}x{height} batch={batch} seed={seed} "
                 f"drive={bool(auto_gd)} [{loc_gd}] {_vram_info()}", "JOB")
            if not (prompt or "").strip():
                dlog("Prompt kosong — dikirim apa adanya.", "WARN")

            if _stop_event.is_set():
                dlog("Dihentikan sebelum mulai.", "STOP")
                yield [], "⏹ Dihentikan sebelum mulai.", "", _log_snapshot()
                return

            if use_lora:
                dlog("STEP 1/5: siapkan LoRA (local dulu, kalau kosong ambil HF/Drive).", "STEP")
                yield [], "STEP 1/5 — Siapkan LoRA...", "", _log_snapshot()
                ensure_model_on_local("lora")
                dlog("LoRA siap.", "OK")

            if use_llm:
                if pipe_llm is None and not _stop_event.is_set():
                    dlog("STEP 2/5: load LLM E4B...", "STEP")
                    yield [], "STEP 2/5 — Load LLM E4B...", "", _log_snapshot()
                    if ensure_model_on_local("llm"):
                        load_llm()
                        clearing_cuda()
                    dlog(f"LLM {'siap' if pipe_llm is not None else 'GAGAL load'} {_vram_info()}", "OK" if pipe_llm is not None else "ERR")
                if pipe_llm is None or _stop_event.is_set():
                    if pipe_llm is None:
                        dlog("LLM tidak tersedia — pakai prompt mentah. KENAPA: load gagal, cek log di atas.", "WARN")
                    final_txt = prompt
                else:
                    dlog("STEP 3/5: enhance prompt via LLM...", "STEP")
                    yield [], "STEP 3/5 — Enhance prompt via LLM...", "", _log_snapshot()
                    final_txt = execute_LLM_generation(
                        build_system_prompt(sys_prompt, prompt), prompt)
                    dlog(f"Prompt final: {str(final_txt)[:300]}", "OK")
            else:
                dlog("LLM enhancer MATI — pakai prompt mentah.", "INFO")
                final_txt = prompt
            # Auto-sisip trigger LoRA aktif (user gak perlu ketik manual, no duplikat).
            try:
                final_txt, _ins = auto_append_lora_triggers(final_txt)
                if _ins:
                    dlog(f"Auto-trigger LoRA: {', '.join(_ins)}", "OK")
            except Exception as e:
                dlog(f"Auto-trigger gagal: {e}", "WARN")
            yield [], "STEP 4/5 — Render SDXL...", final_txt, _log_snapshot()

            if del_llm and (pipe_llm is not None or pipe_vision is not None):
                dlog("Hapus LLM dari VRAM (hemat memori, sesuai opsi Del LLM).", "INFO")
                pipe_globals = globals()
                pipe_globals["pipe_llm"] = None
                pipe_globals["pipe_vision"] = None
                clearing_cuda()

            if pipe_sdxl is None and not _stop_event.is_set():
                dlog("STEP 4/5: load SDXL...", "STEP")
                yield [], "STEP 4/5 — Load SDXL...", final_txt, _log_snapshot()
                if ensure_model_on_local("sdxl"):
                    try:
                        load_sdxl()
                    except Exception as e:
                        dlog(f"Load SDXL gagal. KENAPA: {e}", "ERR")
                dlog(f"SDXL {'siap' if pipe_sdxl is not None else 'GAGAL load'} {_vram_info()}", "OK" if pipe_sdxl is not None else "ERR")
            if pipe_sdxl is None and not _stop_event.is_set():
                # SDXL = baksonya: wajib ada. Raise -> ditangkap except luar -> tampil
                # sebagai [gagal: ...] di UI, tapi jelas gagal (bukan sukses kosong).
                raise RuntimeError(
                    "SDXL tidak tersedia (download + load gagal semua). "
                    "T2I butuh model SDXL — tanpa itu tidak ada yang bisa dirender."
                )
            if use_lora and not _stop_event.is_set():
                dlog("Inject LoRA ke SDXL...", "STEP")
                load_lora()
                dlog("LoRA aktif.", "OK")
            elif pipe_sdxl is not None:
                purge_all_adapters(pipe_sdxl)
                clearing_cuda()

            save_dir = None
            if auto_gd and not _stop_event.is_set():
                try:
                    save_dir = normalize_drive_dir(loc_gd)
                    os.makedirs(save_dir, exist_ok=True)
                    dlog(f"Backup Drive: {save_dir}", "INFO")
                except Exception as e:
                    status = f"[WARN] Backup Drive nonaktif: {e}"
                    dlog(f"Backup Drive nonaktif. KENAPA: {e}", "WARN")

            dlog(f"STEP 5/5: render {batch} gambar @ {width}x{height}, {steps} steps, cfg {cfg}.", "STEP")
            for i in range(batch):
                if _stop_event.is_set():
                    status = f"⏹ Dihentikan user ({len(outs)}/{batch} jadi)."
                    dlog(status, "STOP")
                    break
                progress((i) / max(1, batch), desc=f"Gambar {i+1}/{batch}")
                dlog(f"Render gambar {i+1}/{batch} [seed {int(seed)+i}] {_vram_info()}...", "INFO")
                imgs = execute_SDXL_generation(
                    final_prompt=final_txt, negative_prompt=n_prompt,
                    steps=int(steps), cfg=float(cfg),
                    width=int(int(width) // 8 * 8), height=int(int(height) // 8 * 8),
                    seed=int(seed) + i, batch_count=1, save_dir=save_dir)
                outs += imgs
                progress((i + 1) / max(1, batch), desc=f"Gambar {i+1}/{batch} jadi")
                status = f"Jadi {len(outs)}/{batch} (seed {seed+i})" + (f" — {status}" if status.startswith("[WARN]") else "")
                dlog(f"Gambar {i+1}/{batch} jadi: {imgs[-1] if imgs else '(tidak ada output — cek error di atas)'}", "OK" if imgs else "ERR")
                yield list(outs), status, final_txt, _log_snapshot()
            else:
                status = f"✅ Selesai {len(outs)}/{batch} gambar (seed awal {seed})."
                dlog(f"{status} {_vram_info()}", "OK")
            yield list(outs), status, final_txt, _log_snapshot()
        except Exception as e:
            dlog(f"GAGAL. APA: {type(e).__name__}: {e}", "ERR")
            try:
                dlog(_tb.format_exc(limit=8), "ERR")
            except Exception:
                pass
            yield list(outs), f"[gagal: {e}]", final_txt, _log_snapshot()
        finally:
            _running.clear()
            dlog(f"Job selesai. {_vram_info()}", "INFO")

    with gr.Blocks(title="Airi T2I", css=_MOBILE_CSS) as demo:
        gr.Markdown("# Airi T2I — SDXL + LoRA (murni, LLM OFF default)\nPrompt → Generate. Centang LLM kalau mau prompt-enhancer E4B.")
        prompt_box = gr.Textbox(label="Prompt", lines=3,
                                placeholder="1girl, ... (trigger LoRA otomatis disisipkan, gak perlu ketik manual)")
        with gr.Row(elem_id="action-row"):
            gen_btn = gr.Button("🎨 Generate", variant="primary")
            stop_btn = gr.Button("⏹ Stop", variant="stop")
        gal = gr.Gallery(label="Hasil (gambar terbaru di akhir)", columns=2, elem_id="gal-result")
        status_box = gr.Textbox(label="Status", lines=2, interactive=False)

        with gr.Accordion("🎛 Pengaturan gambar", open=True, elem_id="img-box"):
            with gr.Row():
                steps_s = gr.Slider(5, 100, value=28, step=1, label="Steps")
                cfg_s = gr.Slider(1, 20, value=6.5, step=0.5, label="Guidance (CFG)")
            with gr.Row():
                batch_s = gr.Slider(1, 4, value=1, step=1, label="Batch")
                seed_n = gr.Number(value=-1, precision=0, label="Seed (-1 = acak)")
            with gr.Row():
                w_s = gr.Slider(512, 1536, value=832, step=8, label="Width")
                h_s = gr.Slider(512, 1536, value=1216, step=8, label="Height")

        with gr.Accordion("🧠 LLM, LoRA & Drive", open=False, elem_id="adv-box"):
            with gr.Row():
                llm_c = gr.Checkbox(value=False, label="LLM enhancer (E4B) - OFF = T2I murni")
                lora_c = gr.Checkbox(value=True, label="Pakai LoRA (master)")
            with gr.Row():
                delllm_c = gr.Checkbox(value=False, label="Hapus LLM sesudah generate (hemat VRAM)")
                gd_c = gr.Checkbox(value=True, label="Auto-backup ke Drive")
            loc_t = gr.Textbox(value="Ai_Norvex/Outputs", label="Folder Drive (di bawah MyDrive)")
            sys_box = gr.Textbox(label="System prompt LLM (kosong = default)", lines=2)
            neg_box = gr.Textbox(label="Negative prompt", lines=2,
                                  value="blurry, low quality, worst quality, watermark, deformed")

        with gr.Accordion("🧩 LoRA per-model (on/off + weight) — trigger auto-sisip", open=True):
            _sync_lora_enabled()
            lora_cbs = []
            lora_ws = []
            for _i, _it in enumerate(LORAS):
                _trig = (_it.get("trigger") or "").strip() or "(tanpa trigger, style-only)"
                _en0 = (LORA_ENABLED[_i] if _i < len(LORA_ENABLED) else True)
                with gr.Row():
                    _cb = gr.Checkbox(value=bool(_en0), label=f"{_i+1}. {_it.get('file')} | trigger: {_trig}")
                    _w = gr.Slider(0.0, 1.5, value=float(_it.get("weight", 1.0)), step=0.05, label=f"Weight {_i+1}")
                    lora_cbs.append(_cb)
                    lora_ws.append(_w)
            gr.Markdown("Matikan yang gak dipakai biar hemat VRAM + prompt bersih. Trigger yang ON otomatis ditempel ke prompt (no duplikat).")

        final_box = gr.Textbox(label="Prompt final (kalau LLM OFF = sama dengan input)", lines=3, interactive=False)

        with gr.Accordion("🐞 Debug / Log — lagi apa, di mana, kenapa, error atau tidak", open=True):
            log_box = gr.Textbox(label="Log berjalan (terbaru di bawah)", lines=14,
                                 interactive=False, elem_id="log-box")
            with gr.Row(elem_id="clear-row"):
                clear_btn = gr.Button("🧹 Bersihkan log")

        gen_btn.click(fn=_ui_generate,
                      inputs=[prompt_box, sys_box, neg_box, steps_s, cfg_s, w_s, h_s,
                              seed_n, batch_s, llm_c, delllm_c, lora_c, gd_c, loc_t] + lora_cbs + lora_ws,
                      outputs=[gal, status_box, final_box, log_box])
        stop_btn.click(fn=request_stop, outputs=[status_box, log_box])
        clear_btn.click(fn=clear_log, outputs=[log_box])
        try:
            demo.queue(max_threads=2)  # Stop tetap responsif walau render jalan
        except TypeError:
            demo.queue()  # Gradio lama/baru tanpa max_threads
    # debug=True = stack trace error tampil di UI (yg user minta); fallback bila tak didukung.
    try:
        demo.launch(share=share, debug=bool(debug))
    except TypeError:
        demo.launch(share=share)
    return demo
