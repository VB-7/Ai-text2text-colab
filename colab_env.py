# colab_env — spesialisasi Colab (satu tempat, dipakai T2T + T2I).
# Colab suka ganti-ganti: CUDA torch, versi Python, GPU (T4/L4/A100), paket bawaan.
# Modul ini mendeteksi lingkungan lalu memberi profil yang cocok, biar
# bootstrap + airi + airi_image tidak perlu nebak-nebak sendiri.
#
# Aturan:
# - Aman di luar Colab (IN_COLAB=False, profil CPU/generic).
# - Tanpa dependensi berat: cuma stdlib (+ torch kalau ada).
# - Jangan taruh token di sini.

import os
import sys


def is_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except Exception:
        pass
    return bool(os.environ.get("COLAB_GPU") or os.environ.get("COLAB_RELEASE_TAG"))


IN_COLAB = is_colab()

# Wheel llama-cpp CUDA yang terbukti ada (cek 2026-12-08):
# cu121, cu124, cu125, cu130 ada. cu126/cu128 404.
WHEEL_CANDIDATES = ["cu130", "cu125", "cu124", "cu121"]


def torch_cuda_tag():
    """'124' untuk CUDA 12.4, '121' untuk 12.1, '' kalau CPU/tak dikenal."""
    try:
        import torch
        cu = getattr(torch.version, "cuda", None) or ""
        return str(cu).replace(".", "").strip()
    except Exception:
        return ""


def wheel_candidates():
    """Urutan coba wheel: cu terdeteksi dulu, lalu fallback terbaru->lama."""
    cu = torch_cuda_tag()
    out = []
    if cu:
        out.append("cu" + cu)
    for c in WHEEL_CANDIDATES:
        if c not in out:
            out.append(c)
    return out


def gpu_info():
    """Ringkasan GPU/VRAM. Selalu aman dipanggil (gagal -> dict kosong)."""
    info = {"name": "", "vram_gb": 0.0, "cuda": "", "torch": "", "python": sys.version.split()[0]}
    try:
        import torch
        info["torch"] = getattr(torch, "__version__", "")
        info["cuda"] = getattr(torch.version, "cuda", "") or ""
        if torch.cuda.is_available():
            try:
                p = torch.cuda.get_device_properties(0)
                info["name"] = p.name or ""
                info["vram_gb"] = round(p.total_memory / 1e9, 1)
            except Exception:
                pass
    except Exception:
        pass
    if not info["name"]:
        # fallback nvidia-smi (Colab kadang torch belum ke-load)
        try:
            import subprocess
            r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total",
                                "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=10)
            if r.returncode == 0 and r.stdout.strip():
                parts = [x.strip() for x in r.stdout.strip().split(",")]
                info["name"] = parts[0]
                if len(parts) > 1:
                    try:
                        info["vram_gb"] = round(float(parts[1]) / 1024, 1)
                    except Exception:
                        pass
        except Exception:
            pass
    return info


def gpu_profile():
    """Profil tuning berdasarkan VRAM. Dipakai T2T (n_ctx) + T2I (offload)."""
    g = gpu_info()
    vram = g.get("vram_gb", 0) or 0
    name = (g.get("name") or "").upper()
    # Default aman Colab gratis (T4 15GB).
    prof = {"gpu": name or "UNKNOWN", "vram_gb": vram,
            "t2t_n_ctx": 32768, "t2t_n_batch": 512, "t2t_n_ubatch": 256,
            "t2t_n_gpu_layers": -1, "sdxl_offload": True, "xformers": True}
    if vram <= 0:
        # CPU / tak dikenal: hemat maksimal.
        prof.update({"t2t_n_ctx": 16384, "t2t_n_batch": 256, "t2t_n_ubatch": 128,
                     "t2t_n_gpu_layers": 0, "sdxl_offload": True})
        return prof
    if vram >= 38:
        # A100 40GB: muat ctx besar.
        prof.update({"t2t_n_ctx": 131072, "t2t_n_batch": 1024, "t2t_n_ubatch": 512,
                     "t2t_n_gpu_layers": -1, "sdxl_offload": False})
    elif vram >= 20:
        # L4 22GB / A10: sedang-besar.
        prof.update({"t2t_n_ctx": 65536, "t2t_n_batch": 1024, "t2t_n_ubatch": 512,
                     "t2t_n_gpu_layers": -1, "sdxl_offload": False})
    elif vram >= 14:
        # T4 15GB: hemat ctx (157k bawaan pasti OOM).
        prof.update({"t2t_n_ctx": 32768, "t2t_n_batch": 512, "t2t_n_ubatch": 256,
                     "t2t_n_gpu_layers": -1, "sdxl_offload": True})
    else:
        # GPU kecil (<14GB).
        prof.update({"t2t_n_ctx": 16384, "t2t_n_batch": 256, "t2t_n_ubatch": 128,
                     "t2t_n_gpu_layers": 35, "sdxl_offload": True})
    return prof


def apply_env_fixes():
    """Perbaikan env khusus Colab. Idempoten, aman dipanggil berkali-kali."""
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    # Colab fragmentation OOM: expandable_segments + batas split.
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,max_split_size_mb:128"
    if "PYTORCH_ALLOC_CONF" not in os.environ:
        os.environ["PYTORCH_ALLOC_CONF"] = "max_split_size_mb:128,expandable_segments:True"


def ensure_drive(mountpoint="/content/drive"):
    try:
        if os.path.exists(mountpoint):
            return True
        from google.colab import drive
        drive.mount(mountpoint)
        return os.path.exists(mountpoint)
    except Exception:
        return False


def resolve_secret(secret_name, drive_name="", env_name=""):
    """Urutan: Colab Secrets -> file Drive (Ai_Norvex/Secrets/) -> env."""
    try:
        from google.colab import userdata
        t = userdata.get(secret_name)
        if t and str(t).strip():
            return str(t).strip()
    except Exception:
        pass
    if drive_name:
        for base in ("/content/drive/MyDrive/Ai_Norvex/Secrets",
                     "/content/drive/MyDrive/Ai_Norvex"):
            try:
                p = os.path.join(base, drive_name)
                if os.path.exists(p):
                    t = open(p, encoding="utf-8").read().strip()
                    if t:
                        return t
            except Exception:
                pass
    try:
        v = os.environ.get(env_name or secret_name, "")
        return v.strip() if v else ""
    except Exception:
        return ""


def describe():
    g = gpu_info()
    p = gpu_profile()
    return (f"colab={IN_COLAB} py={g['python']} torch={g['torch']} "
            f"cuda={g['cuda']} gpu={g['name'] or '?'} {g['vram_gb']}GB "
            f"-> t2t_ctx={p['t2t_n_ctx']}")
