#!/usr/bin/env python3
"""Setup & batch-run TencentARC/Pixal3D v2 watertight PNG GLB regeneration on Google Colab.

Outputs `/content/pixal3d_regen_v2.zip` containing UE 5.9 Interchange + Three.js compatible
glTF 2.0 PNG `.glb` meshes (NO EXT_texture_webp) for the 6 v2 targets:
  - snowmobile      (v2 Pixar retro festive snowmobile ref)
  - rider_human     (v2 Pixar seated crimson parka rider ref)
  - hot_cocoa_stall (v2 Pixar wooden Christmas hot cocoa stall ref)
  - cabin           (cohesive cabin ref re-meshed watertight with remesh=True)
  - ornament        (v2 crimson-gold festive bauble ref)
  - moon            (v2 clean sculpted crescent moon ref)
"""
import glob
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile

os.environ["PYTHONUNBUFFERED"] = "1"
REPO_REF = os.environ.get("REPO_REF", "main").strip() or "main"
REPO_URL = f"https://raw.githubusercontent.com/GuavaPopper/pohon-3d-trellis/{REPO_REF}"
OUT_DIR = "/content/pixal3d_regen_v2"
OUT_ZIP = "/content/pixal3d_regen_v2.zip"
TRELLIS_REPO = "/content/TRELLIS.2"
PIXAL_REPO = "/content/Pixal3D"
VENV = "/content/venv312"
VPY = f"{VENV}/bin/python"
VPIP = f"{VENV}/bin/pip"

# (asset_name, repo_rel_ref_path, decimation_target, texture_size)
ASSETS_V2 = [
    ("snowmobile",      "assets/refs/snowmobile_ref.jpg",      45000, 2048),
    ("rider_human",     "assets/refs/rider_human_ref.jpg",     40000, 2048),
    ("hot_cocoa_stall", "assets/refs/hot_cocoa_stall_ref.jpg", 45000, 1024),
    ("cabin",           "assets/refs/cabin_ref.jpg",           55000, 1024),
    ("ornament",        "assets/refs/ornament_ref.jpg",        18000, 1024),
    ("moon",            "assets/refs/moon_ref.jpg",            18000, 1024),
]

RTXPRO_WHEELS = [
    "https://github.com/LDYang694/Storages/releases/download/rtxpro6000/flex_gemm-1.0.0%2Btorch2.11.0.cu130-cp312-cp312-linux_x86_64.whl",
    "https://github.com/LDYang694/Storages/releases/download/rtxpro6000/cumesh-0.0.1%2Btorch2.11.0.cu130-cp312-cp312-linux_x86_64.whl",
    "https://github.com/LDYang694/Storages/releases/download/rtxpro6000/o_voxel-0.0.1%2Btorch2.11.0.cu130-cp312-cp312-linux_x86_64.whl",
    "https://github.com/LDYang694/Storages/releases/download/rtxpro6000/nvdiffrast-0.4.0%2Btorch2.11.0.cu130-cp312-cp312-linux_x86_64.whl",
    "https://github.com/LDYang694/Storages/releases/download/rtxpro6000/nvdiffrec_render-0.0.0%2Btorch2.11.0.cu130-cp312-cp312-linux_x86_64.whl",
]
SPACE_WHEELS_260520 = [
    "https://github.com/JeffreyXiang/Storages/releases/download/Space_Wheels_260520/flex_gemm-1.0.0-cp312-cp312-linux_x86_64.whl",
    "https://github.com/JeffreyXiang/Storages/releases/download/Space_Wheels_260520/cumesh-0.0.1-cp312-cp312-linux_x86_64.whl",
    "https://github.com/JeffreyXiang/Storages/releases/download/Space_Wheels_260520/o_voxel-0.0.1-cp312-cp312-linux_x86_64.whl",
    "https://github.com/JeffreyXiang/Storages/releases/download/Space_Wheels_260520/nvdiffrast-0.4.0-cp312-cp312-linux_x86_64.whl",
    "https://github.com/JeffreyXiang/Storages/releases/download/Space_Wheels_260520/nvdiffrec_render-0.0.0-cp312-cp312-linux_x86_64.whl",
]
FLASH_ATTN_211 = "https://github.com/adithyaxx/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu13torch2.11cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
NATTEN_211 = "https://github.com/SHI-Labs/NATTEN/releases/download/v0.21.6/natten-0.21.6%2Btorch2110cu130-cp312-cp312-linux_x86_64.whl"
UTILS3D_002 = "https://github.com/LDYang694/Storages/releases/download/20260430/utils3d-0.0.2-py3-none-any.whl"


def select_assets(assets, only_env=None):
    raw = (only_env if only_env is not None else os.environ.get("ONLY_ASSETS", "")).strip()
    wanted = [tok.strip() for tok in raw.split(",") if tok.strip()]
    if not wanted:
        return list(assets)
    known = {a[0] for a in assets}
    unknown = [w for w in wanted if w not in known]
    if unknown:
        raise ValueError(f"Unknown ONLY_ASSETS entries: {unknown}. Valid: {sorted(known)}")
    wanted_set = set(wanted)
    return [a for a in assets if a[0] in wanted_set]


def sh(cmd, check=True, env=None):
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, executable="/bin/bash", env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")
    return r.returncode


def gpu_info():
    line = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    name, mem_mib, cap = [x.strip() for x in line.split(",")]
    return name, int(float(mem_mib)), cap


def wheel_supports_sm(url, sm_num):
    if not shutil.which("cuobjdump"):
        return False, "no cuobjdump"
    with tempfile.TemporaryDirectory() as td:
        whl = os.path.join(td, "test.whl")
        if subprocess.run(["curl", "-fsSL", "-o", whl, url]).returncode != 0:
            return False, "download failed"
        sos = []
        with zipfile.ZipFile(whl) as z:
            for name in z.namelist():
                if name.endswith(".so"):
                    sos.append(z.extract(name, td))
        if not sos:
            return False, "no .so"
        info = ""
        for so in sos:
            for flag in ("--list-elf", "--list-ptx"):
                p = subprocess.run(["cuobjdump", flag, so], capture_output=True, text=True)
                info += p.stdout + "\n"
        arches = sorted(set(
            tok for tok in info.replace(".", " ").split()
            if tok.startswith(("sm_", "compute_"))
        ))
        ok = f"sm_{sm_num}" in arches or any(
            a.startswith("compute_") and a.split("_")[1].isdigit() and int(a.split("_")[1]) <= int(sm_num)
            for a in arches
        )
        return ok, ", ".join(arches) or "none"


def patch_cuda13_sources(root):
    patched = 0
    for ext in ("*.cu", "*.cuh", "*.h", "*.hpp", "*.cpp"):
        for path in glob.glob(os.path.join(root, "**", ext), recursive=True):
            try:
                txt = open(path, "r", encoding="utf-8", errors="ignore").read()
            except OSError:
                continue
            if "cub::Sum()" in txt:
                txt = txt.replace("cub::Sum()", "::cuda::std::plus<>()")
                open(path, "w", encoding="utf-8").write(txt)
                patched += 1
    if patched:
        print(f"Patched cub::Sum() in {patched} file(s) under {root}", flush=True)


def check_base_extensions():
    if not os.path.exists(VPY):
        return None
    code = r"""
import torch, cumesh, flex_gemm, o_voxel, nvdiffrast.torch, nvdiffrec_render
mesh = cumesh.CuMesh()
v = torch.tensor([[0,0,0],[1,0,0],[0,1,0]], device="cuda", dtype=torch.float32)
f = torch.tensor([[0,1,2]], device="cuda", dtype=torch.int32)
mesh.init(v, f)
backend = "sdpa"
try:
    from flash_attn import flash_attn_func
    q = torch.randn(1, 16, 4, 64, device="cuda", dtype=torch.float16)
    assert flash_attn_func(q, q, q).shape == q.shape
    backend = "flash_attn"
except Exception as e:
    print("flash_attn unavailable, using sdpa:", e)
print("BASE_OK backend =", backend)
"""
    p = subprocess.run([VPY, "-c", code], capture_output=True, text=True)
    if p.stdout:
        print(p.stdout, end="")
    if p.returncode != 0:
        if p.stderr:
            print(p.stderr[-800:], end="")
        return None
    for line in p.stdout.splitlines():
        if "BASE_OK backend =" in line:
            return line.split("BASE_OK backend =")[-1].strip()
    return None


def build_gen_code(selected_assets, backend, low_vram):
    return f"""
import os, sys, gc, time, zipfile, traceback, torch, numpy as np
os.environ['ATTN_BACKEND'] = {backend!r}
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ['FLEX_GEMM_AUTOTUNE_CACHE_PATH'] = {f"{PIXAL_REPO}/autotune_cache.json"!r}
sys.path.insert(0, {PIXAL_REPO!r})
os.chdir({PIXAL_REPO!r})

if os.environ.get('HF_TOKEN'):
    from huggingface_hub import login
    login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)

from pixal3d.pipelines.rembg import BiRefNet as _BiRefNetCls
_orig_init = _BiRefNetCls.__init__
def _safe_birefnet_init(self, model_name='ZhengPeng7/BiRefNet'):
    # Always use open MIT ZhengPeng7/BiRefNet to avoid gated briaai/RMBG-2.0 failures
    _orig_init(self, 'ZhengPeng7/BiRefNet')
_BiRefNetCls.__init__ = _safe_birefnet_init

import o_voxel
from PIL import Image
import inference as p3d

ASSETS = {selected_assets!r}
OUT_DIR = {OUT_DIR!r}
OUT_ZIP = {OUT_ZIP!r}
LOW_VRAM = {low_vram!r}

batch_t0 = time.time()
rot = np.array([[-1,0,0,0],[0,0,-1,0],[0,-1,0,0],[0,0,0,1]], dtype=np.float64)
produced = []
failed = []

need_gen = [
    a for a in ASSETS
    if not (os.path.exists(os.path.join(OUT_DIR, f'{{a[0]}}.glb')) and os.path.getsize(os.path.join(OUT_DIR, f'{{a[0]}}.glb')) > 100_000)
]

pipeline = None
moge_model = None
if need_gen:
    pipeline = p3d.init_pipeline('TencentARC/Pixal3D', low_vram=LOW_VRAM)
    moge_model = p3d.load_moge_model(device='cpu', model_name='microsoft/moge-2-vitl')

_OOM_TYPES = tuple(
    t for t in (
        getattr(getattr(torch, 'cuda', None), 'OutOfMemoryError', None),
        getattr(torch, 'OutOfMemoryError', None),
    )
    if isinstance(t, type)
)


def is_oom_error(exc):
    return (bool(_OOM_TYPES) and isinstance(exc, _OOM_TYPES)) or ('out of memory' in str(exc).lower())


def clear_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, 'ipc_collect'):
            torch.cuda.ipc_collect()


def log_vram(tag):
    if torch.cuda.is_available() and hasattr(torch.cuda, 'mem_get_info'):
        free_b, total_b = torch.cuda.mem_get_info()
        print(f'[VRAM {{tag}}] free={{free_b / 1e9:.2f}} GB / total={{total_b / 1e9:.2f}} GB', flush=True)


def offload_all():
    if moge_model is not None:
        moge_model.cpu()
    if pipeline is not None:
        for _m in pipeline.models.values():
            _m.cpu()
        if getattr(pipeline, 'rembg_model', None) is not None:
            pipeline.rembg_model.cpu()
        for attr in ('image_cond_model_ss', 'image_cond_model_shape_512', 'image_cond_model_shape_1024', 'image_cond_model_tex_1024'):
            _m = getattr(pipeline, attr, None)
            if _m is not None:
                _m.cpu()
                if getattr(_m, 'naf_model', None) is not None:
                    _m.naf_model.cpu()
        pipeline._device = torch.device('cuda')
    clear_cuda()


def to_glb_watertight_oom_proof(name, mesh, pbr_attr_layout, res, decim, tex_size):
    # Prioritize watertight remesh=True (2 tiers) before falling back to remesh=False
    raw_attempts = [
        ('remesh=True',       True,  decim,             tex_size),
        ('remesh=True/lite',  True,  min(decim, 28000), 1024),
        ('remesh=False/lite', False, min(decim, 32000), 1024),
    ]
    attempts = []
    seen = set()
    for label, use_remesh, att_decim, att_tex in raw_attempts:
        key = (use_remesh, att_decim, att_tex)
        if key not in seen:
            seen.add(key)
            attempts.append((label, use_remesh, att_decim, att_tex))

    for att_i, (label, use_remesh, att_decim, att_tex) in enumerate(attempts, 1):
        oom_msg = None
        try:
            print(f'[{{name}}] to_glb attempt {{att_i}}/{{len(attempts)}} ({{label}}, decim={{att_decim}}, tex={{att_tex}})...', flush=True)
            return o_voxel.postprocess.to_glb(
                vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
                coords=mesh.coords, attr_layout=pbr_attr_layout,
                grid_size=res, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
                decimation_target=att_decim, texture_size=att_tex,
                remesh=use_remesh, remesh_band=1, remesh_project=0, use_tqdm=True,
            )
        except Exception as e:
            if not is_oom_error(e) or att_i == len(attempts):
                raise
            oom_msg = f'{{type(e).__name__}}: {{e}}'
            traceback.clear_frames(e.__traceback__)
        print(f'[{{name}}] to_glb OOM on {{label}} ({{oom_msg}}); retrying with lower VRAM...', flush=True)
        clear_cuda()
        log_vram(f'{{name}} pre-retry {{att_i + 1}}')


def generate_one(name, ref_rel, decim, tex_size, out_glb):
    ref_local = os.path.join(OUT_DIR, os.path.basename(ref_rel))
    if not os.path.exists(ref_local):
        raise FileNotFoundError(f'Missing reference image: {{ref_local}}')
    tmp_path = os.path.join(OUT_DIR, f'_pre_{{name}}.png')
    tmp_glb = os.path.join(OUT_DIR, f'_tmp_{{name}}.glb')
    try:
        img = Image.open(ref_local).convert('RGB')
        image_pre = pipeline.preprocess_image(img)
        image_pre.save(tmp_path)

        moge_model.to('cuda')
        try:
            camera_params = p3d.get_camera_params_wild_moge(
                tmp_path, moge_model, device='cuda', mesh_scale=1.0, extend_pixel=0, image_resolution=512
            )
        finally:
            moge_model.cpu()
            torch.cuda.empty_cache()
        print(f'[{{name}}] camera:', camera_params, flush=True)

        if not LOW_VRAM:
            pipeline.cuda()
            for attr in ('image_cond_model_ss', 'image_cond_model_shape_512', 'image_cond_model_shape_1024', 'image_cond_model_tex_1024'):
                getattr(pipeline, attr).cuda()

        torch.manual_seed(42)
        max_tokens = 32768 if LOW_VRAM else 49152
        mesh_list, (shape_slat, tex_slat, res) = pipeline.run(
            image_pre,
            camera_params=camera_params,
            seed=42,
            preprocess_image=False,
            return_latent=True,
            pipeline_type='1024_cascade',
            max_num_tokens=max_tokens,
        )
        mesh = mesh_list[0]
        pbr_attr_layout = pipeline.pbr_attr_layout
        del shape_slat, tex_slat, mesh_list

        offload_all()
        log_vram(f'{{name}} pre-to_glb')

        glb = to_glb_watertight_oom_proof(name, mesh, pbr_attr_layout, res, decim, tex_size)
        glb.apply_transform(rot)
        # Export standard glTF 2.0 PNG (NO EXT_texture_webp) for direct UE 5.9 + Three.js import!
        glb.export(tmp_glb, extension_webp=False)
        os.replace(tmp_glb, out_glb)
        mb = os.path.getsize(out_glb) / 1e6
        del mesh, glb
        return mb
    finally:
        for p in (tmp_path, tmp_glb):
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass


for idx, (name, ref_rel, decim, tex_size) in enumerate(ASSETS, 1):
    out_glb = os.path.join(OUT_DIR, f'{{name}}.glb')
    if os.path.exists(out_glb) and os.path.getsize(out_glb) > 100_000:
        print(f'[SKIP] [{{idx}}/{{len(ASSETS)}}] {{name}}.glb already exists ({{os.path.getsize(out_glb)/1e6:.2f}} MB)', flush=True)
        produced.append((name, out_glb))
        continue

    t0 = time.time()
    print(f'\\n--- Generating [{{idx}}/{{len(ASSETS)}}] {{name}} (decim={{decim}}, tex={{tex_size}}) from {{ref_rel}} ---', flush=True)
    err = None
    try:
        mb = generate_one(name, ref_rel, decim, tex_size, out_glb)
        elapsed = time.time() - t0
        print(f'ASSET_OK {{name}}.glb {{mb:.2f}} MB ({{elapsed:.1f}}s)', flush=True)
        produced.append((name, out_glb))
    except Exception as e:
        elapsed = time.time() - t0
        err = f'{{type(e).__name__}}: {{e}}'
        print(f'ASSET_FAIL {{name}} ({{elapsed:.1f}}s): {{err}}', flush=True)
        traceback.print_exc()
        traceback.clear_frames(e.__traceback__)
    if err is not None:
        failed.append((name, err))
    offload_all()

with zipfile.ZipFile(OUT_ZIP, 'w', compression=zipfile.ZIP_STORED) as z:
    for name, path in produced:
        z.write(path, arcname=f'{{name}}.glb')
zip_mb = os.path.getsize(OUT_ZIP) / 1e6
total_elapsed = time.time() - batch_t0
if failed:
    print(f'FAILED_ASSETS: {{[n for n, _ in failed]}}', flush=True)
    for n, err in failed:
        print(f'  - {{n}}: {{err}}', flush=True)
print(f'REGEN_V2_TOTAL_TIME {{total_elapsed:.1f}}s (ok={{len(produced)}}, failed={{len(failed)}})', flush=True)
print(f'DONE_REGEN_V2_ZIP {{OUT_ZIP}} {{zip_mb:.2f}} MB ({{len(produced)}} assets)', flush=True)
if failed:
    sys.exit(1)
"""


def main():
    selected_assets = select_assets(ASSETS_V2)
    name, mem_mib, cap = gpu_info()
    sm = cap.replace(".", "")
    print(
        f"=== GPU: {name} ({mem_mib} MiB, sm_{sm}), HOST Python {sys.version.split()[0]}, "
        f"REPO_REF={REPO_REF}, assets={[a[0] for a in selected_assets]} ===",
        flush=True,
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    for asset_name, ref_rel, _, _ in selected_assets:
        dst = os.path.join(OUT_DIR, os.path.basename(ref_rel))
        tmp_dl = dst + ".part"
        url = f"{REPO_URL}/{ref_rel}"
        sh(f"curl -fsSL -o {shlex.quote(tmp_dl)} {shlex.quote(url)}")
        if os.path.getsize(tmp_dl) < 10_000:
            raise RuntimeError(f"Downloaded ref too small: {url}")
        os.replace(tmp_dl, dst)

    if not shutil.which("uv"):
        sh("pip install -q uv")

    uv_pip = f"uv pip install --python {VPY} -q"
    backend = check_base_extensions()
    if backend:
        print(f"=== Reusing existing /content/venv312 base extensions (backend={backend}) ===", flush=True)
    else:
        print("=== Setting up /content/venv312 base extensions ===", flush=True)
        if not os.path.exists(VPY):
            sh(f"uv venv --python 3.12 --seed {VENV}")
        sh(
            f"{uv_pip} torch==2.11.0+cu130 torchvision==0.26.0+cu130 triton==3.6.0 "
            f"--extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match"
        )
        sh(
            f"{uv_pip} setuptools wheel ninja plyfile==1.1.3 pillow==12.0.0 imageio==2.37.2 imageio-ffmpeg==0.6.0 "
            f"tqdm==4.67.1 easydict==1.13 opencv-python-headless==4.12.0.88 trimesh==4.10.1 "
            f"transformers==4.57.3 zstandard==0.25.0 kornia==0.8.2 timm==1.0.22 lpips pandas huggingface_hub"
        )
        sh(f"{uv_pip} --no-deps {FLASH_ATTN_211}", check=False)

        for label, wheels in (("rtxpro6000", RTXPRO_WHEELS), ("Space_Wheels_260520", SPACE_WHEELS_260520)):
            checks = [wheel_supports_sm(w, sm) for w in wheels[:3]]
            print(f"Wheel check {label}:", [(ok, a) for ok, a in checks], flush=True)
            if all(ok for ok, _ in checks):
                for w in wheels:
                    sh(f"{uv_pip} --no-deps --reinstall '{w}'")
                backend = check_base_extensions()
                if backend:
                    break

        if not backend:
            print(f"=== Compiling base CUDA extensions for sm_{sm} ===", flush=True)
            if not os.path.isdir(TRELLIS_REPO):
                sh(f"git clone -q -b main --recursive https://github.com/microsoft/TRELLIS.2.git {TRELLIS_REPO}")
            env = os.environ.copy()
            env["TORCH_CUDA_ARCH_LIST"] = cap
            env["MAX_JOBS"] = "4"
            env["PATH"] = f"{VENV}/bin:" + env.get("PATH", "")
            os.makedirs("/tmp/extensions", exist_ok=True)
            for ext_name, url, branch in (
                ("nvdiffrast", "https://github.com/NVlabs/nvdiffrast.git", "v0.4.0"),
                ("nvdiffrec", "https://github.com/JeffreyXiang/nvdiffrec.git", "renderutils"),
                ("CuMesh", "https://github.com/JeffreyXiang/CuMesh.git", None),
                ("FlexGEMM", "https://github.com/JeffreyXiang/FlexGEMM.git", None),
            ):
                dst = f"/tmp/extensions/{ext_name}"
                if not os.path.isdir(dst):
                    bflag = f"-b {branch}" if branch else "--recursive"
                    sh(f"git clone -q {bflag} {url} {dst}")
                else:
                    sh(f"git -C {dst} submodule update --init --recursive -q", check=False)
                patch_cuda13_sources(dst)
                sh(f"{VPIP} install -v --no-build-isolation --no-deps {dst} 2>&1 | tail -n 60; exit ${{PIPESTATUS[0]}}", env=env)
            patch_cuda13_sources(f"{TRELLIS_REPO}/o-voxel")
            sh(f"{VPIP} install -v --no-build-isolation --no-deps {TRELLIS_REPO}/o-voxel 2>&1 | tail -n 60; exit ${{PIPESTATUS[0]}}", env=env)
            backend = check_base_extensions()
            if not backend:
                raise SystemExit("Base CUDA extension smoke test failed.")

    print("=== Ensuring Pixal3D dependencies ===", flush=True)
    sh(f"{uv_pip} diffusers==0.37.1 accelerate==1.13.0 einops==0.8.2 plyfile==1.1.3 scipy matplotlib click")
    sh(f"{uv_pip} --no-deps --reinstall '{UTILS3D_002}'")
    sh(f"{uv_pip} --no-deps 'git+https://github.com/microsoft/MoGe.git'")
    sh(f"{uv_pip} --no-deps --reinstall '{NATTEN_211}'")

    if not os.path.isdir(PIXAL_REPO):
        sh(f"git clone -q https://github.com/TencentARC/Pixal3D.git {PIXAL_REPO}")

    sh(
        f"{VPY} -c 'import torch, natten, moge.model.v2, utils3d; "
        f"q = torch.randn(1, 16, 16, 4, 64, device=\"cuda\", dtype=torch.float32); "
        f"v = torch.randn(1, 16, 16, 4, 256, device=\"cuda\", dtype=torch.float32); "
        f"out = natten.na2d(q, q, v, kernel_size=(9, 9), dilation=(1, 1), stride=1, backend=\"cutlass-fna\"); "
        f"assert out.shape == v.shape; "
        f"print(\"Pixal3D deps OK: natten\", natten.__version__)'"
    )

    low_vram = mem_mib < 32000
    print(f"\n=== V2 REGENERATING {len(selected_assets)} WATERTIGHT PNG GLBS (backend={backend}, low_vram={low_vram}) ===", flush=True)
    gen_code = build_gen_code(selected_assets, backend, low_vram)
    gen_path = "/content/run_pixal3d_regen_v2_gen.py"
    with open(gen_path, "w") as f:
        f.write(gen_code)
    sh(f"{VPY} {gen_path}")


if __name__ == "__main__":
    main()
