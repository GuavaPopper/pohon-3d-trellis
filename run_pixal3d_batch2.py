"""Setup & batch-run TencentARC/Pixal3D on Colab for ALL 12 scene assets -> /content/pixal3d_all12.zip."""
import os, sys, glob, shlex, shutil, zipfile, tempfile, subprocess

os.environ["PYTHONUNBUFFERED"] = "1"
REPO_REF = os.environ.get("REPO_REF", "main").strip() or "main"
REPO_URL = f"https://raw.githubusercontent.com/GuavaPopper/pohon-3d-trellis/{REPO_REF}"
OUT_DIR = "/content/pixal3d_all12"
OUT_ZIP = "/content/pixal3d_all12.zip"
TRELLIS_REPO = "/content/TRELLIS.2"
PIXAL_REPO = "/content/Pixal3D"
VENV = "/content/venv312"
VPY = f"{VENV}/bin/python"
VPIP = f"{VENV}/bin/pip"

# (asset_name, ref_filename, decimation_target, texture_size)
ASSETS = [
    ("cabin",           "cabin_ref.jpg",           120000, 2048),
    ("snow_pine",       "snow_pine_ref.jpg",        35000, 1024),
    ("moon",            "moon_ref.jpg",             25000, 1024),
    ("ornament",        "ornament_ref.jpg",         15000, 1024),
    ("snowmobile",      "snowmobile_ref.jpg",      100000, 2048),
    ("rider_human",     "rider_human_ref.jpg",      90000, 2048),
    ("reindeer",        "reindeer_ref.jpg",         70000, 1024),
    ("santa_sleigh",    "santa_sleigh_ref.jpg",    100000, 2048),
    ("snowman",         "snowman_ref.jpg",          45000, 1024),
    ("lamp_post",       "lamp_post_ref.jpg",        30000, 1024),
    ("campfire",        "campfire_ref.jpg",         40000, 1024),
    ("hot_cocoa_stall", "hot_cocoa_stall_ref.jpg", 100000, 2048),
]

REF_GEN_MODEL = "playgroundai/playground-v2.5-1024px-aesthetic"
FALLBACK_REF_PROMPTS = {
    "hot_cocoa_stall": (
        "Pixar/Blender stylized 3D miniature rustic wooden Christmas hot cocoa market stall booth, "
        "red-and-white striped snow-covered pitched awning, wooden counter with red cocoa mugs and "
        "candy canes, isolated centered with generous margin on pure solid flat white background "
        "#FFFFFF, studio product render, no ground plane, no people, no smoke"
    ),
}
FALLBACK_REF_NEG_PROMPT = (
    "blurry, low quality, cropped, cut off, dark background, colored background, gray background, "
    "busy background, ground plane, snow floor, harsh cast shadow, people, person, hands, smoke, "
    "steam, text, watermark, frame, border"
)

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


def build_ref_gen_code(missing_refs):
    jobs = [
        (
            name,
            ref_file,
            FALLBACK_REF_PROMPTS.get(
                name,
                f"Pixar/Blender stylized 3D miniature {name.replace('_', ' ')}, isolated centered with "
                "generous margin on pure solid flat white background #FFFFFF, studio product render, "
                "no ground plane, no people, no harsh cast shadow",
            ),
        )
        for name, ref_file in missing_refs
    ]
    return f"""
import os, time, torch
from diffusers import StableDiffusionXLPipeline

if os.environ.get('HF_TOKEN'):
    from huggingface_hub import login
    login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)

OUT_DIR = {OUT_DIR!r}
MODEL_ID = {REF_GEN_MODEL!r}
NEG_PROMPT = {FALLBACK_REF_NEG_PROMPT!r}
JOBS = {jobs!r}

t_load = time.time()
print(f'[refgen] Loading {{MODEL_ID}} (fp16) for {{len(JOBS)}} missing ref(s)...', flush=True)
pipe = StableDiffusionXLPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    variant='fp16',
)
pipe.to('cuda')
if hasattr(pipe, 'enable_vae_slicing'):
    pipe.enable_vae_slicing()
print(f'[refgen] Pipeline loaded in {{time.time() - t_load:.1f}}s', flush=True)

for name, ref_file, prompt in JOBS:
    dst = os.path.join(OUT_DIR, ref_file)
    tmp_dst = os.path.join(OUT_DIR, f'_tmp_{{ref_file}}')
    t0 = time.time()
    print(f'[refgen] Generating {{ref_file}} ({{name}})...', flush=True)
    try:
        gen = torch.Generator(device='cuda').manual_seed(42)
        with torch.inference_mode():
            image = pipe(
                prompt=prompt,
                negative_prompt=NEG_PROMPT,
                width=1024,
                height=1024,
                num_inference_steps=40,
                guidance_scale=3.0,
                generator=gen,
            ).images[0]
        image.convert('RGB').save(tmp_dst, format='JPEG', quality=95)
        os.replace(tmp_dst, dst)
        kb = os.path.getsize(dst) / 1024.0
        print(f'REFGEN_OK {{ref_file}} {{kb:.1f}} KB ({{time.time() - t0:.1f}}s)', flush=True)
    finally:
        if os.path.exists(tmp_dst):
            try:
                os.remove(tmp_dst)
            except OSError:
                pass
"""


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
    try:
        _orig_init(self, model_name)
    except Exception as e:
        msg = str(e).lower()
        if any(tok in msg for tok in ('401', '403', 'gated', 'unauthorized', 'restricted', 'access to model')):
            print(f'[rembg] {{model_name}} gated/unauthorized -> using open MIT ZhengPeng7/BiRefNet', flush=True)
            _orig_init(self, 'ZhengPeng7/BiRefNet')
        else:
            raise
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
    # Load Pixal3D + MoGe ONCE for the entire batch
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
        # Restore device without clobbering pipeline._device (needed for next asset!)
        pipeline._device = torch.device('cuda')
    clear_cuda()


def to_glb_oom_proof(name, mesh, pbr_attr_layout, res, decim, tex_size):
    raw_attempts = [
        ('remesh=True',       True,  decim,             tex_size),
        ('remesh=False',      False, decim,             tex_size),
        ('remesh=False/lite', False, min(decim, 50000), 1024),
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
        # Outside except: exception & frame locals released -> reclaim GPU VRAM before retry
        print(f'[{{name}}] to_glb OOM on {{label}} ({{oom_msg}}); retrying with lower VRAM settings...', flush=True)
        clear_cuda()
        log_vram(f'{{name}} pre-retry {{att_i + 1}}')


def generate_one(name, ref_file, decim, tex_size, out_glb):
    img_path = os.path.join(OUT_DIR, ref_file)
    if not os.path.exists(img_path):
        raise FileNotFoundError(f'Missing reference image: {{img_path}}')
    tmp_path = os.path.join(OUT_DIR, f'_pre_{{name}}.png')
    tmp_glb = os.path.join(OUT_DIR, f'_tmp_{{name}}.glb')
    try:
        img = Image.open(img_path)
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

        # Free full VRAM before o_voxel remesh + UV texture bake
        offload_all()
        log_vram(f'{{name}} pre-to_glb')

        glb = to_glb_oom_proof(name, mesh, pbr_attr_layout, res, decim, tex_size)
        glb.apply_transform(rot)
        glb.export(tmp_glb, extension_webp=True)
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


for idx, (name, ref_file, decim, tex_size) in enumerate(ASSETS, 1):
    out_glb = os.path.join(OUT_DIR, f'{{name}}.glb')
    if os.path.exists(out_glb) and os.path.getsize(out_glb) > 100_000:
        print(f'[SKIP] [{{idx}}/{{len(ASSETS)}}] {{name}}.glb already exists ({{os.path.getsize(out_glb)/1e6:.2f}} MB; delete to regen)', flush=True)
        produced.append((name, out_glb))
        continue

    t0 = time.time()
    print(f'\\n--- Generating [{{idx}}/{{len(ASSETS)}}] {{name}} (decim={{decim}}, tex={{tex_size}}) from {{ref_file}} ---', flush=True)
    err = None
    try:
        mb = generate_one(name, ref_file, decim, tex_size, out_glb)
        elapsed = time.time() - t0
        print(f'ASSET_OK {{name}}.glb {{mb:.2f}} MB ({{elapsed:.1f}}s)', flush=True)
        produced.append((name, out_glb))
    except Exception as e:
        elapsed = time.time() - t0
        err = f'{{type(e).__name__}}: {{e}}'
        print(f'ASSET_FAIL {{name}} ({{elapsed:.1f}}s): {{err}}', flush=True)
        traceback.print_exc()
        # Release stack frame references to GPU tensors before offloading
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
print(f'ALL12_TOTAL_TIME {{total_elapsed:.1f}}s (ok={{len(produced)}}, failed={{len(failed)}})', flush=True)
print(f'DONE_ALL12_ZIP {{OUT_ZIP}} {{zip_mb:.2f}} MB ({{len(produced)}} assets)', flush=True)
if failed:
    sys.exit(1)
"""


def main():
    selected_assets = select_assets(ASSETS)
    name, mem_mib, cap = gpu_info()
    sm = cap.replace(".", "")
    print(
        f"=== GPU: {name} ({mem_mib} MiB, sm_{sm}), HOST Python {sys.version.split()[0]}, "
        f"REPO_REF={REPO_REF}, assets={[a[0] for a in selected_assets]} ===",
        flush=True,
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    for asset_name, ref_file, _, _ in selected_assets:
        out_glb = os.path.join(OUT_DIR, f"{asset_name}.glb")
        if os.path.exists(out_glb) and os.path.getsize(out_glb) > 100_000:
            print(f"[SKIP download] {asset_name}.glb already exists", flush=True)
            continue
        dst = os.path.join(OUT_DIR, ref_file)
        tmp_dl = dst + ".part"
        rc = sh(f"curl -fsSL -o {shlex.quote(tmp_dl)} {shlex.quote(f'{REPO_URL}/{ref_file}')}", check=False)
        if rc == 0 and os.path.exists(tmp_dl) and os.path.getsize(tmp_dl) > 10_000:
            os.replace(tmp_dl, dst)
        else:
            if os.path.exists(tmp_dl):
                os.remove(tmp_dl)
            if os.path.exists(dst) and os.path.getsize(dst) > 10_000:
                print(f"[INFO] Download failed (rc={rc}) for {ref_file}; keeping existing local file.", flush=True)
            else:
                print(f"[WARN] Failed to download {ref_file} from {REPO_URL}/{ref_file} (rc={rc}); will generate locally via SDXL.", flush=True)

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

    # Install Pixal3D extra deps (fast / idempotent)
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

    # Generate any missing reference images (e.g. hot_cocoa_stall_ref.jpg 404) in a separate
    # short subprocess BEFORE Pixal3D starts so 100% of GPU VRAM is freed on process exit.
    missing_refs = [
        (asset_name, ref_file)
        for asset_name, ref_file, _, _ in selected_assets
        if not (os.path.exists(os.path.join(OUT_DIR, f"{asset_name}.glb")) and os.path.getsize(os.path.join(OUT_DIR, f"{asset_name}.glb")) > 100_000)
        and not (os.path.exists(os.path.join(OUT_DIR, ref_file)) and os.path.getsize(os.path.join(OUT_DIR, ref_file)) > 10_000)
    ]
    if missing_refs:
        print(f"\n=== GENERATING {len(missing_refs)} MISSING REF IMAGE(S) VIA {REF_GEN_MODEL}: {[r for _, r in missing_refs]} ===", flush=True)
        ref_gen_path = "/content/run_pixal3d_batch2_refgen.py"
        with open(ref_gen_path, "w") as f:
            f.write(build_ref_gen_code(missing_refs))
        rc = sh(f"{VPY} {ref_gen_path}", check=False)
        if rc != 0:
            print(f"[WARN] Fallback reference image generation exited with rc={rc}; continuing into Pixal3D batch.", flush=True)

    low_vram = mem_mib < 32000
    print(f"\n=== ALL-12 GENERATING {len(selected_assets)} PIXAL3D ASSETS (backend={backend}, low_vram={low_vram}) ===", flush=True)
    gen_code = build_gen_code(selected_assets, backend, low_vram)
    gen_path = "/content/run_pixal3d_all12_gen.py"
    with open(gen_path, "w") as f:
        f.write(gen_code)
    sh(f"{VPY} {gen_path}")


if __name__ == "__main__":
    main()
