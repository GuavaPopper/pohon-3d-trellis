"""Setup & run TencentARC/Pixal3D on Colab (reuses /content/venv312 if present) -> /content/christmas_tree.glb."""
import os, sys, glob, shutil, zipfile, tempfile, subprocess

os.environ["PYTHONUNBUFFERED"] = "1"
IMG = "/content/christmas_tree.jpg"
OUT_GLB = "/content/christmas_tree.glb"
TRELLIS_REPO = "/content/TRELLIS.2"
PIXAL_REPO = "/content/Pixal3D"
VENV = "/content/venv312"
VPY = f"{VENV}/bin/python"
VPIP = f"{VENV}/bin/pip"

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


def main():
    name, mem_mib, cap = gpu_info()
    sm = cap.replace(".", "")
    print(f"=== GPU: {name} ({mem_mib} MiB, sm_{sm}), HOST Python {sys.version.split()[0]} ===", flush=True)

    if not os.path.exists(IMG):
        sh(f"curl -fsSL -o {IMG} https://raw.githubusercontent.com/GuavaPopper/pohon-3d-trellis/main/christmas_tree_ref_1798156333121.jpg")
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

        # Try prebuilt wheels if compatible with GPU sm_XX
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

    # Install Pixal3D extra dependencies (prebuilt natten wheel + MoGe --no-deps + utils3d 0.0.2)
    print("=== Installing Pixal3D dependencies ===", flush=True)
    sh(f"{uv_pip} diffusers==0.37.1 accelerate==1.13.0 einops==0.8.2 plyfile==1.1.3 scipy matplotlib click")
    sh(f"{uv_pip} --no-deps --reinstall '{UTILS3D_002}'")
    sh(f"{uv_pip} --no-deps 'git+https://github.com/microsoft/MoGe.git'")
    sh(f"{uv_pip} --no-deps --reinstall '{NATTEN_211}'")

    if not os.path.isdir(PIXAL_REPO):
        sh(f"git clone -q https://github.com/TencentARC/Pixal3D.git {PIXAL_REPO}")

    # Smoke test natten (actual cutlass-fna kernel with NAF head dims 64/256 fp32) + moge + utils3d
    sh(
        f"{VPY} -c 'import torch, natten, moge.model.v2, utils3d; "
        f"q = torch.randn(1, 16, 16, 4, 64, device=\"cuda\", dtype=torch.float32); "
        f"v = torch.randn(1, 16, 16, 4, 256, device=\"cuda\", dtype=torch.float32); "
        f"out = natten.na2d(q, q, v, kernel_size=(9, 9), dilation=(1, 1), stride=1, backend=\"cutlass-fna\"); "
        f"assert out.shape == v.shape; "
        f"print(\"Pixal3D deps OK: natten\", natten.__version__)'"
    )

    low_vram = mem_mib < 32000
    print(f"\n=== RUNNING TencentARC/Pixal3D (ATTN_BACKEND={backend}, low_vram={low_vram}, res=1024) ===", flush=True)
    gen_code = f"""
import os, sys, time, torch, numpy as np
os.environ['ATTN_BACKEND'] = {backend!r}
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
os.environ['FLEX_GEMM_AUTOTUNE_CACHE_PATH'] = {os.path.join(PIXAL_REPO, 'autotune_cache.json')!r}
sys.path.insert(0, {PIXAL_REPO!r})
os.chdir({PIXAL_REPO!r})

if os.environ.get('HF_TOKEN'):
    from huggingface_hub import login
    login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)

# Fall back to open-source MIT ZhengPeng7/BiRefNet if gated briaai/RMBG-2.0 returns 401/403
# Note: rembg/__init__.py does `from .BiRefNet import *`, shadowing the submodule name with the class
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

pipeline = p3d.init_pipeline('TencentARC/Pixal3D', low_vram={low_vram!r})
img = Image.open({IMG!r})
image_pre = pipeline.preprocess_image(img)
tmp_path = '/content/_tmp_pixal_pre.png'
image_pre.save(tmp_path)

# Upstream inference.py defaults to Ruicheng/moge-2-vitl whose model.pt was removed on migration
moge_model = p3d.load_moge_model(device='cuda', model_name='microsoft/moge-2-vitl')
camera_params = p3d.get_camera_params_wild_moge(tmp_path, moge_model, device='cuda', mesh_scale=1.0, extend_pixel=0, image_resolution=512)
print('Camera params:', camera_params, flush=True)
moge_model.cpu(); del moge_model; torch.cuda.empty_cache()
os.remove(tmp_path)

torch.manual_seed(42)
mesh_list, (shape_slat, tex_slat, res) = pipeline.run(
    image_pre,
    camera_params=camera_params,
    seed=42,
    preprocess_image=False,
    return_latent=True,
    pipeline_type='1024_cascade',
    max_num_tokens=49152,
)
mesh = mesh_list[0]
pbr_attr_layout = pipeline.pbr_attr_layout
del shape_slat, tex_slat, mesh_list
pipeline.cpu(); del pipeline
torch.cuda.empty_cache()

glb = o_voxel.postprocess.to_glb(
    vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs,
    coords=mesh.coords, attr_layout=pbr_attr_layout,
    grid_size=res, aabb=[[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]],
    decimation_target=300000, texture_size=2048,
    remesh=True, remesh_band=1, remesh_project=0, use_tqdm=True,
)
rot = np.array([[-1,0,0,0],[0,0,-1,0],[0,-1,0,0],[0,0,0,1]], dtype=np.float64)
glb.apply_transform(rot)
glb.export({OUT_GLB!r}, extension_webp=True)
mb = os.path.getsize({OUT_GLB!r}) / 1e6
print(f'DONE_GLB {OUT_GLB} {{mb:.2f}} MB', flush=True)
"""
    gen_path = "/content/run_pixal3d_gen.py"
    with open(gen_path, "w") as f:
        f.write(gen_code)
    sh(f"{VPY} {gen_path}")


if __name__ == "__main__":
    main()
