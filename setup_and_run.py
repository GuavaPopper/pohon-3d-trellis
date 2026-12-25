"""Create clean Python 3.12 venv on Colab, install TRELLIS.2, and generate /content/christmas_tree.glb."""
import os, re, sys, glob, shutil, zipfile, tempfile, subprocess

os.environ["PYTHONUNBUFFERED"] = "1"
IMG = "/content/christmas_tree.jpg"
OUT_GLB = "/content/christmas_tree.glb"
REPO = "/content/TRELLIS.2"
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


def sh(cmd, check=True, env=None):
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, executable="/bin/bash", env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")
    return r.returncode


def cap_str():
    return subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
    ).strip().splitlines()[0].strip()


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


def run_smoke_test():
    code = r"""
import torch, cumesh, flex_gemm, o_voxel
print("torch:", torch.__version__, "cuda:", torch.version.cuda, "gpu:", torch.cuda.get_device_name(0))
backend = None
for name in ("flash_attn", "xformers"):
    try:
        if name == "flash_attn":
            from flash_attn import flash_attn_func
            q = torch.randn(1, 16, 4, 64, device="cuda", dtype=torch.float16)
            out = flash_attn_func(q, q, q)
            assert out.shape == q.shape
            backend = "flash_attn"
            break
        else:
            import xformers.ops as xops
            q = torch.randn(1, 16, 4, 64, device="cuda", dtype=torch.float16)
            out = xops.memory_efficient_attention(q, q, q)
            assert out.shape == q.shape
            backend = "xformers"
            break
    except Exception as e:
        print(f"attn {name} unavailable: {e}")
assert backend, "No working attention backend (flash_attn or xformers)"
mesh = cumesh.CuMesh()
v = torch.tensor([[0,0,0],[1,0,0],[0,1,0]], device="cuda", dtype=torch.float32)
f = torch.tensor([[0,1,2]], device="cuda", dtype=torch.int32)
mesh.init(v, f)
print("CuMesh GPU init OK; backend =", backend)
"""
    p = subprocess.run([VPY, "-c", code], capture_output=True, text=True)
    print(p.stdout, end="")
    if p.stderr:
        print(p.stderr, end="")
    if p.returncode != 0:
        return None
    for line in p.stdout.splitlines():
        if "backend =" in line:
            return line.split("backend =")[-1].strip()
    return None


def main():
    cap = cap_str()
    sm = cap.replace(".", "")
    print(f"=== HOST: Python {sys.version.split()[0]}, GPU compute_cap={cap} (sm_{sm}), HF_TOKEN={bool(os.environ.get('HF_TOKEN'))} ===", flush=True)
    sh("nvcc --version || true", check=False)

    if not os.path.exists(IMG):
        sh(f"curl -fsSL -o {IMG} https://raw.githubusercontent.com/GuavaPopper/pohon-3d-trellis/main/christmas_tree_ref_1798156333121.jpg")
    if not os.path.isdir(REPO):
        sh(f"git clone -q -b main --recursive https://github.com/microsoft/TRELLIS.2.git {REPO}")

    # Create clean isolated Python 3.12 venv via uv (avoids Colab py3.13 + broken kernels setuptools hook)
    if not shutil.which("uv"):
        sh("pip install -q uv")
    if not os.path.exists(VPY):
        sh(f"uv venv --python 3.12 --seed {VENV}")
    sh(f"{VPY} --version")

    uv_pip = f"uv pip install --python {VPY} -q"
    # Core deps matching official TRELLIS.2 HF Space
    sh(
        f"{uv_pip} torch==2.11.0+cu130 torchvision==0.26.0+cu130 triton==3.6.0 "
        f"--extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match"
    )
    sh(
        f"{uv_pip} setuptools wheel ninja plyfile pillow==12.0.0 imageio==2.37.2 imageio-ffmpeg==0.6.0 "
        f"tqdm==4.67.1 easydict==1.13 opencv-python-headless==4.12.0.88 trimesh==4.10.1 "
        f"transformers==4.57.3 zstandard==0.25.0 kornia==0.8.2 timm==1.0.22 lpips pandas huggingface_hub "
        f"'git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8'"
    )
    sh(f"{uv_pip} --no-deps {FLASH_ATTN_211}", check=False)

    # Fast path: prebuilt cp312 wheels if all 3 binary extensions support this GPU sm_XX
    backend = None
    for label, wheels in (("rtxpro6000 (torch2.11+cu130)", RTXPRO_WHEELS), ("Space_Wheels_260520", SPACE_WHEELS_260520)):
        checks = [wheel_supports_sm(w, sm) for w in wheels[:3]]
        print(f"Wheel check {label}:", [(ok, a) for ok, a in checks], flush=True)
        if all(ok for ok, _ in checks):
            print(f"=== Installing prebuilt wheels: {label} ===", flush=True)
            for w in wheels:
                sh(f"{uv_pip} --no-deps --reinstall '{w}'")
            backend = run_smoke_test()
            if backend:
                break

    # Fallback: compile cleanly from source inside isolated py3.12 venv
    if not backend:
        print("=== Prebuilt wheels lacked sm_" + sm + "; compiling cleanly in py3.12 venv ===", flush=True)
        env = os.environ.copy()
        env["TORCH_CUDA_ARCH_LIST"] = cap
        env["MAX_JOBS"] = "4"
        env["PATH"] = f"{VENV}/bin:" + env.get("PATH", "")

        os.makedirs("/tmp/extensions", exist_ok=True)
        for name, url, branch in (
            ("nvdiffrast", "https://github.com/NVlabs/nvdiffrast.git", "v0.4.0"),
            ("nvdiffrec", "https://github.com/JeffreyXiang/nvdiffrec.git", "renderutils"),
            ("CuMesh", "https://github.com/JeffreyXiang/CuMesh.git", None),
            ("FlexGEMM", "https://github.com/JeffreyXiang/FlexGEMM.git", None),
        ):
            dst = f"/tmp/extensions/{name}"
            if not os.path.isdir(dst):
                bflag = f"-b {branch}" if branch else "--recursive"
                sh(f"git clone -q {bflag} {url} {dst}")
            else:
                sh(f"git -C {dst} submodule update --init --recursive -q", check=False)
            patch_cuda13_sources(dst)
            sh(f"{VPIP} install -v --no-build-isolation --no-deps {dst} 2>&1 | tail -n 60; exit ${{PIPESTATUS[0]}}", env=env)

        patch_cuda13_sources(f"{REPO}/o-voxel")
        sh(f"{VPIP} install -v --no-build-isolation --no-deps {REPO}/o-voxel 2>&1 | tail -n 60; exit ${{PIPESTATUS[0]}}", env=env)
        backend = run_smoke_test()
        if not backend:
            raise SystemExit("Smoke test failed after source build.")

    print(f"\n=== RUNNING TRELLIS.2 GENERATION (ATTN_BACKEND={backend}) ===", flush=True)
    gen_code = f"""
import os, sys, gc, torch
os.environ['ATTN_BACKEND'] = {backend!r}
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'
sys.path.insert(0, {REPO!r})
os.chdir({REPO!r})

from huggingface_hub import login
if os.environ.get('HF_TOKEN'):
    login(token=os.environ['HF_TOKEN'], add_to_git_credential=False)

import o_voxel
from PIL import Image
from trellis2.pipelines import Trellis2ImageTo3DPipeline

pipeline = Trellis2ImageTo3DPipeline.from_pretrained('microsoft/TRELLIS.2-4B')
pipeline.cuda()

img = Image.open({IMG!r})
mesh = None
for cfg in [
    dict(pipeline_type='1024_cascade', max_num_tokens=49152),
    dict(pipeline_type='1024_cascade', max_num_tokens=32768),
    dict(pipeline_type='512'),
]:
    try:
        print('Running pipeline with:', cfg, flush=True)
        mesh = pipeline.run(img, seed=42, **cfg)[0]
        break
    except torch.cuda.OutOfMemoryError as e:
        print('OOM with', cfg, '-> retrying lower setting:', e, flush=True)
        gc.collect()
        torch.cuda.empty_cache()

assert mesh is not None, 'All pipeline configs OOMed'
mesh.simplify(16777216)
glb = o_voxel.postprocess.to_glb(
    vertices=mesh.vertices, faces=mesh.faces, attr_volume=mesh.attrs, coords=mesh.coords,
    attr_layout=mesh.layout, voxel_size=mesh.voxel_size, aabb=[[-0.5,-0.5,-0.5],[0.5,0.5,0.5]],
    decimation_target=300000, texture_size=2048, remesh=True, remesh_band=1, remesh_project=0, verbose=True
)
glb.export({OUT_GLB!r}, extension_webp=True)
mb = os.path.getsize({OUT_GLB!r}) / 1e6
print(f'DONE_GLB {OUT_GLB} {{mb:.2f}} MB', flush=True)
"""
    gen_path = "/content/run_gen.py"
    with open(gen_path, "w") as f:
        f.write(gen_code)
    sh(f"{VPY} {gen_path}")


if __name__ == "__main__":
    main()
