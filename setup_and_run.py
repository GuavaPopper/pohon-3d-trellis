"""Install working TRELLIS.2 deps on Colab L4/A100/G4 and generate /content/christmas_tree.glb."""
import os, re, sys, glob, shutil, zipfile, tempfile, subprocess

os.environ["PYTHONUNBUFFERED"] = "1"
IMG = "/content/christmas_tree.jpg"
OUT_GLB = "/content/christmas_tree.glb"
REPO = "/content/TRELLIS.2"

SPACE_WHEELS_260520 = [
    "https://github.com/JeffreyXiang/Storages/releases/download/Space_Wheels_260520/flex_gemm-1.0.0-cp312-cp312-linux_x86_64.whl",
    "https://github.com/JeffreyXiang/Storages/releases/download/Space_Wheels_260520/cumesh-0.0.1-cp312-cp312-linux_x86_64.whl",
    "https://github.com/JeffreyXiang/Storages/releases/download/Space_Wheels_260520/o_voxel-0.0.1-cp312-cp312-linux_x86_64.whl",
    "https://github.com/JeffreyXiang/Storages/releases/download/Space_Wheels_260520/nvdiffrast-0.4.0-cp312-cp312-linux_x86_64.whl",
    "https://github.com/JeffreyXiang/Storages/releases/download/Space_Wheels_260520/nvdiffrec_render-0.0.0-cp312-cp312-linux_x86_64.whl",
]
RTXPRO_WHEELS = [
    "https://github.com/LDYang694/Storages/releases/download/rtxpro6000/flex_gemm-1.0.0%2Btorch2.11.0.cu130-cp312-cp312-linux_x86_64.whl",
    "https://github.com/LDYang694/Storages/releases/download/rtxpro6000/cumesh-0.0.1%2Btorch2.11.0.cu130-cp312-cp312-linux_x86_64.whl",
    "https://github.com/LDYang694/Storages/releases/download/rtxpro6000/o_voxel-0.0.1%2Btorch2.11.0.cu130-cp312-cp312-linux_x86_64.whl",
    "https://github.com/LDYang694/Storages/releases/download/rtxpro6000/nvdiffrast-0.4.0%2Btorch2.11.0.cu130-cp312-cp312-linux_x86_64.whl",
    "https://github.com/LDYang694/Storages/releases/download/rtxpro6000/nvdiffrec_render-0.0.0%2Btorch2.11.0.cu130-cp312-cp312-linux_x86_64.whl",
]
FLASH_ATTN_211 = "https://github.com/adithyaxx/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3+cu13torch2.11cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"


def sh(cmd, check=True, env=None):
    print(f"\n$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, executable="/bin/bash", env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"Command failed ({r.returncode}): {cmd}")
    return r.returncode


def cap_str():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"], text=True
    ).strip().splitlines()[0].strip()
    return out


def wheel_supports_sm(url, sm_num):
    """Download one wheel and inspect embedded SASS/PTX arches via cuobjdump."""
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
                    p = z.extract(name, td)
                    sos.append(p)
        if not sos:
            return False, "no .so"
        info = ""
        for so in sos:
            for flag in ("--list-elf", "--list-ptx"):
                p = subprocess.run(["cuobjdump", flag, so], capture_output=True, text=True)
                info += p.stdout + "\n"
        # Match exact sm_XX or compatible PTX compute_XX <= sm_num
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
    """Fix legacy cub::Sum() calls removed in CUDA 13 CCCL."""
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
# Verify compiled CUDA kernels execute on this GPU (catches wrong sm_XX)
mesh = cumesh.CuMesh()
v = torch.tensor([[0,0,0],[1,0,0],[0,1,0]], device="cuda", dtype=torch.float32)
f = torch.tensor([[0,1,2]], device="cuda", dtype=torch.int32)
mesh.init(v, f)
print("CuMesh GPU init OK; backend =", backend)
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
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
    py_tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    print(f"=== ENV: Python {sys.version.split()[0]} ({py_tag}), GPU compute_cap={cap} (sm_{sm}), HF_TOKEN={bool(os.environ.get('HF_TOKEN'))} ===", flush=True)
    sh("nvcc --version || true", check=False)
    sh("ls -d /usr/local/cuda* 2>/dev/null || true", check=False)

    if not os.path.exists(IMG):
        sh(f"curl -fsSL -o {IMG} https://raw.githubusercontent.com/GuavaPopper/pohon-3d-trellis/main/christmas_tree_ref_1798156333121.jpg")
    if not os.path.isdir(REPO):
        sh(f"git clone -q -b main --recursive https://github.com/microsoft/TRELLIS.2.git {REPO}")

    # Pin transformers 4.57.3 (BiRefNet RMBG-2.0 breaks on transformers 5.x) + core deps
    sh("pip install -q transformers==4.57.3 plyfile imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh zstandard kornia timm lpips pandas huggingface_hub")
    sh("pip install -q git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8")

    # Fast path: prebuilt cp312 wheels if compatible with GPU sm_XX
    backend = None
    if py_tag == "cp312":
        chosen_wheels = None
        for label, wheels in (("rtxpro6000 (torch2.11+cu130)", RTXPRO_WHEELS), ("Space_Wheels_260520", SPACE_WHEELS_260520)):
            ok, arches = wheel_supports_sm(wheels[1], sm)  # check cumesh wheel
            print(f"Wheel check {label}: ok={ok}, arches=[{arches}]", flush=True)
            if ok:
                chosen_wheels = (label, wheels)
                break
        if chosen_wheels:
            label, wheels = chosen_wheels
            print(f"=== Using prebuilt wheels: {label} ===", flush=True)
            sh("pip install -q --force-reinstall torch==2.11.0 torchvision==0.26.0 triton==3.6.0 --index-url https://download.pytorch.org/whl/cu130")
            sh(f"pip install -q --no-deps {FLASH_ATTN_211}", check=False)
            for w in wheels:
                sh(f"pip install -q --no-deps --force-reinstall '{w}'")
            backend = run_smoke_test()
            if not backend:
                # Try xformers pinned to torch 2.11.0 in case flash_attn wheel lacked sm_XX
                sh("pip install -q torch==2.11.0 torchvision==0.26.0 xformers --index-url https://download.pytorch.org/whl/cu130", check=False)
                backend = run_smoke_test()

    # Fallback: compile from source matching installed CUDA toolkit
    if not backend:
        print("=== Prebuilt wheels unusable; compiling extensions from source ===", flush=True)
        nvcc_out = subprocess.run("nvcc --version", shell=True, capture_output=True, text=True).stdout
        m = re.search(r"release\s+(\d+)\.(\d+)", nvcc_out)
        maj, minor = (int(m.group(1)), int(m.group(2))) if m else (13, 0)
        print(f"Detected nvcc CUDA {maj}.{minor}", flush=True)
        if maj == 12 and minor >= 8:
            torch_cmd = "pip install -q --force-reinstall torch==2.7.1 torchvision==0.22.1 xformers --index-url https://download.pytorch.org/whl/cu128"
        elif maj == 12 and minor >= 6:
            torch_cmd = "pip install -q --force-reinstall torch==2.6.0 torchvision==0.21.0 xformers --index-url https://download.pytorch.org/whl/cu126"
        elif maj == 12:
            torch_cmd = "pip install -q --force-reinstall torch==2.6.0 torchvision==0.21.0 xformers --index-url https://download.pytorch.org/whl/cu124"
        else:
            torch_cmd = "pip install -q --force-reinstall torch==2.11.0 torchvision==0.26.0 triton==3.6.0 --index-url https://download.pytorch.org/whl/cu130"
        sh(torch_cmd)
        if "cu130" in torch_cmd:
            if py_tag == "cp312":
                sh(f"pip install -q --no-deps {FLASH_ATTN_211}", check=False)
            sh("pip install -q torch==2.11.0 torchvision==0.26.0 xformers --index-url https://download.pytorch.org/whl/cu130", check=False)

        env = os.environ.copy()
        env["TORCH_CUDA_ARCH_LIST"] = cap
        env["MAX_JOBS"] = "4"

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
            sh(f"pip install -v --no-build-isolation --no-deps {dst} 2>&1 | tail -n 60; exit ${{PIPESTATUS[0]}}", env=env)

        patch_cuda13_sources(f"{REPO}/o-voxel")
        sh(f"pip install -v --no-build-isolation --no-deps {REPO}/o-voxel 2>&1 | tail -n 60; exit ${{PIPESTATUS[0]}}", env=env)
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
    sh(f"{sys.executable} {gen_path}")


if __name__ == "__main__":
    main()
