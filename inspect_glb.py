#!/usr/bin/env python3
"""Lightweight zero-dependency glTF 2.0 (.glb) inspector using only Python stdlib."""
import argparse
import base64
import json
import math
import os
import struct
import sys

GLB_MAGIC = b"glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
IDENTITY_4X4 = (
    1.0, 0.0, 0.0, 0.0,
    0.0, 1.0, 0.0, 0.0,
    0.0, 0.0, 1.0, 0.0,
    0.0, 0.0, 0.0, 1.0,
)


def _mat4_mul(a, b):
    # Column-major 4x4 matrix multiplication (glTF convention)
    out = [0.0] * 16
    for col in range(4):
        for row in range(4):
            out[col * 4 + row] = sum(a[k * 4 + row] * b[col * 4 + k] for k in range(4))
    return tuple(out)


def _trs_to_mat4(t, r, s):
    tx, ty, tz = t
    qx, qy, qz, qw = r
    sx, sy, sz = s
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    wx, wy, wz = qw * qx, qw * qy, qw * qz
    return (
        (1.0 - 2.0 * (yy + zz)) * sx, (2.0 * (xy + wz)) * sx,       (2.0 * (xz - wy)) * sx,       0.0,
        (2.0 * (xy - wz)) * sy,       (1.0 - 2.0 * (xx + zz)) * sy, (2.0 * (yz + wx)) * sy,       0.0,
        (2.0 * (xz + wy)) * sz,       (2.0 * (yz - wx)) * sz,       (1.0 - 2.0 * (xx + yy)) * sz, 0.0,
        tx,                           ty,                           tz,                           1.0,
    )


def _node_local_matrix(node):
    if "matrix" in node and len(node["matrix"]) == 16:
        return tuple(float(v) for v in node["matrix"])
    t = node.get("translation", (0.0, 0.0, 0.0))
    r = node.get("rotation", (0.0, 0.0, 0.0, 1.0))
    s = node.get("scale", (1.0, 1.0, 1.0))
    if t == (0.0, 0.0, 0.0) and r == (0.0, 0.0, 0.0, 1.0) and s == (1.0, 1.0, 1.0):
        return IDENTITY_4X4
    return _trs_to_mat4(t, r, s)


def _transform_point(m, p):
    x, y, z = p
    return (
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
    )


def _image_dimensions(raw):
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack_from(">II", raw, 16)
    if len(raw) >= 25 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        fourcc = raw[12:16]
        if fourcc == b"VP8 " and len(raw) >= 30 and raw[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack_from("<HH", raw, 26)
            return (w & 0x3FFF, h & 0x3FFF)
        if fourcc == b"VP8L" and raw[20] == 0x2F:
            bits = struct.unpack_from("<I", raw, 21)[0]
            return ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
        if fourcc == b"VP8X" and len(raw) >= 30:
            w = int.from_bytes(raw[24:27], "little") + 1
            h = int.from_bytes(raw[27:30], "little") + 1
            return (w, h)
    if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(raw):
            if raw[i] != 0xFF:
                break
            marker = raw[i + 1]
            if marker in (0xD8, 0xD9, 0x01) or 0xD0 <= marker <= 0xD7:
                i += 2
                continue
            seg_len = struct.unpack_from(">H", raw, i + 2)[0]
            if marker in (0xC0, 0xC1, 0xC2, 0xC3):
                h, w = struct.unpack_from(">HH", raw, i + 5)
                return (w, h)
            i += 2 + seg_len
    return None


def _accessor_bbox(acc, buffer_views, bin_chunk):
    mn, mx = acc.get("min"), acc.get("max")
    if mn and mx and len(mn) == 3 and len(mx) == 3:
        return [float(v) for v in mn], [float(v) for v in mx]
    # Fallback: scan float32 VEC3 positions directly from BIN chunk
    bv_idx = acc.get("bufferView")
    if bv_idx is None or acc.get("componentType") != 5126 or acc.get("type") != "VEC3":
        return None
    bv = buffer_views[bv_idx]
    if bv.get("buffer", 0) != 0 or not bin_chunk:
        return None
    stride = bv.get("byteStride") or 12
    offset = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    count = acc.get("count", 0)
    if count <= 0 or offset + (count - 1) * stride + 12 > len(bin_chunk):
        return None
    mn = [math.inf, math.inf, math.inf]
    mx = [-math.inf, -math.inf, -math.inf]
    for i in range(count):
        x, y, z = struct.unpack_from("<fff", bin_chunk, offset + i * stride)
        if x < mn[0]: mn[0] = x
        if y < mn[1]: mn[1] = y
        if z < mn[2]: mn[2] = z
        if x > mx[0]: mx[0] = x
        if y > mx[1]: mx[1] = y
        if z > mx[2]: mx[2] = z
    return mn, mx


def _merge_bbox(acc_box, box):
    if box is None:
        return acc_box
    if acc_box is None:
        return [list(box[0]), list(box[1])]
    return [
        [min(acc_box[0][i], box[0][i]) for i in range(3)],
        [max(acc_box[1][i], box[1][i]) for i in range(3)],
    ]


def _transform_bbox(box, mat):
    if box is None:
        return None
    mn, mx = box
    out_mn = [math.inf, math.inf, math.inf]
    out_mx = [-math.inf, -math.inf, -math.inf]
    for x in (mn[0], mx[0]):
        for y in (mn[1], mx[1]):
            for z in (mn[2], mx[2]):
                px, py, pz = _transform_point(mat, (x, y, z))
                if px < out_mn[0]: out_mn[0] = px
                if py < out_mn[1]: out_mn[1] = py
                if pz < out_mn[2]: out_mn[2] = pz
                if px > out_mx[0]: out_mx[0] = px
                if py > out_mx[1]: out_mx[1] = py
                if pz > out_mx[2]: out_mx[2] = pz
    return [out_mn, out_mx]


def parse_glb(data):
    if len(data) < 12 or data[:4] != GLB_MAGIC:
        raise ValueError("Not a valid GLB file (missing 'glTF' header)")
    version, total_len = struct.unpack_from("<II", data, 4)
    if version != 2:
        raise ValueError(f"Unsupported glTF version: {version} (expected 2)")
    if total_len > len(data):
        raise ValueError(f"Truncated GLB: header says {total_len} bytes, file has {len(data)}")

    gltf = None
    bin_chunk = b""
    json_len = 0
    offset = 12
    while offset + 8 <= total_len:
        chunk_len, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        chunk_data = data[offset : offset + chunk_len]
        offset += chunk_len
        if chunk_type == CHUNK_JSON and gltf is None:
            json_len = chunk_len
            gltf = json.loads(chunk_data.decode("utf-8"))
        elif chunk_type == CHUNK_BIN and not bin_chunk:
            bin_chunk = chunk_data

    if gltf is None:
        raise ValueError("GLB contains no JSON chunk")

    accessors = gltf.get("accessors", [])
    buffer_views = gltf.get("bufferViews", [])
    meshes = gltf.get("meshes", [])
    nodes = gltf.get("nodes", [])
    scenes = gltf.get("scenes", [])
    images = gltf.get("images", [])
    textures = gltf.get("textures", [])
    materials = gltf.get("materials", [])

    # Mesh stats and per-mesh local AABB
    prim_count = 0
    vert_count = 0
    tri_count = 0
    mesh_bboxes = []
    raw_bbox = None
    for mesh in meshes:
        mb = None
        for prim in mesh.get("primitives", []):
            prim_count += 1
            attrs = prim.get("attributes", {})
            pos_idx = attrs.get("POSITION")
            v_n = 0
            if pos_idx is not None:
                pos_acc = accessors[pos_idx]
                v_n = int(pos_acc.get("count", 0))
                vert_count += v_n
                box = _accessor_bbox(pos_acc, buffer_views, bin_chunk)
                mb = _merge_bbox(mb, box)
                raw_bbox = _merge_bbox(raw_bbox, box)
            idx_acc = prim.get("indices")
            elem_n = int(accessors[idx_acc].get("count", 0)) if idx_acc is not None else v_n
            mode = prim.get("mode", 4)
            if mode == 4:
                tri_count += elem_n // 3
            elif mode in (5, 6):
                tri_count += max(0, elem_n - 2)
        mesh_bboxes.append(mb)

    # Propagate scene graph transforms for true world-space bounding box
    world_bbox = None
    non_identity_nodes = 0

    def walk(node_idx, parent_mat):
        nonlocal world_bbox, non_identity_nodes
        node = nodes[node_idx]
        local_mat = _node_local_matrix(node)
        if local_mat != IDENTITY_4X4:
            non_identity_nodes += 1
        world_mat = _mat4_mul(parent_mat, local_mat)
        if "mesh" in node:
            world_bbox = _merge_bbox(world_bbox, _transform_bbox(mesh_bboxes[node["mesh"]], world_mat))
        for child in node.get("children", []):
            walk(child, world_mat)

    if scenes:
        scene = scenes[gltf.get("scene", 0)]
        for root_idx in scene.get("nodes", []):
            walk(root_idx, IDENTITY_4X4)
    elif nodes:
        referenced = {c for n in nodes for c in n.get("children", [])}
        for i in range(len(nodes)):
            if i not in referenced:
                walk(i, IDENTITY_4X4)
    if world_bbox is None:
        world_bbox = raw_bbox

    # Images & textures (handles EXT_texture_webp where source lives under extensions)
    image_info = []
    for idx, img in enumerate(images):
        mime = img.get("mimeType")
        raw = b""
        if "bufferView" in img:
            bv = buffer_views[img["bufferView"]]
            off = bv.get("byteOffset", 0)
            raw = bin_chunk[off : off + bv["byteLength"]]
        elif isinstance(img.get("uri"), str) and img["uri"].startswith("data:"):
            header, b64 = img["uri"].split(",", 1)
            if not mime and ";" in header:
                mime = header[5:].split(";")[0]
            raw = base64.b64decode(b64)
        dims = _image_dimensions(raw)
        image_info.append({
            "index": idx,
            "name": img.get("name"),
            "mimeType": mime or "unknown",
            "bytes": len(raw),
            "dimensions": dims,
        })

    def tex_source(tex_ref):
        if not tex_ref or "index" not in tex_ref:
            return None
        t = textures[tex_ref["index"]]
        src = t.get("source")
        if src is None:
            for ext in t.get("extensions", {}).values():
                if isinstance(ext, dict) and "source" in ext:
                    src = ext["source"]
                    break
        if src is None or src >= len(image_info):
            return f"tex#{tex_ref['index']}"
        im = image_info[src]
        dim_s = f"{im['dimensions'][0]}x{im['dimensions'][1]}" if im["dimensions"] else "?x?"
        return f"img#{src}({im['mimeType']}, {dim_s}, {im['bytes']/1e3:.1f}KB)"

    mat_info = []
    for idx, mat in enumerate(materials):
        pbr = mat.get("pbrMetallicRoughness", {})
        mat_info.append({
            "index": idx,
            "name": mat.get("name") or f"material_{idx}",
            "baseColorFactor": pbr.get("baseColorFactor", [1.0, 1.0, 1.0, 1.0]),
            "baseColorTexture": tex_source(pbr.get("baseColorTexture")),
            "metallicFactor": pbr.get("metallicFactor", 1.0),
            "roughnessFactor": pbr.get("roughnessFactor", 1.0),
            "metallicRoughnessTexture": tex_source(pbr.get("metallicRoughnessTexture")),
            "normalTexture": tex_source(mat.get("normalTexture")),
            "emissiveTexture": tex_source(mat.get("emissiveTexture")),
            "alphaMode": mat.get("alphaMode", "OPAQUE"),
            "doubleSided": mat.get("doubleSided", False),
        })

    return {
        "file_bytes": len(data),
        "gltf_version": version,
        "generator": gltf.get("asset", {}).get("generator"),
        "json_bytes": json_len,
        "bin_bytes": len(bin_chunk),
        "meshes": len(meshes),
        "primitives": prim_count,
        "vertices": vert_count,
        "triangles": tri_count,
        "non_identity_nodes": non_identity_nodes,
        "raw_bbox": raw_bbox,
        "world_bbox": world_bbox,
        "images": image_info,
        "textures_count": len(textures),
        "extensionsUsed": gltf.get("extensionsUsed", []),
        "extensionsRequired": gltf.get("extensionsRequired", []),
        "materials": mat_info,
    }


def _fmt_vec(v):
    return f"[{v[0]:.4f}, {v[1]:.4f}, {v[2]:.4f}]"


def print_report(path, info):
    mb = info["file_bytes"] / 1e6
    print(f"File:       {path} ({mb:.2f} MB / {info['file_bytes']:,} bytes)")
    print(f"glTF:       v{info['gltf_version']} (JSON {info['json_bytes']:,} B, BIN {info['bin_bytes']:,} B, generator={info['generator']!r})")
    print(f"Geometry:   {info['meshes']} mesh(es), {info['primitives']} primitive(s), {info['vertices']:,} vertices, {info['triangles']:,} triangles")

    wb = info["world_bbox"]
    if wb:
        size = [wb[1][i] - wb[0][i] for i in range(3)]
        axes = ("X", "Y", "Z")
        tallest = axes[max(range(3), key=lambda i: size[i])]
        orient = "upright Y-up" if tallest == "Y" else f"tallest={tallest} (check Z-up/rotation!)"
        print(f"World BBox: min={_fmt_vec(wb[0])}  max={_fmt_vec(wb[1])}  size={_fmt_vec(size)}")
        print(f"Orientation:{' '}{orient}; non-identity node transforms={info['non_identity_nodes']}")
        rb = info["raw_bbox"]
        if rb and rb != wb:
            rsize = [rb[1][i] - rb[0][i] for i in range(3)]
            print(f"Raw BBox:   min={_fmt_vec(rb[0])}  max={_fmt_vec(rb[1])}  size={_fmt_vec(rsize)}")
    else:
        print("World BBox: unavailable")

    print(f"Extensions: used={info['extensionsUsed']}, required={info['extensionsRequired']}")
    print(f"Textures:   {info['textures_count']} texture(s), {len(info['images'])} image(s)")
    for im in info["images"]:
        dim_s = f"{im['dimensions'][0]}x{im['dimensions'][1]}" if im["dimensions"] else "?x?"
        print(f"  - img#{im['index']}: {im['mimeType']} {dim_s} ({im['bytes']/1e3:.1f} KB)")

    print(f"Materials:  {len(info['materials'])} PBR material(s)")
    for m in info["materials"]:
        print(
            f"  - [{m['index']}] {m['name']}: alpha={m['alphaMode']}, doubleSided={m['doubleSided']}, "
            f"metallic={m['metallicFactor']}, roughness={m['roughnessFactor']}, "
            f"baseColor={m['baseColorTexture'] or m['baseColorFactor']}, "
            f"mrTex={m['metallicRoughnessTexture']}"
            + (f", normal={m['normalTexture']}" if m["normalTexture"] else "")
            + (f", emissive={m['emissiveTexture']}" if m["emissiveTexture"] else "")
        )


def _self_test():
    # Build minimal synthetic GLB: 1 upright pyramid (Y in [0, 2], X/Z in [-0.5, 0.5]) + 1x1 lossless WebP
    verts = [
        -0.5, 0.0, -0.5,
         0.5, 0.0, -0.5,
         0.5, 0.0,  0.5,
        -0.5, 0.0,  0.5,
         0.0, 2.0,  0.0,
    ]
    indices = [0, 1, 4, 1, 2, 4, 2, 3, 4, 3, 0, 4]
    pos_bytes = struct.pack(f"<{len(verts)}f", *verts)
    idx_bytes = struct.pack(f"<{len(indices)}H", *indices)
    # Minimal 2x4 WebP VP8L header (w-1=1, h-1=3)
    bits = (1 & 0x3FFF) | ((3 & 0x3FFF) << 14)
    webp_bytes = b"RIFF" + struct.pack("<I", 20) + b"WEBP" + b"VP8L" + struct.pack("<I", 8) + b"\x2f" + struct.pack("<I", bits) + b"\x00\x00\x00"

    bin_body = pos_bytes + idx_bytes + webp_bytes
    bin_pad = (-len(bin_body)) % 4
    bin_chunk = bin_body + b"\x00" * bin_pad

    doc = {
        "asset": {"version": "2.0", "generator": "inspect_glb-selftest"},
        "extensionsUsed": ["EXT_texture_webp"],
        "extensionsRequired": ["EXT_texture_webp"],
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes)},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(idx_bytes)},
            {"buffer": 0, "byteOffset": len(pos_bytes) + len(idx_bytes), "byteLength": len(webp_bytes)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 5, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 12, "type": "SCALAR"},
        ],
        "images": [{"bufferView": 2, "mimeType": "image/webp"}],
        "textures": [{"extensions": {"EXT_texture_webp": {"source": 0}}}],
        "materials": [{
            "name": "tree_pbr",
            "pbrMetallicRoughness": {
                "baseColorTexture": {"index": 0},
                "metallicFactor": 0.1,
                "roughnessFactor": 0.8,
            },
            "alphaMode": "OPAQUE",
            "doubleSided": False,
        }],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
    }
    json_bytes = json.dumps(doc).encode("utf-8")
    json_pad = (-len(json_bytes)) % 4
    json_chunk = json_bytes + b" " * json_pad
    total_len = 12 + 8 + len(json_chunk) + 8 + len(bin_chunk)
    glb = (
        GLB_MAGIC
        + struct.pack("<II", 2, total_len)
        + struct.pack("<II", len(json_chunk), CHUNK_JSON)
        + json_chunk
        + struct.pack("<II", len(bin_chunk), CHUNK_BIN)
        + bin_chunk
    )

    info = parse_glb(glb)
    assert info["meshes"] == 1 and info["primitives"] == 1
    assert info["vertices"] == 5 and info["triangles"] == 4
    assert info["world_bbox"] == [[-0.5, 0.0, -0.5], [0.5, 2.0, 0.5]], info["world_bbox"]
    assert info["images"][0]["mimeType"] == "image/webp"
    assert info["images"][0]["dimensions"] == (2, 4), info["images"][0]["dimensions"]
    assert info["extensionsRequired"] == ["EXT_texture_webp"]
    assert "image/webp" in info["materials"][0]["baseColorTexture"]
    print_report("<synthetic-self-test.glb>", info)
    print("SELF_TEST_OK")


def main():
    parser = argparse.ArgumentParser(description="Inspect a glTF 2.0 (.glb) file using only Python stdlib.")
    parser.add_argument("path", nargs="?", help="Path to .glb file")
    parser.add_argument("--self-test", action="store_true", help="Run built-in synthetic GLB self-test")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        return
    if not args.path:
        parser.error("provide a .glb path or --self-test")
    if not os.path.isfile(args.path):
        sys.exit(f"File not found: {args.path}")
    with open(args.path, "rb") as f:
        data = f.read()
    info = parse_glb(data)
    print_report(args.path, info)


if __name__ == "__main__":
    main()
