#!/usr/bin/env python3
"""Bob Visual Judge — 2-layer local Apple Silicon visual quality scorer & anti-slop gate.

Layer 1: Native Apple Vision (VNCalculateImageAestheticsScoresRequest via Swift).
Layer 2: Apple FastVLM via MLX-VLM (Q-Align logit expected-value rubric + slop flag probs).

Exit codes: 0 = PASS, 2 = FAIL (anti-slop gate), 1 = error.
License: MIT.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
import warnings
import zlib
from pathlib import Path
from typing import Any

CACHE_DIR = Path.home() / ".cache" / "bob-visual-judge"
SWIFT_SRC = Path(__file__).resolve().parent / "apple_aesthetics.swift"
SWIFT_BIN = CACHE_DIR / "apple-aesthetics"
VENV_DIR = CACHE_DIR / "venv"
VENV_PY = VENV_DIR / "bin" / "python"
DEFAULT_MODEL = os.environ.get("BOB_JUDGE_MODEL", "mlx-community/FastVLM-0.5B-bf16")
PREFERRED_PY = "/opt/homebrew/bin/python3.14"

PASS_COMPOSITE = 7.5
PASS_MIN_AXIS = 6.5
FLAG_THRESHOLD = 0.50
FLAT_FRAME_LUMA_STD = 2.0
FLAT_FRAME_EDGE_MEAN = 0.25

RELIEF_SLOP_FLAGS: tuple[str, ...] = (
    "flat_painted_texture",
    "blobby_displacement",
    "procedural_voronoi_slop",
)

FLAG_THRESHOLDS: dict[str, float] = {
    "clay_look": FLAG_THRESHOLD,
    "broccoli_canopy": FLAG_THRESHOLD,
    "pinecone_feathers": FLAG_THRESHOLD,
    "stick_limbs": FLAG_THRESHOLD,
    "floating_parts": FLAG_THRESHOLD,
    "bad_framing": FLAG_THRESHOLD,
    "flat_painted_texture": 0.50,
    "blobby_displacement": 0.50,
    "procedural_voronoi_slop": 0.50,
}

GRADE_VALUES = {"A": 1.0, "B": 3.0, "C": 5.0, "D": 7.5, "E": 9.5}

AXIS_PROMPTS: dict[str, str] = {
    "organic_realism": (
        "Judge the organic realism of this 3D render.\n"
        "A) Clay, play-doh, plasticine, or crude toy\n"
        "B) Low-poly or faceted amateur 3D model\n"
        "C) Basic stylized indie game asset\n"
        "D) Detailed high-resolution 3D asset\n"
        "E) Photorealistic AAA film-grade organic asset\n"
        "Answer with a single letter (A, B, C, D, or E):"
    ),
    "anatomy_silhouette": (
        "Judge the anatomy, proportions, and silhouette of the subject.\n"
        "A) Broken, blobby, or crude stick shapes\n"
        "B) Stiff, blocky, or unnatural proportions\n"
        "C) Simple stylized silhouette\n"
        "D) Well-proportioned natural silhouette\n"
        "E) Lifelike AAA anatomical precision\n"
        "Answer with a single letter (A, B, C, D, or E):"
    ),
    "material_microdetail": (
        "Judge fine geometric microdetail (individual leaves, soft layered feathers, bark, eyes, scales).\n"
        "A) Smooth clay blob, solid broccoli mass, or chunky pinecone plates\n"
        "B) Coarse faceted polygons with flat plastic shading\n"
        "C) Simple low-detail geometry with minimal surface detail\n"
        "D) Individual leaves, layered fine feathers, or crisp natural bark and skin\n"
        "E) Photorealistic AAA micro-geometry and PBR surface detail\n"
        "Answer with a single letter (A, B, C, D, or E):"
    ),
    "lighting_composition": (
        "Judge lighting, contact shadows, contrast, and camera framing.\n"
        "A) Flat harsh lighting, missing contact shadows, or broken framing\n"
        "B) Basic grey studio lighting with weak contrast\n"
        "C) Clean neutral render lighting and acceptable framing\n"
        "D) Strong studio or natural lighting with crisp shadows and composition\n"
        "E) Cinematic AAA lighting, rich contrast, and masterful composition\n"
        "Answer with a single letter (A, B, C, D, or E):"
    ),
}

SLOP_PROMPTS: dict[str, str] = {
    "clay_look": "Does this 3D render look like clay, play-doh, plasticine, or a low-poly toy? Answer Yes or No:",
    "broccoli_canopy": "Does this image show a tree canopy shaped like a solid green blob or broccoli instead of individual leaves? Answer Yes or No:",
    "pinecone_feathers": "Does this image show bird feathers shaped like chunky pinecone scales or stiff plates? Answer Yes or No:",
    "stick_limbs": "Do the legs, roots, or limbs look like crude sticks, tubes, or blocky pegs? Answer Yes or No:",
    "floating_parts": "Are any parts visibly floating or disconnected from the body or ground? Answer Yes or No:",
    "bad_framing": "Is the main subject badly cropped, off-center, or mostly cut off? Answer Yes or No:",
    "flat_painted_texture": "Is a flat 2D pattern painted onto a smooth cylinder, cone, sphere, or flat cardboard cutout? Answer Yes or No:",
    "blobby_displacement": "Do any surfaces look like lumpy, glossy, puffed-up blobs, corn kernels, or crumpled bumpy balls with dark pinched creases? Answer Yes or No:",
    "procedural_voronoi_slop": "Do any spheres or objects show generic Voronoi cells, crumpled foil texture, or mottled airbrushed CGI blotches? Answer Yes or No:",
}

FIX_HINTS: dict[str, str] = {
    "clay_look": "Eliminate clay/play-doh smoothness: add high-frequency silhouette breakup, fine surface roughness variation, and PBR micro-detail.",
    "broccoli_canopy": "Replace solid blob/broccoli canopy with alpha-cutout or geometric individual leaf clusters, open air gaps, and visible interior twigs.",
    "pinecone_feathers": "Replace chunky overlapping plate/pinecone feathers with sleek overlapping plumage contours, barb texture, and smooth wing-to-body transitions.",
    "stick_limbs": "Replace crude stick/tube legs or roots with organic tapered anatomy, joint articulation, and natural ground flare.",
    "floating_parts": "Ground and weld all disconnected or floating sub-parts with proper anatomical attachment and contact shadows.",
    "bad_framing": "Reframe camera to center the full subject with balanced margins and clean three-quarter readability.",
    "flat_painted_texture": "Replace flat 2D painted textures on smooth primitives with real 3D overlapping geometry, layered scales/barbs, and true silhouette relief.",
    "blobby_displacement": "Eliminate blobby/corncob/meatball vertex displacement and dark pinched crevices: lower naive heightfield amplitude, use directional overlapping relief, and fix normals.",
    "procedural_voronoi_slop": "Eliminate obvious Voronoi cells, crumpled aluminum-foil noise, and airbrushed CGI blotches: build multi-scale physically grounded surface detail and natural roughness.",
    "is_utility": "Image flagged as utility/non-aesthetic by Apple Vision; improve composition, contrast, and visual polish.",
}


def ensure_swift_binary() -> Path:
    """Compile apple_aesthetics.swift to ~/.cache/bob-visual-judge/apple-aesthetics if missing or stale."""
    if platform.system() != "Darwin":
        raise RuntimeError("Apple Vision Layer 1 requires macOS 15+ (Apple Silicon).")
    if not SWIFT_SRC.is_file():
        raise FileNotFoundError(f"Missing Swift source: {SWIFT_SRC}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    need_build = not SWIFT_BIN.is_file() or SWIFT_SRC.stat().st_mtime > SWIFT_BIN.stat().st_mtime
    if need_build:
        swiftc = shutil.which("swiftc")
        if not swiftc:
            raise RuntimeError("swiftc not found on PATH; install Xcode Command Line Tools.")
        proc = subprocess.run([swiftc, "-O", str(SWIFT_SRC), "-o", str(SWIFT_BIN)], capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"swiftc compile failed: {proc.stderr.strip()}")
    return SWIFT_BIN


def run_apple_vision(image_path: Path) -> dict[str, Any]:
    """Run Layer 1 Apple Vision VNCalculateImageAestheticsScoresRequest."""
    proc = subprocess.run([str(ensure_swift_binary()), str(image_path)], capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"apple-aesthetics failed: {proc.stderr.strip()}")
    data = json.loads(proc.stdout.strip())
    return {
        "overall_score": float(data["overall_score"]),
        "aesthetic_10": float(data["aesthetic_10"]),
        "is_utility": bool(data["is_utility"]),
        "elapsed_ms": float(data["elapsed_ms"]),
    }


def _sanity_from_luma_grid(width: int, height: int, luma: list[float], orig_size: tuple[int, int]) -> dict[str, Any]:
    """Compute deterministic luminance variance and finite-difference edge energy."""
    n = max(1, len(luma))
    mean = sum(luma) / n
    luma_std = math.sqrt(sum((v - mean) ** 2 for v in luma) / n)
    edges: list[float] = []
    for y in range(height - 1):
        row = y * width
        nxt = row + width
        for x in range(width - 1):
            c = luma[row + x]
            edges.append(abs(luma[row + x + 1] - c) + abs(luma[nxt + x] - c))
    edge_mean = (sum(edges) / len(edges)) if edges else 0.0
    is_flat = luma_std < FLAT_FRAME_LUMA_STD or edge_mean < FLAT_FRAME_EDGE_MEAN
    sanity_flags = ["flat_painted_texture"] if is_flat else []
    return {
        "width": orig_size[0],
        "height": orig_size[1],
        "luma_std": round(luma_std, 2),
        "edge_mean": round(edge_mean, 2),
        "is_flat_frame": is_flat,
        "sanity_flags": sanity_flags,
    }


def _stdlib_png_sanity(image_path: Path) -> dict[str, Any] | None:
    """Fast zero-dependency PNG sanity check for small 8-bit filter-0/1/2 RGB/RGBA/L PNGs."""
    raw = image_path.read_bytes()
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    pos, width, height, depth, ctype, interlace = 8, 0, 0, 0, 0, 0
    idat = bytearray()
    while pos + 8 <= len(raw):
        length, tag = struct.unpack(">I4s", raw[pos : pos + 8])
        chunk = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if tag == b"IHDR" and len(chunk) >= 13:
            width, height, depth, ctype, _, _, interlace = struct.unpack(">IIBBBBB", chunk[:13])
        elif tag == b"IDAT":
            idat.extend(chunk)
        elif tag == b"IEND":
            break
    bpp = {0: 1, 2: 3, 6: 4}.get(ctype, 0)
    if depth != 8 or bpp == 0 or interlace != 0 or width == 0 or height == 0 or width * height > 65536:
        return None
    data = zlib.decompress(bytes(idat))
    stride = width * bpp
    if len(data) < height * (stride + 1):
        return None
    prev = bytearray(stride)
    luma: list[float] = []
    for y in range(height):
        ftype = data[y * (stride + 1)]
        row = bytearray(data[y * (stride + 1) + 1 : (y + 1) * (stride + 1)])
        if ftype == 1:
            for i in range(bpp, stride):
                row[i] = (row[i] + row[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                row[i] = (row[i] + prev[i]) & 0xFF
        elif ftype != 0:
            return None
        prev = row
        if bpp == 1:
            luma.extend(float(v) for v in row)
        else:
            for i in range(0, stride, bpp):
                luma.append(0.299 * row[i] + 0.587 * row[i + 1] + 0.114 * row[i + 2])
    return _sanity_from_luma_grid(width, height, luma, (width, height))


def compute_image_sanity(image_path: Path, pil_image: Any | None = None) -> dict[str, Any] | None:
    """Deterministic image-level sanity check (PIL fast-path or stdlib PNG fallback)."""
    try:
        if pil_image is None:
            from PIL import Image  # type: ignore[import-not-found]
            pil_image = Image.open(image_path).convert("RGB")
        orig_size = pil_image.size
        gray = pil_image.convert("L")
        if max(gray.size) > 256:
            gray.thumbnail((256, 256))
        w, h = gray.size
        return _sanity_from_luma_grid(w, h, [float(v) for v in gray.getdata()], orig_size)
    except ImportError:
        try:
            return _stdlib_png_sanity(image_path)
        except Exception:
            return None
    except Exception:
        return None


def ensure_mlx_venv() -> Path:
    """Ensure ~/.cache/bob-visual-judge/venv exists with mlx-vlm installed via uv."""
    if VENV_PY.is_file():
        chk = subprocess.run([str(VENV_PY), "-c", "import mlx_vlm, PIL"], capture_output=True, text=True, check=False)
        if chk.returncode == 0:
            return VENV_PY
    if os.environ.get("BOB_JUDGE_NO_BOOTSTRAP") == "1":
        raise RuntimeError(f"mlx-vlm venv missing at {VENV_DIR} and auto-bootstrap disabled.")
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv not found on PATH; install uv or pre-create ~/.cache/bob-visual-judge/venv.")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    py_spec = PREFERRED_PY if Path(PREFERRED_PY).is_file() else sys.executable
    for cmd in (
        [uv, "venv", "--python", py_spec, str(VENV_DIR)],
        [uv, "pip", "install", "--python", str(VENV_PY), "mlx-vlm", "pillow"],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"venv setup failed ({' '.join(cmd)}): {proc.stderr.strip()}")
    return VENV_PY


def run_fastvlm_inprocess(image_path: Path, model_id: str, subject_prompt: str | None) -> dict[str, Any]:
    """Run Layer 2 Apple FastVLM rubric + slop-flag scoring using MLX-VLM logit probabilities."""
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()

    import mlx_vlm  # type: ignore[import-not-found]
    from mlx_vlm.generate import generate_step, prepare_inputs  # type: ignore[import-not-found]
    from mlx_vlm.prompt_utils import apply_chat_template  # type: ignore[import-not-found]
    from mlx_vlm.utils import load_config  # type: ignore[import-not-found]
    from PIL import Image  # type: ignore[import-not-found]

    model, processor = mlx_vlm.load(model_id, trust_remote_code=False)
    config = load_config(model_id)
    tok = processor.tokenizer
    img_tok_idx = getattr(model.config, "image_token_index", config.get("image_token_index"))
    img = Image.open(image_path).convert("RGB")
    prefix = f"Target asset description: {subject_prompt.strip()}.\n" if subject_prompt else ""

    def tok_id(text: str) -> int:
        return int(tok.encode(text, add_special_tokens=False)[0])

    grade_ids = {g: [tok_id(g), tok_id(f" {g}")] for g in GRADE_VALUES}
    yes_ids = [tok_id(w) for w in ("Yes", "yes", "YES")]
    no_ids = [tok_id(w) for w in ("No", "no", "NO")]

    def first_logprobs(question: str) -> Any:
        prompt = apply_chat_template(processor, config, prefix + question, num_images=1)
        inputs = prepare_inputs(processor, images=[img], audio=None, prompts=prompt, image_token_index=img_tok_idx)
        extras = {k: v for k, v in inputs.items() if k not in ("input_ids", "pixel_values", "attention_mask")}
        step = generate_step(
            inputs["input_ids"], model, inputs.get("pixel_values"), inputs.get("attention_mask"),
            max_tokens=1, temp=0.0, **extras,
        )
        return next(step)[1]

    axes: dict[str, float] = {}
    for axis, question in AXIS_PROMPTS.items():
        lp = first_logprobs(question)
        raw = {g: max(float(lp[i]) for i in ids) for g, ids in grade_ids.items()}
        hi = max(raw.values())
        exps = {g: math.exp(v - hi) for g, v in raw.items()}
        total = sum(exps.values())
        score = sum((exps[g] / total) * GRADE_VALUES[g] for g in GRADE_VALUES)
        axes[axis] = round(min(10.0, max(0.0, score)), 2)

    flag_probs: dict[str, float] = {}
    slop_flags: list[str] = []
    for flag, question in SLOP_PROMPTS.items():
        lp = first_logprobs(question)
        py = max(float(lp[i]) for i in yes_ids)
        pn = max(float(lp[i]) for i in no_ids)
        hi = max(py, pn)
        prob_yes = math.exp(py - hi) / (math.exp(py - hi) + math.exp(pn - hi))
        flag_probs[flag] = round(prob_yes, 3)
        if prob_yes > FLAG_THRESHOLDS.get(flag, FLAG_THRESHOLD):
            slop_flags.append(flag)

    return {
        "model": model_id,
        "axes": axes,
        "slop_flags": slop_flags,
        "flag_probs": flag_probs,
        "image_sanity": compute_image_sanity(image_path, pil_image=img),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_fastvlm(image_path: Path, model_id: str, subject_prompt: str | None) -> dict[str, Any]:
    """Run Layer 2 either in-process (if mlx_vlm available) or via ~/.cache/bob-visual-judge/venv."""
    try:
        import mlx_vlm  # noqa: F401
        return run_fastvlm_inprocess(image_path, model_id, subject_prompt)
    except ImportError:
        venv_py = ensure_mlx_venv()
        cmd = [str(venv_py), str(Path(__file__).resolve()), str(image_path), "--model", model_id, "--_vlm-worker"]
        if subject_prompt:
            cmd.extend(["--prompt", subject_prompt])
        env = dict(os.environ)
        env["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
        env["PYTHONWARNINGS"] = "ignore"
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"FastVLM worker failed: {proc.stderr.strip()}")
        return json.loads(proc.stdout.strip().splitlines()[-1])


def evaluate_gate(
    vision: dict[str, Any],
    vlm: dict[str, Any] | None,
    image_sanity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine Layer 1 + Layer 2 + deterministic sanity checks and apply the strict anti-slop gate."""
    is_utility = bool(vision["is_utility"])
    if image_sanity is None and vlm is not None:
        image_sanity = vlm.get("image_sanity")
    if vlm is not None:
        axes = vlm["axes"]
        vlm_mean = sum(axes.values()) / len(axes)
        composite_10 = round(0.85 * vlm_mean + 0.15 * float(vision["aesthetic_10"]), 2)
        min_axis = round(min(axes.values()), 2)
        slop_flags = list(vlm["slop_flags"])
        mode = "apple_vision+fastvlm"
    else:
        axes = {}
        composite_10 = round(float(vision["aesthetic_10"]), 2)
        min_axis = composite_10
        slop_flags = []
        mode = "vision_only"

    if image_sanity:
        for sflag in image_sanity.get("sanity_flags", []):
            if sflag not in slop_flags:
                slop_flags.append(sflag)

    fixes: list[str] = []
    if is_utility:
        fixes.append(FIX_HINTS["is_utility"])
    for flag in slop_flags:
        fixes.append(f"[{flag}] {FIX_HINTS.get(flag, 'Fix detected visual slop defect.')}")
    for axis, val in axes.items():
        if val < PASS_MIN_AXIS:
            fixes.append(f"[{axis}={val:.2f} < {PASS_MIN_AXIS}] Raise {axis.replace('_', ' ')} quality.")
    if composite_10 < PASS_COMPOSITE:
        fixes.append(f"[composite={composite_10:.2f} < {PASS_COMPOSITE}] Improve overall visual fidelity.")

    passed = composite_10 >= PASS_COMPOSITE and min_axis >= PASS_MIN_AXIS and not slop_flags and not is_utility
    return {
        "mode": mode,
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "composite_10": composite_10,
        "min_axis": min_axis,
        "thresholds": {
            "composite_10": PASS_COMPOSITE,
            "min_axis": PASS_MIN_AXIS,
            "max_slop_flags": 0,
            "flag_thresholds": dict(FLAG_THRESHOLDS),
        },
        "vision": vision,
        "vlm": vlm,
        "image_sanity": image_sanity,
        "slop_flags": slop_flags,
        "fixes": fixes,
    }


def format_human(report: dict[str, Any]) -> str:
    """Render compact human-readable judge summary (<= 1.5 KB)."""
    vis = report["vision"]
    lines = [
        f"VERDICT: {report['verdict']} | composite={report['composite_10']:.2f}/10 | min_axis={report['min_axis']:.2f}/10 | mode={report['mode']}",
        f"  Apple Vision: aesthetic_10={vis['aesthetic_10']:.2f} (overall={vis['overall_score']:+.4f}, is_utility={vis['is_utility']}, {vis['elapsed_ms']:.1f}ms)",
    ]
    if report["vlm"]:
        axes = report["vlm"]["axes"]
        ax_str = " ".join(f"{k}={v:.2f}" for k, v in axes.items())
        lines.append(f"  FastVLM ({report['vlm']['model']}): {ax_str} ({report['vlm']['elapsed_ms']:.0f}ms)")
    if report.get("image_sanity"):
        sn = report["image_sanity"]
        lines.append(f"  Sanity: {sn['width']}x{sn['height']} luma_std={sn['luma_std']:.1f} edge_mean={sn['edge_mean']:.2f} flat_frame={sn['is_flat_frame']}")
    if report["vlm"] or report["slop_flags"]:
        lines.append(f"  Slop flags: {', '.join(report['slop_flags']) if report['slop_flags'] else 'none'}")
    if report["fixes"]:
        lines.append("  Required fixes:")
        lines.extend(f"    - {fix}" for fix in report["fixes"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bob Apple Vision + FastVLM MLX visual quality judge.")
    parser.add_argument("image", type=Path, help="Path to rendered PNG/JPEG image.")
    parser.add_argument("--prompt", default=None, help="Optional target asset description for rubric context.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit strict JSON output.")
    parser.add_argument("--vision-only", action="store_true", help="Run only Layer 1 Apple Vision (<100ms, offline).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"MLX VLM model ID (default: {DEFAULT_MODEL}).")
    parser.add_argument("--_vlm-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        print(f"error: image not found: {image_path}", file=sys.stderr)
        return 1

    try:
        if args._vlm_worker:
            print(json.dumps(run_fastvlm_inprocess(image_path, args.model, args.prompt), sort_keys=True))
            return 0
        vision = run_apple_vision(image_path)
        vlm = None if args.vision_only else run_fastvlm(image_path, args.model, args.prompt)
        sanity = vlm.get("image_sanity") if vlm is not None else compute_image_sanity(image_path)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    report = evaluate_gate(vision, vlm, image_sanity=sanity)
    report["image"] = str(image_path)
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_human(report))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
