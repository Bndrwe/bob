#!/usr/bin/env python3
"""Bob Visual Judge — 3-layer local Apple Silicon AAA visual quality scorer & anti-slop gate.

Layer 1: Native Apple Vision (VNCalculateImageAestheticsScoresRequest via Swift).
Layer 2: Apple FastVLM via MLX-VLM (AAA Quixel/UE5 Q-Align rubric + slop flag probs).
Layer 3: Deterministic image detectors (coarse_bristle_shell, synthetic_noise_contour,
         missing_contact_ao, flat_frame) + optional --ref photo comparison via analyze_ref.py.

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
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from detectors import (  # noqa: E402
    ANALYZE_REF_PY,
    compute_deterministic_detectors,
    compute_image_sanity,
    compute_ref_metrics,
)
from rubric import (  # noqa: E402
    AXIS_PROMPTS,
    CG_SLOP_CAP,
    CG_SLOP_FLAGS,
    FIX_HINTS,
    FLAG_THRESHOLD,
    FLAG_THRESHOLDS,
    FLAT_FRAME_EDGE_MEAN,
    FLAT_FRAME_LUMA_STD,
    GRADE_VALUES,
    PASS_COMPOSITE,
    PASS_MIN_AXIS,
    REF_FFT_MICRO_DROP_MAX,
    REF_FFT_MICRO_MIN_BASE,
    REF_FFT_MICRO_RATIO_MIN,
    REF_PALETTE_DE_LIMIT,
    REF_PERCEPTUAL_DIST_LIMIT,
    RELIEF_SLOP_FLAGS,
    SLOP_PROMPTS,
)

CACHE_DIR = Path.home() / ".cache" / "bob-visual-judge"
SWIFT_SRC = Path(__file__).resolve().parent / "apple_aesthetics.swift"
SWIFT_BIN = CACHE_DIR / "apple-aesthetics"
VENV_DIR = CACHE_DIR / "venv"
VENV_PY = VENV_DIR / "bin" / "python"
DEFAULT_MODEL = os.environ.get("BOB_JUDGE_MODEL", "mlx-community/FastVLM-0.5B-bf16")
PREFERRED_PY = "/opt/homebrew/bin/python3.14"

__all__ = [
    "ANALYZE_REF_PY",
    "AXIS_PROMPTS",
    "CG_SLOP_CAP",
    "CG_SLOP_FLAGS",
    "FIX_HINTS",
    "FLAG_THRESHOLD",
    "FLAG_THRESHOLDS",
    "FLAT_FRAME_EDGE_MEAN",
    "FLAT_FRAME_LUMA_STD",
    "GRADE_VALUES",
    "PASS_COMPOSITE",
    "PASS_MIN_AXIS",
    "REF_FFT_MICRO_DROP_MAX",
    "REF_FFT_MICRO_MIN_BASE",
    "REF_FFT_MICRO_RATIO_MIN",
    "REF_PALETTE_DE_LIMIT",
    "REF_PERCEPTUAL_DIST_LIMIT",
    "RELIEF_SLOP_FLAGS",
    "SLOP_PROMPTS",
    "compute_deterministic_detectors",
    "compute_image_sanity",
    "compute_ref_metrics",
    "evaluate_gate",
    "format_human",
    "main",
]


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
        "deterministic_detectors": compute_deterministic_detectors(image_path, pil_image=img),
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
    deterministic_detectors: dict[str, Any] | None = None,
    ref_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Combine Layer 1 + Layer 2 + deterministic detectors + --ref metrics and apply strict AAA gate."""
    is_utility = bool(vision["is_utility"])
    if image_sanity is None and vlm is not None:
        image_sanity = vlm.get("image_sanity")
    if deterministic_detectors is None and vlm is not None:
        deterministic_detectors = vlm.get("deterministic_detectors")

    if vlm is not None:
        axes = vlm["axes"]
        vlm_mean = sum(axes.values()) / len(axes)
        raw_composite = 0.88 * vlm_mean + 0.12 * float(vision["aesthetic_10"])
        min_axis = round(min(axes.values()), 2)
        slop_flags = list(vlm["slop_flags"])
        mode = "apple_vision+fastvlm"
    else:
        axes = {}
        raw_composite = float(vision["aesthetic_10"])
        min_axis = round(raw_composite, 2)
        slop_flags = []
        mode = "vision_only"

    if image_sanity:
        for sflag in image_sanity.get("sanity_flags", []):
            if sflag not in slop_flags:
                slop_flags.append(sflag)

    if deterministic_detectors:
        for dflag in deterministic_detectors.get("triggered_flags", []):
            if dflag not in slop_flags:
                slop_flags.append(dflag)

    flag_penalty = min(2.0, 0.35 * len(slop_flags))
    composite = max(0.0, raw_composite - flag_penalty)

    has_cg_slop = any(f in CG_SLOP_FLAGS for f in slop_flags)
    low_realism_axes = bool(
        axes
        and (
            float(axes.get("organic_realism", 10.0)) < 6.0
            or float(axes.get("material_microdetail", 10.0)) < 6.0
        )
    )
    if has_cg_slop or low_realism_axes:
        composite = min(composite, CG_SLOP_CAP)

    ref_violations: list[str] = []
    if ref_metrics is not None:
        composite = max(0.0, composite - float(ref_metrics.get("total_penalty", 0.0)))
        ref_violations = list(ref_metrics.get("violations", []))
        if ref_metrics.get("fft_micro_deficit") or float(ref_metrics.get("perceptual_distance", 0.0)) > REF_PERCEPTUAL_DIST_LIMIT:
            composite = min(composite, CG_SLOP_CAP)

    composite_10 = round(min(10.0, max(0.0, composite)), 2)

    fixes: list[str] = []
    if is_utility:
        fixes.append(FIX_HINTS["is_utility"])
    for flag in slop_flags:
        fixes.append(f"[{flag}] {FIX_HINTS.get(flag, 'Fix detected visual slop defect.')}")
    for viol in ref_violations:
        fixes.append(f"[ref_mismatch] {viol}")
    for axis, val in axes.items():
        if val < PASS_MIN_AXIS:
            fixes.append(f"[{axis}={val:.2f} < {PASS_MIN_AXIS}] Raise {axis.replace('_', ' ')} quality.")
    if composite_10 < PASS_COMPOSITE:
        fixes.append(f"[composite={composite_10:.2f} < {PASS_COMPOSITE}] Improve overall visual fidelity.")

    passed = (
        composite_10 >= PASS_COMPOSITE
        and min_axis >= PASS_MIN_AXIS
        and not slop_flags
        and not is_utility
        and not ref_violations
    )
    return {
        "mode": mode,
        "verdict": "PASS" if passed else "FAIL",
        "passed": passed,
        "score": composite_10,
        "composite": composite_10,
        "composite_10": composite_10,
        "min_axis": min_axis,
        "thresholds": {
            "composite_10": PASS_COMPOSITE,
            "min_axis": PASS_MIN_AXIS,
            "cg_slop_cap": CG_SLOP_CAP,
            "max_slop_flags": 0,
            "flag_thresholds": dict(FLAG_THRESHOLDS),
            "ref_palette_dE": REF_PALETTE_DE_LIMIT,
            "ref_perceptual_distance": REF_PERCEPTUAL_DIST_LIMIT,
        },
        "vision": vision,
        "vlm": vlm,
        "image_sanity": image_sanity,
        "deterministic_detectors": deterministic_detectors,
        "ref_metrics": ref_metrics,
        "flags": slop_flags,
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
    if report.get("deterministic_detectors"):
        dd = report["deterministic_detectors"]
        br = dd.get("coarse_bristle_shell", {})
        ct = dd.get("synthetic_noise_contour", {})
        ao = dd.get("missing_contact_ao", {})
        lines.append(
            f"  Detectors: bristle={br.get('vertical_streak_rate', 0):.4f}({br.get('triggered', False)}) "
            f"contour={ct.get('contour_score', 0):.3f}({ct.get('triggered', False)}) "
            f"no_ao={ao.get('no_ao_ratio', 0):.3f}({ao.get('triggered', False)})"
        )
    if report.get("ref_metrics"):
        rm = report["ref_metrics"]
        lines.append(
            f"  Ref: dE={rm['palette_dE']:.2f} mich_d={rm['michelson_delta']:.3f} "
            f"fft_micro={rm['fft_render']['micro_frac']:.3f}/{rm['fft_ref']['micro_frac']:.3f} "
            f"dist={rm['perceptual_distance']:.4f} pen=-{rm['total_penalty']:.2f}"
        )
    if report["vlm"] or report["slop_flags"]:
        lines.append(f"  Slop flags: {', '.join(report['slop_flags']) if report['slop_flags'] else 'none'}")
    if report["fixes"]:
        lines.append("  Required fixes:")
        lines.extend(f"    - {fix}" for fix in report["fixes"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bob Apple Vision + FastVLM MLX AAA visual quality judge.")
    parser.add_argument("image", type=Path, help="Path to rendered PNG/JPEG image.")
    parser.add_argument("--ref", type=Path, default=None, help="Optional real reference photo for palette/FFT/perceptual comparison.")
    parser.add_argument("--prompt", default=None, help="Optional target asset description for rubric context.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit strict JSON output.")
    parser.add_argument("--vision-only", action="store_true", help="Run only Layer 1 Apple Vision + deterministic detectors (<200ms, offline).")
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"MLX VLM model ID (default: {DEFAULT_MODEL}).")
    parser.add_argument("--_vlm-worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    image_path = args.image.expanduser().resolve()
    if not image_path.is_file():
        print(f"error: image not found: {image_path}", file=sys.stderr)
        return 1

    ref_path: Path | None = None
    if args.ref is not None:
        ref_path = args.ref.expanduser().resolve()
        if not ref_path.is_file():
            print(f"error: ref image not found: {ref_path}", file=sys.stderr)
            return 1

    try:
        if args._vlm_worker:
            print(json.dumps(run_fastvlm_inprocess(image_path, args.model, args.prompt), sort_keys=True))
            return 0
        vision = run_apple_vision(image_path)
        vlm = None if args.vision_only else run_fastvlm(image_path, args.model, args.prompt)
        sanity = vlm.get("image_sanity") if vlm is not None else compute_image_sanity(image_path)
        detectors = vlm.get("deterministic_detectors") if vlm is not None else compute_deterministic_detectors(image_path)
        ref_metrics = compute_ref_metrics(image_path, ref_path) if ref_path is not None else None
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    report = evaluate_gate(
        vision,
        vlm,
        image_sanity=sanity,
        deterministic_detectors=detectors,
        ref_metrics=ref_metrics,
    )
    report["image"] = str(image_path)
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_human(report))
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
