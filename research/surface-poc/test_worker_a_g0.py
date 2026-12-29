#!/usr/bin/env python3
"""Worker A — G0 Validation & Analytic-vs-FD GPU Benchmark for surface_field.slang.

Compiles research/surface-poc/surface_field.slang via slangc to Metal MSL (+ xcrun metallib),
Vulkan SPIR-V, and D3D12 HLSL/DXIL, then executes the compiled Metal compute kernel on GPU
to verify all 5 synthetic G0 fixtures numerically and benchmark analytic vs finite-difference gradients.
"""

from __future__ import annotations

import json
import math
import platform
import shutil
import struct
import subprocess
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SLANG_SRC = ROOT / "research" / "surface-poc" / "surface_field.slang"

SF_SPACE_OBJECT = 0
SF_GRAD_ANALYTIC = 0
SF_GRAD_FD_CENTRAL = 1
SF_GRAD_FD_TETRA = 2

SF_FIXTURE_FLAT = 0
SF_FIXTURE_SLOPE = 1
SF_FIXTURE_SINE = 2
SF_FIXTURE_GROOVE = 3
SF_FIXTURE_BRICK = 4

TAU = 2.0 * math.pi
IN_FMT = "<4f4I4f"    # 48 bytes: pos_fp(4f), meta(4I), fd_cfg(4f)
OUT_FMT = "<11fI4f"   # 64 bytes: height_bounds_var(4f), grad_mortar(4f), normal(3f)+gid(I), masks_band(4f)

METAL_RUNNER_OBJCPP = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>

struct G0DispatchParams { uint32_t count, p0, p1, p2; };

int main(int argc, const char** argv) {
    if (argc < 5) { fprintf(stderr, "usage: runner <metallib> <in.bin> <out.bin> <iters>\n"); return 2; }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "no Metal device\n"); return 3; }
        NSError* err = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
        id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
        if (!lib) { fprintf(stderr, "lib err: %s\n", err.localizedDescription.UTF8String); return 4; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"cs_g0_eval"];
        if (!fn) { fprintf(stderr, "missing cs_g0_eval\n"); return 5; }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { fprintf(stderr, "pso err: %s\n", err.localizedDescription.UTF8String); return 6; }

        NSData* inData = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:argv[2]]];
        if (!inData || (inData.length % 48) != 0) { fprintf(stderr, "bad input size\n"); return 7; }
        uint32_t count = (uint32_t)(inData.length / 48);
        int iters = atoi(argv[4]);
        if (iters < 1) iters = 1;

        G0DispatchParams params = { count, 0, 0, 0 };
        id<MTLBuffer> bParams = [dev newBufferWithBytes:&params length:sizeof(params) options:MTLResourceStorageModeShared];
        id<MTLBuffer> bIn = [dev newBufferWithBytes:inData.bytes length:inData.length options:MTLResourceStorageModeShared];
        id<MTLBuffer> bOut = [dev newBufferWithLength:(NSUInteger)count * 64 options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [dev newCommandQueue];

        auto dispatchOnce = [&]() -> double {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso];
            [enc setBuffer:bParams offset:0 atIndex:0];
            [enc setBuffer:bIn offset:0 atIndex:1];
            [enc setBuffer:bOut offset:0 atIndex:2];
            MTLSize grid = MTLSizeMake(count, 1, 1);
            MTLSize tg = MTLSizeMake(64, 1, 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        };

        if (iters > 1) { for (int w = 0; w < 5; ++w) dispatchOnce(); } // warmup GPU clocks
        double total_ms = 0.0;
        for (int i = 0; i < iters; ++i) total_ms += dispatchOnce();

        FILE* fp = fopen(argv[3], "wb");
        if (!fp) return 8;
        fwrite(bOut.contents, 64, count, fp);
        fclose(fp);
        printf("%.6f\n", total_ms / (double)iters);
    }
    return 0;
}
"""


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=False)


def compile_targets(tmp_dir: Path) -> dict[str, object]:
    results: dict[str, object] = {}
    slangc = shutil.which("slangc")
    assert slangc, "slangc not found in PATH"

    msl_path = tmp_dir / "surface_field.metal"
    spv_path = tmp_dir / "surface_field.spv"
    hlsl_path = tmp_dir / "surface_field.hlsl"
    dxil_path = tmp_dir / "surface_field.dxil"

    for name, args, out_p in [
        ("metal_msl", ["-target", "metal", "-entry", "cs_g0_eval", "-o", str(msl_path)], msl_path),
        ("spirv", ["-target", "spirv", "-entry", "cs_g0_eval", "-o", str(spv_path)], spv_path),
        ("hlsl_cs60", ["-target", "hlsl", "-profile", "cs_6_0", "-entry", "cs_g0_eval", "-o", str(hlsl_path)], hlsl_path),
    ]:
        p = run_cmd([slangc, str(SLANG_SRC), *args])
        assert p.returncode == 0, f"slangc {name} failed:\n{p.stderr}"
        results[name] = {"ok": True, "bytes": out_p.stat().st_size}

    # Optional DXIL (requires Windows dxc/dxcompiler)
    p_dxil = run_cmd([slangc, str(SLANG_SRC), "-target", "dxil", "-profile", "cs_6_0", "-entry", "cs_g0_eval", "-o", str(dxil_path)])
    if p_dxil.returncode == 0 and dxil_path.exists():
        results["dxil"] = {"ok": True, "bytes": dxil_path.stat().st_size}
    else:
        results["dxil"] = {"ok": False, "note": "dxc unavailable on host; HLSL SM 6.0 + SPIR-V verified"}

    # Validate MSL -> AIR -> metallib on macOS
    if platform.system() == "Darwin":
        air_path = tmp_dir / "surface_field.air"
        lib_path = tmp_dir / "surface_field.metallib"
        p1 = run_cmd(["xcrun", "-sdk", "macosx", "metal", "-c", str(msl_path), "-o", str(air_path)])
        assert p1.returncode == 0, f"xcrun metal failed:\n{p1.stderr}"
        p2 = run_cmd(["xcrun", "-sdk", "macosx", "metallib", str(air_path), "-o", str(lib_path)])
        assert p2.returncode == 0, f"xcrun metallib failed:\n{p2.stderr}"
        results["metallib"] = {"ok": True, "bytes": lib_path.stat().st_size, "path": str(lib_path)}
    return results


def build_metal_runner(tmp_dir: Path) -> Path:
    mm_path = tmp_dir / "runner.mm"
    bin_path = tmp_dir / "metal_runner"
    mm_path.write_text(METAL_RUNNER_OBJCPP, encoding="utf-8")
    p = run_cmd([
        "clang++", "-std=c++20", "-O2", "-fobjc-arc",
        str(mm_path), "-o", str(bin_path),
        "-framework", "Metal", "-framework", "Foundation",
    ])
    assert p.returncode == 0, f"clang++ runner build failed:\n{p.stderr}"
    return bin_path


def gpu_eval(runner: Path, metallib: Path, tmp_dir: Path, samples: list[tuple], iters: int = 1) -> tuple[list[dict], float]:
    in_path = tmp_dir / "in.bin"
    out_path = tmp_dir / "out.bin"
    buf = bytearray(len(samples) * 48)
    for i, (x, y, z, fp, fix_id, gmode, seed, eps) in enumerate(samples):
        struct.pack_into(IN_FMT, buf, i * 48, x, y, z, fp, fix_id, gmode, seed, SF_SPACE_OBJECT, eps, 0.0, 0.0, 0.0)
    in_path.write_bytes(buf)
    p = run_cmd([str(runner), str(metallib), str(in_path), str(out_path), str(iters)])
    assert p.returncode == 0, f"metal_runner failed:\n{p.stderr}"
    gpu_ms = float(p.stdout.strip().splitlines()[-1])
    raw = out_path.read_bytes()
    out: list[dict] = []
    for i in range(len(samples)):
        vals = struct.unpack_from(OUT_FMT, raw, i * 64)
        out.append({
            "h": vals[0], "h_min": vals[1], "h_max": vals[2], "fvar": vals[3],
            "grad": (vals[4], vals[5], vals[6]), "mortar": vals[7],
            "normal": (vals[8], vals[9], vals[10]), "grain_id": vals[11],
            "cavity": vals[12], "edge_wear": vals[13], "moisture": vals[14], "w_micro": vals[15],
        })
    return out, gpu_ms


def vec3_err(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def assert_finite(row: dict) -> None:
    for k in ("h", "h_min", "h_max", "fvar", "mortar", "cavity", "edge_wear", "moisture", "w_micro"):
        assert math.isfinite(row[k]), f"non-finite {k}: {row[k]}"
    for v in row["grad"] + row["normal"]:
        assert math.isfinite(v), f"non-finite vec component: {v}"


def verify_g0_flat(runner: Path, lib: Path, tmp: Path) -> dict:
    pts = [(-1.0 + 2.0 * i / 15.0, -1.0 + 2.0 * j / 15.0, 0.1 * (i - j), 0.0, SF_FIXTURE_FLAT, SF_GRAD_ANALYTIC, 42, 1e-4)
           for i in range(16) for j in range(16)]
    out, _ = gpu_eval(runner, lib, tmp, pts)
    max_h = max(abs(r["h"]) for r in out)
    max_g = max(vec3_err(r["grad"], (0.0, 0.0, 0.0)) for r in out)
    for r in out:
        assert_finite(r)
        assert r["h_min"] <= r["h"] <= r["h_max"]
        assert vec3_err(r["normal"], (0.0, 0.0, 1.0)) < 1e-6
        assert r["mortar"] == 0.0 and r["cavity"] == 0.0 and r["edge_wear"] == 0.0 and r["moisture"] == 0.0
    assert max_h == 0.0 and max_g == 0.0
    return {"pass": True, "samples": len(out), "max_h_err": max_h, "max_grad_err": max_g}


def verify_g0_slope(runner: Path, lib: Path, tmp: Path) -> dict:
    slope = (0.25, -0.15, 0.0)
    h0 = 0.01
    coords = [(-1.5 + 3.0 * i / 15.0, -1.5 + 3.0 * j / 15.0, 0.0) for i in range(16) for j in range(16)]
    out_a, _ = gpu_eval(runner, lib, tmp, [(x, y, z, 0.0, SF_FIXTURE_SLOPE, SF_GRAD_ANALYTIC, 42, 1e-4) for x, y, z in coords])
    out_fd, _ = gpu_eval(runner, lib, tmp, [(x, y, z, 0.0, SF_FIXTURE_SLOPE, SF_GRAD_FD_CENTRAL, 42, 1e-4) for x, y, z in coords])
    max_h_err = 0.0
    max_ga_err = 0.0
    max_fd_err = 0.0
    for (x, y, z), ra, rfd in zip(coords, out_a, out_fd):
        assert_finite(ra)
        expected_h = h0 + slope[0] * x + slope[1] * y + slope[2] * z
        max_h_err = max(max_h_err, abs(ra["h"] - expected_h))
        max_ga_err = max(max_ga_err, vec3_err(ra["grad"], slope))
        max_fd_err = max(max_fd_err, vec3_err(rfd["grad"], slope))
        assert ra["h_min"] - 1e-6 <= ra["h"] <= ra["h_max"] + 1e-6
    assert max_h_err < 1e-6, f"slope h err {max_h_err}"
    assert max_ga_err < 1e-6, f"slope analytic grad err {max_ga_err}"
    assert max_fd_err < 5e-4, f"slope fd grad err {max_fd_err}"
    return {"pass": True, "samples": len(coords), "max_h_err": max_h_err, "max_analytic_grad_err": max_ga_err, "max_fd_grad_err": max_fd_err}


def verify_g0_sine(runner: Path, lib: Path, tmp: Path) -> dict:
    amp, kx, ky, kz, phi = 0.02, 2.0, 1.0, 0.0, 0.35
    coords = [(-0.8 + 1.6 * i / 15.0, -0.8 + 1.6 * j / 15.0, 0.0) for i in range(16) for j in range(16)]
    out_a, _ = gpu_eval(runner, lib, tmp, [(x, y, z, 0.0, SF_FIXTURE_SINE, SF_GRAD_ANALYTIC, 42, 1e-4) for x, y, z in coords])
    gt_h = [amp * math.sin(TAU * (kx * x + ky * y + kz * z) + phi) for x, y, z in coords]
    gt_g = [(amp * TAU * math.cos(TAU * (kx * x + ky * y + kz * z) + phi) * kx,
             amp * TAU * math.cos(TAU * (kx * x + ky * y + kz * z) + phi) * ky, 0.0) for x, y, z in coords]

    max_h_err = max(abs(r["h"] - eh) for r, eh in zip(out_a, gt_h))
    max_ga_err = max(vec3_err(r["grad"], eg) for r, eg in zip(out_a, gt_g))
    for r in out_a:
        assert_finite(r)
        assert r["h_min"] - 1e-6 <= r["h"] <= r["h_max"] + 1e-6
    assert max_h_err < 1e-6 and max_ga_err < 1e-5

    eps_sweep = {}
    for eps in (1e-2, 1e-3, 1e-4, 1e-5):
        out_c, _ = gpu_eval(runner, lib, tmp, [(x, y, z, 0.0, SF_FIXTURE_SINE, SF_GRAD_FD_CENTRAL, 42, eps) for x, y, z in coords])
        out_t, _ = gpu_eval(runner, lib, tmp, [(x, y, z, 0.0, SF_FIXTURE_SINE, SF_GRAD_FD_TETRA, 42, eps) for x, y, z in coords])
        eps_sweep[f"{eps:.0e}"] = {
            "fd_central_max_err": max(vec3_err(r["grad"], eg) for r, eg in zip(out_c, gt_g)),
            "fd_tetra_max_err": max(vec3_err(r["grad"], eg) for r, eg in zip(out_t, gt_g)),
        }
    assert eps_sweep["1e-04"]["fd_central_max_err"] < 5e-4

    # Band-limiting check: k_len = sqrt(5) ~= 2.236 m^-1 -> wavelength ~= 0.447 m.
    out_fp, _ = gpu_eval(runner, lib, tmp, [
        (0.11, 0.07, 0.0, 0.0, SF_FIXTURE_SINE, SF_GRAD_ANALYTIC, 42, 1e-4),
        (0.11, 0.07, 0.0, 0.40, SF_FIXTURE_SINE, SF_GRAD_ANALYTIC, 42, 1e-4),
        (0.11, 0.07, 0.0, 1.00, SF_FIXTURE_SINE, SF_GRAD_ANALYTIC, 42, 1e-4),
    ])
    assert abs(out_fp[0]["h"]) > 1e-3
    assert abs(out_fp[1]["h"]) < abs(out_fp[0]["h"])
    assert abs(out_fp[2]["h"]) < 1e-6 and out_fp[2]["fvar"] > 0.0

    return {
        "pass": True, "samples": len(coords),
        "max_h_err": max_h_err, "max_analytic_grad_err": max_ga_err,
        "eps_sweep": eps_sweep, "fp_attenuated_var": out_fp[2]["fvar"],
    }


def verify_g0_groove(runner: Path, lib: Path, tmp: Path) -> dict:
    depth, half_w, bevel = 0.008, 0.015, 0.004
    xs = [-0.025 + 0.050 * i / 200.0 for i in range(201)]
    out_a, _ = gpu_eval(runner, lib, tmp, [(x, 0.0, 0.0, 0.0, SF_FIXTURE_GROOVE, SF_GRAD_ANALYTIC, 42, 1e-4) for x in xs])
    out_fd, _ = gpu_eval(runner, lib, tmp, [(x, 0.0, 0.0, 0.0, SF_FIXTURE_GROOVE, SF_GRAD_FD_CENTRAL, 42, 5e-5) for x in xs])

    center_row = out_a[100]  # x == 0.0
    outer_row = out_a[0]     # x == -0.025
    assert abs(center_row["h"] - (-depth)) < 1e-6
    assert abs(outer_row["h"]) < 1e-6
    assert center_row["cavity"] == 1.0 and center_row["mortar"] == 1.0
    assert outer_row["cavity"] == 0.0 and outer_row["mortar"] == 0.0

    max_bevel_fd_err = 0.0
    bevel_edge_wear_max = 0.0
    for x, ra, rfd in zip(xs, out_a, out_fd):
        assert_finite(ra)
        assert ra["h_min"] - 1e-6 <= ra["h"] <= ra["h_max"] + 1e-6
        ax = abs(x)
        if (half_w - bevel + 2e-4) < ax < (half_w - 2e-4):
            max_bevel_fd_err = max(max_bevel_fd_err, vec3_err(ra["grad"], rfd["grad"]))
            bevel_edge_wear_max = max(bevel_edge_wear_max, ra["edge_wear"])
    assert max_bevel_fd_err < 5e-3, f"groove bevel fd err {max_bevel_fd_err}"
    assert bevel_edge_wear_max > 0.9
    return {
        "pass": True, "samples": len(xs), "center_depth_m": center_row["h"],
        "outer_height_m": outer_row["h"], "max_bevel_fd_err": max_bevel_fd_err,
        "peak_edge_wear": bevel_edge_wear_max,
    }


def verify_g0_brick(runner: Path, lib: Path, tmp: Path) -> dict:
    # 40x40 grid spanning 0.50m x 0.25m (multiple bricks + running-bond stagger)
    coords = [(0.50 * i / 39.0, 0.25 * j / 39.0, 0.0) for i in range(40) for j in range(40)]
    out_a, _ = gpu_eval(runner, lib, tmp, [(x, y, z, 0.0, SF_FIXTURE_BRICK, SF_GRAD_ANALYTIC, 1337, 1e-4) for x, y, z in coords])
    out_a2, _ = gpu_eval(runner, lib, tmp, [(x, y, z, 0.0, SF_FIXTURE_BRICK, SF_GRAD_ANALYTIC, 1337, 1e-4) for x, y, z in coords])
    out_fd, _ = gpu_eval(runner, lib, tmp, [(x, y, z, 0.0, SF_FIXTURE_BRICK, SF_GRAD_FD_CENTRAL, 1337, 5e-5) for x, y, z in coords])

    grain_ids = set()
    mortar_hits = 0
    face_hits = 0
    fd_errs = []
    for ra, ra2, rfd in zip(out_a, out_a2, out_fd):
        assert_finite(ra)
        assert ra["h_min"] - 1e-6 <= ra["h"] <= ra["h_max"] + 1e-6, f"bounds violated: {ra['h']} not in [{ra['h_min']}, {ra['h_max']}]"
        assert ra["grain_id"] == ra2["grain_id"] and ra["h"] == ra2["h"], "non-deterministic brick eval"
        grain_ids.add(ra["grain_id"])
        if ra["mortar"] > 0.99:
            mortar_hits += 1
        elif ra["mortar"] < 0.01:
            face_hits += 1
        fd_errs.append(vec3_err(ra["grad"], rfd["grad"]))

    fd_errs.sort()
    p95_fd_err = fd_errs[int(0.95 * len(fd_errs))]
    assert len(grain_ids) >= 6, f"expected >= 6 distinct bricks, got {len(grain_ids)}"
    assert mortar_hits > 20 and face_hits > 500
    assert p95_fd_err < 1e-2, f"brick p95 analytic vs FD err too high: {p95_fd_err}"

    # Footprint micro band-limiting check (micro_freq = 120 m^-1 -> wavelength = 8.3 mm)
    out_fp, _ = gpu_eval(runner, lib, tmp, [
        (0.10, 0.03, 0.0, 0.0, SF_FIXTURE_BRICK, SF_GRAD_ANALYTIC, 1337, 1e-4),
        (0.10, 0.03, 0.0, 0.05, SF_FIXTURE_BRICK, SF_GRAD_ANALYTIC, 1337, 1e-4),
    ])
    assert out_fp[0]["w_micro"] == 1.0 and out_fp[1]["w_micro"] == 0.0 and out_fp[1]["fvar"] > 0.0

    return {
        "pass": True, "samples": len(coords), "distinct_grain_ids": len(grain_ids),
        "mortar_hits": mortar_hits, "face_hits": face_hits,
        "p95_analytic_vs_fd_err": p95_fd_err,
        "bounds_m": [out_a[0]["h_min"], out_a[0]["h_max"]],
        "micro_band_filtered_var": out_fp[1]["fvar"],
    }


def benchmark_grad_modes(runner: Path, lib: Path, tmp: Path, n_samples: int = 262144) -> dict:
    bench = {}
    for fname, fid in (("sine", SF_FIXTURE_SINE), ("brick", SF_FIXTURE_BRICK)):
        bench[fname] = {}
        for mname, mode in (("analytic", SF_GRAD_ANALYTIC), ("fd_central_6tap", SF_GRAD_FD_CENTRAL), ("fd_tetra_4tap", SF_GRAD_FD_TETRA)):
            samples = [((i & 511) * 0.002, (i >> 9) * 0.002, 0.0, 0.0, fid, mode, 1337, 1e-4) for i in range(n_samples)]
            _, ms = gpu_eval(runner, lib, tmp, samples, iters=20)
            bench[fname][mname] = {"gpu_ms": round(ms, 4), "msamples_per_s": round((n_samples / 1e6) / (ms / 1000.0), 2) if ms > 0 else 0.0}
        t_a = bench[fname]["analytic"]["gpu_ms"]
        bench[fname]["speedup_vs_fd_central"] = round(bench[fname]["fd_central_6tap"]["gpu_ms"] / max(t_a, 1e-6), 2)
        bench[fname]["speedup_vs_fd_tetra"] = round(bench[fname]["fd_tetra_4tap"]["gpu_ms"] / max(t_a, 1e-6), 2)
    return bench


def main() -> int:
    run_id = f"worker_a_g0_{uuid.uuid4().hex[:8]}"
    tmp_dir = Path("/tmp/bob-runs") / run_id
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        report: dict[str, object] = {"slang_source": str(SLANG_SRC.relative_to(ROOT))}
        compile_res = compile_targets(tmp_dir)
        report["compile"] = compile_res

        if platform.system() != "Darwin":
            print(json.dumps(report, indent=2))
            return 0

        runner = build_metal_runner(tmp_dir)
        metallib = Path(compile_res["metallib"]["path"])

        report["g0_fixtures"] = {
            "1_flat": verify_g0_flat(runner, metallib, tmp_dir),
            "2_slope": verify_g0_slope(runner, metallib, tmp_dir),
            "3_sine": verify_g0_sine(runner, metallib, tmp_dir),
            "4_groove": verify_g0_groove(runner, metallib, tmp_dir),
            "5_brick": verify_g0_brick(runner, metallib, tmp_dir),
        }
        report["gpu_benchmark_262k"] = benchmark_grad_modes(runner, metallib, tmp_dir, n_samples=262144)
        print(json.dumps(report, indent=2))
        return 0
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
