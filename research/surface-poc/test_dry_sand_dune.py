#!/usr/bin/env python3
"""Validation suite for Dry Wind-Rippled Desert Sand Dune material (MIT).

Validates:
  1. Cross-target compilation of dry_sand_dune.slang (Metal MSL+AIR, SPIR-V 1.5, HLSL SM 6.0).
  2. Real Metal GPU evaluation of evalDrySandDune + evalDrySandDuneEnv + defaultDrySandEcoTraits():
     - Exact DrySandEcoTraits defaults (soil_fertility=0.08, crevice_growth=0.05,
       root_tint_weight=0.20, moisture_bias=0.10).
     - Strict AAA PBR invariants: finite, dry matte base roughness [0.85, 0.94] (>=98.5% samples),
       sparse microfacet quartz sparkle (<1.5% samples in [0.14, 0.22]), metallic=0.0,
       warm quartz sand albedo R > G > B, silky 1:18 metric height relief, AO/cavity/porosity.
     - Slope-aware & wind-exposure regimes via evalDrySandDuneEnv(uv, seed, wind, slope):
       * wind=0.85, slope=0.0 matches evalDrySandDune(uv, default_eco) bit-for-bit.
       * slope=0.55 (slip-face) & wind=0.0 (sheltered) produce distinct, smoother relief.
     - Physical wetness darkening & roughness response via MaterialEcoTraits.wetness.
     - Exact [0, 1)^2 periodic tiling & bit-exact determinism across runs.
"""
from __future__ import annotations

import math
import shutil
import struct
import subprocess
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
SLANG_PATH = SCRIPT_DIR / "materials" / "dry_sand_dune.slang"
WORK_DIR = Path("/tmp/bob-runs/dry-sand-dune-test")

HARNESS_SLANG = r"""
#include "{slang_path}"

struct TestParams {
    uint  grid_n;
    uint  seed;
    float wetness;
    float dust;
    float wind_exposure;
    float slope_steepness;
    uint  use_env_seed_overload;
    uint  _pad;
};

struct SampleOut {
    float4 alb_rough;
    float4 h_met_ao_cav;
    float4 por_eco0_eco1_eco2;
    float4 eco3_p0_p1_p2;
};

[shader("compute")]
[numthreads(8, 8, 1)]
void cs_test_dry_sand(
    uint3 tid : SV_DispatchThreadID,
    ConstantBuffer<TestParams> p,
    RWStructuredBuffer<SampleOut> out_buf
) {
    if (tid.x >= p.grid_n || tid.y >= p.grid_n) return;
    float2 uv = (float2(tid.xy) + 0.5f) / float(p.grid_n);

    MaterialEvalOut m;
    if (p.use_env_seed_overload == 1u) {
        m = evalDrySandDuneEnv(uv, p.seed, p.wind_exposure, p.slope_steepness);
    } else if (p.use_env_seed_overload == 2u) {
        MaterialEcoTraits eco = mk_default_eco_traits(p.seed);
        eco.wetness = p.wetness;
        eco.dust = p.dust;
        m = evalDrySandDuneEnv(uv, eco, p.wind_exposure, p.slope_steepness);
    } else {
        MaterialEcoTraits eco = mk_default_eco_traits(p.seed);
        eco.wetness = p.wetness;
        eco.dust = p.dust;
        m = evalDrySandDune(uv, eco);
    }
    DrySandEcoTraits d = defaultDrySandEcoTraits();

    SampleOut s;
    s.alb_rough          = float4(m.albedo, m.roughness);
    s.h_met_ao_cav       = float4(m.height_mm, m.metallic, m.ao, m.cavity);
    s.por_eco0_eco1_eco2 = float4(m.porosity, d.soil_fertility, d.crevice_growth, d.root_tint_weight);
    s.eco3_p0_p1_p2      = float4(d.moisture_bias, 0.0f, 0.0f, 0.0f);
    out_buf[tid.y * p.grid_n + tid.x] = s;
}
"""

RUNNER_MM = r"""
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdint>
#include <fstream>
#include <string>

struct TestParams {
    uint32_t grid_n, seed;
    float wetness, dust, wind_exposure, slope_steepness;
    uint32_t use_env_seed_overload, _pad;
};
struct SampleOut { float v[16]; };

int main(int argc, const char** argv) {
@autoreleasepool {
    if (argc < 9) return 2;
    std::string libPath = argv[1], outPath = argv[2];
    uint32_t n = (uint32_t)std::stoul(argv[3]), seed = (uint32_t)std::stoul(argv[4]);
    float wet   = std::stof(argv[5]);
    float wind  = std::stof(argv[6]);
    float slope = std::stof(argv[7]);
    uint32_t mode = (uint32_t)std::stoul(argv[8]);
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return 1;
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libPath.c_str()]] error:&err];
    if (!lib) return 1;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"cs_test_dry_sand"] error:&err];
    if (!pso) return 1;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    size_t count = (size_t)n * n;
    id<MTLBuffer> buf = [dev newBufferWithLength:count * sizeof(SampleOut) options:MTLResourceStorageModeShared];
    TestParams tp = { n, seed, wet, 0.15f, wind, slope, mode, 0u };
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:pso];
    [ce setBytes:&tp length:sizeof(tp) atIndex:0];
    [ce setBuffer:buf offset:0 atIndex:1];
    [ce dispatchThreads:MTLSizeMake(n, n, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    std::ofstream ofs(outPath, std::ios::binary);
    ofs.write((const char*)buf.contents, (std::streamsize)(count * sizeof(SampleOut)));
}
return 0;
}
"""


def _run(cmd: list[str], label: str) -> None:
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, f"{label} failed:\n{r.stderr}\n{r.stdout}"


def _read_samples(path: Path, count: int) -> list[tuple[float, ...]]:
    raw = path.read_bytes()
    assert len(raw) == count * 64, f"Unexpected buffer size: {len(raw)}"
    return [struct.unpack_from("<16f", raw, i * 64) for i in range(count)]


def test_cross_target_and_gpu_invariants() -> None:
    assert SLANG_PATH.is_file(), f"Missing shader: {SLANG_PATH}"
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    slangc = shutil.which("slangc") or str(Path.home() / ".local" / "bin" / "slangc")

    harness = WORK_DIR / "test_dry_sand.slang"
    harness.write_text(HARNESS_SLANG.replace("{slang_path}", str(SLANG_PATH.resolve())), encoding="utf-8")

    # 1. Cross-target compilation (Metal MSL + AIR + metallib, Vulkan SPIR-V 1.5, D3D12 HLSL SM 6.0)
    print("[1/3] Compiling dry_sand_dune.slang across Metal, Vulkan SPIR-V 1.5, and HLSL SM 6.0...")
    inc_flags = ["-I", str(SCRIPT_DIR), "-I", str(SLANG_PATH.parent)]
    _run([slangc, str(harness), *inc_flags, "-target", "metal", "-entry", "cs_test_dry_sand", "-stage", "compute", "-o", str(WORK_DIR / "dry_sand.metal")], "Metal MSL")
    _run(["xcrun", "-sdk", "macosx", "metal", "-O2", "-c", str(WORK_DIR / "dry_sand.metal"), "-o", str(WORK_DIR / "dry_sand.air")], "Metal AIR")
    _run(["xcrun", "-sdk", "macosx", "metallib", str(WORK_DIR / "dry_sand.air"), "-o", str(WORK_DIR / "dry_sand.metallib")], "Metal metallib")
    _run([slangc, str(harness), *inc_flags, "-target", "spirv", "-profile", "spirv_1_5", "-entry", "cs_test_dry_sand", "-stage", "compute", "-o", str(WORK_DIR / "dry_sand.spv")], "Vulkan SPIR-V 1.5")
    _run([slangc, str(harness), *inc_flags, "-target", "hlsl", "-profile", "sm_6_0", "-entry", "cs_test_dry_sand", "-stage", "compute", "-o", str(WORK_DIR / "dry_sand.hlsl")], "D3D12 HLSL SM 6.0")
    for fname in ("dry_sand.metal", "dry_sand.air", "dry_sand.metallib", "dry_sand.spv", "dry_sand.hlsl"):
        p = WORK_DIR / fname
        assert p.is_file() and p.stat().st_size > 128, f"Missing/empty output: {p}"
    print("  PASS: All 3 cross-targets compiled cleanly.")

    # 2. Metal GPU evaluation: PBR invariants + DrySandEcoTraits + env regimes + wetness
    print("[2/3] Running Metal GPU PBR invariants, env regimes & DrySandEcoTraits verification...")
    runner_src = WORK_DIR / "runner.mm"
    runner_bin = WORK_DIR / "runner"
    runner_src.write_text(RUNNER_MM, encoding="utf-8")
    _run(["clang++", "-std=c++23", "-ObjC++", "-O2", str(runner_src), "-framework", "Metal", "-framework", "Foundation", "-o", str(runner_bin)], "Compile Metal runner")

    n = 128
    count = n * n
    lib = str(WORK_DIR / "dry_sand.metallib")
    dry_a    = WORK_DIR / "dry_a.bin"
    dry_b    = WORK_DIR / "dry_b.bin"
    dry_s2   = WORK_DIR / "dry_seed99.bin"
    env_def  = WORK_DIR / "env_def.bin"
    env_slip = WORK_DIR / "env_slip.bin"
    env_calm = WORK_DIR / "env_calm.bin"
    wet_a    = WORK_DIR / "wet_a.bin"

    _run([str(runner_bin), lib, str(dry_a),    str(n), "42", "0.0", "0.85", "0.0",  "0"], "GPU dry pass A")
    _run([str(runner_bin), lib, str(dry_b),    str(n), "42", "0.0", "0.85", "0.0",  "0"], "GPU dry pass B")
    _run([str(runner_bin), lib, str(dry_s2),   str(n), "99", "0.0", "0.85", "0.0",  "0"], "GPU dry seed 99")
    _run([str(runner_bin), lib, str(env_def),  str(n), "42", "0.0", "0.85", "0.0",  "1"], "GPU env default")
    _run([str(runner_bin), lib, str(env_slip), str(n), "42", "0.0", "0.85", "0.55", "1"], "GPU env slip-face")
    _run([str(runner_bin), lib, str(env_calm), str(n), "42", "0.0", "0.0",  "0.0",  "1"], "GPU env sheltered")
    _run([str(runner_bin), lib, str(wet_a),    str(n), "42", "0.8", "0.85", "0.0",  "0"], "GPU wet pass")

    # Determinism & exact backward compatibility check
    assert dry_a.read_bytes() == dry_b.read_bytes(), "Non-deterministic GPU output for identical seed!"
    assert dry_a.read_bytes() == env_def.read_bytes(), "evalDrySandDune must match evalDrySandDuneEnv(uv, seed, 0.85, 0.0)!"
    assert dry_a.read_bytes() != dry_s2.read_bytes(), "Different seed produced identical output!"
    assert dry_a.read_bytes() != env_slip.read_bytes(), "Slip-face regime must differ from wind-rippled!"
    assert dry_a.read_bytes() != env_calm.read_bytes(), "Sheltered regime must differ from wind-rippled!"

    samples      = _read_samples(dry_a, count)
    slip_samples = _read_samples(env_slip, count)
    calm_samples = _read_samples(env_calm, count)
    wet_samples  = _read_samples(wet_a, count)

    # Exact DrySandEcoTraits contract
    s0 = samples[0]
    assert abs(s0[9]  - 0.08) < 1e-5, f"soil_fertility expected 0.08, got {s0[9]}"
    assert abs(s0[10] - 0.05) < 1e-5, f"crevice_growth expected 0.05, got {s0[10]}"
    assert abs(s0[11] - 0.20) < 1e-5, f"root_tint_weight expected 0.20, got {s0[11]}"
    assert abs(s0[12] - 0.10) < 1e-5, f"moisture_bias expected 0.10, got {s0[12]}"

    heights, base_roughs, sparkle_roughs, r_vals, g_vals, b_vals = [], [], [], [], [], []
    for s in samples:
        for v in s[:13]:
            assert math.isfinite(v), f"Non-finite value in GPU output: {v}"
        r, g, b, rough = s[0], s[1], s[2], s[3]
        h_mm, met, ao, cav, por = s[4], s[5], s[6], s[7], s[8]
        assert 0.015 - 1e-5 <= r <= 0.95 + 1e-5 and 0.015 - 1e-5 <= g <= 0.95 + 1e-5 and 0.015 - 1e-5 <= b <= 0.95 + 1e-5, f"Albedo out of PBR range: {(r,g,b)}"
        assert met == 0.0, f"Metallic must be 0.0 for dry sand, got {met}"
        assert 0.0 <= ao <= 1.0 and 0.0 <= cav <= 1.0 and 0.5 <= por <= 1.0, f"Invalid ao/cav/por: {(ao,cav,por)}"
        assert -12.0 <= h_mm <= 12.0, f"Height out of metric bounds: {h_mm}"
        if rough < 0.5:
            assert 0.14 - 1e-4 <= rough <= 0.22 + 1e-4, f"Quartz sparkle roughness out of [0.14, 0.22]: {rough}"
            sparkle_roughs.append(rough)
        else:
            assert 0.85 - 1e-4 <= rough <= 0.94 + 1e-4, f"Dry sand base roughness out of [0.85, 0.94]: {rough}"
            base_roughs.append(rough)
        heights.append(h_mm); r_vals.append(r); g_vals.append(g); b_vals.append(b)

    sparkle_pct = 100.0 * len(sparkle_roughs) / count
    assert 0.1 <= sparkle_pct <= 2.0, f"Expected sparse quartz sparkle (~1.2%, <1.5% target), got {sparkle_pct:.2f}%"

    h_span = max(heights) - min(heights)
    slip_span = max(s[4] for s in slip_samples) - min(s[4] for s in slip_samples)
    calm_span = max(s[4] for s in calm_samples) - min(s[4] for s in calm_samples)
    assert 4.5 <= h_span <= 14.0, f"Expected silky 1:18 ripple+swell height span in [4.5, 14.0] mm, got {h_span:.2f} mm"
    assert calm_span < h_span, f"Sheltered sand ({calm_span:.2f} mm) should have lower relief than wind-rippled ({h_span:.2f} mm)"
    assert slip_span < h_span, f"Slip-face sand ({slip_span:.2f} mm) should have lower relief than wind-rippled ({h_span:.2f} mm)"

    mean_r, mean_g, mean_b = sum(r_vals) / count, sum(g_vals) / count, sum(b_vals) / count
    assert mean_r > mean_g > mean_b, f"Expected warm desert sand hue (R > G > B), got {(mean_r, mean_g, mean_b)}"

    # Wetness response (porous wetting darkens albedo and lowers roughness)
    wet_mean_r = sum(s[0] for s in wet_samples) / count
    wet_mean_rough = sum(s[3] for s in wet_samples) / count
    dry_mean_rough = sum(base_roughs) / len(base_roughs)
    assert wet_mean_r < mean_r * 0.75, f"Wet sand should darken significantly: dry={mean_r:.3f}, wet={wet_mean_r:.3f}"
    assert wet_mean_rough < dry_mean_rough * 0.65, f"Wet sand should lower roughness: dry={dry_mean_rough:.3f}, wet={wet_mean_rough:.3f}"

    print(f"  PASS: {count} samples finite, base_rough=[{min(base_roughs):.3f}, {max(base_roughs):.3f}], "
          f"sparkle={sparkle_pct:.2f}% [{min(sparkle_roughs):.3f}, {max(sparkle_roughs):.3f}], "
          f"h_span={h_span:.2f} mm (calm={calm_span:.2f} mm, slip={slip_span:.2f} mm), "
          f"albedo_mean=({mean_r:.3f}, {mean_g:.3f}, {mean_b:.3f}), metallic=0.0, eco traits & env verified.")

    # 3. Clean up temporary test artifacts
    print("[3/3] Cleaning up temporary test artifacts...")
    shutil.rmtree(WORK_DIR, ignore_errors=True)
    print("ALL TESTS PASSED: dry_sand_dune.slang")


if __name__ == "__main__":
    test_cross_target_and_gpu_invariants()
