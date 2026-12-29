// desc: Harness v4.0.0 verification matrix (Mac + Win, invariants, pack, optional build=1, suites, <=1.5KB summary)
// Usage:
//   codemode run .codemode/verify.rhai --workdir . --max-context 8192
//   codemode run .codemode/verify.rhai --workdir . --arg build=1 --timeout 300 --max-context 8192
//   codemode run .codemode/verify.rhai --workdir . --arg require_bin=1 --timeout 300 --max-context 8192

let do_build = false;
let require_bin = false;
for a in ARGS {
    if a == "build=1" || a == "build" {
        do_build = true;
    }
    if a == "require_bin=1" || a == "require_bin" {
        require_bin = true;
    }
}

// Cross-platform Python resolution (macOS + Windows)
let py = "python3";
let py_chk = run_shell_full("python3 --version");
if !py_chk.success {
    let py2 = run_shell_full("python --version");
    if py2.success {
        py = "python";
    } else {
        py = "py -3";
    }
}

// Portable env-injecting Python runner (avoids POSIX VAR=val / $PWD on Windows)
let bob_exec = py + " -c \"from os import environ; import pathlib,subprocess,sys; env=dict(environ, BOB=str(pathlib.Path(sys.argv[1]).resolve())); sys.exit(subprocess.call([sys.executable]+sys.argv[2:], env=env))\"";

let steps = [
    ["pack_check", py + " tools/text/pack.py --check"],
];

let hk_chk = run_shell_full("harness-kit --help");
if hk_chk.success {
    steps.push(["invariants", "harness-kit invariants --repo . --diff-only --no-log"]);
} else {
    steps.push(["invariants", py + " -m harness_kit.invariants --repo . --diff-only --no-log"]);
}

if do_build {
    steps.push([
        "build_metal",
        py + " -c \"from os import environ; import subprocess,sys; env=dict(environ, SCCACHE_CACHE_SIZE='4G'); sys.exit(subprocess.call([sys.executable,'tools/metal/build.py'], env=env))\""
    ]);
}

steps.push(["metal_fields", py + " tools/metal/check.py --fields"]);
steps.push(["metal_compat", py + " tools/metal/test_compat.py"]);

let rows = [];
let passed = 0;
let skipped = 0;
let failed = 0;

for item in steps {
    let name = item[0];
    let cmd = item[1];
    let r = run_shell_full(cmd);
    if r.success {
        passed += 1;
        rows.push("| " + name + " | PASS | ok |");
    } else {
        failed += 1;
        let msg = trimmed(r.stderr);
        if msg == "" {
            msg = trimmed(r.stdout);
        }
        let ls = lines(msg);
        let tail = if ls.len() > 0 { trimmed(ls[ls.len() - 1]) } else { "rc=" + r.exit_code };
        if tail.len() > 40 {
            tail.truncate(40);
        }
        rows.push("| " + name + " | FAIL | rc=" + r.exit_code + " " + tail + " |");
    }
}

// Resolve compiled Bob binary (macOS Metal or Windows/generic native)
let bob_bin = "";
let candidates = ["target/bob-metal", "target/bob.exe", "target/bob", "target/release/bob.exe", "target/release/bob"];
for c in candidates {
    if path_exists(c) {
        bob_bin = c;
        break;
    }
}

if bob_bin != "" {
    let bench_suite = [
        ["displace", "bench/test_displace.py"],
        ["deform_more", "bench/test_deform_more.py"],
        ["remesh", "bench/test_remesh.py"],
        ["remesh_hi", "bench/test_remesh_hi.py"],
        ["blend", "bench/test_blend.py"],
        ["blend_hi", "bench/test_blend_hi.py"],
        ["branch", "bench/test_branch.py"],
        ["branch_v2", "bench/test_branch_v2.py"],
        ["lint", "bench/test_lint.py"],
        ["formats", "bench/test_formats.py"],
        ["read", "bench/test_read.py"],
        ["import_morph", "bench/test_import_morph.py"],
        ["game_export", "bench/test_game_export.py"],
        ["glb_inst", "bench/test_glb_instances.py"],
        ["glb_gpu_instancing", "bench/test_glb_gpu_instancing.py"],
        ["obj_uv", "bench/test_obj_uv.py"],
        ["nedo", "bench/test_nedo.py"],
        ["retopo", "bench/test_retopo.py"],
        ["art2d", "bench/test_art2d.py"],
        ["organic_topo", "bench/test_organic_topo.py"],
        ["texgen", "bench/test_texgen.py"],
        ["coat", "bench/test_coat.py"],
        ["phys_bind", "bench/test_phys_bind.py"],
        ["hardening", "bench/test_hardening.py"],
        ["craft", "bench/test_craft.py"],
        ["foliage", "bench/test_foliage.py"],
        ["alpha_cutout", "bench/test_alpha_cutout.py"],
        ["canopy", "bench/test_foliage_canopy.py"],
        ["foliage_etapa4", "bench/test_foliage_etapa4.py"],
        ["texgraph", "bench/test_texgraph.py"],
        ["relief_pom", "bench/test_relief_pom.py"],
        ["chicken_anatomy", "bench/test_chicken_anatomy.py"],
        ["avian_rig", "bench/test_avian_rig.py"],
        ["avian_anim", "bench/test_avian_anim.py"],
        ["plumage_aaa", "bench/test_plumage_aaa.py"],
        ["proc_plumage", "bench/test_proc_plumage.py"],
        ["slang_parity", "bench/test_slang_parity.py"],
        ["fuzz_cases", "bench/fuzz.py check --expect pass bench/cases/182_displace.pipe bench/cases/183_remesh_hi.pipe bench/cases/184_branch.pipe bench/cases/185_lint_aaa.pipe bench/cases/186_cc0_attach.pipe bench/cases/187_game_export.pipe bench/cases/188_nedo_cloth.pipe bench/cases/189_nedo_organic.pipe bench/cases/190_sdf_organic_hi.pipe bench/cases/191_organic_retopo.pipe bench/cases/192_art_to_3d.pipe bench/cases/193_organic_sculpt.pipe bench/cases/194_organic_stdlib.pipe bench/cases/195_pbr_texgen.pipe bench/cases/196_organic_coat.pipe bench/cases/197_chicken_lifecycle.pipe bench/cases/198_foliage_aaa.pipe bench/cases/199_alpha_sprig_bark.pipe bench/cases/200_tree_bark_winter.pipe bench/cases/201_oak_canopy_real.pipe bench/cases/202_foliage_biome_3species.pipe bench/cases/203_texgraph_materials.pipe bench/cases/204_relief_masonry_wall.pipe bench/cases/205_relief_tarsus_rock.pipe bench/cases/206_chicken_anatomy_base.pipe bench/cases/207_chicken_rooster_flock.pipe"],
    ];
    for item in bench_suite {
        let name = item[0];
        let cmd = bob_exec + " " + bob_bin + " " + item[1];
        let r = run_shell_full(cmd);
        if r.success {
            passed += 1;
            rows.push("| " + name + " | PASS | ok |");
        } else {
            failed += 1;
            let msg = trimmed(r.stderr);
            if msg == "" {
                msg = trimmed(r.stdout);
            }
            let ls = lines(msg);
            let tail = if ls.len() > 0 { trimmed(ls[ls.len() - 1]) } else { "rc=" + r.exit_code };
            if tail.len() > 40 {
                tail.truncate(40);
            }
            rows.push("| " + name + " | FAIL | rc=" + r.exit_code + " " + tail + " |");
        }
    }
} else if require_bin || do_build {
    failed += 1;
    rows.push("| bench_bin | FAIL | target/bob* missing |");
} else {
    skipped += 1;
    rows.push("| bench_suites | SKIP | no target/bob* (use build=1) |");
}

let status = if failed == 0 { "PASS" } else { "FAIL" };
let out = "VERIFY " + status + " (" + passed + " pass, " + skipped + " skip, " + failed + " fail)\n";
out += "| Suite | Status | Detail |\n|---|---|---|\n";
out += join(rows, "\n");
if out.len() > 1480 {
    out.truncate(1460);
    out += "\n...(truncated <=1.5KB)";
}
print(out);

if failed > 0 {
    throw "verify failed: " + failed + " suite(s)";
}
