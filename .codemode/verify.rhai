// desc: Harness v3.1 verification matrix (pack, optional build=1, all suites, <=1.5KB summary)
// Usage:
//   codemode run .codemode/verify.rhai --timeout 300 --max-context 16384
//   codemode run .codemode/verify.rhai --arg build=1 --timeout 300 --max-context 16384

let do_build = false;
for a in ARGS {
    if a == "build=1" || a == "build" {
        do_build = true;
    }
}

let steps = [
    ["pack_check", "python3 tools/text/pack.py --check"],
];

if do_build {
    steps.push(["build_metal", "SCCACHE_CACHE_SIZE=4G python3 tools/metal/build.py"]);
}

let suite = [
    ["metal_fields", "python3 tools/metal/check.py --fields"],
    ["metal_compat", "python3 tools/metal/test_compat.py"],
    ["test_displace", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_displace.py"],
    ["test_deform_more", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_deform_more.py"],
    ["test_remesh", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_remesh.py"],
    ["test_remesh_hi", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_remesh_hi.py"],
    ["test_blend", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_blend.py"],
    ["test_branch", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_branch.py"],
    ["test_lint", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_lint.py"],
    ["test_formats", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_formats.py"],
    ["test_read", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_read.py"],
    ["test_import_morph", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_import_morph.py"],
    ["test_game_export", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_game_export.py"],
    ["test_glb_instances", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_glb_instances.py"],
    ["test_obj_uv", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_obj_uv.py"],
    ["test_nedo", "BOB=\"$PWD/target/bob-metal\" python3 bench/test_nedo.py"],
    ["fuzz_cases", "BOB=\"$PWD/target/bob-metal\" python3 bench/fuzz.py check --expect pass bench/cases/182_displace.pipe bench/cases/183_remesh_hi.pipe bench/cases/184_branch.pipe bench/cases/185_lint_aaa.pipe bench/cases/186_cc0_attach.pipe bench/cases/187_game_export.pipe bench/cases/188_nedo_cloth.pipe"],
];

for item in suite {
    steps.push(item);
}

let rows = [];
let passed = 0;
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
        if tail.len() > 48 {
            tail.truncate(48);
        }
        rows.push("| " + name + " | FAIL | rc=" + r.exit_code + " " + tail + " |");
    }
}

let status = if failed == 0 { "PASS" } else { "FAIL" };
let out = "VERIFY " + status + " (" + passed + "/" + (passed + failed) + ")\n";
out += "| Suite | Status | Detail |\n|---|---|---|\n";
out += join(rows, "\n");
print(out);

if failed > 0 {
    throw "verify failed: " + failed + " suite(s)";
}
