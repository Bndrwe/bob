// Included in cli.rs in the native reader build.
fn transfer_fbx(path: &str, o: &Opts) -> Result<bool, Fail> {
    if path != o.script || !o.outs.iter().any(|p| fbx_wanted(o, p)) {
        return Ok(false);
    }
    if !o.renders.is_empty() || !o.outs.iter().all(|p| fbx_wanted(o, p)) {
        return Err(words!("Convert FBX to FBX separately from other outputs"));
    }
    Ok(true)
}

fn describe_fbx(asset: &crate::fbx_read::Asset, json: bool, out: &mut String) {
    if !json {
        for warning in &asset.warnings {
            put!(*out, warning, '\n');
        }
        for (name, seconds) in &asset.clips {
            put!(*out, "clip ", name, ": ", Jn(rl(*seconds)), " s\n");
        }
        return;
    }
    // Close parts and leave fbx open for inspect()'s common closing braces.
    let names = |values: Vec<&str>| {
        values
            .into_iter()
            .map(|n| cat!(Quoted(n, true)))
            .collect::<Vec<_>>()
            .join(",")
    };
    out.push_str("},\"fbx\":{\"joints\":[");
    out.push_str(&names(asset.joints().collect()));
    out.push_str("],\"shapes\":[");
    out.push_str(&names(asset.shapes().into_iter().collect()));
    out.push_str("],\"warnings\":[");
    out.push_str(&names(asset.warnings.iter().map(String::as_str).collect()));
    out.push_str("],\"clips\":{");
    for (i, (name, seconds)) in asset.clips.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        put!(*out, Quoted(name, true), ':', Jn(rl(*seconds)));
    }
    out.push('}');
}
