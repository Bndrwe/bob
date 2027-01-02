// Included in lang.rs so the reader uses Bob's existing argument and asset cache.
impl Interp {
    fn load_fbx(&mut self, a: &Args) -> Result<Option<Value>, Fail> {
        let path = a
            .kw(w!("path"))
            .or_else(|| a.kw(w!("file")))
            .or_else(|| a.get(0, w!("path")));
        if !path.is_some_and(|p| word(p).to_ascii_lowercase().ends_with(".fbx")) {
            return Ok(None);
        }
        let all = a.boolean(99, w!("parts"), false);
        let Some(file) = loaded(a, &self.assets, &mut self.missing_assets, self.line)? else {
            return Ok(Some(if all {
                Value::None
            } else {
                mesh_val(Mesh::new())
            }));
        };
        let asset = file
            .fbx
            .as_ref()
            .ok_or_else(|| words!("FBX: missing scene"))?;
        self.timed |= !asset.clips.is_empty();
        for warning in &asset.warnings {
            once(&mut self.scene.warn, warning.clone());
        }
        let part = a.word(99, w!("part"), "");
        let clip = a.word(99, w!("clip"), "");
        let shape = a.word(99, w!("shape"), "");
        let weight = a.num(99, w!("weight"), rl(1.0)).get();
        if shape.is_empty() && a.kw(w!("weight")).is_some() {
            return Err(words!("FBX: weight needs shape=..."));
        }
        let mut seconds = self.time[0] / self.time[2];
        let mut take = 0;
        if all && clip.is_empty() && a.kw(w!("time")).is_none() && !asset.clips.is_empty() {
            if !self.scene.clips.is_empty() {
                return Err(words!(
                    "FBX: choose clip= when using clips() or a second animated file"
                ));
            }
            for (name, length) in &asset.clips {
                self.scene.clips.push(Clip::new(name, rl(*length), false));
            }
            if self.pick > 0 {
                take = self.pick - 1;
            } else {
                let total: f64 = self
                    .scene
                    .clips
                    .iter()
                    .map(|c| c.frames(self.time[2]).get())
                    .sum();
                seconds = seconds * (total / self.time[1].get().max(1.0));
                while take + 1 < self.scene.clips.len() {
                    let duration = self.scene.clips[take].frames(self.time[2]) / self.time[2];
                    if seconds < duration {
                        break;
                    }
                    seconds = seconds - duration;
                    take += 1;
                }
            }
        }
        let seconds = a.num(99, w!("time"), seconds).get();
        let from = known_unit(a.word(99, w!("from"), "m"))?;
        let to = known_unit(a.word(99, w!("to"), &from))?;
        let scale = (unit_mm(&from) / unit_mm(&to)).get();
        let request = crate::fbx_read::Sample {
            part: &part,
            clip: &clip,
            take,
            seconds,
            shape: &shape,
            weight,
            scale,
        };
        let mut parts = asset.sample(&request).map_err(|why| words!("FBX: ", why))?;
        if all {
            for (name, m) in parts {
                self.scene.set_part(&name, shared(m), None);
            }
            self.scene.units = to;
            Ok(Some(Value::None))
        } else {
            if parts.len() != 1 {
                return Err(words!(
                    "FBX: choose part= for one mesh or use load(...,parts=true) for the scene"
                ));
            }
            Ok(Some(mesh_val(place(parts.remove(0).1, a)?)))
        }
    }
}
