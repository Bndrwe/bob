//! Offline FBX adapter for the native build. No paths or external assets are opened by ufbx.
use crate::lang::{Scene, Value};
use crate::math::{rl, vf, V3};
use crate::mesh::{BoxMesh, Mesh};
use crate::read::{Loaded, Parts};
use crate::rig::{self, Quat, Rest, Rig, Share};
use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;
use ufbx as fb;

type Result<T> = std::result::Result<T, String>;

pub struct Asset {
    scene: fb::SceneRoot,
    pub clips: Vec<(String, f64)>,
    nodes: Vec<(usize, String)>,
    skeleton: Skeleton,
    pub transfer: bool,
    pub warnings: Vec<String>,
    sliders: BTreeSet<u32>,
}

#[derive(Default)]
pub struct Sample<'a> {
    pub part: &'a str,
    pub clip: &'a str,
    pub take: usize,
    pub seconds: f64,
    pub shape: &'a str,
    pub weight: f64,
    pub scale: f64,
}

fn allocator() -> fb::AllocatorOpts {
    fb::AllocatorOpts {
        memory_limit: 512 << 20,
        ..Default::default()
    }
}

pub fn load(bytes: &[u8], file: &mut Loaded) -> Result<()> {
    let opts = fb::LoadOpts {
        file_format: fb::FileFormat::Fbx,
        target_axes: fb::axes_right_handed_z_up(),
        target_unit_meters: 1.0,
        space_conversion: fb::SpaceConversion::ModifyGeometry,
        index_error_handling: fb::IndexErrorHandling::AbortLoading,
        load_external_files: false,
        ignore_embedded: true,
        temp_allocator: allocator(),
        result_allocator: allocator(),
        node_depth_limit: 256,
        ..Default::default()
    };
    let scene = fb::load_memory(bytes, opts).map_err(|e| e.description.to_string())?;
    let mut clips = Vec::new();
    let mut duration = 0.0;
    for stack in &scene.anim_stacks {
        let length = stack.time_end - stack.time_begin;
        if length == 0.0 {
            continue;
        }
        duration += length;
        if !duration.is_finite()
            || length < 0.0
            || length > 300.0
            || duration > 3600.0
            || clips.len() >= 256
        {
            return Err("unsupported animation duration or number of clips".into());
        }
        let name = stack.element.name.to_string();
        if name.is_empty() || clips.iter().any(|(n, _)| n == &name) {
            return Err("animation stacks need distinct, non-empty names".into());
        }
        clips.push((name, length));
    }
    let mut nodes = Vec::new();
    let mut names = BTreeSet::new();
    let mut budget = 0usize;
    for (index, node) in scene.nodes.iter().enumerate() {
        let Some(mesh) = &node.mesh else { continue };
        if mesh.num_triangles == 0 {
            continue;
        }
        budget = budget
            .saturating_add(mesh.num_vertices)
            .saturating_add(mesh.num_indices);
        if budget > 8_000_000 || nodes.len() >= 8192 {
            return Err("expanded mesh instances exceed the FBX limit".into());
        }
        let mut name = node.element.name.to_string();
        if name.is_empty() {
            name = format!("mesh_{index}");
        }
        while !names.insert(name.clone()) {
            name.push_str(&format!("_{index}"));
        }
        nodes.push((index, name));
    }
    if nodes.is_empty() {
        return Err("no polygon meshes".into());
    }
    let skeleton = Skeleton::new(&scene)?;
    let mut warnings = Vec::new();
    if scene.nodes.iter().any(|n| n.materials.len() > 1) {
        warnings.push("FBX: only the first material on each mesh is imported".into());
    }
    if !scene.textures.is_empty() {
        warnings.push("FBX: texture maps are not imported".into());
    }
    let sliders = scene
        .blend_channels
        .iter()
        .filter(|c| {
            !scene
                .anim_layers
                .iter()
                .any(|l| !fb::find_anim_props(l, &c.element).is_empty())
        })
        .map(|c| c.element.typed_id)
        .collect();
    let asset = Asset {
        scene,
        clips,
        nodes,
        skeleton,
        sliders,
        warnings,
        transfer: false,
    };
    file.parts = asset.sample(&Sample {
        scale: 1.0,
        ..Default::default()
    })?;
    file.unit = "m".into();
    file.fbx = Some(asset);
    Ok(())
}

fn point(p: fb::Vec3, scale: f64) -> Result<V3> {
    let v = vf(p.x * scale, p.y * scale, p.z * scale);
    if !v.len2().is_finite() {
        return Err("non-finite coordinates".into());
    }
    Ok(v)
}

// Bob's joint axes are world aligned at rest. Express each world-space
// change from bind pose relative to its parent's change, not its rest axes.
struct Skeleton {
    joints: Vec<(usize, String, usize, fb::Matrix)>,
    indices: HashMap<u32, usize>,
}

impl Skeleton {
    fn new(scene: &fb::Scene) -> Result<Self> {
        let mut indices = HashMap::new();
        let mut joints = Vec::new();
        if scene.skin_deformers.is_empty() {
            return Ok(Self { joints, indices });
        }
        let mut binds = HashMap::new();
        for cluster in &scene.skin_clusters {
            let bone = cluster
                .bone_node
                .as_ref()
                .ok_or("skin cluster without a joint")?;
            if let Some(previous) = binds.insert(bone.element.typed_id, cluster.bind_to_world) {
                let delta = fb::matrix_mul(&previous, &fb::matrix_invert(&cluster.bind_to_world));
                if !identity(&delta) {
                    return Err(format!(
                        "inconsistent bind matrices for joint {}",
                        bone.element.name
                    ));
                }
            }
        }
        let bones: Vec<_> = scene
            .nodes
            .iter()
            .filter(|n| n.bone.is_some() || binds.contains_key(&n.element.typed_id))
            .collect();
        let names: BTreeSet<_> = bones.iter().map(|n| n.element.name.as_ref()).collect();
        // Bob writes a second set of siblings at half rotation, regenerated by bend().
        let halves = !bones.is_empty()
            && bones.iter().all(|n| {
                let name = n.element.name.as_ref();
                if let Some(full) = name.strip_suffix("_half") {
                    names.contains(full)
                } else {
                    names.contains(format!("{name}_half").as_str())
                }
            });
        let mut named = HashMap::new();
        for node in &bones {
            let id = node.element.typed_id;
            let name = node.element.name.replace(char::is_whitespace, "_");
            if halves && name.ends_with("_half") {
                continue;
            }
            if name.is_empty() || named.insert(name.clone(), joints.len()).is_some() {
                return Err(format!("missing or duplicate joint name: {name}"));
            }
            if joints.len() >= rig::MOST {
                return Err(format!("more than {} joints", rig::MOST));
            }
            let mut parent = node.parent.as_deref();
            let mut up = rig::ROOT;
            while let Some(p) = parent {
                if let Some(&j) = indices.get(&p.element.typed_id) {
                    up = j;
                    break;
                }
                parent = p.parent.as_deref();
            }
            indices.insert(id, joints.len());
            joints.push((
                id as usize,
                name,
                up,
                *binds.get(&id).unwrap_or(&node.node_to_world),
            ));
        }
        if halves {
            for node in &bones {
                if let Some(full) = node.element.name.strip_suffix("_half") {
                    let i = named
                        .get(&full.replace(char::is_whitespace, "_"))
                        .ok_or("unmatched half joint")?;
                    indices.insert(node.element.typed_id, i + joints.len());
                }
            }
        }
        Ok(Self { joints, indices })
    }

    fn pose(&self, scene: &fb::Scene, scale: f64) -> Result<Rig> {
        let mut out = Rig {
            bones: Vec::new(),
            names: String::new(),
            like: 0,
        };
        let mut world: Vec<(Quat, V3)> = Vec::new();
        for (i, (id, name, up, bind)) in self.joints.iter().enumerate() {
            let now = &scene.nodes[*id].node_to_world;
            let head = point(fb::matrix_to_transform(bind).translation, scale)?;
            let pos = point(fb::matrix_to_transform(now).translation, scale)?;
            let change = fb::matrix_mul(now, &fb::matrix_invert(bind));
            let t = fb::matrix_to_transform(&change);
            let r = t.rotation;
            if [t.scale.x, t.scale.y, t.scale.z]
                .iter()
                .any(|s| !s.is_finite() || (s - 1.0).abs() > 1e-4)
                || ![r.w, r.x, r.y, r.z].iter().all(|s| s.is_finite())
            {
                return Err(format!(
                    "joint {name} has animated scale or a singular bind matrix"
                ));
            }
            let global = Quat {
                w: rl(r.w),
                v: vf(r.x, r.y, r.z),
            }
            .unit();
            let (q, mv) = if *up == rig::ROOT {
                (global, pos.sub(head))
            } else {
                let (parent, at) = world[*up];
                let base = out.get(*up).head;
                if head.to(base) > rl(1e-12) {
                    out.get_mut(*up).tail = head;
                }
                (
                    parent.inv().mul(global),
                    parent.inv().turn(pos.sub(at)).sub(head.sub(base)),
                )
            };
            // Leaf length is display-only, skinning uses the pivot and pose.
            out.set(i, head, head.add(vf(0.0, 0.0, 0.01 * scale)), *up);
            let bone = out.get_mut(i);
            bone.q = q;
            bone.mv = mv;
            if i != 0 {
                out.names.push(' ');
            }
            out.names.push_str(name);
            world.push((global, pos));
        }
        // bend() settles only Bob's auxiliary half bones. Resolve the real
        // joints first, as the pose() evaluator does for a native skeleton.
        if out.settle(0).is_some() {
            return Err("invalid joint length".into());
        }
        Ok(out)
    }

    fn bind(&self, mesh: &mut Mesh, skin: &fb::SkinDeformer, rig: &Rig) -> Result<()> {
        if !matches!(
            skin.skinning_method,
            fb::SkinningMethod::Linear | fb::SkinningMethod::Rigid
        ) {
            return Err("only linear and rigid skins are supported".into());
        }
        if skin.vertices.len() != mesh.verts.len() {
            return Err("skin vertex count mismatch".into());
        }
        let mut rest = Vec::with_capacity(mesh.verts.len());
        for (&p, vertex) in mesh.verts.iter().zip(&skin.vertices) {
            let mut share = Share {
                b: [0; 4],
                w: [rl(0.0); 4],
            };
            let mut sum = 0.0f64;
            let mut used = 0;
            let start = vertex.weight_begin as usize;
            let weights = skin
                .weights
                .get(start..start + vertex.num_weights as usize)
                .ok_or("invalid skin weight range")?;
            for weight in weights {
                if weight.weight == 0.0 {
                    continue;
                }
                if used == 4 {
                    return Err("more than four joint weights on one vertex".into());
                }
                let node = skin
                    .clusters
                    .get(weight.cluster_index as usize)
                    .and_then(|c| c.bone_node.as_ref())
                    .ok_or("missing joint")?;
                let index = *self
                    .indices
                    .get(&node.element.typed_id)
                    .ok_or("unknown joint")?;
                if !weight.weight.is_finite() || weight.weight < 0.0 {
                    return Err("invalid skin weight".into());
                }
                share.b[used] = index as u8;
                share.w[used] = rl(weight.weight);
                used += 1;
                sum += weight.weight;
            }
            if !sum.is_finite() || sum <= 0.0 {
                return Err("skin has an unweighted vertex".into());
            }
            for w in &mut share.w {
                *w = *w / sum;
            }
            rest.push(Rest::imported(p, share));
        }
        let key = rig::mark(&mesh.verts, 0);
        mesh.hold();
        rig::bend(mesh, key, Arc::new(rest), Value::Rig(Box::new(rig.clone())));
        Ok(())
    }
}
impl Asset {
    pub fn joints(&self) -> impl Iterator<Item = &str> {
        self.skeleton.joints.iter().map(|j| j.1.as_str())
    }

    pub fn shapes(&self) -> BTreeSet<&str> {
        self.scene
            .blend_channels
            .iter()
            .map(|c| c.element.name.as_ref())
            .collect()
    }

    fn evaluate(&self, req: &Sample) -> Result<Option<fb::SceneRoot>> {
        let name = if !req.clip.is_empty() {
            req.clip
        } else if self.clips.is_empty() {
            return Ok(None);
        } else {
            &self.clips.get(req.take).ok_or("clip index out of range")?.0
        };
        let clip = fb::find_anim_stack(&self.scene, name)
            .ok_or_else(|| format!("unknown clip '{name}'"))?;
        if !req.seconds.is_finite() {
            return Err("invalid clip time".into());
        }
        let time = (clip.time_begin + req.seconds)
            .min(clip.time_end)
            .max(clip.time_begin);
        let opts = fb::EvaluateOpts {
            temp_allocator: allocator(),
            result_allocator: allocator(),
            ..Default::default()
        };
        fb::evaluate_scene(&self.scene, &clip.anim, time, opts)
            .map(Some)
            .map_err(|e| e.description.to_string())
    }

    pub fn sample(&self, req: &Sample) -> Result<Parts> {
        let current = self.evaluate(req)?;
        let scene = current.as_deref().unwrap_or(&self.scene);
        let rig = self.skeleton.pose(scene, req.scale)?;
        let mut parts = Vec::new();
        let mut found = req.shape.is_empty();
        for (index, name) in &self.nodes {
            if !req.part.is_empty() && req.part != name {
                continue;
            }
            let node = &scene.nodes[*index];
            let src = node.mesh.as_ref().ok_or("lost mesh during evaluation")?;
            if src.skin_deformers.len() > 1 || !src.cache_deformers.is_empty() {
                return Err(format!(
                    "{name}: unsupported multiple skins or vertex cache"
                ));
            }
            let skin = src.skin_deformers.first();
            let matrix = if let Some(skin) = skin {
                let cluster = skin.clusters.first().ok_or("empty skin")?;
                fb::matrix_mul(&cluster.bind_to_world, &cluster.geometry_to_bone)
            } else {
                node.geometry_to_world
            };
            let mut verts = src.vertices.to_vec();
            for blend in &src.blend_deformers {
                for channel in &blend.channels {
                    if channel.element.name.as_ref() == req.shape && !req.shape.is_empty() {
                        found = true;
                        if channel.keyframes.len() != 1 {
                            return Err("manual shape override needs one target".into());
                        }
                        let key = &channel.keyframes[0];
                        if !req.weight.is_finite() || key.target_weight == 0.0 {
                            return Err("invalid shape weight".into());
                        }
                        fb::add_blend_shape_vertex_offsets(
                            &key.shape,
                            &mut verts,
                            req.weight / key.target_weight,
                        );
                    } else if !self.transfer || !self.sliders.contains(&channel.element.typed_id) {
                        for key in &channel.keyframes {
                            if key.effective_weight != 0.0 {
                                fb::add_blend_shape_vertex_offsets(
                                    &key.shape,
                                    &mut verts,
                                    key.effective_weight,
                                );
                            }
                        }
                    }
                }
            }
            let mut mesh = geometry(src, node, &matrix, verts, req.scale)?;
            if let Some(skin) = skin {
                self.skeleton
                    .bind(&mut mesh, skin, &rig)
                    .map_err(|why| format!("{name}: {why}"))?;
            }
            parts.push((name.clone(), mesh));
        }
        if parts.is_empty() {
            return Err(format!("unknown mesh '{}'", req.part));
        }
        if !found {
            return Err(format!("unknown blend shape '{}'", req.shape));
        }
        Ok(parts)
    }

    // Preserve unkeyed controls on direct FBX-to-FBX conversion. Keyed
    // deformations already went through Bob's regular per-frame sampler.
    pub fn sliders(
        &self,
        scene: &Scene,
        chosen: &[usize],
        takes: &[crate::export::Take],
        rec: &mut crate::fbx::Recording,
    ) -> Result<()> {
        let current = self.evaluate(&Sample::default())?;
        let source = current.as_deref().unwrap_or(&self.scene);
        let scale = 1000.0 / crate::export::unit_mm(&scene.units).get();
        for (i, &j) in chosen.iter().enumerate() {
            let (label, mesh) = &scene.parts[j];
            let (index, _) = self
                .nodes
                .iter()
                .find(|(_, n)| n == label)
                .ok_or("missing FBX shape owner")?;
            let node = &source.nodes[*index];
            let src = node.mesh.as_ref().ok_or("missing FBX shape mesh")?;
            let base: &Mesh = if takes[i].poses.is_empty() {
                mesh
            } else {
                &takes[i].rest
            };
            for c in src.blend_deformers.iter().flat_map(|d| d.channels.iter()) {
                if !self.sliders.contains(&c.element.typed_id) {
                    continue;
                }
                let name = c.element.name.as_ref();
                if name.is_empty() || !c.weight.is_finite() {
                    return Err(format!("{label}: invalid blend shape name or weight"));
                }
                let targets = self.sample(&Sample {
                    part: label,
                    shape: name,
                    weight: 1.0,
                    scale,
                    ..Default::default()
                })?;
                let target = &targets[0].1;
                if !crate::fbx_shape::matches_mesh(base, target) {
                    return Err("incompatible FBX shape topology".into());
                }
                let before = rec.limit;
                rec.shapes[i].capture(base, target, name.to_string(), false, &mut rec.limit)?;
                if rec.limit != before {
                    rec.shapes[i].set_initial(rl(c.weight * 100.0));
                }
            }
        }
        Ok(())
    }
}

fn identity(m: &fb::Matrix) -> bool {
    [
        m.m00 - 1.0,
        m.m11 - 1.0,
        m.m22 - 1.0,
        m.m01,
        m.m02,
        m.m03,
        m.m10,
        m.m12,
        m.m13,
        m.m20,
        m.m21,
        m.m23,
    ]
    .iter()
    .all(|v| v.abs() < 1e-5)
}

fn geometry(
    src: &fb::Mesh,
    node: &fb::Node,
    matrix: &fb::Matrix,
    verts: Vec<fb::Vec3>,
    scale: f64,
) -> Result<BoxMesh> {
    let mut mesh = Mesh::new();
    for v in verts {
        mesh.verts
            .push(point(fb::transform_position(matrix, v), scale)?);
    }
    let flipped = fb::matrix_determinant(matrix) < 0.0;
    let mut corners = Vec::new();
    let mut uvs = Vec::new();
    for &face in &src.faces {
        if face.num_indices < 3 {
            continue;
        }
        let count = fb::triangulate_face_vec(&mut corners, src, face) as usize;
        for tri in corners[..count * 3].chunks_exact(3) {
            let mut ids = [tri[0] as usize, tri[1] as usize, tri[2] as usize];
            if flipped {
                ids.swap(1, 2);
            }
            let [a, b, c] = ids.map(|i| src.vertex_indices[i]);
            mesh.tri(a, b, c);
            if src.vertex_uv.exists {
                for v in [a, b, c] {
                    uvs.push(mesh.verts[v as usize]);
                }
                for i in ids {
                    let uv = src.vertex_uv[i];
                    if !uv.x.is_finite() || !uv.y.is_finite() {
                        return Err("non-finite UV".into());
                    }
                    uvs.push(vf(uv.x, uv.y, 1.0));
                }
            }
        }
    }
    mesh.mat.set(None, uvs);
    if let Some(material) = node.materials.first() {
        let pbr = &material.pbr;
        mesh.mat.name = material.element.name.to_string();
        if pbr.base_color.has_value {
            let c = pbr.base_color.value_vec4;
            mesh.mat.color = vf(c.x, c.y, c.z);
        }
        if pbr.roughness.has_value {
            mesh.mat.roughness = rl(pbr.roughness.value_vec4.x);
        }
        if pbr.metalness.has_value {
            mesh.mat.metallic = rl(pbr.metalness.value_vec4.x);
        }
        if pbr.opacity.has_value {
            mesh.mat.alpha = rl(pbr.opacity.value_vec4.x);
        }
    }
    Ok(mesh)
}
