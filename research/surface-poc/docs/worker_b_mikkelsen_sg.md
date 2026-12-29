# Worker B — Surface Gradient & Normal Mapping (Morten Mikkelsen Framework)

**Scope:** Standalone Slang PoC for Aethera procedural material surfaces (`Metal` macOS + `D3D12`/Vulkan Windows). Zero external textures, zero edits to production `src/`.

**Files:**
- [`research/surface-poc/surface_gradient.slang`](../surface_gradient.slang)
- [`research/surface-poc/test_worker_b_sg.py`](../test_worker_b_sg.py)

---

## 1. Exported Slang API (`module surface_gradient`)

| Symbol | Signature | Purpose |
| --- | --- | --- |
| `sg_safe_normalize` | `float3 sg_safe_normalize(float3 v, float3 fallback)` | NaN/zero-safe normalization |
| `sg_make_transform` | `SGTransform sg_make_transform(float3x3 model_to_world, float3 world_origin)` | Exact $M^{-1}$, $M^{-T}$, and $\operatorname{sign}(\det M)$ |
| `sg_from_3d_grad` | `float3 sg_from_3d_grad(float3 N, float3 grad_3d)` | Projects 3D height gradient onto tangent plane $T_p S$ |
| `sg_from_height_derivs` | `float3 sg_from_height_derivs(float3 N, float3 dPdx, float3 dPdy, float dhdx, float dhdy)` | Parametric/screen-space chain-rule surface gradient |
| `sg_from_tangent_normal` | `float3 sg_from_tangent_normal(float3 N, float3 T, float3 B, float3 ts_normal)` | Converts tangent-space normal map sample to surface gradient |
| `sg_combine2` / `sg_combine3` | `float3 sg_combine2(float3 sg_a, float w_a, float3 sg_b, float w_b)` | Linear additive composition of multiple detail layers |
| `sg_blend_lerp` | `float3 sg_blend_lerp(float3 sg_a, float3 sg_b, float t)` | Material mask interpolation in gradient space |
| `sg_triplanar_weights` | `float3 sg_triplanar_weights(float3 N, float sharpness)` | $C^{k-1}$ partition-of-unity blend weights |
| `sg_from_triplanar_derivs` | `float3 sg_from_triplanar_derivs(float3 N, float2 d_yz, float2 d_zx, float2 d_xy, float sharpness)` | Seam-free triplanar gradient combiner from 2D derivatives |
| `sg_from_triplanar` | `float3 sg_from_triplanar(float3 p, float3 N, float freq, float sharpness)` | Self-contained procedural triplanar surface gradient |
| `sg_from_biplanar` | `float3 sg_from_biplanar(float3 p, float3 N, float freq, float sharpness)` | Top-2 axis continuous biplanar surface gradient (33% cheaper) |
| `sg_resolve_normal` | `float3 sg_resolve_normal(float3 N_geo, float3 V, float3 surf_grad, float scale)` | Resolves unit normal with guaranteed $N\cdot N_g \ge 0.25$ and $N\cdot V \ge 0.05$ |
| `sg_transform_normal_to_world` | `float3 sg_transform_normal_to_world(SGTransform xf, float3 N_obj)` | Orientation-preserving $M^{-T}$ normal transform |
| `sg_transform_grad_to_world` | `float3 sg_transform_grad_to_world(SGTransform xf, float3 N_obj, float3 sg_obj)` | Non-uniform scale + mirror covector gradient transform |
| `sg_toksvig_roughness` | `float sg_toksvig_roughness(float base_roughness, float avg_normal_len)` | Toksvig (2005) filtered normal-length variance to GGX roughness |
| `sg_kaplanyan_specular_aa` | `float sg_kaplanyan_specular_aa(float base_roughness, float3 dNdx, float3 dNdy, float variance_scale, float threshold)` | Tokuyoshi/Kaplanyan (2019) screen-space Specular AA |
| `sg_analytic_specular_aa` | `float sg_analytic_specular_aa(float base_roughness, float3 surf_grad, float filter_width, float freq, float strength)` | Derivative-free compute/raytracing Specular AA |
| `sg_eval_space` | `SGResolveResult sg_eval_space(...)` | Unified object-space vs world-space evaluation helper |

---

## 2. Mathematical Derivation

### 2.1 Surface Gradient & Tangent-Plane Projection
For a smooth surface $S$ with unit geometric normal $N$ and a displaced surface $p' = p + h(p) N$, Mikkelsen (2020) defines the **surface gradient** $\nabla_S h \in T_p S$ as the orthogonal projection of the ambient 3D gradient $\nabla h \in \mathbb{R}^3$ onto the tangent plane:

$$\nabla_S h = \nabla h - (\nabla h \cdot N)\,N.$$

The perturbed shading normal is then:

$$N' = \frac{N - s\,\nabla_S h}{\|N - s\,\nabla_S h\|}.$$

Because $\nabla_S h \in T_p S$ lives in a linear vector space, composing $K$ independent height layers $h = \sum_{k=1}^K w_k h_k$ is exact linear addition **before** a single resolve:

$$\nabla_S h = \sum_{k=1}^K w_k\,\nabla_S h_k.$$

This eliminates the order dependence, energy bias, and renormalization drift of sequential tangent-space normal blending (RNM / UDN / Whiteout).

### 2.2 Seam-Free Triplanar & Biplanar Formulation
Given three planar 2D height fields $h_x(y, z)$, $h_y(z, x)$, $h_z(x, y)$ with partial derivatives in **ambient coordinate axes** (no `sign(N_i)` UV flips):

$$g_x = (0, \partial_y h_x, \partial_z h_x), \quad g_y = (\partial_x h_y, 0, \partial_z h_y), \quad g_z = (\partial_x h_z, \partial_y h_z, 0).$$

With smooth partition-of-unity weights $w_i = |N_i|^k / \sum_j |N_j|^k$ ($k \ge 1$):

$$\nabla_S h = \operatorname{proj}_N\!\left(w_x g_x + w_y g_y + w_z g_z\right).$$

Because neither $g_i$ nor $w_i$ has a sign discontinuity at $N_i = 0$ and the projection uses only $N$ (no tangent frame $T, B$), there are zero UV seams, zero hairy-ball poles, and $C^{k-1}$ continuity across every octant boundary.

For **biplanar** evaluation, we select the major ($a_{\text{ma}}$) and median ($a_{\text{me}}$) axes of $|N|$ and subtract the minor floor $a_{\text{mi}}$ before raising to $k$:

$$w_0 \propto (a_{\text{ma}} - a_{\text{mi}})^k, \qquad w_1 \propto (a_{\text{me}} - a_{\text{mi}})^k.$$

As $a_{\text{me}} \to a_{\text{mi}}$, $w_1 \to 0$ smoothly, preventing any seam when the second and third axes swap roles.

### 2.3 Mirrored & Non-Uniformly Scaled Transforms
For an affine transform $p_w = M p_o + t$ with invertible $M \in \mathbb{R}^{3\times 3}$:

1. **True Inverse-Transpose ($M^{-T}$):**
   $$M^{-T} = \frac{\operatorname{cof}(M)}{\det(M)}.$$
   Dividing by signed $\det(M)$ (rather than using raw $\operatorname{cof}(M)$) preserves outward geometric normal orientation even for mirrored transforms ($\det(M) < 0$, e.g. $\operatorname{diag}(-1, 1, 1)$):
   $$N_w = \frac{M^{-T} N_o}{\|M^{-T} N_o\|}.$$

2. **Metric Gradient Scaling:**
   Under $p_o' = p_o + h_o N_o$, the displaced normal in object space is proportional to $N_o - \nabla_S h_o$. Transforming by $M^{-T}$:
   $$M^{-T}(N_o - \nabla_S h_o) = \|M^{-T} N_o\|\,N_w - M^{-T}\nabla_S h_o.$$
   Dividing by $\|M^{-T} N_o\|$ and projecting onto $T_{p_w} S_w$ yields the metric-scaled world-space surface gradient:
   $$\nabla_{S_w} h_w = \operatorname{proj}_{N_w}\!\left(\frac{M^{-T}\,\nabla_{S_o} h_o}{\|M^{-T} N_o\|}\right).$$
   For axis-aligned faces under $M = \operatorname{diag}(1, 3, 0.5)$, this matches the exact deformed geometric surface normal to machine precision (`< 1e-5`), and remains linear in $\nabla_{S_o} h_o$ so multi-layer additivity is preserved.

### 2.4 Guaranteed Anti-Inversion & Zero Black Acne (`sg_resolve_normal`)
Let $g = s\,\nabla_S h$ with $g \perp N_g$.

1. **Hemisphere Guard ($N \cdot N_g \ge 0.25$):**
   Since $N \cdot N_g = (1 + \|g\|^2)^{-1/2}$, clamping $\|g\| \le \sqrt{1 - c_{\min}^2}/c_{\min} \approx 3.865$ (with $c_{\min} = 0.2505$ fp32 safety margin) guarantees $N \cdot N_g \ge 0.25$ ($\le 75.5^\circ$ tilt) while leaving all physically plausible slopes unmodified.

2. **Grazing View Guard ($N \cdot V \ge 0.05$):**
   Let $a = N_g \cdot V$, $b = g \cdot V$, $m = \|g\|$, $c = 0.0505$.
   - When $a \ge c$ and $N(1) \cdot V < c$, we attenuate $g \mapsto t g$ ($t \in [0, 1]$) by solving $N(t) \cdot V = c$ analytically via the cancellation-free Citardauq root:
     $$t^* = \frac{a^2 - c^2}{a b + c\sqrt{b^2 + m^2(a^2 - c^2)}}.$$
     Because $t^* \in [0, 1]$, $\|t^* g\| \le \|g\| \le g_{\max}$, so **both** $N \cdot N_g \ge 0.25$ and $N \cdot V \ge 0.05$ hold simultaneously.
   - When $0 \le a < c$ (geometric normal itself is at extreme grazing), $N_g$ is rotated minimally toward $V_\perp$ in the $(N_g, V)$ plane, clamped to $\arccos(c_{\min})$, fading bump to zero to eliminate grazing black acne.

### 2.5 Specular Anti-Aliasing (Toksvig & Kaplanyan)
- **Toksvig (2005):** From filtered normal length $\bar{L} \in (0, 1]$, $\sigma_T^2 = (1-\bar{L})/\bar{L}$ maps to GGX $\alpha_{\text{aa}}^2 = \operatorname{clamp}(\alpha^2 + 2\sigma_T^2, \alpha^2, 1)$, $r_{\text{aa}} = \alpha_{\text{aa}}^{1/2}$.
- **Kaplanyan/Tokuyoshi (2019):** Screen-space derivative variance $v = k (\|\partial_x N\|^2 + \|\partial_y N\|^2)$ inflates $\alpha_{\text{aa}}^2 = \operatorname{clamp}(\alpha^2 + \min(2v, \tau), \alpha^2, 1)$.
- **Analytic Gradient Variance:** For compute/raytracing without `ddx/ddy`, Nyquist ratio $\operatorname{smoothstep}(0.25, 1.5, w_{\text{filter}} \cdot f)$ scales $\|\nabla_S h\|^2$ into $\alpha_{\text{aa}}^2$.

---

## 3. Failure-Mode Analysis

| Failure Mode | Root Cause in Naive Pipelines | Mitigation in `surface_gradient.slang` |
| --- | --- | --- |
| **Mirrored normal inversion** | Using raw cofactor $\operatorname{cof}(M)$ without dividing by $\det(M)$ flips normals inward when $\det(M) < 0$. | `sg_make_transform` divides by signed $\det(M)$ and records `det_sign`. |
| **Non-uniform scale slope distortion** | Transforming $\nabla_S h$ by $M^{-T}$ without $1/\|M^{-T} N_o\|$ ignores height scaling along $N_w$ (off by $2\times$ on $z=0.5$ scale). | `sg_transform_grad_to_world` divides by $\|M^{-T} N_o\|$ before projecting onto $T_{p_w} S_w$. |
| **Grazing black acne / NaN** | Strong bump tilts $N$ behind $V$ ($N\cdot V \le 0$), causing black pixels or negative Fresnel/G1 terms in GGX. | Closed-form $t^*$ attenuation guarantees $N\cdot N_g \ge 0.25$ and $N\cdot V \ge 0.05$; NaN/Inf sanitized. |
| **Triplanar UV-sign seam** | Flipping UV sign via `sign(N.x)` creates a jump discontinuity across $N_x = 0$. | Derivatives are evaluated directly in ambient axes $(y,z), (z,x), (x,y)$ with $C^{k-1}$ weights. |
| **Order-dependent detail blending** | Sequential normal-map re-perturbation breaks commutativity and flattens stacked micro-detail. | All layers sum linearly in $T_p S$ (`sg_combine2`/`sg_combine3`) before a single `sg_resolve_normal`. |
| **Sub-pixel specular fireflies** | Unfiltered high-frequency gradients alias into single-pixel GGX spikes. | `sg_toksvig_roughness`, `sg_kaplanyan_specular_aa`, and `sg_analytic_specular_aa` inflate GGX roughness monotonically. |

---

## 4. Verification Results

Executed `python3 research/surface-poc/test_worker_b_sg.py`:

- **Slang -> Metal MSL (`slangc -target metal`):** PASS (17,999 bytes)
- **Apple Metal Frontend (`xcrun -sdk macosx metal -c` -> `.air`):** PASS (21,744 bytes)
- **Slang -> Vulkan SPIR-V (`slangc -target spirv`):** PASS (26,196 bytes, valid magic `0x07230203`)
- **Slang -> D3D12 HLSL (`slangc -target hlsl -profile cs_6_0`):** PASS (16,339 bytes; DXIL automatically enabled on hosts with DXC)
- **Projection & Linear Composition:** PASS (200 normals, orthogonality & linearity `< 1e-6`)
- **Mirrored Transforms (`mirror_x`, `mirror_xyz`, `rot_mirror_x`):** PASS (outward orientation preserved, displaced surface parity `< 1e-5`)
- **Non-Uniform Scale `(1, 3, 0.5)` (+ rotated + mirrored):** PASS (exact axis-aligned parity `< 1e-5`, oblique `< 0.025`)
- **Grazing Anti-Inversion & NaN Safety:** PASS (385 grazing/extreme + 4 NaN/Inf stress cases; 0 black acne, 0 NaN)
- **Triplanar & Biplanar Seam Continuity:** PASS (6 boundary crossings across $N_i=0$ and axis swaps)
- **Specular AA (Toksvig / Kaplanyan / Analytic):** PASS (monotonic, bounded in $[r_0, 1]$)
- **Exported Signatures:** PASS (all 18 public Slang symbols verified)

---

## 5. License Audit

All algorithms and code in this deliverable comply with the repository's **100% MIT / Apache-2.0 / CC0-1.0 / Public-Domain** license boundary (zero SMPL/SMPL-X, zero copyleft, zero external textures):

| Component | Author / Reference | License |
| --- | --- | --- |
| Surface Gradient-Based Bump Mapping Framework | Morten S. Mikkelsen, *JCGT* Vol. 9, No. 3 (2020); Unity SRP Core `SurfaceGradient.hlsl` | Public-domain mathematics / MIT (Unity SRP Core) |
| Triplanar & Biplanar Surface Gradients | Mikkelsen (2020) Sec. 4; Inigo Quilez Biplanar Mapping | Public-domain mathematics / MIT |
| Toksvig Specular Anti-Aliasing | Michael Toksvig, *JGT* Vol. 10, No. 3 (2005) | Public-domain mathematics |
| Kaplanyan / Tokuyoshi Geometric Specular AA | Yusuke Tokuyoshi & Anton Kaplanyan, *I3D* (2019) / *JCGT* (2021); Filament / Unity HDRP | Apache-2.0 (Filament) / MIT (Unity HDRP) |
| `surface_gradient.slang` & `test_worker_b_sg.py` | Clean-room implementation for Aethera / Bob | MIT |
