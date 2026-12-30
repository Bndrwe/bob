// Bob Procedural Biome Generation — Onda 4: C++23 BiomeRecipe (256B) + ContactStamp (48B) ABI
// Data-only presets (BIOME_FOREST_TRAIL & BIOME_ALPINE_RIDGE): switching biomes changes ZERO shader code.
// License: MIT / Apache-2.0.
#pragma once

#include <cmath>
#include <cstdint>
#include <simd/simd.h>
#include <string>

static constexpr uint32_t kBMatCobblestone = 0u;
static constexpr uint32_t kBMatDirtGravel  = 1u;
static constexpr uint32_t kBMatMoss        = 2u;
static constexpr uint32_t kBMatForestFloor = 3u;
static constexpr uint32_t kBMatGranite     = 4u;
static constexpr uint32_t kBMatAlpineSnow  = 5u;

static constexpr uint32_t kSoleNone       = 0u;
static constexpr uint32_t kSoleBootLugged = 1u;
static constexpr uint32_t kSoleHorseshoe  = 2u;
static constexpr uint32_t kSoleWagonWheel = 3u;
static constexpr uint32_t kSoleAvianClaw  = 4u;

static constexpr uint32_t kMaxContactStamps = 32u;

// Canonical 256-byte GPU BiomeRecipe (1:1 ABI match with biome_recipe.slang).
struct BiomeRecipe {
    simd::uint4  slot_mat_ids;        // [0]  x=slot0, y=slot1, z=slot2, w=slot3
    simd::float4 slot_fertility;      // [1]  soil_fertility per slot [0..3]
    simd::float4 slot_crevice_growth; // [2]  crevice_growth per slot [0..3]
    simd::float4 terrain_cover_rules; // [3]  x=cover_ny_min, y=cover_ny_max, z=ridge_relief_scale, w=cover_strength
    simd::float4 eco_env_rules;       // [4]  x=moisture_bias, y=sun_canopy_min, z=path_flagstone_blend, w=deform_plasticity
    simd::float4 grass_root_col_dens; // [5]  rgb=grass root color, w=grass_density_scale
    simd::float4 grass_tip_col_dry;   // [6]  rgb=grass tip color,  w=grass_dry_ratio
    simd::float4 grass_dry_col_hmin;  // [7]  rgb=dry stalk color,  w=grass_height_min_m
    simd::float4 grass_far_col_hmax;  // [8]  rgb=far canopy color, w=grass_height_max_m
    simd::float4 prop_weights_0_3;    // [9]  x=fern, y=clover, z=mushroom, w=wildflower
    simd::float4 prop_weights_4_7;    // [10] x=twig, y=pebble, z=fallen_log, w=boulder
    simd::float4 prop_scales_0_3;     // [11] x=fern, y=clover, z=mushroom, w=wildflower
    simd::float4 prop_scales_4_7;     // [12] x=twig, y=pebble, z=fallen_log, w=boulder
    simd::float4 sun_col_intensity;   // [13] rgb=sun color,        w=sun_intensity
    simd::float4 fog_col_density;     // [14] rgb=fog/horizon tint, w=fog_density
    simd::float4 particle_col_snow;   // [15] rgb=loose particle,   w=top_cover_snow_factor (0=moss/mud, 1=snow)
};
static_assert(sizeof(BiomeRecipe) == 256, "BiomeRecipe GPU ABI must be <= 256 bytes (exact 256B)");

// Canonical 48-byte ContactStamp (1:1 ABI match with mat_pipe/deform_stamp.slang).
struct ContactStamp {
    float    world_pos[3];      // world-space XZ center (meters)
    uint32_t sole_type;         // 0=gust/none, 1=boot_lugged, 2=horseshoe, 3=wagon, 4=avian
    float    mass_kg;           // applied load (kg)
    float    contact_area_cm2;  // contact footprint area (cm^2)
    float    impact_factor;     // 1.0 standing, 1.35 walking, 2.2 running
    float    heading;           // yaw angle (radians)
    float    age_s;             // elapsed seconds since contact
    float    _pad0;
    float    _pad1;
    float    _pad2;
};
static_assert(sizeof(ContactStamp) == 48, "ContactStamp GPU ABI must be exactly 48 bytes");

// Preset #1: BIOME_FOREST_TRAIL (Medieval Forest Cobblestone Trail — 100% parity with Onda 3C)
static inline BiomeRecipe make_forest_recipe() {
    BiomeRecipe r = {};
    r.slot_mat_ids        = simd::make_uint4(kBMatCobblestone, kBMatDirtGravel, kBMatMoss, kBMatForestFloor);
    r.slot_fertility      = simd::make_float4(0.00f, 0.66f, 0.94f, 0.88f);
    r.slot_crevice_growth = simd::make_float4(0.00f, 0.84f, 0.98f, 0.76f);
    r.terrain_cover_rules = simd::make_float4(0.62f, 0.85f, 1.00f, 0.88f);
    r.eco_env_rules       = simd::make_float4(0.55f, 0.16f, 1.00f, 0.72f);
    r.grass_root_col_dens = simd::make_float4(0.015f, 0.040f, 0.009f, 1.00f);
    r.grass_tip_col_dry   = simd::make_float4(0.052f, 0.102f, 0.016f, 0.13f);
    r.grass_dry_col_hmin  = simd::make_float4(0.240f, 0.175f, 0.048f, 0.12f);
    r.grass_far_col_hmax  = simd::make_float4(0.036f, 0.072f, 0.015f, 0.34f);
    r.prop_weights_0_3    = simd::make_float4(1.00f, 1.00f, 1.00f, 1.00f);
    r.prop_weights_4_7    = simd::make_float4(1.00f, 1.00f, 1.00f, 1.00f);
    r.prop_scales_0_3     = simd::make_float4(1.00f, 1.00f, 1.00f, 1.00f);
    r.prop_scales_4_7     = simd::make_float4(1.00f, 1.00f, 1.00f, 1.00f);
    r.sun_col_intensity   = simd::make_float4(1.00f, 0.70f, 0.36f, 7.80f);
    r.fog_col_density     = simd::make_float4(0.16f, 0.20f, 0.26f, 0.0068f);
    r.particle_col_snow   = simd::make_float4(0.140f, 0.068f, 0.020f, 0.00f);
    return r;
}

// Preset #2: BIOME_ALPINE_RIDGE (Granite Cliffs + Snow on N.y > 0.65 + Gravel Trail + Dry Alpine Tufts)
static inline BiomeRecipe make_alpine_recipe() {
    BiomeRecipe r = {};
    r.slot_mat_ids        = simd::make_uint4(kBMatGranite, kBMatDirtGravel, kBMatAlpineSnow, kBMatGranite);
    r.slot_fertility      = simd::make_float4(0.00f, 0.88f, 0.00f, 0.00f); // 0 grass on bare rock or deep snow!
    r.slot_crevice_growth = simd::make_float4(0.00f, 0.70f, 0.00f, 0.00f);
    r.terrain_cover_rules = simd::make_float4(0.65f, 0.84f, 1.52f, 0.94f); // snow strictly on N.y > 0.65
    r.eco_env_rules       = simd::make_float4(0.36f, 0.78f, 0.00f, 0.94f); // open alpine sky, gravel trail, deep snow indent
    r.grass_root_col_dens = simd::make_float4(0.068f, 0.056f, 0.024f, 1.00f);
    r.grass_tip_col_dry   = simd::make_float4(0.210f, 0.158f, 0.056f, 0.84f); // golden-alpine dry tufts
    r.grass_dry_col_hmin  = simd::make_float4(0.295f, 0.222f, 0.090f, 0.085f);
    r.grass_far_col_hmax  = simd::make_float4(0.165f, 0.138f, 0.080f, 0.25f);
    // Data-driven species control: 0 ferns, 0 clover, 0 mushrooms; rare alpine flowers; high boulders & pebbles + sparse dry logs
    r.prop_weights_0_3    = simd::make_float4(0.00f, 0.00f, 0.00f, 0.72f);
    r.prop_weights_4_7    = simd::make_float4(0.75f, 1.85f, 0.55f, 2.00f);
    r.prop_scales_0_3     = simd::make_float4(0.00f, 0.00f, 0.00f, 0.90f);
    r.prop_scales_4_7     = simd::make_float4(0.95f, 1.18f, 0.95f, 1.25f);
    r.sun_col_intensity   = simd::make_float4(1.00f, 0.94f, 0.86f, 8.20f); // crisp high-altitude daylight
    r.fog_col_density     = simd::make_float4(0.32f, 0.42f, 0.56f, 0.0040f);
    r.particle_col_snow   = simd::make_float4(0.155f, 0.118f, 0.068f, 1.00f); // dry alpine debris + snow top-coat
    return r;
}

static inline BiomeRecipe make_biome_recipe(const std::string& biome_name) {
    return (biome_name == "alpine") ? make_alpine_recipe() : make_forest_recipe();
}

static inline float recipe_approx_trail_x(float z) {
    return 0.65f * std::sin(z * 0.25f + 0.30f) + 0.26f * std::sin(z * 0.56f - 0.90f);
}

// Populates unified 48B ContactStamp buffer feeding ground deformation, foliage bend, and loose particle wake.
static inline uint32_t build_contact_stamps(simd::float3 player_pos, float side_offset, ContactStamp* out) {
    for (uint32_t i = 0; i < kMaxContactStamps; ++i) out[i] = {};
    float px = player_pos.x + side_offset, py = player_pos.y, pz = player_pos.z;
    // 0: active player boot step (heavy hiker 95 kg, walking impact 1.45)
    out[0] = { { px, py, pz }, kSoleBootLugged, 95.0f, 220.0f, 1.45f, 0.08f, 0.0f, 0.0f, 0.0f, 0.0f };
    // 1..5: persistent footstep trail behind player (left/right alternating boots along trail & snow/mud shoulder)
    const float dzs[5]  = { 0.58f, 1.18f, 1.80f, 2.42f, 3.05f };
    const float dxs[5]  = { -0.20f, 0.18f, -0.19f, 0.17f, -0.18f };
    const float ages[5] = { 0.18f, 0.55f, 1.05f, 1.65f, 2.30f };
    const float yaws[5] = { -0.09f, 0.11f, -0.08f, 0.10f, -0.07f };
    for (int i = 0; i < 5; ++i) {
        float sz = pz + dzs[i];
        float sx = recipe_approx_trail_x(sz) + side_offset + dxs[i];
        out[1 + i] = { { sx, py, sz }, kSoleBootLugged, 95.0f, 220.0f, 1.40f, yaws[i], ages[i], 0.0f, 0.0f, 0.0f };
    }
    // 6: active wind gust (SOLE_NONE -> bends foliage + wakes loose leaves/debris, zero boot indent in ground)
    out[6] = { { px - 0.35f, py, pz - 0.85f }, kSoleNone, 110.0f, 1800.0f, 1.35f, -0.65f, 0.0f, 0.0f, 0.0f, 0.0f };
    return 7u;
}
