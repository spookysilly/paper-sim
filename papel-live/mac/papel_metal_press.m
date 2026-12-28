// Real-time 60-120 FPS Physical Print Press Metal Post-Pass for Blood pkg/ui.
// Hooks `blood_mac_set_post_pass` so every live interactive UI frame passes through
// a physical print pipeline (Letterpress, Risograph, CMYK Offset, Xerox 1982, Thermal)
// composited onto a pre-baked `papel` paper substrate texture in < 0.5 ms on Apple Silicon.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef void (*UiMetalPostPassFn)(
    void *ctx,
    void *mtl_device,
    void *mtl_cmd_buf,
    void *mtl_target_tex,
    uint32_t w_pt,
    uint32_t h_pt,
    float scale
);

extern void blood_mac_set_post_pass(uint64_t host, UiMetalPostPassFn fn, void *ctx);

typedef struct PapelPressUniforms {
    uint32_t mode;          // 0=Digital, 1=Letterpress, 2=Risograph, 3=CMYK, 4=Xerox, 5=Thermal
    float split_x;          // 0.0 = full printed UI; 0..1 = digital left / printed right wipe
    float lpi;              // halftone / screen ruling (LPI)
    float dot_gain;         // halftone dot gain / ink spread
    float misreg_px;        // plate/drum misregistration in physical pixels
    float deboss;           // letterpress deboss depth
    float light_angle_rad;  // raking light angle in radians
    float grain;            // ink grain / paper tooth interaction
    float contrast;         // Xerox / thermal tonal crush
    float speckle;          // Xerox electrostatic speckle & streaks
    float paper_strength;   // paper texture visibility multiplier
    float vignette;         // scanner/edge lighting falloff
    float ink1_r, ink1_g, ink1_b;
    float ink2_r, ink2_g, ink2_b;
    float dpi;              // virtual print DPI for dot/relief physical sizing
    float time_s;           // elapsed seconds
    float scale;            // Retina backing scale (set on render thread)
    uint32_t tex_w;         // target pixel width (set on render thread)
    uint32_t tex_h;         // target pixel height (set on render thread)
    float pad0;
} PapelPressUniforms;

_Static_assert(sizeof(PapelPressUniforms) == 96, "PapelPressUniforms ABI size mismatch");

static NSString *const kPapelPressMSL =
@"#include <metal_stdlib>\n"
"using namespace metal;\n"
"\n"
"struct PressUniforms {\n"
"    uint  mode;\n"
"    float split_x;\n"
"    float lpi;\n"
"    float dot_gain;\n"
"    float misreg_px;\n"
"    float deboss;\n"
"    float light_angle_rad;\n"
"    float grain;\n"
"    float contrast;\n"
"    float speckle;\n"
"    float paper_strength;\n"
"    float vignette;\n"
"    float ink1_r; float ink1_g; float ink1_b;\n"
"    float ink2_r; float ink2_g; float ink2_b;\n"
"    float dpi;\n"
"    float time_s;\n"
"    float scale;\n"
"    uint  tex_w;\n"
"    uint  tex_h;\n"
"    float pad0;\n"
"};\n"
"\n"
"struct VSOut {\n"
"    float4 pos [[position]];\n"
"    float2 uv;\n"
"};\n"
"\n"
"vertex VSOut papel_press_vs(uint vid [[vertex_id]]) {\n"
"    float2 pos[3] = {\n"
"        float2(-1.0, -1.0),\n"
"        float2( 3.0, -1.0),\n"
"        float2(-1.0,  3.0)\n"
"    };\n"
"    VSOut out;\n"
"    out.pos = float4(pos[vid], 0.0, 1.0);\n"
"    out.uv = float2(pos[vid].x * 0.5 + 0.5, 0.5 - pos[vid].y * 0.5);\n"
"    return out;\n"
"}\n"
"\n"
"static inline float luma(float3 c) {\n"
"    return dot(c, float3(0.2126, 0.7152, 0.0722));\n"
"}\n"
"\n"
"static inline float3 srgb_to_lin_approx(float3 c) {\n"
"    float3 lo = c / 12.92;\n"
"    float3 hi = pow(max((c + 0.055) / 1.055, float3(0.0)), float3(2.4));\n"
"    return select(hi, lo, c <= float3(0.04045));\n"
"}\n"
"\n"
"static inline float3 lin_to_srgb_approx(float3 c) {\n"
"    c = clamp(c, float3(0.0), float3(1.0));\n"
"    float3 lo = c * 12.92;\n"
"    float3 hi = 1.055 * pow(max(c, float3(1e-6)), float3(1.0 / 2.4)) - 0.055;\n"
"    return select(hi, lo, c <= float3(0.0031308));\n"
"}\n"
"\n"
"static inline float hash21(float2 p) {\n"
"    p = fract(p * float2(123.34, 456.21));\n"
"    p += dot(p, p + 45.32);\n"
"    return fract(p.x * p.y);\n"
"}\n"
"\n"
"// Ink impression coverage from linear UI color (used by Letterpress & Sobel deboss)\n"
"static inline float letterpress_cov(float3 lin_rgb) {\n"
"    float3 s = lin_to_srgb_approx(lin_rgb);\n"
"    float lum = luma(s);\n"
"    float sat = max(s.r, max(s.g, s.b)) - min(s.r, min(s.g, s.b));\n"
"    float cov = clamp((0.975 - lum) / 0.935, 0.0, 1.0);\n"
"    return max(cov, smoothstep(0.08, 0.42, sat) * 0.90);\n"
"}\n"
"\n"
"// Per-plate CMYK separation with neutral-keyline protection (eliminates CMY halos on black/gray text)\n"
"static inline float4 cmyk_sep_srgb(float3 s) {\n"
"    float mx = max(s.r, max(s.g, s.b));\n"
"    float mn = min(s.r, min(s.g, s.b));\n"
"    float sat = mx - mn;\n"
"    float k_raw = 1.0 - mx;\n"
"    float is_neutral = 1.0 - smoothstep(0.06, 0.16, sat);\n"
"    float key_w = is_neutral * smoothstep(0.18, 0.48, k_raw);\n"
"    float k_ucr = k_raw * 0.72;\n"
"    float denom = max(1.0 - k_ucr, 0.08);\n"
"    float c = clamp((1.0 - s.r - k_ucr) / denom, 0.0, 1.0) * (1.0 - key_w * 0.96);\n"
"    float m = clamp((1.0 - s.g - k_ucr) / denom, 0.0, 1.0) * (1.0 - key_w * 0.96);\n"
"    float y = clamp((1.0 - s.b - k_ucr) / denom, 0.0, 1.0) * (1.0 - key_w * 0.96);\n"
"    // Keep bright warm yellows clean (reduce muddy K on gold/yellow fills)\n"
"    float yellow_clean = smoothstep(0.25, 0.65, y) * (1.0 - smoothstep(0.10, 0.35, c));\n"
"    float k_out = mix(k_raw, k_raw * 0.35, yellow_clean * (1.0 - key_w));\n"
"    return float4(c, m, y, k_out);\n"
"}\n"
"\n"
"// Rotated halftone spot function (round/elliptical dot screen)\n"
"static inline float halftone_dot(float2 px, float angle_deg, float period_px, float cov, float dot_gain, float grain_n) {\n"
"    if (cov <= 0.002) return 0.0;\n"
"    if (cov >= 0.992) return 1.0;\n"
"    float c = clamp(cov + dot_gain * cov * (1.0 - cov) * 1.35, 0.0, 1.0);\n"
"    float rad = angle_deg * 0.0174532925;\n"
"    float ca = cos(rad);\n"
"    float sa = sin(rad);\n"
"    float2 rot = float2(px.x * ca + px.y * sa, -px.x * sa + px.y * ca) / max(period_px, 2.0);\n"
"    float2 cell = fract(rot) - 0.5;\n"
"    float d = length(float2(cell.x * 0.94, cell.y * 1.06)) * 1.41421356;\n"
"    float radius = sqrt(c) * 1.03 + grain_n * 0.04;\n"
"    float aa = max(0.08, 1.10 / max(period_px, 2.0));\n"
"    return smoothstep(d - aa, d + aa, radius);\n"
"}\n"
"\n"
"// 4x4 Bayer matrix threshold in [0..1]\n"
"static inline float bayer4(uint2 p) {\n"
"    const uint m[16] = {\n"
"         0,  8,  2, 10,\n"
"        12,  4, 14,  6,\n"
"         3, 11,  1,  9,\n"
"        15,  7, 13,  5\n"
"    };\n"
"    return (float(m[((p.y & 3u) << 2u) | (p.x & 3u)]) + 0.5) / 16.0;\n"
"}\n"
"\n"
"// Murray-Davies / Beer-Lambert ink transmittance onto linear paper reflectance\n"
"static inline float3 apply_ink_lin(float3 paper, float3 ink_lin, float cov, float density) {\n"
"    float3 t = pow(clamp(ink_lin, float3(0.012), float3(0.995)), float3(density));\n"
"    return paper * (1.0 - cov * (1.0 - t));\n"
"}\n"
"\n"
"fragment float4 papel_press_fs(\n"
"    VSOut in [[stage_in]],\n"
"    texture2d<float, access::sample> ui_tex    [[texture(0)]],\n"
"    texture2d<float, access::sample> paper_tex [[texture(1)]],\n"
"    texture2d<float, access::sample> grain_tex [[texture(2)]],\n"
"    constant PressUniforms &u                  [[buffer(0)]]\n"
") {\n"
"    constexpr sampler s_lin(coord::normalized, address::clamp_to_edge, filter::linear);\n"
"    constexpr sampler s_rep(coord::normalized, address::repeat, filter::linear);\n"
"\n"
"    float2 uv = in.uv;\n"
"    float2 res = float2(float(u.tex_w), float(u.tex_h));\n"
"    float2 px = uv * res;\n"
"    float2 texel = 1.0 / max(res, float2(1.0));\n"
"\n"
"    // Hardware BGRA8Unorm_sRGB automatically decodes ui_tex to linear light!\n"
"    float3 ui_lin = ui_tex.sample(s_lin, uv).rgb;\n"
"\n"
"    // Mode 0 or left side of interactive split-screen wipe = raw digital UI\n"
"    if (u.mode == 0u) {\n"
"        return float4(ui_lin, 1.0);\n"
"    }\n"
"    if (u.split_x > 0.005) {\n"
"        float dist_px = abs(uv.x - u.split_x) * res.x;\n"
"        if (dist_px < 1.25 * u.scale) {\n"
"            return float4(float3(0.75, 0.10, 0.08), 1.0);\n"
"        }\n"
"        if (uv.x < u.split_x) {\n"
"            return float4(ui_lin, 1.0);\n"
"        }\n"
"    }\n"
"\n"
"    // Real `papel`-baked linear paper substrate + tileable multi-channel grain texture\n"
"    float3 paper_raw = paper_tex.sample(s_lin, uv).rgb;\n"
"    float3 paper_mean = float3(0.86, 0.83, 0.77);\n"
"    float3 paper = mix(paper_mean, paper_raw, clamp(u.paper_strength, 0.0, 1.6));\n"
"\n"
"    // Multi-scale tileable grain (R=fine paper tooth, G=med ink grain, B=fibers, A=coarse mottle)\n"
"    float2 g_uv1 = px / (256.0 * max(u.scale * 0.5, 0.5));\n"
"    float2 g_uv2 = px / (768.0 * max(u.scale * 0.5, 0.5));\n"
"    float4 g1 = grain_tex.sample(s_rep, g_uv1) * 2.0 - 1.0;\n"
"    float4 g2 = grain_tex.sample(s_rep, g_uv2) * 2.0 - 1.0;\n"
"\n"
"    // Convert live UI linear RGB to perceptual sRGB for clean ink separation\n"
"    float3 ui_s = lin_to_srgb_approx(ui_lin);\n"
"    float ui_lum = luma(ui_s);\n"
"    float ui_max = max(ui_s.r, max(ui_s.g, ui_s.b));\n"
"    float ui_min = min(ui_s.r, min(ui_s.g, ui_s.b));\n"
"    float ui_sat = ui_max - ui_min;\n"
"\n"
"    float3 out_lin = paper;\n"
"\n"
"    // MODE 1: LETTERPRESS BROADSIDE (Cotton Rag + Live Sobel Deboss + Squash Halo)\n"
"    if (u.mode == 1u) {\n"
"        float ink_cov = letterpress_cov(ui_lin);\n"
"\n"
"        // Multi-radius 3x3 Sobel deboss on full ink coverage (including colored swatches & rules)\n"
"        float step_px = max(1.45 * u.scale, 1.25);\n"
"        float2 d = texel * step_px;\n"
"        float tl = letterpress_cov(ui_tex.sample(s_lin, uv + float2(-d.x, -d.y)).rgb);\n"
"        float tc = letterpress_cov(ui_tex.sample(s_lin, uv + float2( 0.0, -d.y)).rgb);\n"
"        float tr = letterpress_cov(ui_tex.sample(s_lin, uv + float2( d.x, -d.y)).rgb);\n"
"        float ml = letterpress_cov(ui_tex.sample(s_lin, uv + float2(-d.x,  0.0)).rgb);\n"
"        float mr = letterpress_cov(ui_tex.sample(s_lin, uv + float2( d.x,  0.0)).rgb);\n"
"        float bl = letterpress_cov(ui_tex.sample(s_lin, uv + float2(-d.x,  d.y)).rgb);\n"
"        float bc = letterpress_cov(ui_tex.sample(s_lin, uv + float2( 0.0,  d.y)).rgb);\n"
"        float br = letterpress_cov(ui_tex.sample(s_lin, uv + float2( d.x,  d.y)).rgb);\n"
"\n"
"        float gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);\n"
"        float gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);\n"
"        float avg_nb = (tl + tc + tr + ml + mr + bl + bc + br) * 0.125;\n"
"\n"
"        // Tactile raking-light impression bevel + subtle pillow highlight right outside debossed edge\n"
"        float2 ldir = float2(cos(u.light_angle_rad), sin(u.light_angle_rad));\n"
"        float relief = dot(float2(gx, gy), ldir) * u.deboss * 0.34;\n"
"        float cavity = -0.075 * u.deboss * ink_cov;\n"
"        float shoulder = clamp(avg_nb - ink_cov, 0.0, 1.0) * 0.10 * u.deboss;\n"
"        float shade = clamp(1.0 + relief + cavity + shoulder, 0.58, 1.32);\n"
"\n"
"        // Ink squash halo: denser ink pushed to stroke rim, slightly thinner center + cotton tooth\n"
"        float rim = clamp(ink_cov - avg_nb, 0.0, 1.0);\n"
"        float dens = 1.08 + 1.15 * rim * u.deboss - 0.18 * ink_cov + u.grain * (0.30 * g1.r + 0.14 * g2.g);\n"
"        float wg = grain_tex.sample(s_rep, float2(px.x / 640.0, px.y / 38.0)).r * 2.0 - 1.0;\n"
"        dens += smoothstep(0.55, 0.92, avg_nb) * u.grain * 0.28 * wg;\n"
"\n"
"        // Route true crimson/red accents (low green) to Vermilion spot ink; keep gold/blue/teal warm letterpress-toned\n"
"        float accent_w = smoothstep(0.16, 0.42, ui_sat) * smoothstep(0.16, 0.42, ui_s.r - ui_s.g) * (1.0 - smoothstep(0.24, 0.40, ui_s.g));\n"
"        float3 ink1 = srgb_to_lin_approx(float3(u.ink1_r, u.ink1_g, u.ink1_b));\n"
"        float3 ink2 = srgb_to_lin_approx(float3(u.ink2_r, u.ink2_g, u.ink2_b));\n"
"        float other_col = smoothstep(0.14, 0.38, ui_sat) * (1.0 - accent_w);\n"
"        float3 ink_col = mix(ink1, ink2, accent_w);\n"
"        ink_col = mix(ink_col, clamp(ui_lin * 0.78 + float3(0.015, 0.01, 0.005), float3(0.02), float3(0.82)), other_col * 0.85);\n"
"\n"
"        out_lin = apply_ink_lin(paper * shade, ink_col, ink_cov, clamp(dens, 0.45, 2.35));\n"
"    }\n"
"\n"
"    // MODE 2: RISOGRAPH (Fluorescent Pink + Federal Blue Soy-Ink Drums + Overprint)\n"
"    else if (u.mode == 2u) {\n"
"        // Anchor Federal Blue structure closely while Fluorescent Pink drum carries expressive drift\n"
"        float2 shift_b = float2( 0.28, -0.18) * u.misreg_px * texel;\n"
"        float2 shift_p = float2(-0.95,  0.82) * u.misreg_px * texel;\n"
"\n"
"        float3 s_b = lin_to_srgb_approx(ui_tex.sample(s_lin, clamp(uv - shift_b, float2(0.0), float2(1.0))).rgb);\n"
"        float3 s_p = lin_to_srgb_approx(ui_tex.sample(s_lin, clamp(uv - shift_p, float2(0.0), float2(1.0))).rgb);\n"
"\n"
"        float lum_b = luma(s_b);\n"
"        float lum_p = luma(s_p);\n"
"        float red_p = clamp((s_p.r - s_p.g) * 1.45, 0.0, 1.0);\n"
"        float gold_p = clamp((min(s_p.r, s_p.g) - s_p.b) * 1.15, 0.0, 1.0) * (1.0 - red_p * 0.6);\n"
"        float warm_p = clamp(red_p * 1.15 + gold_p * 0.55, 0.0, 1.0);\n"
"        float cool_b = clamp((max(s_b.b, s_b.g) - s_b.r * 0.75) * 1.15, 0.0, 1.0);\n"
"\n"
"        float cov_blue = clamp((0.97 - lum_b) * 1.05 + cool_b * 0.45 - warm_p * 0.65, 0.0, 1.0);\n"
"        float cov_pink = clamp(red_p * 1.10 + gold_p * 0.52 + clamp((0.90 - lum_p) * 0.34, 0.0, 0.38), 0.0, 1.0);\n"
"        float deep_k = smoothstep(0.62, 0.92, 1.0 - lum_b);\n"
"        cov_blue = max(cov_blue, deep_k * 0.94);\n"
"        cov_pink = max(cov_pink, smoothstep(0.76, 0.98, 1.0 - lum_p) * 0.34);\n"
"        // Keep white reversed labels inside pink solids legible while preserving outer misreg glow\n"
"        float white_guard = smoothstep(0.86, 0.97, ui_lum) * smoothstep(0.08, 0.25, 1.0 - ui_sat);\n"
"        cov_pink *= mix(1.0, 0.38, white_guard * smoothstep(0.5, 0.9, cov_pink));\n"
"\n"
"        float period = max(u.dpi / max(u.lpi, 24.0), 2.5);\n"
"        float mesh_b = 0.5 * (cos((px.x * 0.966 + px.y * 0.259) * 6.28318 / period) +\n"
"                              cos((-px.x * 0.259 + px.y * 0.966) * 6.28318 / period));\n"
"        float mesh_p = 0.5 * (cos((px.x * 0.259 + px.y * 0.966) * 6.28318 / period) +\n"
"                              cos((-px.x * 0.966 + px.y * 0.259) * 6.28318 / period));\n"
"        float f_b = clamp(0.5 + 0.26 * g1.r + 0.16 * g2.g + 0.12 * mesh_b, 0.02, 0.98);\n"
"        float f_p = clamp(0.5 + 0.26 * g1.g + 0.16 * g2.b + 0.12 * mesh_p, 0.02, 0.98);\n"
"\n"
"        float soft = mix(0.32, 0.12, clamp(u.grain, 0.0, 1.0));\n"
"        float scr_b = mix(cov_blue, smoothstep(f_b - soft, f_b + soft, cov_blue), clamp(u.grain * 0.95, 0.0, 0.95));\n"
"        float scr_p = mix(cov_pink, smoothstep(f_p - soft, f_p + soft, cov_pink), clamp(u.grain * 0.95, 0.0, 0.95));\n"
"        scr_b = max(scr_b, smoothstep(0.66, 0.94, cov_blue) * (0.95 + 0.05 * g1.r));\n"
"\n"
"        float3 col_blue = srgb_to_lin_approx(float3(u.ink1_r, u.ink1_g, u.ink1_b));\n"
"        float3 col_pink = srgb_to_lin_approx(float3(u.ink2_r, u.ink2_g, u.ink2_b));\n"
"        float d_b = clamp(1.08 + u.grain * 0.24 * g1.r + 0.06 * g2.a, 0.4, 2.0);\n"
"        float d_p = clamp(1.02 + u.grain * 0.24 * g1.g + 0.06 * g2.a, 0.4, 2.0);\n"
"\n"
"        out_lin = apply_ink_lin(paper, col_blue, scr_b, d_b);\n"
"        out_lin = apply_ink_lin(out_lin, col_pink, scr_p, d_p);\n"
"\n"
"        float rx1 = abs(uv.x - 0.455) * res.x;\n"
"        float rx2 = abs(uv.x - 0.545) * res.x;\n"
"        float rmin = min(rx1, rx2);\n"
"        float rib = exp(-pow(rmin / (4.0 * u.scale), 2.0));\n"
"        float tread = pow(0.5 + 0.5 * cos(px.y * 0.55 / max(u.scale, 1.0)), 2.0);\n"
"        out_lin *= (1.0 - 0.025 * u.grain * rib * tread);\n"
"    }\n"
"\n"
"    // MODE 3: 1964 CMYK COMIC / OFFSET HALFTONE (Rotated Rosettes + Keyline K)\n"
"    else if (u.mode == 3u) {\n"
"        float2 off_c = float2( 0.84, -0.54) * u.misreg_px * texel;\n"
"        float2 off_m = float2(-0.68,  0.73) * u.misreg_px * texel;\n"
"        float2 off_y = float2( 0.49,  0.87) * u.misreg_px * texel;\n"
"\n"
"        float3 sc = lin_to_srgb_approx(ui_tex.sample(s_lin, clamp(uv - off_c, float2(0.0), float2(1.0))).rgb);\n"
"        float3 sm = lin_to_srgb_approx(ui_tex.sample(s_lin, clamp(uv - off_m, float2(0.0), float2(1.0))).rgb);\n"
"        float3 sy = lin_to_srgb_approx(ui_tex.sample(s_lin, clamp(uv - off_y, float2(0.0), float2(1.0))).rgb);\n"
"\n"
"        float c_cov = cmyk_sep_srgb(sc).x;\n"
"        float m_cov = cmyk_sep_srgb(sm).y;\n"
"        float y_cov = cmyk_sep_srgb(sy).z;\n"
"        float4 k_here = cmyk_sep_srgb(ui_s);\n"
"        float k_raw = 1.0 - ui_max;\n"
"\n"
"        // Protect bright white knocked-out text inside colored swatches from shifted plate bleed\n"
"        float white_ko = smoothstep(0.86, 0.97, ui_lum) * (1.0 - smoothstep(0.05, 0.14, ui_sat));\n"
"        // Only attenuate inside colored areas where shifted plates are dense\n"
"        float plate_dens = max(c_cov, max(m_cov, y_cov));\n"
"        float ko_scale = mix(1.0, 0.25, white_ko * smoothstep(0.35, 0.80, plate_dens));\n"
"        c_cov *= ko_scale;\n"
"        m_cov *= ko_scale;\n"
"        y_cov *= ko_scale;\n"
"\n"
"        float is_neutral = 1.0 - smoothstep(0.06, 0.16, ui_sat);\n"
"        float keyline_w = is_neutral * smoothstep(0.18, 0.48, k_raw);\n"
"        float k_scr_in = clamp((k_here.w - 0.08) / 0.92, 0.0, 1.0) * (1.0 - keyline_w);\n"
"        float k_key = clamp(k_raw * 1.06, 0.0, 1.0) * keyline_w;\n"
"\n"
"        float period = max(u.dpi / max(u.lpi, 28.0), 3.0);\n"
"        float hc = halftone_dot(px, 15.0, period, c_cov, u.dot_gain, g1.r * u.grain);\n"
"        float hm = halftone_dot(px, 75.0, period, m_cov, u.dot_gain, g1.g * u.grain);\n"
"        float hy = halftone_dot(px,  0.0, period, y_cov, u.dot_gain, g1.b * u.grain);\n"
"        float hk = halftone_dot(px, 45.0, period, k_scr_in, u.dot_gain, g1.a * u.grain);\n"
"        hk = max(hk, k_key);\n"
"\n"
"        float3 col_y = srgb_to_lin_approx(float3(0.98, 0.87, 0.10));\n"
"        float3 col_m = srgb_to_lin_approx(float3(0.86, 0.14, 0.44));\n"
"        float3 col_c = srgb_to_lin_approx(float3(0.04, 0.58, 0.84));\n"
"        float3 col_k = srgb_to_lin_approx(float3(0.10, 0.095, 0.09));\n"
"\n"
"        float ig = 1.0 + u.grain * 0.22 * g1.r;\n"
"        out_lin = apply_ink_lin(paper, col_y, hy, 1.02 * ig);\n"
"        out_lin = apply_ink_lin(out_lin, col_m, hm, 1.06 * ig);\n"
"        out_lin = apply_ink_lin(out_lin, col_c, hc, 1.06 * ig);\n"
"        out_lin = apply_ink_lin(out_lin, col_k, hk, 1.15 * ig);\n"
"    }\n"
"\n"
"    // MODE 4: 1982 XEROX ZINE PHOTOCOPY (Crushed Toner + Fuser Streaks + Speckle)\n"
"    else if (u.mode == 4u) {\n"
"        float2 d = texel * max(0.75 * u.scale, 0.65);\n"
"        float3 b_lin = (ui_lin * 2.5\n"
"            + ui_tex.sample(s_lin, uv + float2( d.x, 0.0)).rgb\n"
"            + ui_tex.sample(s_lin, uv + float2(-d.x, 0.0)).rgb\n"
"            + ui_tex.sample(s_lin, uv + float2(0.0,  d.y)).rgb\n"
"            + ui_tex.sample(s_lin, uv + float2(0.0, -d.y)).rgb) / 6.5;\n"
"        float3 bs = lin_to_srgb_approx(b_lin);\n"
"        // 1982 selenium drum sensitivity: warm yellow/gold copies lighter-midtone so black labels read cleanly\n"
"        float lum_b = dot(bs, float3(0.42, 0.50, 0.08)) + smoothstep(0.35, 0.90, bs.r + bs.g - bs.b * 2.0) * 0.14;\n"
"        float lum_s = dot(ui_s, float3(0.42, 0.50, 0.08)) + smoothstep(0.35, 0.90, ui_s.r + ui_s.g - ui_s.b * 2.0) * 0.14;\n"
"        float dark = clamp(max(1.0 - lum_b, (1.0 - lum_s) * 0.92), 0.0, 1.0);\n"
"\n"
"        float breakup = (0.55 * g1.r + 0.30 * g2.g + 0.15 * g1.b) * 0.24 * u.grain;\n"
"        float toner = clamp((dark - 0.27 + breakup) * (1.75 + u.contrast * 2.1) + 0.5, 0.0, 1.0);\n"
"        toner *= smoothstep(0.02, 0.11, dark + breakup * 0.45);\n"
"        // Preserve crisp small text strokes without washing them out\n"
"        toner = max(toner, smoothstep(0.45, 0.78, 1.0 - lum_s) * (0.88 + 0.12 * g1.r));\n"
"\n"
"        float streak_n = grain_tex.sample(s_rep, float2(px.x / (180.0 * max(u.scale * 0.5, 0.5)), 0.13)).g;\n"
"        float streak = smoothstep(0.78, 0.96, streak_n) * 0.24 * u.speckle;\n"
"        float sp_h = hash21(floor(px / max(u.scale * 0.85, 1.0)));\n"
"        float dust = smoothstep(1.0 - 0.0045 * u.speckle, 1.0, sp_h) * 0.72;\n"
"        toner = clamp(toner + streak + dust, 0.0, 1.0);\n"
"\n"
"        float edge = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));\n"
"        float border_dark = (1.0 - smoothstep(0.0, 0.022, edge)) * 0.55 * u.vignette;\n"
"        toner = clamp(toner + border_dark * (0.7 + 0.3 * g1.r), 0.0, 1.0);\n"
"\n"
"        float3 toner_col = srgb_to_lin_approx(float3(u.ink1_r, u.ink1_g, u.ink1_b));\n"
"        float d_ton = clamp(1.25 + u.grain * 0.35 * g1.r, 0.5, 2.2);\n"
"        out_lin = apply_ink_lin(paper, toner_col, toner, d_ton);\n"
"    }\n"
"\n"
"    // MODE 5: DIRECT THERMAL RECEIPT (Crisp 2px Bayer Dither + Printhead Banding)\n"
"    else if (u.mode == 5u) {\n"
"        // Crisp 2px thermal dot pitch on Retina (1pt = 2 physical pixels)\n"
"        float dot_px = max(round(1.0 * u.scale), 2.0);\n"
"        float2 cell = floor(px / dot_px);\n"
"        float2 c_base = cell * dot_px;\n"
"        // 4-tap sub-cell coverage so 1pt borders & thin text stems NEVER drop out\n"
"        float d0 = 1.0 - luma(lin_to_srgb_approx(ui_tex.sample(s_lin, clamp((c_base + float2(0.25, 0.25) * dot_px) * texel, float2(0.0), float2(1.0))).rgb));\n"
"        float d1 = 1.0 - luma(lin_to_srgb_approx(ui_tex.sample(s_lin, clamp((c_base + float2(0.75, 0.25) * dot_px) * texel, float2(0.0), float2(1.0))).rgb));\n"
"        float d2 = 1.0 - luma(lin_to_srgb_approx(ui_tex.sample(s_lin, clamp((c_base + float2(0.25, 0.75) * dot_px) * texel, float2(0.0), float2(1.0))).rgb));\n"
"        float d3 = 1.0 - luma(lin_to_srgb_approx(ui_tex.sample(s_lin, clamp((c_base + float2(0.75, 0.75) * dot_px) * texel, float2(0.0), float2(1.0))).rgb));\n"
"        float dark_avg = (d0 + d1 + d2 + d3) * 0.25;\n"
"        float dark_max = max(max(d0, d1), max(d2, d3));\n"
"        float dark_pix = 1.0 - ui_lum;\n"
"        // Blend sub-cell average & peak for crisp rules, while letting solid fills & midtones dither cleanly\n"
"        float dark_cell = clamp((mix(dark_avg, dark_max, 0.55) - 0.02) * (0.90 + u.contrast * 0.45), 0.0, 1.0);\n"
"\n"
"        // Crisp 4x4 ordered Bayer dither on 2px thermal dot cells\n"
"        float bthr = bayer4(uint2(cell));\n"
"        float dithered = step(bthr, dark_cell + g1.r * 0.03 * u.grain);\n"
"        // Lock neutral dark text/borders at full native pixel crispness while colored fills show crisp 2px Bayer dither\n"
"        float is_neutral_t = 1.0 - smoothstep(0.10, 0.28, ui_sat);\n"
"        float sharp_stroke = is_neutral_t * smoothstep(0.42, 0.72, dark_pix);\n"
"        // Keep white text knocked out inside dark dithered swatches legible\n"
"        float white_ko = smoothstep(0.84, 0.96, ui_lum);\n"
"        float cov = max(dithered * (1.0 - white_ko * 0.85), sharp_stroke);\n"
"\n"
"        // Subtle horizontal printhead heat banding\n"
"        float band = grain_tex.sample(s_rep, float2(0.31, px.y / (80.0 * max(u.scale, 1.0)))).r * 2.0 - 1.0;\n"
"        float heat = clamp(1.0 + 0.26 * u.grain * band, 0.62, 1.28);\n"
"\n"
"        // Occasional faint dead thermal element vertical hairline\n"
"        float noz_h = hash21(float2(cell.x, 7.0));\n"
"        float dead_elem = smoothstep(0.995, 0.999, noz_h) * 0.38 * u.speckle;\n"
"        cov *= (1.0 - dead_elem);\n"
"\n"
"        float3 dye_col = srgb_to_lin_approx(float3(u.ink1_r, u.ink1_g, u.ink1_b));\n"
"        out_lin = apply_ink_lin(paper, dye_col, cov, 1.08 * heat);\n"
"    }\n"
"\n"
"    // Global flatbed scanner lighting falloff & subtle paper micro-grain\n"
"    if (u.vignette > 0.001) {\n"
"        float2 dc = uv - 0.5;\n"
"        float vig = 1.0 - u.vignette * 0.35 * dot(dc, dc) * 2.2;\n"
"        float dir_l = 1.0 - u.vignette * 0.09 * clamp(dot(dc, float2(cos(u.light_angle_rad), sin(u.light_angle_rad))) + 0.5, 0.0, 1.0);\n"
"        out_lin *= clamp(vig * dir_l, 0.65, 1.05);\n"
"    }\n"
"    out_lin *= (1.0 + g1.r * 0.009 * u.grain);\n"
"\n"
"    return float4(clamp(out_lin, float3(0.0), float3(1.0)), 1.0);\n"
"}\n";

@interface PapelPressCtx : NSObject {
@public
    pthread_mutex_t mu;
    PapelPressUniforms uniforms;

    // Pending CPU-staged textures uploaded from Blood (applied on Metal render thread)
    uint8_t *pending_paper;
    uint32_t pending_paper_w;
    uint32_t pending_paper_h;
    bool     paper_dirty;

    uint8_t *pending_grain;
    uint32_t pending_grain_w;
    uint32_t pending_grain_h;
    bool     grain_dirty;

    // Metal objects (owned & used only on the Metal render thread)
    id<MTLDevice>              device;
    id<MTLRenderPipelineState> pso;
    MTLPixelFormat             pso_fmt;
    id<MTLTexture>             snapshot_tex;
    id<MTLTexture>             paper_tex;
    id<MTLTexture>             grain_tex;
    id<MTLTexture>             fallback_paper_tex;
    id<MTLTexture>             fallback_grain_tex;
}
@end

@implementation PapelPressCtx

- (instancetype)init {
    self = [super init];
    if (self) {
        pthread_mutex_init(&mu, NULL);
    }
    return self;
}

- (void)dealloc {
    pthread_mutex_lock(&mu);
    if (pending_paper) {
        free(pending_paper);
        pending_paper = NULL;
    }
    if (pending_grain) {
        free(pending_grain);
        pending_grain = NULL;
    }
    pthread_mutex_unlock(&mu);
    pthread_mutex_destroy(&mu);
}

@end

static id<MTLTexture> make_rgba_tex(id<MTLDevice> dev, MTLPixelFormat fmt, uint32_t w, uint32_t h, const uint8_t *rgba) {
    if (!dev || w == 0 || h == 0 || !rgba) return nil;
    MTLTextureDescriptor *desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:w height:h mipmapped:NO];
    desc.usage = MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [dev newTextureWithDescriptor:desc];
    if (!tex) return nil;
    [tex replaceRegion:MTLRegionMake2D(0, 0, w, h) mipmapLevel:0 withBytes:rgba bytesPerRow:(NSUInteger)w * 4u];
    return tex;
}

static bool ensure_pipeline(PapelPressCtx *c, id<MTLDevice> dev, MTLPixelFormat fmt) {
    if (c->pso && c->device == dev && c->pso_fmt == fmt) return true;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:kPapelPressMSL options:nil error:&err];
    if (!lib) {
        fprintf(stderr, "papel-live metal shader compile failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return false;
    }
    id<MTLFunction> vs = [lib newFunctionWithName:@"papel_press_vs"];
    id<MTLFunction> fs = [lib newFunctionWithName:@"papel_press_fs"];
    if (!vs || !fs) return false;

    MTLRenderPipelineDescriptor *pd = [[MTLRenderPipelineDescriptor alloc] init];
    pd.vertexFunction = vs;
    pd.fragmentFunction = fs;
    pd.colorAttachments[0].pixelFormat = fmt;
    id<MTLRenderPipelineState> pso = [dev newRenderPipelineStateWithDescriptor:pd error:&err];
    if (!pso) {
        fprintf(stderr, "papel-live metal pso failed: %s\n",
                err ? err.localizedDescription.UTF8String : "unknown");
        return false;
    }
    c->device = dev;
    c->pso = pso;
    c->pso_fmt = fmt;

    // 1x1 warm ivory fallback paper + neutral 1x1 grain until Blood uploads real papel textures
    uint8_t fp[4] = { 244, 239, 228, 255 };
    uint8_t fg[4] = { 128, 128, 128, 128 };
    c->fallback_paper_tex = make_rgba_tex(dev, MTLPixelFormatRGBA8Unorm_sRGB, 1, 1, fp);
    c->fallback_grain_tex = make_rgba_tex(dev, MTLPixelFormatRGBA8Unorm, 1, 1, fg);
    return true;
}

static void papel_press_post_pass(
    void *raw_ctx,
    void *raw_dev,
    void *raw_cb,
    void *raw_target,
    uint32_t w_pt,
    uint32_t h_pt,
    float scale
) {
    (void)w_pt;
    (void)h_pt;
    if (!raw_ctx || !raw_dev || !raw_cb || !raw_target) return;

    @autoreleasepool {
        PapelPressCtx       *c      = (__bridge PapelPressCtx *)raw_ctx;
        id<MTLDevice>        dev    = (__bridge id<MTLDevice>)raw_dev;
        id<MTLCommandBuffer> cb     = (__bridge id<MTLCommandBuffer>)raw_cb;
        id<MTLTexture>       target = (__bridge id<MTLTexture>)raw_target;

        pthread_mutex_lock(&c->mu);
        PapelPressUniforms u = c->uniforms;
        uint8_t *new_paper = NULL;
        uint32_t pw = 0, ph = 0;
        if (c->paper_dirty && c->pending_paper) {
            new_paper = c->pending_paper;
            pw = c->pending_paper_w;
            ph = c->pending_paper_h;
            c->pending_paper = NULL;
            c->paper_dirty = false;
        }
        uint8_t *new_grain = NULL;
        uint32_t gw = 0, gh = 0;
        if (c->grain_dirty && c->pending_grain) {
            new_grain = c->pending_grain;
            gw = c->pending_grain_w;
            gh = c->pending_grain_h;
            c->pending_grain = NULL;
            c->grain_dirty = false;
        }
        pthread_mutex_unlock(&c->mu);

        if (new_paper) {
            id<MTLTexture> t = make_rgba_tex(dev, MTLPixelFormatRGBA8Unorm_sRGB, pw, ph, new_paper);
            if (t) c->paper_tex = t;
            free(new_paper);
        }
        if (new_grain) {
            id<MTLTexture> t = make_rgba_tex(dev, MTLPixelFormatRGBA8Unorm, gw, gh, new_grain);
            if (t) c->grain_tex = t;
            free(new_grain);
        }

        if (u.mode == 0u) return;

        MTLPixelFormat fmt = target.pixelFormat;
        if (!ensure_pipeline(c, dev, fmt)) return;

        NSUInteger tw = target.width;
        NSUInteger th = target.height;
        if (tw == 0 || th == 0) return;

        if (!c->snapshot_tex || c->snapshot_tex.width != tw || c->snapshot_tex.height != th || c->snapshot_tex.pixelFormat != fmt) {
            MTLTextureDescriptor *sd = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt width:tw height:th mipmapped:NO];
            sd.usage = MTLTextureUsageShaderRead;
            sd.storageMode = MTLStorageModePrivate;
            c->snapshot_tex = [dev newTextureWithDescriptor:sd];
        }
        if (!c->snapshot_tex) return;

        // 1. GPU-to-GPU blit copy of rendered Blood UI into snapshot_tex (~0.04 ms)
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        if (!blit) return;
        [blit copyFromTexture:target
                  sourceSlice:0
                  sourceLevel:0
                 sourceOrigin:MTLOriginMake(0, 0, 0)
                   sourceSize:MTLSizeMake(tw, th, 1)
                    toTexture:c->snapshot_tex
             destinationSlice:0
             destinationLevel:0
            destinationOrigin:MTLOriginMake(0, 0, 0)];
        [blit endEncoding];

        // 2. Full-screen physical print fragment pass straight into target_tex (~0.3 ms)
        u.tex_w = (uint32_t)tw;
        u.tex_h = (uint32_t)th;
        u.scale = scale > 0.1f ? scale : 2.0f;

        MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
        rpd.colorAttachments[0].texture = target;
        rpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:rpd];
        if (!enc) return;
        [enc setRenderPipelineState:c->pso];
        [enc setFragmentTexture:c->snapshot_tex atIndex:0];
        [enc setFragmentTexture:(c->paper_tex ? c->paper_tex : c->fallback_paper_tex) atIndex:1];
        [enc setFragmentTexture:(c->grain_tex ? c->grain_tex : c->fallback_grain_tex) atIndex:2];
        [enc setFragmentBytes:&u length:sizeof(u) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [enc endEncoding];
    }
}

uint64_t papel_press_attach(uint64_t host) {
    if (host == 0) return 0;
    @autoreleasepool {
        PapelPressCtx *c = [[PapelPressCtx alloc] init];
        if (!c) return 0;
        void *retained = (__bridge_retained void *)c;
        blood_mac_set_post_pass(host, papel_press_post_pass, retained);
        return (uint64_t)(uintptr_t)retained;
    }
}

void papel_press_detach(uint64_t host, uint64_t handle) {
    if (host != 0) {
        blood_mac_set_post_pass(host, NULL, NULL);
    }
    if (handle == 0) return;
    @autoreleasepool {
        PapelPressCtx *c = (__bridge_transfer PapelPressCtx *)(void *)(uintptr_t)handle;
        (void)c;
    }
}

void papel_press_set_uniforms(uint64_t handle, const PapelPressUniforms *u) {
    if (handle == 0 || !u) return;
    PapelPressCtx *c = (__bridge PapelPressCtx *)(void *)(uintptr_t)handle;
    pthread_mutex_lock(&c->mu);
    c->uniforms = *u;
    pthread_mutex_unlock(&c->mu);
}

uint64_t papel_press_upload_paper(uint64_t handle, const uint8_t *rgba, uint64_t len, uint32_t w, uint32_t h) {
    if (handle == 0 || !rgba || w == 0 || h == 0) return 0;
    uint64_t need = (uint64_t)w * (uint64_t)h * 4uLL;
    if (len < need || need > (uint64_t)SIZE_MAX) return 0;
    uint8_t *copy = (uint8_t *)malloc((size_t)need);
    if (!copy) return 0;
    memcpy(copy, rgba, (size_t)need);
    PapelPressCtx *c = (__bridge PapelPressCtx *)(void *)(uintptr_t)handle;
    pthread_mutex_lock(&c->mu);
    if (c->pending_paper) free(c->pending_paper);
    c->pending_paper = copy;
    c->pending_paper_w = w;
    c->pending_paper_h = h;
    c->paper_dirty = true;
    pthread_mutex_unlock(&c->mu);
    return 1;
}

uint64_t papel_press_upload_grain(uint64_t handle, const uint8_t *rgba, uint64_t len, uint32_t w, uint32_t h) {
    if (handle == 0 || !rgba || w == 0 || h == 0) return 0;
    uint64_t need = (uint64_t)w * (uint64_t)h * 4uLL;
    if (len < need || need > (uint64_t)SIZE_MAX) return 0;
    uint8_t *copy = (uint8_t *)malloc((size_t)need);
    if (!copy) return 0;
    memcpy(copy, rgba, (size_t)need);
    PapelPressCtx *c = (__bridge PapelPressCtx *)(void *)(uintptr_t)handle;
    pthread_mutex_lock(&c->mu);
    if (c->pending_grain) free(c->pending_grain);
    c->pending_grain = copy;
    c->pending_grain_w = w;
    c->pending_grain_h = h;
    c->grain_dirty = true;
    pthread_mutex_unlock(&c->mu);
    return 1;
}
