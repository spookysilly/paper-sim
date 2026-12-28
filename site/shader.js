// Papel — Full-Sheet Native 120Hz ProMotion GLSL ES 3.00 Physical Print Shader
// Renders directly onto the full-document WebGL2 canvas (`preserveDrawingBuffer: true`);
// iOS Safari Core Animation scrolls the printed GPU layer natively at 120 FPS with ZERO JS/WebGL.

(function (global) {
  'use strict';

  function srgbChanToLin(c) {
    return c <= 0.04045 ? c / 12.92 : Math.pow(Math.max((c + 0.055) / 1.055, 0.0), 2.4);
  }

  function srgbToLinRgb(rgb) {
    return [srgbChanToLin(rgb[0]), srgbChanToLin(rgb[1]), srgbChanToLin(rgb[2])];
  }

  const PRESS_VS = `#version 300 es
precision highp float;
out vec2 v_uv;

void main() {
  vec2 pos[3] = vec2[3](
    vec2(-1.0, -1.0),
    vec2( 3.0, -1.0),
    vec2(-1.0,  3.0)
  );
  vec2 p = pos[gl_VertexID];
  gl_Position = vec4(p, 0.0, 1.0);
  v_uv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
}
`;

  const PRESS_FS = `#version 300 es
precision highp float;

in vec2 v_uv;
out vec4 fragColor;

uniform sampler2D u_ui_tex;
uniform sampler2D u_paper_tex;
uniform sampler2D u_grain_tex;

uniform int   u_mode;            // 0=Digital, 1=Letterpress, 2=Risograph, 3=CMYK, 4=Xerox, 5=Thermal
uniform float u_split_x;         // 0.0 = full print; 0..1 = digital left / printed right wipe
uniform float u_lpi;
uniform float u_dot_gain;
uniform float u_misreg_px;
uniform float u_deboss;
uniform vec2  u_light_dir;       // precomputed (cos(rad), sin(rad)) on CPU
uniform float u_grain;
uniform float u_contrast;
uniform float u_speckle;
uniform float u_paper_strength;
uniform float u_vignette;
uniform vec3  u_ink1_lin;        // precomputed linear ink1 on CPU
uniform vec3  u_ink2_lin;        // precomputed linear ink2 on CPU
uniform float u_dpi;
uniform float u_scale;           // CSS -> physical pixel DPR (capped at 2.0)
uniform vec2  u_res;             // full sheet canvas physical pixel resolution (w, h)
uniform float u_paper_h_px;      // 1:1 physical paper tile height in physical pixels

const vec3 DIVIDER_SRGB = vec3(0.88082, 0.34919, 0.31399);
const vec3 CMYK_Y_LIN   = vec3(0.95597, 0.73046, 0.01002);
const vec3 CMYK_M_LIN   = vec3(0.71165, 0.01764, 0.16203);
const vec3 CMYK_C_LIN   = vec3(0.00310, 0.29614, 0.67244);
const vec3 CMYK_K_LIN   = vec3(0.01002, 0.00913, 0.00857);

float luma(vec3 c) {
  return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

vec3 srgb_to_lin(vec3 c) {
  vec3 lo = c / 12.92;
  vec3 hi = pow(max((c + 0.055) / 1.055, vec3(0.0)), vec3(2.4));
  return mix(hi, lo, step(c, vec3(0.04045)));
}

vec3 lin_to_srgb(vec3 c) {
  c = clamp(c, vec3(0.0), vec3(1.0));
  vec3 lo = c * 12.92;
  vec3 hi = 1.055 * pow(max(c, vec3(1e-6)), vec3(1.0 / 2.4)) - 0.055;
  return mix(hi, lo, step(c, vec3(0.0031308)));
}

float hash21(vec2 p) {
  p = fract(p * vec2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

vec3 sample_ui_px(vec2 p) {
  if (p.y < 0.0 || p.y > u_res.y || p.x < 0.0 || p.x > u_res.x) {
    return vec3(1.0);
  }
  return texture(u_ui_tex, p / u_res).rgb;
}

float letterpress_cov_srgb(vec3 s) {
  float lum = luma(s);
  float sat = max(s.r, max(s.g, s.b)) - min(s.r, min(s.g, s.b));
  float cov = clamp((0.975 - lum) / 0.935, 0.0, 1.0);
  return max(cov, smoothstep(0.08, 0.42, sat) * 0.90);
}

vec4 cmyk_sep_srgb(vec3 s) {
  float mx = max(s.r, max(s.g, s.b));
  float mn = min(s.r, min(s.g, s.b));
  float sat = mx - mn;
  float k_raw = 1.0 - mx;
  float is_neutral = 1.0 - smoothstep(0.06, 0.16, sat);
  float key_w = is_neutral * smoothstep(0.18, 0.48, k_raw);
  float k_ucr = k_raw * 0.72;
  float denom = max(1.0 - k_ucr, 0.08);
  float c = clamp((1.0 - s.r - k_ucr) / denom, 0.0, 1.0) * (1.0 - key_w * 0.96);
  float m = clamp((1.0 - s.g - k_ucr) / denom, 0.0, 1.0) * (1.0 - key_w * 0.96);
  float y = clamp((1.0 - s.b - k_ucr) / denom, 0.0, 1.0) * (1.0 - key_w * 0.96);
  float yellow_clean = smoothstep(0.25, 0.65, y) * (1.0 - smoothstep(0.10, 0.35, c));
  float k_out = mix(k_raw, k_raw * 0.35, yellow_clean * (1.0 - key_w));
  return vec4(c, m, y, k_out);
}

float halftone_dot_cs(vec2 px, float ca, float sa, float inv_period, float cov, float dot_gain, float grain_n) {
  if (cov <= 0.002) return 0.0;
  if (cov >= 0.992) return 1.0;
  float c = clamp(cov + dot_gain * cov * (1.0 - cov) * 1.35, 0.0, 1.0);
  vec2 rot = vec2(px.x * ca + px.y * sa, -px.x * sa + px.y * ca) * inv_period;
  vec2 cell = fract(rot) - 0.5;
  float d = length(vec2(cell.x * 0.94, cell.y * 1.06)) * 1.41421356;
  float radius = sqrt(c) * 1.03 + grain_n * 0.04;
  float aa = max(0.08, 1.10 * inv_period);
  return smoothstep(d - aa, d + aa, radius);
}

float bayer4(ivec2 p) {
  int x = p.x & 3;
  int y = p.y & 3;
  int idx = (y << 2) | x;
  const float m[16] = float[16](
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0
  );
  return (m[idx] + 0.5) / 16.0;
}

vec3 apply_ink_lin(vec3 paper, vec3 ink_lin, float cov, float density) {
  if (cov <= 0.001) return paper;
  vec3 t = pow(clamp(ink_lin, vec3(0.012), vec3(0.995)), vec3(density));
  return paper * (1.0 - cov * (1.0 - t));
}

void main() {
  vec2 uv = v_uv;
  vec2 res = max(u_res, vec2(1.0));
  vec2 px = uv * res;
  float dpr_norm = max(u_scale * 0.5, 0.5);

  vec3 ui_s = texture(u_ui_tex, uv).rgb;

  if (u_mode == 0) {
    fragColor = vec4(ui_s, 1.0);
    return;
  }
  if (u_split_x > 0.005) {
    float dist_px = abs(uv.x - u_split_x) * res.x;
    if (dist_px < 1.25 * u_scale) {
      fragColor = vec4(DIVIDER_SRGB, 1.0);
      return;
    }
    if (uv.x < u_split_x) {
      fragColor = vec4(ui_s, 1.0);
      return;
    }
  }

  vec2 paper_uv = vec2(uv.x, px.y / max(u_paper_h_px, 1.0));
  vec3 paper_raw = srgb_to_lin(texture(u_paper_tex, paper_uv).rgb);
  vec3 paper_mean = vec3(0.86, 0.83, 0.77);
  vec3 paper = mix(paper_mean, paper_raw, clamp(u_paper_strength, 0.0, 1.6));

  vec2 g_uv1 = px / (256.0 * dpr_norm);
  vec2 g_uv2 = px / (768.0 * dpr_norm);
  vec4 g1 = texture(u_grain_tex, g_uv1) * 2.0 - 1.0;
  vec4 g2 = texture(u_grain_tex, g_uv2) * 2.0 - 1.0;

  float ui_lum = luma(ui_s);
  float ui_max = max(ui_s.r, max(ui_s.g, ui_s.b));
  float ui_min = min(ui_s.r, min(ui_s.g, ui_s.b));
  float ui_sat = ui_max - ui_min;

  vec3 out_lin = paper;

  // MODE 1: LETTERPRESS BROADSIDE
  if (u_mode == 1) {
    float ink_cov = letterpress_cov_srgb(ui_s);

    float step_px = max(1.45 * u_scale, 1.25);
    float tl = letterpress_cov_srgb(sample_ui_px(px + vec2(-step_px, -step_px)));
    float tc = letterpress_cov_srgb(sample_ui_px(px + vec2(     0.0, -step_px)));
    float tr = letterpress_cov_srgb(sample_ui_px(px + vec2( step_px, -step_px)));
    float ml = letterpress_cov_srgb(sample_ui_px(px + vec2(-step_px,      0.0)));
    float mr = letterpress_cov_srgb(sample_ui_px(px + vec2( step_px,      0.0)));
    float bl = letterpress_cov_srgb(sample_ui_px(px + vec2(-step_px,  step_px)));
    float bc = letterpress_cov_srgb(sample_ui_px(px + vec2(     0.0,  step_px)));
    float br = letterpress_cov_srgb(sample_ui_px(px + vec2( step_px,  step_px)));

    float gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
    float gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
    float avg_nb = (tl + tc + tr + ml + mr + bl + bc + br) * 0.125;

    float relief = dot(vec2(gx, gy), u_light_dir) * u_deboss * 0.34;
    float cavity = -0.075 * u_deboss * ink_cov;
    float shoulder = clamp(avg_nb - ink_cov, 0.0, 1.0) * 0.10 * u_deboss;
    float shade = clamp(1.0 + relief + cavity + shoulder, 0.58, 1.32);

    if (ink_cov <= 0.001) {
      out_lin = paper * shade;
    } else {
      float rim = clamp(ink_cov - avg_nb, 0.0, 1.0);
      float dens = 1.08 + 1.15 * rim * u_deboss - 0.18 * ink_cov + u_grain * (0.30 * g1.r + 0.14 * g2.g);
      float wg = texture(u_grain_tex, vec2(px.x / (640.0 * dpr_norm), px.y / (38.0 * dpr_norm))).r * 2.0 - 1.0;
      dens += smoothstep(0.55, 0.92, avg_nb) * u_grain * 0.28 * wg;

      float accent_w = smoothstep(0.16, 0.42, ui_sat)
                     * smoothstep(0.16, 0.42, ui_s.r - ui_s.g)
                     * (1.0 - smoothstep(0.24, 0.40, ui_s.g));
      float other_col = smoothstep(0.14, 0.38, ui_sat) * (1.0 - accent_w);
      vec3 ink_col = mix(u_ink1_lin, u_ink2_lin, accent_w);
      if (other_col > 0.001) {
        vec3 ui_lin = srgb_to_lin(ui_s);
        ink_col = mix(ink_col, clamp(ui_lin * 0.78 + vec3(0.015, 0.01, 0.005), vec3(0.02), vec3(0.82)), other_col * 0.85);
      }
      out_lin = apply_ink_lin(paper * shade, ink_col, ink_cov, clamp(dens, 0.45, 2.35));
    }
  }

  // MODE 2: RISOGRAPH
  else if (u_mode == 2) {
    float mis = u_misreg_px * dpr_norm;
    vec2 shift_b = vec2( 0.28, -0.18) * mis;
    vec2 shift_p = vec2(-0.95,  0.82) * mis;

    vec3 s_b = sample_ui_px(px - shift_b);
    vec3 s_p = sample_ui_px(px - shift_p);

    float lum_b = luma(s_b);
    float lum_p = luma(s_p);
    float red_p = clamp((s_p.r - s_p.g) * 1.45, 0.0, 1.0);
    float gold_p = clamp((min(s_p.r, s_p.g) - s_p.b) * 1.15, 0.0, 1.0) * (1.0 - red_p * 0.6);
    float warm_p = clamp(red_p * 1.15 + gold_p * 0.55, 0.0, 1.0);
    float cool_b = clamp((max(s_b.b, s_b.g) - s_b.r * 0.75) * 1.15, 0.0, 1.0);

    float cov_blue = clamp((0.97 - lum_b) * 1.05 + cool_b * 0.45 - warm_p * 0.65, 0.0, 1.0);
    float cov_pink = clamp(red_p * 1.10 + gold_p * 0.52 + clamp((0.90 - lum_p) * 0.34, 0.0, 0.38), 0.0, 1.0);
    float deep_k = smoothstep(0.62, 0.92, 1.0 - lum_b);
    cov_blue = max(cov_blue, deep_k * 0.94);
    cov_pink = max(cov_pink, smoothstep(0.76, 0.98, 1.0 - lum_p) * 0.34);

    float white_guard = smoothstep(0.86, 0.97, ui_lum) * smoothstep(0.08, 0.25, 1.0 - ui_sat);
    cov_pink *= mix(1.0, 0.38, white_guard * smoothstep(0.5, 0.9, cov_pink));

    if (cov_blue > 0.001 || cov_pink > 0.001) {
      float inv_p = 6.28318 / max((u_dpi / max(u_lpi, 24.0)) * dpr_norm, 2.5);
      float mesh_b = 0.5 * (cos((px.x * 0.966 + px.y * 0.259) * inv_p) +
                            cos((-px.x * 0.259 + px.y * 0.966) * inv_p));
      float mesh_p = 0.5 * (cos((px.x * 0.259 + px.y * 0.966) * inv_p) +
                            cos((-px.x * 0.966 + px.y * 0.259) * inv_p));
      float f_b = clamp(0.5 + 0.26 * g1.r + 0.16 * g2.g + 0.12 * mesh_b, 0.02, 0.98);
      float f_p = clamp(0.5 + 0.26 * g1.g + 0.16 * g2.b + 0.12 * mesh_p, 0.02, 0.98);

      float soft = mix(0.32, 0.12, clamp(u_grain, 0.0, 1.0));
      float scr_b = mix(cov_blue, smoothstep(f_b - soft, f_b + soft, cov_blue), clamp(u_grain * 0.95, 0.0, 0.95));
      float scr_p = mix(cov_pink, smoothstep(f_p - soft, f_p + soft, cov_pink), clamp(u_grain * 0.95, 0.0, 0.95));
      scr_b = max(scr_b, smoothstep(0.66, 0.94, cov_blue) * (0.95 + 0.05 * g1.r));

      float d_b = clamp(1.08 + u_grain * 0.24 * g1.r + 0.06 * g2.a, 0.4, 2.0);
      float d_p = clamp(1.02 + u_grain * 0.24 * g1.g + 0.06 * g2.a, 0.4, 2.0);

      out_lin = apply_ink_lin(paper, u_ink1_lin, scr_b, d_b);
      out_lin = apply_ink_lin(out_lin, u_ink2_lin, scr_p, d_p);
    }

    float rx1 = abs(uv.x - 0.44) * res.x;
    float rx2 = abs(uv.x - 0.56) * res.x;
    float rmin = min(rx1, rx2);
    float rib = exp(-pow(rmin / (4.0 * u_scale), 2.0));
    float tread = pow(0.5 + 0.5 * cos(px.y * 0.55 / max(u_scale, 1.0)), 2.0);
    out_lin *= (1.0 - 0.025 * u_grain * rib * tread);
  }

  // MODE 3: 1964 CMYK COMIC
  else if (u_mode == 3) {
    float mis = u_misreg_px * dpr_norm;
    vec2 off_c = vec2( 0.84, -0.54) * mis;
    vec2 off_m = vec2(-0.68,  0.73) * mis;
    vec2 off_y = vec2( 0.49,  0.87) * mis;

    vec3 sc = sample_ui_px(px - off_c);
    vec3 sm = sample_ui_px(px - off_m);
    vec3 sy = sample_ui_px(px - off_y);

    float c_cov = cmyk_sep_srgb(sc).x;
    float m_cov = cmyk_sep_srgb(sm).y;
    float y_cov = cmyk_sep_srgb(sy).z;
    vec4 k_here = cmyk_sep_srgb(ui_s);
    float k_raw = 1.0 - ui_max;

    float white_ko = smoothstep(0.86, 0.97, ui_lum) * (1.0 - smoothstep(0.05, 0.14, ui_sat));
    float plate_dens = max(c_cov, max(m_cov, y_cov));
    float ko_scale = mix(1.0, 0.25, white_ko * smoothstep(0.35, 0.80, plate_dens));
    c_cov *= ko_scale;
    m_cov *= ko_scale;
    y_cov *= ko_scale;

    float is_neutral = 1.0 - smoothstep(0.06, 0.16, ui_sat);
    float keyline_w = is_neutral * smoothstep(0.18, 0.48, k_raw);
    float k_scr_in = clamp((k_here.w - 0.08) / 0.92, 0.0, 1.0) * (1.0 - keyline_w);
    float k_key = clamp(k_raw * 1.06, 0.0, 1.0) * keyline_w;

    float inv_period = 1.0 / max((u_dpi / max(u_lpi, 28.0)) * dpr_norm, 3.0);
    float hc = halftone_dot_cs(px, 0.9659258, 0.2588190, inv_period, c_cov, u_dot_gain, g1.r * u_grain);
    float hm = halftone_dot_cs(px, 0.2588190, 0.9659258, inv_period, m_cov, u_dot_gain, g1.g * u_grain);
    float hy = halftone_dot_cs(px, 1.0,       0.0,       inv_period, y_cov, u_dot_gain, g1.b * u_grain);
    float hk = halftone_dot_cs(px, 0.7071068, 0.7071068, inv_period, k_scr_in, u_dot_gain, g1.a * u_grain);
    hk = max(hk, k_key);

    float ig = 1.0 + u_grain * 0.22 * g1.r;
    out_lin = apply_ink_lin(paper, CMYK_Y_LIN, hy, 1.02 * ig);
    out_lin = apply_ink_lin(out_lin, CMYK_M_LIN, hm, 1.06 * ig);
    out_lin = apply_ink_lin(out_lin, CMYK_C_LIN, hc, 1.06 * ig);
    out_lin = apply_ink_lin(out_lin, CMYK_K_LIN, hk, 1.15 * ig);
  }

  // MODE 4: 1982 XEROX ZINE PHOTOCOPY
  else if (u_mode == 4) {
    float d_px = max(0.75 * u_scale, 0.65);
    vec3 bs = (ui_s * 2.5
      + sample_ui_px(px + vec2( d_px,  0.0))
      + sample_ui_px(px + vec2(-d_px,  0.0))
      + sample_ui_px(px + vec2(  0.0,  d_px))
      + sample_ui_px(px + vec2(  0.0, -d_px))) / 6.5;

    float lum_b = dot(bs, vec3(0.42, 0.50, 0.08)) + smoothstep(0.35, 0.90, bs.r + bs.g - bs.b * 2.0) * 0.14;
    float lum_s = dot(ui_s, vec3(0.42, 0.50, 0.08)) + smoothstep(0.35, 0.90, ui_s.r + ui_s.g - ui_s.b * 2.0) * 0.14;
    float dark = clamp(max(1.0 - lum_b, (1.0 - lum_s) * 0.92), 0.0, 1.0);

    float breakup = (0.55 * g1.r + 0.30 * g2.g + 0.15 * g1.b) * 0.24 * u_grain;
    float toner = clamp((dark - 0.27 + breakup) * (1.75 + u_contrast * 2.1) + 0.5, 0.0, 1.0);
    toner *= smoothstep(0.02, 0.11, dark + breakup * 0.45);
    toner = max(toner, smoothstep(0.45, 0.78, 1.0 - lum_s) * (0.88 + 0.12 * g1.r));

    float streak_n = texture(u_grain_tex, vec2(px.x / (180.0 * dpr_norm), 0.13)).g;
    float streak = smoothstep(0.78, 0.96, streak_n) * 0.24 * u_speckle;
    float sp_h = hash21(floor(px / max(u_scale * 0.85, 1.0)));
    float dust = smoothstep(1.0 - 0.0045 * u_speckle, 1.0, sp_h) * 0.72;
    toner = clamp(toner + streak + dust, 0.0, 1.0);

    float edge_px = min(min(px.x, res.x - px.x), min(px.y, res.y - px.y));
    float edge_norm = edge_px / max(min(res.x, res.y), 1.0);
    float border_dark = (1.0 - smoothstep(0.0, 0.026, edge_norm)) * 0.52 * u_vignette;
    toner = clamp(toner + border_dark * (0.7 + 0.3 * g1.r), 0.0, 1.0);

    float d_ton = clamp(1.25 + u_grain * 0.35 * g1.r, 0.5, 2.2);
    out_lin = apply_ink_lin(paper, u_ink1_lin, toner, d_ton);
  }

  // MODE 5: DIRECT THERMAL RECEIPT
  else if (u_mode == 5) {
    float dot_px = max(floor(1.0 * u_scale + 0.5), 2.0);
    vec2 cell_s = floor(px / dot_px);
    vec2 c_base = cell_s * dot_px;

    float d0 = 1.0 - luma(sample_ui_px(c_base + vec2(0.25, 0.25) * dot_px));
    float d1 = 1.0 - luma(sample_ui_px(c_base + vec2(0.75, 0.25) * dot_px));
    float d2 = 1.0 - luma(sample_ui_px(c_base + vec2(0.25, 0.75) * dot_px));
    float d3 = 1.0 - luma(sample_ui_px(c_base + vec2(0.75, 0.75) * dot_px));
    float dark_avg = (d0 + d1 + d2 + d3) * 0.25;
    float dark_max = max(max(d0, d1), max(d2, d3));
    float dark_pix = 1.0 - ui_lum;
    float dark_cell = clamp((mix(dark_avg, dark_max, 0.55) - 0.02) * (0.90 + u_contrast * 0.45), 0.0, 1.0);

    ivec2 b_cell = ivec2(cell_s);
    float bthr = bayer4(b_cell);
    float dithered = step(bthr, dark_cell + g1.r * 0.03 * u_grain);

    float is_neutral_t = 1.0 - smoothstep(0.10, 0.28, ui_sat);
    float sharp_stroke = is_neutral_t * smoothstep(0.42, 0.72, dark_pix);
    float white_ko = smoothstep(0.84, 0.96, ui_lum);
    float cov = max(dithered * (1.0 - white_ko * 0.85), sharp_stroke);

    if (cov > 0.001) {
      float band = texture(u_grain_tex, vec2(0.31, px.y / (80.0 * max(u_scale, 1.0)))).r * 2.0 - 1.0;
      float heat = clamp(1.0 + 0.26 * u_grain * band, 0.62, 1.28);

      float noz_h = hash21(vec2(float(b_cell.x), 7.0));
      float dead_elem = smoothstep(0.995, 0.999, noz_h) * 0.38 * u_speckle;
      cov *= (1.0 - dead_elem);

      out_lin = apply_ink_lin(paper, u_ink1_lin, cov, 1.08 * heat);
    }
  }

  if (u_vignette > 0.001) {
    vec2 dc = uv - 0.5;
    float vig = 1.0 - u_vignette * 0.30 * (dc.x * dc.x * 2.2 + dc.y * dc.y * 1.4);
    float dir_l = 1.0 - u_vignette * 0.07 * clamp(dot(dc, u_light_dir) + 0.5, 0.0, 1.0);
    out_lin *= clamp(vig * dir_l, 0.68, 1.05);
  }
  out_lin *= (1.0 + g1.r * 0.009 * u_grain);

  fragColor = vec4(lin_to_srgb(clamp(out_lin, vec3(0.0), vec3(1.0))), 1.0);
}
`;

  const PRESS_MODES = {
    letterpress: {
      id: 1,
      label: 'Letterpress',
      preset: 'letterpress-broadside',
      stockSpec: '300 DPI · COTTON RAG',
      stockNote: 'numbered copies on cotton stock',
      fieldNote: 'Raking-light Sobel deboss impression, edge ink-squash halo, and subtle woodtype grain over real cotton-rag fibers.',
      paperUrl: './assets/paper_letterpress.png',
      themeColor: '#eee7d5',
      caretColor: '#dc2626',
      uniforms: {
        lpi: 95,
        dot_gain: 0.14,
        misreg_px: 0.0,
        deboss: 1.05,
        light_angle_deg: 135,
        grain: 0.44,
        contrast: 0.40,
        speckle: 0.10,
        paper_strength: 1.12,
        vignette: 0.24,
        ink1: [0.065, 0.060, 0.062],
        ink2: [0.78, 0.14, 0.10],
        dpi: 300,
      },
    },
    riso: {
      id: 2,
      label: 'Risograph',
      preset: 'riso-pink-blue',
      stockSpec: '300 DPI · MUNKEN CREAM',
      stockNote: 'numbered copies on Munken cream',
      fieldNote: 'Two translucent soy-ink drums (Federal Blue + Fluorescent Pink) with drum drift, stochastic grain-touch, and violet overprint.',
      paperUrl: './assets/paper_riso.png',
      themeColor: '#f1ebda',
      caretColor: '#dc2626',
      uniforms: {
        lpi: 72,
        dot_gain: 0.20,
        misreg_px: 2.0,
        deboss: 0.0,
        light_angle_deg: 135,
        grain: 0.50,
        contrast: 0.45,
        speckle: 0.15,
        paper_strength: 1.08,
        vignette: 0.18,
        ink1: [0.10, 0.21, 0.54],
        ink2: [0.98, 0.22, 0.46],
        dpi: 300,
      },
    },
    cmyk: {
      id: 3,
      label: 'CMYK Comic',
      preset: 'cmyk-comic-1964',
      stockSpec: '50 LPI · 1964 NEWSPRINT',
      stockNote: 'numbered copies on 1964 newsprint',
      fieldNote: 'Rotated 4-plate Ben-Day halftone rosettes (15°/75°/0°/45°) with plate misregistration and crisp unscreened K keylines.',
      paperUrl: './assets/paper_cmyk.png',
      themeColor: '#ded0b0',
      caretColor: '#dc2626',
      uniforms: {
        lpi: 50,
        dot_gain: 0.22,
        misreg_px: 1.65,
        deboss: 0.0,
        light_angle_deg: 135,
        grain: 0.42,
        contrast: 0.45,
        speckle: 0.10,
        paper_strength: 1.12,
        vignette: 0.26,
        ink1: [0.09, 0.085, 0.08],
        ink2: [0.86, 0.14, 0.44],
        dpi: 320,
      },
    },
    xerox: {
      id: 4,
      label: 'Xerox 1982',
      preset: 'xerox-zine-1982',
      stockSpec: '300 DPI · PHOTOCOPY BOND',
      stockNote: 'numbered zine copies on bond',
      fieldNote: 'Selenium-drum crushed carbon toner breakup, vertical fuser streaks, electrostatic dust speckle, and dark platen edge shadow.',
      paperUrl: './assets/paper_xerox.png',
      themeColor: '#e7e5df',
      caretColor: '#18181b',
      uniforms: {
        lpi: 65,
        dot_gain: 0.28,
        misreg_px: 0.0,
        deboss: 0.0,
        light_angle_deg: 135,
        grain: 0.58,
        contrast: 0.65,
        speckle: 0.55,
        paper_strength: 1.00,
        vignette: 0.45,
        ink1: [0.06, 0.06, 0.07],
        ink2: [0.06, 0.06, 0.07],
        dpi: 300,
      },
    },
    thermal: {
      id: 5,
      label: 'Thermal',
      preset: 'thermal-receipt',
      stockSpec: '203 DPI · THERMAL ROLL',
      stockNote: 'printed on direct thermal roll',
      fieldNote: 'Crisp 2px 4×4 ordered Bayer dithering on leuco-dye receipt stock with horizontal printhead heat banding and faint dead elements.',
      paperUrl: './assets/paper_thermal.png',
      themeColor: '#f2f0e9',
      caretColor: '#18181b',
      uniforms: {
        lpi: 80,
        dot_gain: 0.15,
        misreg_px: 0.0,
        deboss: 0.0,
        light_angle_deg: 135,
        grain: 0.48,
        contrast: 0.52,
        speckle: 0.35,
        paper_strength: 1.00,
        vignette: 0.12,
        ink1: [0.11, 0.12, 0.15],
        ink2: [0.11, 0.12, 0.15],
        dpi: 203,
      },
    },
    digital: {
      id: 0,
      label: 'Digital Off',
      preset: 'digital-bypass',
      stockSpec: 'RAW DIGITAL UI',
      stockNote: 'raw digital UI (press bypassed)',
      fieldNote: 'Physical print shader bypassed — showing the clean high-contrast digital artwork before it enters the GPU press.',
      paperUrl: './assets/paper_letterpress.png',
      themeColor: '#ffffff',
      caretColor: '#dc2626',
      uniforms: {
        lpi: 72,
        dot_gain: 0.20,
        misreg_px: 0.0,
        deboss: 0.0,
        light_angle_deg: 135,
        grain: 0.0,
        contrast: 0.50,
        speckle: 0.0,
        paper_strength: 0.0,
        vignette: 0.0,
        ink1: [0.08, 0.08, 0.08],
        ink2: [0.78, 0.15, 0.11],
        dpi: 300,
      },
    },
  };

  global.PAPEL_SHADER = {
    PRESS_VS,
    PRESS_FS,
    PRESS_MODES,
    srgbToLinRgb,
  };
})(window);
