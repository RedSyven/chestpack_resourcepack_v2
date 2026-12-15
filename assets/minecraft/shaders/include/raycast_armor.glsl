#ifndef RCA_GLSL
#define RCA_GLSL

// Raycast Armor 3: texture data, corner identification, window bounds.
#define RCA_SIGNATURE ivec4(12, 34, 56, 253)

float rca_texel_float(sampler2D data, ivec2 p) {
    uvec4 b = uvec4(texelFetch(data, p, 0) * 255.0 + 0.5);
    return uintBitsToFloat(b.r | (b.g << 8u) | (b.b << 16u) | (b.a << 24u));
}
uint rca_texel_uint(sampler2D data, ivec2 p) {
    uvec4 b = uvec4(texelFetch(data, p, 0) * 255.0 + 0.5);
    return b.r | (b.g << 8u) | (b.b << 16u) | (b.a << 24u);
}
uint rca_word(sampler2D data, int shift, int i) {
    return rca_texel_uint(data, ivec2(i & ((1 << shift) - 1), 1 + (i >> shift)));
}
float rca_word_float(sampler2D data, int shift, int i) {
    return uintBitsToFloat(rca_word(data, shift, i));
}
vec2 rca_unpack16(uint w) {
    return vec2(float(w & 0xFFFFu), float(w >> 16u));
}
vec2 rca_unpack_s16(uint w) {
    ivec2 v = ivec2(int(w << 16u) >> 16, int(w) >> 16);
    return vec2(v) / 32767.0;
}

bool rca_is_marked(sampler2D data) {
    return ivec4(texelFetch(data, ivec2(0, 0), 0) * 255.0 + 0.5) == RCA_SIGNATURE;
}

#define RCA_HELMET 0
#define RCA_CHESTPLATE 1
#define RCA_LEGGINGS 2
#define RCA_BOOTS 3
// Header (row 0): signature, version/inflation/flags/row width, scale bound,
// box base, reach x4, cylinder x4, body and arm bounds.
struct RcaHeader {
    float inflation;
    bool dyeable;
    int piece;
    int shift;
    float scaleBound;
    int boxBase;
    bool baby;
};
RcaHeader rca_header(sampler2D data) {
    ivec4 h = ivec4(texelFetch(data, ivec2(1, 0), 0) * 255.0 + 0.5);
    RcaHeader r;
    r.inflation = float(h.g) * 0.25;
    r.dyeable = (h.b & 1) != 0;
    r.piece = (h.b >> 1) & 3;
    r.baby = (h.b & 8) != 0;
    r.shift = h.a;
    r.scaleBound = rca_texel_float(data, ivec2(2, 0));
    r.boxBase = int(rca_texel_uint(data, ivec2(3, 0)));
    return r;
}
float rca_reach(sampler2D data, int region) {
    return rca_texel_float(data, ivec2(4 + region, 0));
}

vec3 rca_cyl(sampler2D data, int region) {
    return vec3(rca_texel_float(data, ivec2(8 + 3 * region, 0)), rca_texel_float(data, ivec2(9 + 3 * region, 0)),
                rca_texel_float(data, ivec2(10 + 3 * region, 0)));
}

// UV lattice: a corner's slot (0-3) comes from its UV alone.
ivec2 rca_texel(vec2 uv) {
    return ivec2(floor(uv * vec2(64.0, 32.0) + 0.5));
}
bool rca_head_band(ivec2 t, int piece) {
    if (t.y != 16) return t.y < 16;
    if (t.x == 8) return piece == RCA_HELMET;
    return (t.x % 8) == 0;
}
int rca_label_u(int x, bool head) {
    if (head) return (x % 8 == 0 && x >= 0 && x <= 64) ? (x / 8) & 1 : -1;
    if (x % 4 != 0 || x < 0 || x > 56) return -1;
    if (x <= 16 || x >= 40) return (x / 4) & 1;
    return x == 20 ? 1 : x == 28 ? 0 : x == 32 ? 1 : x == 36 ? 1 : -1;
}
int rca_label_v(int y, bool head) {
    if (head) return y == 0 ? 1 : y == 8 ? 0 : y == 16 ? 1 : -1;
    return y == 16 ? 1 : y == 20 ? 0 : y == 32 ? 1 : -1;
}
int rca_slot(ivec2 t, int piece) {
    bool head = rca_head_band(t, piece);
    int lu = rca_label_u(t.x, head), lv = rca_label_v(t.y, head);
    return (lu < 0 || lv < 0) ? -1 : lu * 2 + lv;
}
// Carrier faces: head and leg WEST, body and arm SOUTH.
// Region of a carrier corner: 0 head, 1 body, 2 arm, 3 leg; -1 if none.
int rca_carrier_region(ivec2 t, int piece) {
    bool head = rca_head_band(t, piece);
    ivec4 r[4] = ivec4[4](ivec4(0, 8, 8, 16), ivec4(32, 20, 40, 32), ivec4(52, 20, 56, 32), ivec4(0, 20, 4, 32));
    for (int i = 0; i < 4; i++) {
        if ((i == 0) != head) continue;
        if ((t.x == r[i].x || t.x == r[i].z) && (t.y == r[i].y || t.y == r[i].w)) return i;
    }
    return -1;
}
bool rca_carrier_corner(ivec2 t, int piece) {
    return rca_carrier_region(t, piece) >= 0;
}
// UV of a carrier region's corner by slot: bit 0 picks v, bit 1 picks u
// (flipped for body and arm, matching rca_slot's lattice labels).
vec2 rca_slot_uv(vec4 rect, bool flipU, int s) {
    return vec2((s >= 2) != flipU ? rect.z : rect.x, (s & 1) == 1 ? rect.w : rect.y);
}
// A corner on a region border may belong to either region: take the larger.
float rca_corner_reach(sampler2D data, ivec2 t, int piece) {
    if (rca_head_band(t, piece)) return rca_reach(data, 0);
    float r = 0.0;
    if (t.x <= 16) r = max(r, rca_reach(data, 3));
    if (t.x >= 16 && t.x <= 40) r = max(r, rca_reach(data, 1));
    if (t.x >= 40) r = max(r, rca_reach(data, 2));
    return r;
}
vec3 rca_corner_cyl(sampler2D data, ivec2 t, int piece) {
    if (rca_head_band(t, piece)) return rca_cyl(data, 0);
    vec3 c = vec3(0.0);
    if (t.x <= 16) { vec3 k = rca_cyl(data, 3); c = vec3(min(c.x, k.x), max(c.y, k.y), max(c.z, k.z)); }
    if (t.x >= 16 && t.x <= 40) { vec3 k = rca_cyl(data, 1); c = vec3(min(c.x, k.x), max(c.y, k.y), max(c.z, k.z)); }
    if (t.x >= 40) { vec3 k = rca_cyl(data, 2); c = vec3(min(c.x, k.x), max(c.y, k.y), max(c.z, k.z)); }
    return c;
}

// Screen bounds of shapes that each hold all of a part's geometry.
bool rca_sphere_bounds(vec4 A, vec4 W, vec3 c, float r, out vec2 bounds) {
    float ac = dot(A.xyz, c) + A.w, wc = dot(W.xyz, c) + W.w;
    float a2 = wc * wc - r * r * dot(W.xyz, W.xyz);
    if (a2 <= 0.0 || wc <= 0.0) return false;
    float b = ac * wc - r * r * dot(A.xyz, W.xyz);
    float c0 = ac * ac - r * r * dot(A.xyz, A.xyz);
    float disc = max(b * b - a2 * c0, 0.0);
    float s = sqrt(disc);
    bounds = vec2((b - s) / a2, (b + s) / a2);
    return true;
}

// Also valid when the shape crosses the camera plane.
vec2 rca_sphere_bounds_clipped(vec4 A, vec4 W, vec3 c, float r) {
    vec2 b;
    if (rca_sphere_bounds(A, W, c, r, b)) return b;
    float ac = dot(A.xyz, c) + A.w, wc = dot(W.xyz, c) + W.w;
    float a2 = wc * wc - r * r * dot(W.xyz, W.xyz);
    float bb = ac * wc - r * r * dot(A.xyz, W.xyz);
    float c0 = ac * ac - r * r * dot(A.xyz, A.xyz);
    float disc = bb * bb - a2 * c0;
    vec2 res = vec2(-4.0, 4.0);
    if (abs(a2) > 1e-12 && disc >= 0.0) {
        float s = sqrt(disc);
        for (int i = 0; i < 2; i++) {
            float k = (bb + (i == 0 ? -s : s)) / a2;
            float side = ac - k * wc;
            if (side < 0.0) res.y = min(res.y, k);
            else if (side > 0.0) res.x = max(res.x, k);
        }
    }
    return res;
}

int rca_sphere_outside(vec4 X, vec4 Y, vec4 W, vec3 c, float r) {
    vec4 P[5] = vec4[5](W + X, W - X, W + Y, W - Y, W);
    for (int i = 0; i < 5; i++)
        if (dot(P[i].xyz, c) + P[i].w < -r * length(P[i].xyz)) return i + 1;
    return 0;
}

bool rca_disk_bounds(vec4 A, vec4 W, vec3 c, vec3 n, float r, out vec2 b) {
    vec3 A3 = A.xyz - dot(A.xyz, n) * n, W3 = W.xyz - dot(W.xyz, n) * n;
    float ac = dot(A.xyz, c) + A.w, wc = dot(W.xyz, c) + W.w;
    float a2 = wc * wc - r * r * dot(W3, W3);
    if (a2 <= 0.0 || wc <= 0.0) return false;
    float bb = ac * wc - r * r * dot(A3, W3);
    float c0 = ac * ac - r * r * dot(A3, A3);
    float s = sqrt(max(bb * bb - a2 * c0, 0.0));
    b = vec2((bb - s) / a2, (bb + s) / a2);
    return true;
}
float rca_cyl_ext(vec4 R, vec3 n, float hl, float r) {
    float rn = dot(R.xyz, n);
    return abs(rn) * hl + r * sqrt(max(dot(R.xyz, R.xyz) - rn * rn, 0.0));
}
vec2 rca_obb_bounds(vec4 A, vec4 W, vec3 c, mat3 E, vec3 h);
vec2 rca_cyl_bounds(vec4 A, vec4 W, vec3 cm, vec3 n, float hl, float r) {
    vec2 b0, b1;
    if (rca_disk_bounds(A, W, cm - n * hl, n, r, b0) && rca_disk_bounds(A, W, cm + n * hl, n, r, b1))
        return vec2(min(b0.x, b1.x), max(b0.y, b1.y));
    vec3 e1 = normalize(cross(n, abs(n.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0)));
    return rca_obb_bounds(A, W, cm, mat3(e1, cross(n, e1), n), vec3(r, r, hl));
}
int rca_cyl_outside(vec4 X, vec4 Y, vec4 W, vec3 cm, vec3 n, float hl, float r) {
    vec4 P[5] = vec4[5](W + X, W - X, W + Y, W - Y, W);
    for (int i = 0; i < 5; i++)
        if (dot(P[i].xyz, cm) + P[i].w < -rca_cyl_ext(P[i], n, hl, r)) return i + 1;
    return 0;
}
float rca_obb_ext(vec4 R, mat3 E, vec3 h) {
    return dot(abs(R.xyz * E), h);
}
vec2 rca_obb_bounds(vec4 A, vec4 W, vec3 c, mat3 E, vec3 h) {
    float ac = dot(A.xyz, c) + A.w, wc = dot(W.xyz, c) + W.w;
    float ew = rca_obb_ext(W, E, h);
    if (wc - ew > 0.0) {
        vec2 b = vec2(1e30, -1e30);
        for (int i = 0; i < 8; i++) {
            vec3 p = c + E * (vec3((i & 1) != 0 ? 1.0 : -1.0, (i & 2) != 0 ? 1.0 : -1.0, (i & 4) != 0 ? 1.0 : -1.0) * h);
            float x = (dot(A.xyz, p) + A.w) / (dot(W.xyz, p) + W.w);
            b = vec2(min(b.x, x), max(b.y, x));
        }
        return b;
    }
    float up = -1e30, lo = 1e30;
    float xs[8], ws[8];
    for (int i = 0; i < 8; i++) {
        vec3 p = c + E * (vec3((i & 1) != 0 ? 1.0 : -1.0, (i & 2) != 0 ? 1.0 : -1.0, (i & 4) != 0 ? 1.0 : -1.0) * h);
        xs[i] = dot(A.xyz, p) + A.w; ws[i] = dot(W.xyz, p) + W.w;
        if (ws[i] > 0.0) { up = max(up, xs[i] / ws[i]); lo = min(lo, xs[i] / ws[i]); }
    }
    if (up < -1e29) return vec2(-4.0, 4.0);
    bool upOk = true, loOk = true;
    for (int i = 0; i < 8; i++) {
        if (ws[i] > 0.0) continue;
        if (xs[i] - up * ws[i] > 0.0) upOk = false;
        if (xs[i] - lo * ws[i] < 0.0) loOk = false;
    }
    return vec2(loOk ? lo : -4.0, upOk ? up : 4.0);
}
int rca_obb_outside(vec4 X, vec4 Y, vec4 W, vec3 c, mat3 E, vec3 h) {
    vec4 P[5] = vec4[5](W + X, W - X, W + Y, W - Y, W);
    for (int i = 0; i < 5; i++)
        if (dot(P[i].xyz, c) + P[i].w < -rca_obb_ext(P[i], E, h)) return i + 1;
    return 0;
}

// Upright windows: assume no roll past these tolerances (degrees).
#ifndef RCA_UPRIGHT_BODY_TOLERANCE
#define RCA_UPRIGHT_BODY_TOLERANCE 10.0
#endif
#ifndef RCA_UPRIGHT_ARM_TOLERANCE
#define RCA_UPRIGHT_ARM_TOLERANCE 25.0
#endif
bool rca_upright_box(sampler2D data, ivec2 t, float inflation, vec3 P, vec3 n, float sb,
                      out vec3 c, out mat3 E, out vec3 h) {
    int k;
    ivec4 r;
    vec3 hb;
    if (t.x >= 32 && t.x <= 40 && t.y >= 20 && t.y <= 32) { k = 0; r = ivec4(32, 20, 40, 32); hb = (vec3(4.0, 6.0, 2.0) + inflation) / 16.0; }
    else if (t.x >= 52 && t.x <= 56 && t.y >= 20 && t.y <= 32) { k = 1; r = ivec4(52, 20, 56, 32); hb = (vec3(2.0, 6.0, 2.0) + inflation) / 16.0; }
    else return false;
    vec3 lo, hi;
    for (int i = 0; i < 3; i++) {
        lo[i] = rca_texel_float(data, ivec2(20 + 6 * k + i, 0));
        hi[i] = rca_texel_float(data, ivec2(23 + 6 * k + i, 0));
    }
    if (lo == vec3(0.0) && hi == vec3(0.0)) return false;
    vec3 vp = vec3(0.0, 1.0, 0.0) - n.y * n;
    float vl = length(vp);
    float sd = sin(radians(k == 0 ? RCA_UPRIGHT_BODY_TOLERANCE : RCA_UPRIGHT_ARM_TOLERANCE)) / max(vl, 1e-6);
    if (vl < 0.3 || sd >= 0.999) return false;
    float cd = sqrt(1.0 - sd * sd);
    vec3 cb = vec3(hb.x * (1.0 - 2.0 * float(t.x - r.x) / float(r.z - r.x)),
                   hb.y * (2.0 * float(t.y - r.y) / float(r.w - r.y) - 1.0), hb.z);
    vec3 rlo = min(lo - cb, vec3(0.0)), rhi = max(hi - cb, vec3(0.0));
    if (k == 1) {
        float m = max(abs(lo.x), abs(hi.x)) + hb.x;
        rlo.x = -m; rhi.x = m;
    }
// An upside-down wearer has the same normal: bound both ways up.
#ifndef RCA_UPRIGHT_NEVER_UPSIDE_DOWN
    {
        vec2 m = max(abs(rlo.xy), abs(rhi.xy));
        rlo.xy = -m; rhi.xy = m;
    }
#endif
    vec2 q[4] = vec2[4](rlo.xy, vec2(rhi.x, rlo.y), rhi.xy, vec2(rlo.x, rhi.y));
    vec2 mn = vec2(1e30), mx = vec2(-1e30);
    float rad = 0.0;
    for (int i = 0; i < 4; i++) {
        rad = max(rad, length(q[i]));
        for (int j = -1; j <= 1; j++) {
            float s = sd * float(j), cc = j == 0 ? 1.0 : cd;
            vec2 p = vec2(cc * q[i].x - s * q[i].y, s * q[i].x + cc * q[i].y);
            mn = min(mn, p); mx = max(mx, p);
        }
    }
    float bulge = rad * (1.0 - cd);
    rlo = vec3(mn - bulge, rlo.z) * sb;
    rhi = vec3(mx + bulge, rhi.z) * sb;
    vec3 ey = -normalize(vp), ez = n, ex = cross(ey, ez);
    E = mat3(ex, ey, ez);
    float pad = 0.02 * length(max(abs(rlo), abs(rhi))) + 1e-4;
    h = 0.5 * (rhi - rlo) * 1.001 + pad;
    c = P + E * (0.5 * (rlo + rhi));
    return true;
}

// Vanilla humanoid armor layout (64x32).
void rca_box(int kind, out vec2 origin, out vec3 dims) {
    origin = kind == 0 ? vec2(0.0, 0.0) : kind == 1 ? vec2(16.0, 16.0)
           : kind == 2 ? vec2(40.0, 16.0) : vec2(0.0, 16.0);
    dims = kind == 0 ? vec3(8.0, 8.0, 8.0) : kind == 1 ? vec3(8.0, 12.0, 4.0) : vec3(4.0, 12.0, 4.0);
}
vec4 rca_box_rect(vec2 o, vec3 s, int face) {
    float w = s.x, h = s.y, d = s.z;
    if (face == 0) return vec4(o.x + d, o.y, o.x + d + w, o.y + d);
    if (face == 1) return vec4(o.x + d + w, o.y, o.x + d + 2.0 * w, o.y + d);
    if (face == 2) return vec4(o.x, o.y + d, o.x + d, o.y + d + h);
    if (face == 3) return vec4(o.x + d, o.y + d, o.x + d + w, o.y + d + h);
    if (face == 4) return vec4(o.x + d + w, o.y + d, o.x + 2.0 * d + w, o.y + d + h);
    return vec4(o.x + 2.0 * d + w, o.y + d, o.x + 2.0 * d + 2.0 * w, o.y + d + h);
}
vec4 rca_face_rect(int kind, int face) {
    vec2 o; vec3 s; rca_box(kind, o, s);
    return rca_box_rect(o, s, face);
}

// Baby armor (26.1+ humanoid_baby layer, 64x64 UVs): one box per part, and
// left and right limbs have their own UVs. From HumanoidModel.createBabyArmorMesh
// (zombie, husk, drowned, frostbite). grow is the per-axis CubeDeformation:
// outer (-0.1, 0.5, 0.3) for head, chest and feet; inner extended by -0.1 for
// waist and legs. Ids: 1 head, 2 chest body, 3/4 right/left arm, 5 waist,
// 6/7 right/left leg, 8/9 right/left foot (vanilla's names for the feet are
// swapped: the wearer's right foot is "left_foot", texOffs 0, 29, mirrored).
void rca_baby_box(int id, out vec2 uv, out vec3 dims, out vec3 grow) {
    uv = id == 1 ? vec2(0.0, 0.0) : id == 2 ? vec2(0.0, 17.0) : id == 3 ? vec2(30.0, 25.0)
       : id == 4 ? vec2(30.0, 17.0) : id == 5 ? vec2(0.0, 36.0) : id == 6 ? vec2(18.0, 17.0)
       : id == 7 ? vec2(18.0, 24.0) : id == 8 ? vec2(0.0, 29.0) : vec2(0.0, 25.0);
    dims = id == 1 ? vec3(9.0, 8.0, 8.0) : id == 2 ? vec3(6.0, 5.0, 3.0) : (id == 3 || id == 4) ? vec3(2.0, 5.0, 3.0)
         : id == 5 ? vec3(5.9, 2.0, 2.9) : (id == 6 || id == 7) ? vec3(3.0, 4.0, 3.0) : vec3(3.0, 1.0, 3.0);
    grow = (id >= 5 && id <= 7) ? vec3(-0.2, 0.2, 0.2) : vec3(-0.1, 0.5, 0.3);
}
// Carrier face: head, legs and boots WEST, body and arms SOUTH (as for adults).
int rca_baby_face(int id) {
    return (id >= 2 && id <= 5) ? 5 : 2;
}
vec4 rca_baby_rect(int id) {
    vec2 o; vec3 s, g;
    rca_baby_box(id, o, s, g);
    return rca_box_rect(o, s, rca_baby_face(id));
}
int rca_baby_region(int id) {
    return id == 1 ? 0 : (id == 2 || id == 5) ? 1 : (id == 3 || id == 4) ? 2 : 3;
}
// Part table index (body 0, head 1, right/left arm 2/3, leg 4/5, foot 6/7).
int rca_baby_part(int id) {
    return id == 1 ? 1 : (id == 2 || id == 5) ? 0 : id == 3 ? 2 : id == 4 ? 3
         : id == 6 ? 4 : id == 7 ? 5 : id == 8 ? 6 : 7;
}
// A vertex on a carrier corner: its part id (slot 0-3 from its corner); 0 if none.
int rca_baby_carrier(vec2 p, int piece, out int slot) {
    slot = 0;
    for (int id = 1; id <= 9; id++) {
        bool inPiece = piece == RCA_HELMET ? id == 1 : piece == RCA_CHESTPLATE ? (id >= 2 && id <= 4)
                     : piece == RCA_LEGGINGS ? (id >= 5 && id <= 7) : id >= 8;
        if (!inPiece) continue;
        vec4 r = rca_baby_rect(id);
        bool u0 = abs(p.x - r.x) < 0.02, u1 = abs(p.x - r.z) < 0.02;
        bool v0 = abs(p.y - r.y) < 0.02, v1 = abs(p.y - r.w) < 0.02;
        if ((u0 || u1) && (v0 || v1)) {
            slot = (u1 ? 2 : 0) + (v1 ? 1 : 0);
            return id;
        }
    }
    return 0;
}
bool rca_identify(vec4 rect, out int kind, out int face) {
    kind = rect.y < 16.0 ? 0 : rect.x >= 40.0 ? 2 : rect.x >= 16.0 ? 1 : 3;
    vec2 o; vec3 dims;
    rca_box(kind, o, dims);
    float w = dims.x, d = dims.z;
    vec2 r = rect.xy - o;
    face = r.y < d ? (r.x < d + w ? 0 : 1)
         : (r.x < d ? 2 : r.x < d + w ? 3 : r.x < 2.0 * d + w ? 4 : 5);
    return all(lessThan(abs(rca_face_rect(kind, face) - rect), vec4(0.25)));
}
bool rca_is_carrier(int kind, int face) {
    return (kind == 0 || kind == 3) ? face == 2 : face == 5;
}
// Texel -> box space for one face.
void rca_face_map(int face, vec4 r, vec3 hb, out vec3 L0, out vec3 Lu, out vec3 Lv, out vec3 N) {
    float W = r.z - r.x, H = r.w - r.y;
    if (face == 0) {
        L0 = vec3(-hb.x, -hb.y, hb.z); Lu = vec3(2.0 * hb.x / W, 0, 0); Lv = vec3(0, 0, -2.0 * hb.z / H); N = vec3(0, -1, 0);
    } else if (face == 1) {
        L0 = vec3(-hb.x, hb.y, hb.z); Lu = vec3(2.0 * hb.x / W, 0, 0); Lv = vec3(0, 0, -2.0 * hb.z / H); N = vec3(0, 1, 0);
    } else if (face == 2) {
        L0 = vec3(-hb.x, -hb.y, hb.z); Lu = vec3(0, 0, -2.0 * hb.z / W); Lv = vec3(0, 2.0 * hb.y / H, 0); N = vec3(-1, 0, 0);
    } else if (face == 3) {
        L0 = vec3(-hb.x, -hb.y, -hb.z); Lu = vec3(2.0 * hb.x / W, 0, 0); Lv = vec3(0, 2.0 * hb.y / H, 0); N = vec3(0, 0, -1);
    } else if (face == 4) {
        L0 = vec3(hb.x, -hb.y, -hb.z); Lu = vec3(0, 0, 2.0 * hb.z / W); Lv = vec3(0, 2.0 * hb.y / H, 0); N = vec3(1, 0, 0);
    } else {
        L0 = vec3(hb.x, -hb.y, hb.z); Lu = vec3(-2.0 * hb.x / W, 0, 0); Lv = vec3(0, 2.0 * hb.y / H, 0); N = vec3(0, 0, 1);
    }
}

vec2 rca_slab(vec3 o, vec3 invD, vec3 lo, vec3 hi) {
    vec3 t0 = (lo - o) * invD, t1 = (hi - o) * invD;
    vec3 tn = min(t0, t1), tf = max(t0, t1);
    return vec2(max(max(tn.x, tn.y), tn.z), min(min(tf.x, tf.y), tf.z));
}

mat3 rca_quat_mat(vec4 q) {
    q /= max(length(q), 1e-6);
    float x = q.x, y = q.y, z = q.z, w = q.w;
    return mat3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w),
                2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w),
                2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y));
}

#endif
