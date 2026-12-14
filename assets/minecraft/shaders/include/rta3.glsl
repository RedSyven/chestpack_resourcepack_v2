// Raycast Armor 3: 3D cube models on humanoid equipment, any GPU.
//
// Vertex stage: each armor vertex finds its corner slot from its UV (a fixed
// lattice over the 64x32 layout, so slots never change with batching). Only
// one face per box carries the model (its carrier face); the carrier's four
// corners each move to the screen-space bound of a sphere around themselves
// that holds all of the part's geometry, so the carrier window covers the
// part from any angle and distance.
// Fragment stage: the rasterizer interpolates every corner's original
// position and UV; the three corners of the pixel's triangle give the face,
// and so the limb's full pose, scale and mirroring. Non-carrier faces are
// discarded at once; carrier pixels ray-cast the part's cubes through a BVH
// and write the hit's depth.
#ifndef RTA3_GLSL
#define RTA3_GLSL

#define RTA3_SIGNATURE ivec4(12, 34, 56, 253)

// ── Data texture ─────────────────────────────────────────────────────────────
float rta3_texel_float(sampler2D data, ivec2 p) {
    uvec4 b = uvec4(texelFetch(data, p, 0) * 255.0 + 0.5);
    return uintBitsToFloat(b.r | (b.g << 8u) | (b.b << 16u) | (b.a << 24u));
}
uint rta3_texel_uint(sampler2D data, ivec2 p) {
    uvec4 b = uvec4(texelFetch(data, p, 0) * 255.0 + 0.5);
    return b.r | (b.g << 8u) | (b.b << 16u) | (b.a << 24u);
}
// Stream word i: rows of 2^shift texels from row 1.
uint rta3_word(sampler2D data, int shift, int i) {
    return rta3_texel_uint(data, ivec2(i & ((1 << shift) - 1), 1 + (i >> shift)));
}
float rta3_word_float(sampler2D data, int shift, int i) {
    return uintBitsToFloat(rta3_word(data, shift, i));
}
vec2 rta3_unpack16(uint w) {
    return vec2(float(w & 0xFFFFu), float(w >> 16u));
}
vec2 rta3_unpack_s16(uint w) {
    ivec2 v = ivec2(int(w << 16u) >> 16, int(w) >> 16);   // sign-extend each half
    return vec2(v) / 32767.0;
}

bool rta3_is_marked(sampler2D data) {
    return ivec4(texelFetch(data, ivec2(0, 0), 0) * 255.0 + 0.5) == RTA3_SIGNATURE;
}

// Header row 0: px1 = (3, inflation * 4, flags, log2 row width), flags bit 0
// dyeable, bits 1-2 piece (0 helmet, 1 chestplate, 2 leggings, 3 boots);
// px2 scale bound f32; px3 box base u32; px4-7 reach f32 (head, body, arms,
// legs; 0 = no geometry); px8-19 cylinder (axial min, axial max, radius) per
// region about each carrier corner's normal (all zero in older exports: the
// reach sphere alone bounds them); px20-25 / px26-31 body / arm geometry
// bounds in box space (upright windows only).
#define RTA3_HELMET 0
#define RTA3_CHESTPLATE 1
#define RTA3_LEGGINGS 2
#define RTA3_BOOTS 3
struct Rta3Header {
    float inflation;
    bool dyeable;
    int piece;
    int shift;
    float scaleBound;
    int boxBase;
};
Rta3Header rta3_header(sampler2D data) {
    ivec4 h = ivec4(texelFetch(data, ivec2(1, 0), 0) * 255.0 + 0.5);
    Rta3Header r;
    r.inflation = float(h.g) * 0.25;
    r.dyeable = (h.b & 1) != 0;
    r.piece = (h.b >> 1) & 3;
    r.shift = h.a;
    r.scaleBound = rta3_texel_float(data, ivec2(2, 0));
    r.boxBase = int(rta3_texel_uint(data, ivec2(3, 0)));
    return r;
}
float rta3_reach(sampler2D data, int region) {
    return rta3_texel_float(data, ivec2(4 + region, 0));
}

vec3 rta3_cyl(sampler2D data, int region) {
    return vec3(rta3_texel_float(data, ivec2(8 + 3 * region, 0)), rta3_texel_float(data, ivec2(9 + 3 * region, 0)),
                rta3_texel_float(data, ivec2(10 + 3 * region, 0)));
}

// ── UV lattice (vertex stage) ───────────────────────────────────────────────
// A vertex's UV is a corner of its face's rect on the 64x32 layout. Every
// rect edge position has a label (0/1) chosen so each face's left/right and
// top/bottom edges differ: slot = 2 * label(u) + label(v) gives a face's four
// corners four different slots from the UV alone. Head (v <= 16) and the
// lower boxes (v >= 16) use different u tables; they meet only at (8, 16),
// which the piece type settles (helmets draw the head, leggings and boots the
// legs; chestplates have no vertex there).
ivec2 rta3_texel(vec2 uv) {
    return ivec2(floor(uv * vec2(64.0, 32.0) + 0.5));
}
bool rta3_head_band(ivec2 t, int piece) {
    if (t.y != 16) return t.y < 16;
    if (t.x == 8) return piece == RTA3_HELMET;
    return (t.x % 8) == 0;
}
int rta3_label_u(int x, bool head) {
    if (head) return (x % 8 == 0 && x >= 0 && x <= 64) ? (x / 8) & 1 : -1;
    if (x % 4 != 0 || x < 0 || x > 56) return -1;
    if (x <= 16 || x >= 40) return (x / 4) & 1;
    return x == 20 ? 1 : x == 28 ? 0 : x == 32 ? 1 : x == 36 ? 1 : -1;
}
int rta3_label_v(int y, bool head) {
    if (head) return y == 0 ? 1 : y == 8 ? 0 : y == 16 ? 1 : -1;
    return y == 16 ? 1 : y == 20 ? 0 : y == 32 ? 1 : -1;
}
int rta3_slot(ivec2 t, int piece) {
    bool head = rta3_head_band(t, piece);
    int lu = rta3_label_u(t.x, head), lv = rta3_label_v(t.y, head);
    return (lu < 0 || lv < 0) ? -1 : lu * 2 + lv;
}
// Carrier faces: head WEST, body SOUTH, arm SOUTH, leg WEST (texel rects).
// Their corners are shared with the fewest other faces in the layout.
bool rta3_carrier_corner(ivec2 t, int piece) {
    bool head = rta3_head_band(t, piece);
    ivec4 r[4] = ivec4[4](ivec4(0, 8, 8, 16), ivec4(32, 20, 40, 32), ivec4(52, 20, 56, 32), ivec4(0, 20, 4, 32));
    for (int i = 0; i < 4; i++) {
        if ((i == 0) != head) continue;
        if ((t.x == r[i].x || t.x == r[i].z) && (t.y == r[i].y || t.y == r[i].w)) return true;
    }
    return false;
}
// Largest reach among the regions this corner may belong to (a corner on a
// boundary between two regions could be either). 0: nothing to draw.
float rta3_corner_reach(sampler2D data, ivec2 t, int piece) {
    if (rta3_head_band(t, piece)) return rta3_reach(data, 0);
    float r = 0.0;
    if (t.x <= 16) r = max(r, rta3_reach(data, 3));
    if (t.x >= 16 && t.x <= 40) r = max(r, rta3_reach(data, 1));
    if (t.x >= 40) r = max(r, rta3_reach(data, 2));
    return r;
}
// The same union for the cylinders (one axis: the vertex's own normal, so
// candidates merge as the widest axial range and radius).
vec3 rta3_corner_cyl(sampler2D data, ivec2 t, int piece) {
    if (rta3_head_band(t, piece)) return rta3_cyl(data, 0);
    vec3 c = vec3(0.0);
    if (t.x <= 16) { vec3 k = rta3_cyl(data, 3); c = vec3(min(c.x, k.x), max(c.y, k.y), max(c.z, k.z)); }
    if (t.x >= 16 && t.x <= 40) { vec3 k = rta3_cyl(data, 1); c = vec3(min(c.x, k.x), max(c.y, k.y), max(c.z, k.z)); }
    if (t.x >= 40) { vec3 k = rta3_cyl(data, 2); c = vec3(min(c.x, k.x), max(c.y, k.y), max(c.z, k.z)); }
    return c;
}

// Screen bounds of a sphere through the world -> clip matrix M (any
// projective matrix: view bobbing and orthographic previews included).
// For NDC x = (A.p) / (W.p) the tangent planes (A - kW).p = 0 give
//   k^2 [(W.C)^2 - r^2 |W3|^2] - 2k [(A.C)(W.C) - r^2 A3.W3] + [(A.C)^2 - r^2 |A3|^2] = 0.
// Returns (min, max); false when the sphere reaches w <= 0 (unbounded).
bool rta3_sphere_bounds(vec4 A, vec4 W, vec3 c, float r, out vec2 bounds) {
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

// Screen bounds of the part of a sphere in front of the camera (w > 0), for a
// sphere that may cross the camera plane. Any shape inside the half-space
// A.p - k W.p <= 0 has x / w <= k wherever w > 0 (>= k for the other side),
// whether or not it crosses the plane. The planes A.p = k W.p all hold the
// camera's own axis line A.p = W.p = 0; the sphere's two tangent planes among
// them are the quadratic's roots, and the side the centre lies on says which
// bound each one gives. Wholly in front these are the usual exact bounds; a
// side with no such plane (the axis line pierces the sphere) is unbounded
// (+-4, clamped by the caller). Needs w > 0 somewhere on the sphere
// (rta3_sphere_outside culls the rest).
vec2 rta3_sphere_bounds_clipped(vec4 A, vec4 W, vec3 c, float r) {
    vec2 b;
    if (rta3_sphere_bounds(A, W, c, r, b)) return b;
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
            float side = ac - k * wc;                 // centre's side of A.p - k W.p
            if (side < 0.0) res.y = min(res.y, k);
            else if (side > 0.0) res.x = max(res.x, k);
        }
    }
    return res;
}

// Which view boundary a sphere lies wholly outside of: 0 none, 1 left,
// 2 right, 3 bottom, 4 top, 5 behind the camera. Planes in world space from
// the world -> clip rows (inside: P.(p, 1) >= 0).
int rta3_sphere_outside(vec4 X, vec4 Y, vec4 W, vec3 c, float r) {
    vec4 P[5] = vec4[5](W + X, W - X, W + Y, W - Y, W);
    for (int i = 0; i < 5; i++)
        if (dot(P[i].xyz, c) + P[i].w < -r * length(P[i].xyz)) return i + 1;
    return 0;
}

// ── Window bounds of a cylinder and of an oriented box ─────────────────────
// Each shape holds all of the part's geometry; the vertex stage intersects
// the bounds of every shape it has (each alone is valid).
// Disk (centre c, unit normal n, radius r): the sphere tangent condition with
// the components perpendicular to n. False unless wholly in front (w > 0).
bool rta3_disk_bounds(vec4 A, vec4 W, vec3 c, vec3 n, float r, out vec2 b) {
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
// Half-width of R.p over a cylinder (axis n through cm, half length hl, radius r).
float rta3_cyl_ext(vec4 R, vec3 n, float hl, float r) {
    float rn = dot(R.xyz, n);
    return abs(rn) * hl + r * sqrt(max(dot(R.xyz, R.xyz) - rn * rn, 0.0));
}
// A cylinder is the convex hull of its end disks: in front of the camera its
// screen box is the union of theirs. Crossing the camera plane: per side, as
// for the sphere (only a side reaching toward the plane is unbounded).
vec2 rta3_obb_bounds(vec4 A, vec4 W, vec3 c, mat3 E, vec3 h);
vec2 rta3_cyl_bounds(vec4 A, vec4 W, vec3 cm, vec3 n, float hl, float r) {
    vec2 b0, b1;
    if (rta3_disk_bounds(A, W, cm - n * hl, n, r, b0) && rta3_disk_bounds(A, W, cm + n * hl, n, r, b1))
        return vec2(min(b0.x, b1.x), max(b0.y, b1.y));
    // Crossing the camera plane: bound the box around the cylinder.
    vec3 e1 = normalize(cross(n, abs(n.x) < 0.9 ? vec3(1.0, 0.0, 0.0) : vec3(0.0, 1.0, 0.0)));
    return rta3_obb_bounds(A, W, cm, mat3(e1, cross(n, e1), n), vec3(r, r, hl));
}
int rta3_cyl_outside(vec4 X, vec4 Y, vec4 W, vec3 cm, vec3 n, float hl, float r) {
    vec4 P[5] = vec4[5](W + X, W - X, W + Y, W - Y, W);
    for (int i = 0; i < 5; i++)
        if (dot(P[i].xyz, cm) + P[i].w < -rta3_cyl_ext(P[i], n, hl, r)) return i + 1;
    return 0;
}
// Oriented box: centre c, unit axes (columns of E), half extents h.
float rta3_obb_ext(vec4 R, mat3 E, vec3 h) {
    return dot(abs(R.xyz * E), h);
}
vec2 rta3_obb_bounds(vec4 A, vec4 W, vec3 c, mat3 E, vec3 h) {
    float ac = dot(A.xyz, c) + A.w, wc = dot(W.xyz, c) + W.w;
    float ew = rta3_obb_ext(W, E, h);
    if (wc - ew > 0.0) {
        vec2 b = vec2(1e30, -1e30);
        for (int i = 0; i < 8; i++) {
            vec3 p = c + E * (vec3((i & 1) != 0 ? 1.0 : -1.0, (i & 2) != 0 ? 1.0 : -1.0, (i & 4) != 0 ? 1.0 : -1.0) * h);
            float x = (dot(A.xyz, p) + A.w) / (dot(W.xyz, p) + W.w);
            b = vec2(min(b.x, x), max(b.y, x));
        }
        return b;
    }
    // Crossing the camera plane: the tightest half-spaces A.p - k W.p <= 0
    // (>= 0) holding all eight corners, as for the sphere. k must reach the
    // corners in front (x / w) and keep those behind on the same side.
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
int rta3_obb_outside(vec4 X, vec4 Y, vec4 W, vec3 c, mat3 E, vec3 h) {
    vec4 P[5] = vec4[5](W + X, W - X, W + Y, W - Y, W);
    for (int i = 0; i < 5; i++)
        if (dot(P[i].xyz, c) + P[i].w < -rta3_obb_ext(P[i], E, h)) return i + 1;
    return 0;
}

// Upright-pose windows (opt-in, RTA3_UPRIGHT). A body or arm carrier (SOUTH)
// face turned only by yaw and by pitch about its own sideways axis has its
// box "up" (-y) along world up projected onto the face: walking, crouching,
// swimming and arm swings forward and back keep that. Any other rotation of
// up to the tolerance (body / arms, degrees) is covered: it can turn the
// face's "up" by asin(sin(tolerance) / |projected up|), which grows as the
// face tilts toward level; past 90 degrees the corner keeps the cylinder.
// Vanilla rolls: arms up to ~23 degrees in the attack swing; the body never,
// except the death fall and elytra banking. Rotations past the tolerance
// (posed armor stands, the death fall) cut geometry off. The same normal
// also fits the wearer upside down, so both "ups" are bounded unless
// RTA3_UPRIGHT_NEVER_UPSIDE_DOWN (tighter; cuts geometry off while swimming
// downward and on upside-down mobs). Head and leg
// carriers (WEST) turn about their normal when looking up and down and when
// walking, so they always keep the cylinder.
#ifndef RTA3_UPRIGHT_BODY_TOLERANCE
#define RTA3_UPRIGHT_BODY_TOLERANCE 10.0
#endif
#ifndef RTA3_UPRIGHT_ARM_TOLERANCE
#define RTA3_UPRIGHT_ARM_TOLERANCE 25.0
#endif
bool rta3_upright_box(sampler2D data, ivec2 t, float inflation, vec3 P, vec3 n, float sb,
                      out vec3 c, out mat3 E, out vec3 h) {
    int k;
    ivec4 r;
    vec3 hb;
    if (t.x >= 32 && t.x <= 40 && t.y >= 20 && t.y <= 32) { k = 0; r = ivec4(32, 20, 40, 32); hb = (vec3(4.0, 6.0, 2.0) + inflation) / 16.0; }
    else if (t.x >= 52 && t.x <= 56 && t.y >= 20 && t.y <= 32) { k = 1; r = ivec4(52, 20, 56, 32); hb = (vec3(2.0, 6.0, 2.0) + inflation) / 16.0; }
    else return false;
    vec3 lo, hi;
    for (int i = 0; i < 3; i++) {
        lo[i] = rta3_texel_float(data, ivec2(20 + 6 * k + i, 0));
        hi[i] = rta3_texel_float(data, ivec2(23 + 6 * k + i, 0));
    }
    if (lo == vec3(0.0) && hi == vec3(0.0)) return false;
    vec3 vp = vec3(0.0, 1.0, 0.0) - n.y * n;
    float vl = length(vp);
    float sd = sin(radians(k == 0 ? RTA3_UPRIGHT_BODY_TOLERANCE : RTA3_UPRIGHT_ARM_TOLERANCE)) / max(vl, 1e-6);
    if (vl < 0.3 || sd >= 0.999) return false;       // face too close to level: no usable "up"
    float cd = sqrt(1.0 - sd * sd);
    // This corner in box space (SOUTH face map: texture u runs along -x, v along +y).
    vec3 cb = vec3(hb.x * (1.0 - 2.0 * float(t.x - r.x) / float(r.z - r.x)),
                   hb.y * (2.0 * float(t.y - r.y) / float(r.w - r.y) - 1.0), hb.z);
    vec3 rlo = min(lo - cb, vec3(0.0)), rhi = max(hi - cb, vec3(0.0));    // 0: any scale down to none
    if (k == 1) {                                     // either arm, mirrored or not
        float m = max(abs(lo.x), abs(hi.x)) + hb.x;
        rlo.x = -m; rhi.x = m;
    }
#ifndef RTA3_UPRIGHT_NEVER_UPSIDE_DOWN
    {   // A wearer turned 180 degrees and pitched past level (swimming
        // downward, Dinnerbone) gives the face the same normal with "up"
        // reversed: bound the box and its half turn about the normal.
        vec2 m = max(abs(rlo.xy), abs(rhi.xy));
        rlo.xy = -m; rhi.xy = m;
    }
#endif
    // Roll tolerance: sweep the box's x-y rectangle about the corner's normal.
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
    // Normal quantization (8-bit): the frame may be off by ~0.02 rad.
    float pad = 0.02 * length(max(abs(rlo), abs(rhi))) + 1e-4;
    h = 0.5 * (rhi - rlo) * 1.001 + pad;
    c = P + E * (0.5 * (rlo + rhi));
    return true;
}

// ── Vanilla humanoid armor layout (ModelPart.Cube, 64x32) ────────────────────
// kind: 0 head, 1 body, 2 arm, 3 leg. face: 0 DOWN, 1 UP, 2 WEST, 3 NORTH,
// 4 EAST, 5 SOUTH. Local space: ModelPart axes (+y down), box-centred, blocks.
void rta3_box(int kind, out vec2 origin, out vec3 dims) {
    origin = kind == 0 ? vec2(0.0, 0.0) : kind == 1 ? vec2(16.0, 16.0)
           : kind == 2 ? vec2(40.0, 16.0) : vec2(0.0, 16.0);
    dims = kind == 0 ? vec3(8.0, 8.0, 8.0) : kind == 1 ? vec3(8.0, 12.0, 4.0) : vec3(4.0, 12.0, 4.0);
}
vec4 rta3_face_rect(int kind, int face) {
    vec2 o; vec3 s; rta3_box(kind, o, s);
    float w = s.x, h = s.y, d = s.z;
    if (face == 0) return vec4(o.x + d, o.y, o.x + d + w, o.y + d);
    if (face == 1) return vec4(o.x + d + w, o.y, o.x + d + 2.0 * w, o.y + d);
    if (face == 2) return vec4(o.x, o.y + d, o.x + d, o.y + d + h);
    if (face == 3) return vec4(o.x + d, o.y + d, o.x + d + w, o.y + d + h);
    if (face == 4) return vec4(o.x + d + w, o.y + d, o.x + 2.0 * d + w, o.y + d + h);
    return vec4(o.x + 2.0 * d + w, o.y + d, o.x + 2.0 * d + 2.0 * w, o.y + d + h);
}
bool rta3_identify(vec4 rect, out int kind, out int face) {
    kind = rect.y < 16.0 ? 0 : rect.x >= 40.0 ? 2 : rect.x >= 16.0 ? 1 : 3;
    vec2 o; vec3 dims;
    rta3_box(kind, o, dims);
    float w = dims.x, d = dims.z;
    vec2 r = rect.xy - o;
    face = r.y < d ? (r.x < d + w ? 0 : 1)
         : (r.x < d ? 2 : r.x < d + w ? 3 : r.x < 2.0 * d + w ? 4 : 5);
    return all(lessThan(abs(rta3_face_rect(kind, face) - rect), vec4(0.25)));
}
bool rta3_is_carrier(int kind, int face) {
    return (kind == 0 || kind == 3) ? face == 2 : face == 5;
}
// Local position of texel (u, v) on face f (un-mirrored box, half extents hb):
// L0 + Lu * (u - U0) + Lv * (v - V0).
void rta3_face_map(int face, vec4 r, vec3 hb, out vec3 L0, out vec3 Lu, out vec3 Lv, out vec3 N) {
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

// Ray/AABB slab: (tEnter, tExit).
vec2 rta3_slab(vec3 o, vec3 invD, vec3 lo, vec3 hi) {
    vec3 t0 = (lo - o) * invD, t1 = (hi - o) * invD;
    vec3 tn = min(t0, t1), tf = max(t0, t1);
    return vec2(max(max(tn.x, tn.y), tn.z), min(min(tf.x, tf.y), tf.z));
}

mat3 rta3_quat_mat(vec4 q) {
    q /= max(length(q), 1e-6);
    float x = q.x, y = q.y, z = q.z, w = q.w;
    return mat3(1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + z * w), 2.0 * (x * z - y * w),
                2.0 * (x * y - z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z + x * w),
                2.0 * (x * z + y * w), 2.0 * (y * z - x * w), 1.0 - 2.0 * (x * x + y * y));
}

#endif
