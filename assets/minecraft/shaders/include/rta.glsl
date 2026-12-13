// Raycast Armor (RTA): 3D models on humanoid equipment without any
// cross-vertex communication in the vertex stage.
//
// Vertex stage: each carrier vertex is expanded INDEPENDENTLY into a proxy
// that encloses the model (identity-free: only its own position, normal and
// vertex index are used).
// Fragment stage: the rasterizer interpolates every carrier vertex's ORIGINAL
// position and UV; their screen-space derivatives give the exact UV->world
// affine map of the vanilla face, i.e. the limb's full pose, scale and
// mirroring. The fragment then ray-casts the model in limb space and writes the
// hit's depth. Interpolation and derivatives are core GLSL 330: nothing here
// depends on how a GPU groups vertices, and no extension is required.
#ifndef RTA_GLSL
#define RTA_GLSL

#define RTA_MARKER ivec4(12, 34, 56, 252)   // data format 2

// One float per RGBA8 texel, little-endian IEEE-754 bytes.
float rta_texel_float(sampler2D data, ivec2 p) {
    uvec4 b = uvec4(texelFetch(data, p, 0) * 255.0 + 0.5);
    return uintBitsToFloat(b.r | (b.g << 8u) | (b.b << 16u) | (b.a << 24u));
}

// Format 2 stream: one 32-bit word per texel from row 1, rows of 2^shift
// texels (shifts and masks, no integer division).
uint rta_word(sampler2D data, int shift, int i) {
    uvec4 b = uvec4(texelFetch(data, ivec2(i & ((1 << shift) - 1), 1 + (i >> shift)), 0) * 255.0 + 0.5);
    return b.r | (b.g << 8u) | (b.b << 16u) | (b.a << 24u);
}
float rta_word_float(sampler2D data, int shift, int i) {
    return uintBitsToFloat(rta_word(data, shift, i));
}
vec2 rta_unpack16(uint w) {
    return vec2(float(w & 0xFFFFu), float(w >> 16u));
}
// Three 21-bit unsigned values in two words: x | y << 21, y >> 11 | z << 10.
vec3 rta_unpack21(uint a, uint b) {
    return vec3(float(a & 0x1FFFFFu), float((a >> 21u) | ((b & 0x3FFu) << 11u)), float(b >> 10u));
}

bool rta_is_marked(sampler2D data) {
    return ivec4(texelFetch(data, ivec2(0, 0), 0) * 255.0 + 0.5) == RTA_MARKER;
}

// Header row 0: px1 = (version, inflation * 4, flags, 0); px2 = protrusion:
// how far (per axis, blocks) the model leaves its vanilla box; px3 = wearer
// scale bound; px4 = stream index of the first triangle.
struct RtaHeader {
    float inflation;
    int flags;
    int shift;          // log2 of the data row width
    float protrusion;
    float scaleBound;
};

RtaHeader rta_header(sampler2D data) {
    ivec4 h = ivec4(texelFetch(data, ivec2(1, 0), 0) * 255.0 + 0.5);
    RtaHeader r;
    r.inflation = float(h.g) * 0.25;
    r.flags = h.b;
    r.shift = h.a;
    r.protrusion = rta_texel_float(data, ivec2(2, 0));
    r.scaleBound = rta_texel_float(data, ivec2(3, 0));
    return r;
}

// Largest humanoid armor face half-diagonal (body front 10x14 px), in blocks.
#define RTA_FACE_HALF_DIAGONAL 0.54

// How far the vertex stage pushes every face out along its normal (world).
float rta_push(RtaHeader h) {
    return h.protrusion * h.scaleBound;
}

// Signed distance of the camera beyond the pushed face plane (> 0: the camera
// is outside it). The owning face of a ray is its EXIT face, which always has
// the camera on its inner side, so faces with the camera clearly outside never
// shade and are dropped in the vertex stage (larger margin) and re-tested
// exactly in the fragment stage (smaller margin), so every dropped face also
// fails the fragment test.
float rta_camera_side(vec3 normal, vec3 pointOnFace, vec3 camera, float push) {
    return dot(normalize(normal), camera - pointOnFace) - push;
}
#define RTA_DROP_MARGIN(scaleBound) (0.02 * (scaleBound) + 0.01)
#define RTA_REJECT_MARGIN(scaleBound) (0.01 * (scaleBound) + 0.005)

// Vertex stage. role = vertex index & 3: within a quad this is the true corner
// order rotated by the (unknown) vertex-buffer base, so the four proxy corners
// still go round the square in order and both triangles tile it. The square,
// centred on this corner, covers the pushed face grown by the push in-plane
// (any corner lies within one face half-diagonal of the face centre).
// Corners are wound counter-clockwise as seen from the camera, so the proxy
// survives back-face culling too.
vec3 rta_proxy_corner(vec3 position, vec3 normal, int role, float push, float scaleBound, vec3 camera) {
    vec3 n = normalize(normal);
    // Same n on all four corners -> same tangent frame on all four corners.
    vec3 helper = abs(n.y) < 0.9 ? vec3(0.0, 1.0, 0.0) : vec3(1.0, 0.0, 0.0);
    vec3 t1 = normalize(cross(helper, n));
    vec3 t2 = cross(n, t1);
    float half_ = 2.0 * RTA_FACE_HALF_DIAGONAL * scaleBound + 1.42 * push;
    vec2 s = role == 0 ? vec2(1.0, 1.0) : role == 1 ? vec2(-1.0, 1.0)
           : role == 2 ? vec2(-1.0, -1.0) : vec2(1.0, -1.0);
    // (t1, t2, n) is right-handed: this cycle is CCW seen from +n.
    if (dot(n, camera - position) - push < 0.0) s.y = -s.y;
    return position + n * push + (t1 * s.x + t2 * s.y) * half_;
}

vec2 rta_viewport_corner(int role) {
    return role == 0 ? vec2(1.0, 1.0) : role == 1 ? vec2(-1.0, 1.0)
         : role == 2 ? vec2(-1.0, -1.0) : vec2(1.0, -1.0);
}

// ── Vanilla humanoid armor layout (ModelPart.Cube, 64x32 texture) ───────────
// kind: 0 head, 1 body, 2 arm, 3 leg. face: 0 DOWN, 1 UP, 2 WEST, 3 NORTH,
// 4 EAST, 5 SOUTH (ModelPart order). Rects in texels; local space is model
// space (y down) centred on the box, in blocks.
void rta_box(int kind, out vec2 origin, out vec3 dims) {
    origin = kind == 0 ? vec2(0.0, 0.0) : kind == 1 ? vec2(16.0, 16.0)
           : kind == 2 ? vec2(40.0, 16.0) : vec2(0.0, 16.0);
    dims = kind == 0 ? vec3(8.0, 8.0, 8.0) : kind == 1 ? vec3(8.0, 12.0, 4.0) : vec3(4.0, 12.0, 4.0);
}

vec4 rta_face_rect(int kind, int face) {
    vec2 o; vec3 s; rta_box(kind, o, s);
    float w = s.x, h = s.y, d = s.z;
    if (face == 0) return vec4(o.x + d, o.y, o.x + d + w, o.y + d);
    if (face == 1) return vec4(o.x + d + w, o.y, o.x + d + 2.0 * w, o.y + d);
    if (face == 2) return vec4(o.x, o.y + d, o.x + d, o.y + d + h);
    if (face == 3) return vec4(o.x + d, o.y + d, o.x + d + w, o.y + d + h);
    if (face == 4) return vec4(o.x + d + w, o.y + d, o.x + 2.0 * d + w, o.y + d + h);
    return vec4(o.x + 2.0 * d + w, o.y + d, o.x + 2.0 * d + 2.0 * w, o.y + d + h);
}

// Identify a face from its texel rect in O(1): the layout region gives the box
// (left and right limbs share rects and are told apart by mirroring), the
// position inside the box's strip gives the face; then require an exact match.
bool rta_identify(vec4 rect, out int kind, out int face) {
    kind = rect.y < 16.0 ? 0 : rect.x >= 40.0 ? 2 : rect.x >= 16.0 ? 1 : 3;
    vec2 o; vec3 dims;
    rta_box(kind, o, dims);
    float w = dims.x, d = dims.z;
    vec2 r = rect.xy - o;
    face = r.y < d ? (r.x < d + w ? 0 : 1)
         : (r.x < d ? 2 : r.x < d + w ? 3 : r.x < 2.0 * d + w ? 4 : 5);
    return all(lessThan(abs(rta_face_rect(kind, face) - rect), vec4(0.25)));
}

// Local position of texel (u, v) on face f of an un-mirrored box with half
// extents hb (ModelPart.Cube vertex/UV assignment). Affine in (u, v):
// result = L0 + Lu * (u - U0) + Lv * (v - V0) for the face rect (U0, V0)-(U1, V1).
void rta_face_map(int face, vec4 r, vec3 hb, out vec3 L0, out vec3 Lu, out vec3 Lv, out vec3 N) {
    float W = r.z - r.x, H = r.w - r.y;
    if (face == 0) {        // DOWN: y = min; u -> +x, v -> -z
        L0 = vec3(-hb.x, -hb.y, hb.z); Lu = vec3(2.0 * hb.x / W, 0, 0); Lv = vec3(0, 0, -2.0 * hb.z / H); N = vec3(0, -1, 0);
    } else if (face == 1) { // UP: y = max; u -> +x, v -> -z (UV rect has v1 > v2)
        L0 = vec3(-hb.x, hb.y, hb.z); Lu = vec3(2.0 * hb.x / W, 0, 0); Lv = vec3(0, 0, -2.0 * hb.z / H); N = vec3(0, 1, 0);
    } else if (face == 2) { // WEST: x = min; u -> -z, v -> +y
        L0 = vec3(-hb.x, -hb.y, hb.z); Lu = vec3(0, 0, -2.0 * hb.z / W); Lv = vec3(0, 2.0 * hb.y / H, 0); N = vec3(-1, 0, 0);
    } else if (face == 3) { // NORTH: z = min; u -> +x, v -> +y
        L0 = vec3(-hb.x, -hb.y, -hb.z); Lu = vec3(2.0 * hb.x / W, 0, 0); Lv = vec3(0, 2.0 * hb.y / H, 0); N = vec3(0, 0, -1);
    } else if (face == 4) { // EAST: x = max; u -> +z, v -> +y
        L0 = vec3(hb.x, -hb.y, -hb.z); Lu = vec3(0, 0, 2.0 * hb.z / W); Lv = vec3(0, 2.0 * hb.y / H, 0); N = vec3(1, 0, 0);
    } else {                // SOUTH: z = max; u -> -x, v -> +y
        L0 = vec3(hb.x, -hb.y, hb.z); Lu = vec3(-2.0 * hb.x / W, 0, 0); Lv = vec3(0, 2.0 * hb.y / H, 0); N = vec3(0, 0, 1);
    }
}

// Ray/AABB slab test; returns (tEnter, tExit), axis-signed entry/exit faces.
vec2 rta_slab(vec3 o, vec3 d, vec3 lo, vec3 hi, out vec3 enterN, out vec3 exitN) {
    vec3 inv = 1.0 / d;
    vec3 t0 = (lo - o) * inv, t1 = (hi - o) * inv;
    vec3 tn = min(t0, t1), tf = max(t0, t1);
    float te = max(max(tn.x, tn.y), tn.z), tx = min(min(tf.x, tf.y), tf.z);
    enterN = te == tn.x ? vec3(-sign(d.x), 0, 0) : te == tn.y ? vec3(0, -sign(d.y), 0) : vec3(0, 0, -sign(d.z));
    exitN = tx == tf.x ? vec3(sign(d.x), 0, 0) : tx == tf.y ? vec3(0, sign(d.y), 0) : vec3(0, 0, sign(d.z));
    return vec2(te, tx);
}

#endif
