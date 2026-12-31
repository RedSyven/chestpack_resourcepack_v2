#version 330
#extension GL_ARB_separate_shader_objects : require

// Skip hidden window pixels early. Vulkan renderer only: on OpenGL it
// breaks the shader on Mesa drivers (AMD/Intel Linux).
// #define RCA_EARLY_DEPTH
#if defined(RCA_EARLY_DEPTH) && defined(ALPHA_CUTOUT) && defined(NO_OVERLAY) && defined(PER_FACE_LIGHTING)   // armor pipelines only
#extension GL_EXT_spirv_intrinsics : require
spirv_execution_mode(15);   // DepthLess (a gl_FragDepth layout needs #version 420)
#define RCA_DEPTH_PROMISE
#endif

#ifdef GLINT
#include <minecraft:globals.glsl>
#endif
#if defined(PER_FACE_LIGHTING) || !defined(NO_CARDINAL_LIGHTING)
#include <minecraft:light.glsl>
#endif
#include <minecraft:fog.glsl>
#include <minecraft:dynamictransforms.glsl>
#include <minecraft:projection.glsl>
#include <minecraft:oit.glsl>
#include <minecraft:raycast_armor.glsl>

// Raycast runs only in the armor pipelines (ARMOR_CUTOUT_NO_CULL,
// ARMOR_DECAL_CUTOUT_NO_CULL and WOLF_ARMOR_CRACKS all define these three).
// Every other entity program compiles without Raycast and without the
// gl_FragDepth write, so it keeps early depth testing.
#if defined(ALPHA_CUTOUT) && defined(NO_OVERLAY) && defined(PER_FACE_LIGHTING)
#define RCA_ARMOR_PIPELINE
#endif

uniform sampler2D Sampler0;

#ifdef DISSOLVE
uniform sampler2D DissolveMaskSampler;
#endif

#ifdef GLINT
uniform sampler2D GlintSampler;
#endif

layout(location = 0) in vec4 packedDistTex;
#define sphericalVertexDistance packedDistTex.x
#define cylindricalVertexDistance packedDistTex.y
#define texCoord0 packedDistTex.zw

#ifdef PER_FACE_LIGHTING
layout(location = 1) in vec4 vertexPerFaceColorBack;
layout(location = 2) in vec4 vertexPerFaceColorFront;
#else
layout(location = 1) in vec4 vertexColor;
#endif

#ifndef EMISSIVE
layout(location = 3) in vec4 lightMapColor;
#endif

#ifndef NO_OVERLAY
layout(location = 4) in vec4 overlayColor;
#endif

#ifdef GLINT
layout(location = 5) in vec2 texCoordGlint;
#endif

layout(location = 6) in vec4 rcaSlotW;
layout(location = 7) in vec4 rcaSlotC;
layout(location = 9) in vec4 rcaSlotX;
layout(location = 10) in vec4 rcaSlotY;
layout(location = 11) in vec4 rcaSlotZ;
layout(location = 12) in vec4 rcaProxyNx;
layout(location = 13) noperspective in vec3 rcaNyz;
layout(location = 14) flat in vec4 rcaCamera;

#ifndef OIT_ALPHA_ONLY
layout(location = 0) out vec4 fragColor;
#endif

#ifdef ALPHA_CUTOUT
#define RCA_ALPHA_CUTOUT ALPHA_CUTOUT
#else
#define RCA_ALPHA_CUTOUT 0.1
#endif

// Show window pixels that hit nothing as a grey checker. Turn off for release.
//#define RCA_DEBUG_WINDOWS
// Profiling: stop window pixels after stage 1 (drawing the window), 2 (face
// check), 3 (corner positions), 4 (header read), 5 (frame and ray),
// 6 (part bounds read and test) or 7 (BVH traversal). Armor disappears.
// #define RCA_PROFILE_STAGE 1
#ifdef OIT_ALPHA_ONLY
#define RCA_PROFILE_KEEP() { gl_FragDepth = gl_FragCoord.z; return; }
#else
#define RCA_PROFILE_KEEP() { fragColor = vec4(1.0); gl_FragDepth = gl_FragCoord.z; return; }
#endif

#if defined(RCA_DEBUG_WINDOWS) && !defined(OIT_ALPHA_ONLY) && !defined(RCA_PROFILE_STAGE)
#define RCA_MISS() { ivec2 dp = ivec2(gl_FragCoord.xy); if (((dp.x + dp.y) & 1) != 0) discard; fragColor = vec4(0.33, 0.33, 0.33, 1.0); gl_FragDepth = gl_FragCoord.z; return; }
#else
#define RCA_MISS() discard
#endif

#define RCA_STACK 24
#define RCA_BOX_WORDS 24

vec4 calculateFinalColorAt(vec4 color, float sphericalDistance, float cylindricalDistance) {
    #ifndef NO_OVERLAY
    color.rgb = mix(overlayColor.rgb, color.rgb, overlayColor.a);
    #endif

    #ifndef EMISSIVE
    color *= lightMapColor;
    #endif

    #ifdef GLINT
    vec4 glintColor = GlintAlpha * texture(GlintSampler, texCoordGlint);
    color.rgb += glintColor.rgb * glintColor.rgb;
    #endif

    #ifdef OIT_ACCUMULATE
    color = sampleColorForAccumulation(color);
    vec4 fogColor = vec4(FogColor.rgb * color.a, FogColor.a);
    #else
    vec4 fogColor = FogColor;
    #endif

    return apply_fog(color, sphericalDistance, cylindricalDistance, FogEnvironmentalStart, FogEnvironmentalEnd, FogRenderDistanceStart, FogRenderDistanceEnd, fogColor);
}

vec4 calculateFinalColor(vec4 color) {
    return calculateFinalColorAt(color, sphericalVertexDistance, cylindricalVertexDistance);
}

#ifdef RCA_ARMOR_PIPELINE
float rca_device_depth(vec3 world) {
    vec4 clip = ProjMat * (ModelViewMat * vec4(world, 1.0));
    float ndc = clip.z / clip.w;
    #ifdef RENDERPEARL_DEPTH_IS_ZERO_TO_ONE
    return ndc;
    #else
    return ndc * 0.5 + 0.5;
    #endif
}

// Lu and Lv each lie along one axis. Built from one-hot axes: indexing by a
// runtime axis would push registers to slow local memory.
mat3 rca_frame(vec3 JuT, vec3 JvT, vec3 Lu, vec3 Lv, float detR, out float scale) {
    vec3 ea = vec3(notEqual(Lu, vec3(0.0))), eb = vec3(notEqual(Lv, vec3(0.0))), ec = 1.0 - ea - eb;
    int a = int(dot(ea, vec3(0.0, 1.0, 2.0)) + 0.5), b = int(dot(eb, vec3(0.0, 1.0, 2.0)) + 0.5);
    vec3 colA = JuT / (Lu.x + Lu.y + Lu.z);
    vec3 colB = JvT / (Lv.x + Lv.y + Lv.z);
    scale = 0.5 * (length(colA) + length(colB));
    float eps = ((b - a + 3) % 3) == 1 ? 1.0 : -1.0;
    vec3 colC = detR * eps * cross(colA, colB) / scale;
    return mat3(colA * ea.x + colB * eb.x + colC * ec.x,
                colA * ea.y + colB * eb.y + colC * ec.y,
                colA * ea.z + colB * eb.z + colC * ec.z);
}

// All four slots at once (selects, never a runtime index). The divisors are
// the same for every attribute: iW = 1 / weight, iD = 1 / the larger weight
// derivative, useX picks that derivative, direct picks the weight.
vec4 rca_corner4(vec4 slot, vec4 dsx, vec4 dsy, vec4 iW, vec4 iD, bvec4 useX, bvec4 direct) {
    return mix(mix(dsy, dsx, useX) * iD, slot * iW, direct);
}

// One BVH leaf: nearest visible face of its boxes. A box is hit on its entry
// face, or on its exit face (seen from inside) when the entry face is
// missing or transparent there. Axes are picked with selects, never by a
// runtime index (that pushes registers to slow local memory).
#ifdef RCA_COUNT_WORK
int rcaCntNode = 0, rcaCntBox = 0, rcaCntRot = 0;   // test only
#endif
float rca_pick(vec3 v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : v.z;
}
void rca_leaf(uint ref, int boxBase, int sh, vec3 qlo, vec3 qs, float hs, vec3 oL, vec3 dL, float iDD, float iLenD, float tMin,
              inout float best, inout bool found, inout vec4 hitTexel, inout vec3 hitNormal) {
    int first = int(ref & 0x0FFFFFFFu);
    int count = int((ref >> 28u) & 7u) + 1;
    for (int j = 0; j < count; j++) {
        int b = boxBase + (first + j) * RCA_BOX_WORDS;
#ifdef RCA_COUNT_WORK
        rcaCntBox++;
#endif
        vec2 w0 = rca_unpack16(rca_word(Sampler0, sh, b));
        vec2 w1 = rca_unpack16(rca_word(Sampler0, sh, b + 1));
        vec2 w2 = rca_unpack16(rca_word(Sampler0, sh, b + 2));
        vec3 c = qlo + vec3(w0.x, w0.y, w1.x) * qs;
        vec3 h = vec3(w1.y, w2.x, w2.y) * hs;
        // Bounding sphere first: rotation keeps distances, so a clear miss (or
        // a box starting past the current hit) skips the rotation work.
        vec3 oc = oL - c;
        float r = length(h) * 1.001 + 1e-4;
        float tc = -dot(oc, dL) * iDD;
        vec3 off = oc + dL * tc;
        if (dot(off, off) > r * r || tc - r * iLenD >= best || tc + r * iLenD <= tMin) continue;
        // Unrotated boxes (stored as quaternion 0, 0, 0, 1) skip the matrix work.
        uint q0 = rca_word(Sampler0, sh, b + 3), q1 = rca_word(Sampler0, sh, b + 4);
        bool unrotated = q0 == 0u && q1 == 0x7FFF0000u;
        mat3 R = mat3(1.0);
        vec3 o2 = oL - c, d2 = dL;
        if (!unrotated) {
#ifdef RCA_COUNT_WORK
            rcaCntRot++;
#endif
            R = rca_quat_mat(vec4(rca_unpack_s16(q0), rca_unpack_s16(q1)));
            mat3 Rt = transpose(R);
            o2 = Rt * o2;
            d2 = Rt * d2;
        }
        d2 += vec3(equal(d2, vec3(0.0))) * 1e-20;
        vec3 t0 = (-h - o2) / d2, t1 = (h - o2) / d2;
        vec3 tn = min(t0, t1), tf = max(t0, t1);
        float tIn = max(max(tn.x, tn.y), tn.z), tOut = min(min(tf.x, tf.y), tf.z);
        if (tIn > tOut || tOut <= tMin || tIn >= best) continue;
        int aIn = tIn == tn.x ? 0 : tIn == tn.y ? 1 : 2;
        int aOut = tOut == tf.x ? 0 : tOut == tf.y ? 1 : 2;
        uint mask = rca_word(Sampler0, sh, b + 5);
        for (int pass = 0; pass < 2; pass++) {
            float t = pass == 0 ? tIn : tOut;
            if (t <= tMin || t >= best) continue;
            int a = pass == 0 ? aIn : aOut;
            float sgn = (pass == 0 ? -1.0 : 1.0) * sign(rca_pick(d2, a));
            int f = 2 * a + (sgn > 0.0 ? 0 : 1);
            if (((mask >> uint(f)) & 1u) == 0u) continue;
            vec3 p = o2 + d2 * t;
            int sa = a == 0 ? 2 : 0;
            int ta2 = a == 1 ? 2 : 1;
            float hS = rca_pick(h, sa), hT = rca_pick(h, ta2);
            // 0.01 margin keeps edge rays from rounding into a neighbouring texture region.
            float s = hS > 0.0 ? clamp((rca_pick(p, sa) + hS) / (2.0 * hS), 0.01, 0.99) : 0.5;
            float tt = hT > 0.0 ? clamp((rca_pick(p, ta2) + hT) / (2.0 * hT), 0.01, 0.99) : 0.5;
            int fw = b + 6 + 3 * f;
            vec2 uv = rca_unpack16(rca_word(Sampler0, sh, fw)) / 65535.0
                    + s * rca_unpack_s16(rca_word(Sampler0, sh, fw + 1))
                    + tt * rca_unpack_s16(rca_word(Sampler0, sh, fw + 2));
            vec4 texel = textureLod(Sampler0, uv, 0.0);
            if (texel.a < RCA_ALPHA_CUTOUT) continue;
            best = t;
            found = true;
            hitTexel = texel;
            vec3 nl = vec3(a == 0 ? sgn : 0.0, a == 1 ? sgn : 0.0, a == 2 ? sgn : 0.0);
            hitNormal = unrotated ? nl : R * nl;
            break;
        }
    }
}

void rca_fragment(vec4 dWx, vec4 dWy, vec4 dCx, vec4 dCy,
                  vec4 dXx, vec4 dXy, vec4 dYx, vec4 dYy, vec4 dZx, vec4 dZy) {
    // Corner UVs from the slots: the triangle has three of the four.
    bvec4 absent = bvec4(vec4(equal(rcaSlotW, vec4(0.0))) * vec4(equal(dWx, vec4(0.0))) * vec4(equal(dWy, vec4(0.0))));
    if (dot(vec4(absent), vec4(1.0)) != 1.0) discard;
    int m = absent.x ? 0 : absent.y ? 1 : absent.z ? 2 : 3;
    // Exact neighbour test: a slot is zero everywhere (value and derivatives)
    // only if its vertex is not a carrier corner. The flag test in main()
    // misses neighbours whose other corner projects near infinity.
    vec4 cAbsent = vec4(equal(rcaSlotC, vec4(0.0))) * vec4(equal(dCx, vec4(0.0))) * vec4(equal(dCy, vec4(0.0)));
    if (dot(cAbsent - vec4(absent), vec4(1.0)) != 0.0) discard;
    bvec4 useX = greaterThanEqual(abs(dWx), abs(dWy)), direct = greaterThan(rcaSlotW, vec4(0.05));
    vec4 iW = 1.0 / rcaSlotW, iD = 1.0 / mix(dWy, dWx, useX);
    // The vertex shader tags carrier corners with their region; a triangle
    // reaching here has one region (the flag is constant), so the face and
    // its corner UVs are known without recovering them.
    // Baby armor tags its corners with 10 + part id.
    // Branches, not selects: adult pixels must not evaluate the baby tables.
    bool baby = rcaNyz.z > 9.5;
    int babyId = 0, region, kind, face;
    vec4 rect;
    bool flipU;
    if (baby) {
        babyId = int(rcaNyz.z + 0.5) - 10;
        region = rca_baby_region(babyId);
        kind = region;
        face = rca_baby_face(babyId);
        rect = rca_baby_rect(babyId);
        flipU = false;
    } else {
        region = int(rcaNyz.z + 0.5) - 1;
        kind = region;
        face = (region == 0 || region == 3) ? 2 : 5;
        rect = rca_face_rect(kind, face);
        flipU = region == 1 || region == 2;
    }
    vec2 T[3];
    T[0] = rca_slot_uv(rect, flipU, m == 0 ? 1 : 0);
    T[1] = rca_slot_uv(rect, flipU, m <= 1 ? 2 : 1);
    T[2] = rca_slot_uv(rect, flipU, m <= 2 ? 3 : 2);
#ifdef RCA_PROFILE_STAGE
#if RCA_PROFILE_STAGE == 2
    if (rect.x == -12345.0) { RCA_PROFILE_KEEP(); }
    discard;
#endif
#endif
    // Test only.
    #if defined(RCA_COUNT_CARRIER) && !defined(OIT_ALPHA_ONLY)
    fragColor = vec4(1.0 / 255.0); gl_FragDepth = gl_FragCoord.z; return;
    #endif

    vec4 X4 = rca_corner4(rcaSlotX, dXx, dXy, iW, iD, useX, direct);
    vec4 Y4 = rca_corner4(rcaSlotY, dYx, dYy, iW, iD, useX, direct);
    vec4 Z4 = rca_corner4(rcaSlotZ, dZx, dZy, iW, iD, useX, direct);
    vec3 P[3];
    P[0] = m == 0 ? vec3(X4.y, Y4.y, Z4.y) : vec3(X4.x, Y4.x, Z4.x);
    P[1] = m <= 1 ? vec3(X4.z, Y4.z, Z4.z) : vec3(X4.y, Y4.y, Z4.y);
    P[2] = m <= 2 ? vec3(X4.w, Y4.w, Z4.w) : vec3(X4.z, Y4.z, Z4.z);
    vec2 dt1 = T[1] - T[0], dt2 = T[2] - T[0];
    float detT = dt1.x * dt2.y - dt2.x * dt1.y;
    if (detT == 0.0) discard;
    vec3 dp1 = P[1] - P[0], dp2 = P[2] - P[0];
    vec3 JuT = (dp1 * dt2.y - dp2 * dt1.y) / detT;
    vec3 JvT = (dp2 * dt1.x - dp1 * dt2.x) / detT;
    vec3 cornerWorld = P[0] + JuT * (rect.x - T[0].x) + JvT * (rect.y - T[0].y);
#ifdef RCA_PROFILE_STAGE
#if RCA_PROFILE_STAGE == 3
    if (cornerWorld.x + JuT.y + JvT.z == -12345.0) { RCA_PROFILE_KEEP(); }
    discard;
#endif
#endif

    RcaHeader header = rca_header(Sampler0);
#ifdef RCA_PROFILE_STAGE
#if RCA_PROFILE_STAGE == 4
    if (cornerWorld.x + JuT.y + JvT.z + header.inflation + float(header.shift + header.piece + header.boxBase) == -12345.0) { RCA_PROFILE_KEEP(); }
    discard;
#endif
#endif
    vec2 boxOrigin; vec3 dims;
    vec3 hb;
    if (baby) {
        vec3 babyGrow;
        rca_baby_box(babyId, boxOrigin, dims, babyGrow);
        hb = (dims * 0.5 + babyGrow) / 16.0;
    } else {
        rca_box(kind, boxOrigin, dims);
        hb = (dims * 0.5 + header.inflation - (kind == 3 ? 0.1 : 0.0)) / 16.0;
    }
    vec3 L0, Lu, Lv, N;
    rca_face_map(face, rect, hb, L0, Lu, Lv, N);
    bool ortho = ProjMat[3][3] == 1.0;
    bool reflect = ortho;
    float scale;
    mat3 A = rca_frame(JuT, JvT, Lu, Lv, 1.0, scale);
    vec3 vNormal = vec3(rcaProxyNx.w, rcaNyz.xy);
    bool flip = dot(A * N, vNormal) < 0.0;
    bool mirror = (baby || kind >= 2) && (flip != reflect);
    if (mirror) {
        vec3 mx = vec3(-1.0, 1.0, 1.0);
        L0 *= mx; Lu *= mx; Lv *= mx; N *= mx;
    }
    float detR = reflect ? -1.0 : 1.0;
    if (mirror || reflect) A = rca_frame(JuT, JvT, Lu, Lv, detR, scale);   // otherwise the inputs are unchanged
    if (!(scale > 0.0)) discard;
    vec3 center = cornerWorld - A * L0;
    mat3 Ainv = transpose(A) / (scale * scale);

    // This pixel's view ray.
    vec3 orgW, dirW;
    float tFloor;
    if (ortho) {
        dirW = normalize((inverse(ModelViewMat) * vec4(0.0, 0.0, -1.0, 0.0)).xyz);
        orgW = rcaProxyNx.xyz;
        tFloor = -1e30;
    } else {
        orgW = rcaCamera.xyz;
        dirW = rcaProxyNx.xyz - orgW;
        tFloor = 0.0;
    }
    vec3 oL = Ainv * (orgW - center);
    vec3 dL = Ainv * dirW;
    dL += vec3(equal(dL, vec3(0.0))) * 1e-20;
    vec3 invD = 1.0 / dL;
#ifdef RCA_PROFILE_STAGE
#if RCA_PROFILE_STAGE == 5
    if (oL.x + invD.y + invD.z + invD.x + float(kind + header.shift + header.piece) == -12345.0) { RCA_PROFILE_KEEP(); }
    discard;
#endif
#endif

    // Early reject against the part bounds.
    int part = baby ? rca_baby_part(babyId) : kind == 0 ? 1 : kind == 1 ? 0
             : kind == 2 ? (mirror ? 3 : 2)
             : (header.piece == RCA_BOOTS ? (mirror ? 7 : 6) : (mirror ? 5 : 4));
    int sh = header.shift;
    int tableAt = part * 8;
    uint ref = rca_word(Sampler0, sh, tableAt);
    if (ref == 0xFFFFFFFFu) RCA_MISS();
    vec3 qlo = vec3(rca_word_float(Sampler0, sh, tableAt + 2), rca_word_float(Sampler0, sh, tableAt + 3), rca_word_float(Sampler0, sh, tableAt + 4));
    vec3 qhi = vec3(rca_word_float(Sampler0, sh, tableAt + 5), rca_word_float(Sampler0, sh, tableAt + 6), rca_word_float(Sampler0, sh, tableAt + 7));
    vec3 ext = qhi - qlo;
    vec3 qs = ext / 65535.0;
    float hs = max(max(max(ext.x, ext.y), ext.z), 1e-6) / 65535.0;
    vec3 pad = vec3(1e-3 * (1.0 + length(ext))) + qs;
    vec2 tp = rca_slab(oL, invD, qlo - pad, qhi + pad);
    if (tp.y < max(tp.x, tFloor)) RCA_MISS();
#ifdef RCA_PROFILE_STAGE
#if RCA_PROFILE_STAGE == 6
    if (tp.x == -12345.0) { RCA_PROFILE_KEEP(); }
    discard;
#endif
#endif

    // Clamp hits to the near/far planes.
    vec4 c0 = ProjMat * (ModelViewMat * vec4(orgW, 1.0));
    vec4 c1 = ProjMat * (ModelViewMat * vec4(dirW, 0.0));
    #ifdef RENDERPEARL_DEPTH_IS_ZERO_TO_ONE
    vec2 nearPlane = vec2(c0.z, c1.z);
    #else
    vec2 nearPlane = vec2(c0.z + c0.w, c1.z + c1.w);
    #endif
    vec2 farPlane = vec2(c0.w - c0.z, c1.w - c1.z);
    float tMin = tFloor;
    float best = 1e30;
    if (nearPlane.y > 0.0) tMin = max(tMin, -nearPlane.x / nearPlane.y);
    else if (nearPlane.y < 0.0) best = min(best, -nearPlane.x / nearPlane.y);
    else if (nearPlane.x < 0.0) RCA_MISS();
    if (farPlane.y > 0.0) tMin = max(tMin, -farPlane.x / farPlane.y);
    else if (farPlane.y < 0.0) best = min(best, -farPlane.x / farPlane.y);
    else if (farPlane.x < 0.0) RCA_MISS();

    // Nearest hit, front to back through the BVH.
    float iDD = 1.0 / dot(dL, dL), iLenD = sqrt(iDD);
    bool found = false;
    vec4 hitTexel = vec4(0.0);
    vec3 hitNormal = vec3(0.0, 1.0, 0.0);
    vec3 boxPad = vec3(1e-4) + qs;
    if ((ref & 0x80000000u) != 0u) {
        // A single leaf (small parts): no stack.
        rca_leaf(ref, header.boxBase, sh, qlo, qs, hs, oL, dL, iDD, iLenD, tMin, best, found, hitTexel, hitNormal);
    } else {
        uint stack[RCA_STACK];
        int sp = 0;
        stack[sp++] = ref;
        while (sp > 0) {
            ref = stack[--sp];
            if ((ref & 0x80000000u) == 0u) {
                int nb = 64 + int(ref) * 8;
#ifdef RCA_COUNT_WORK
                rcaCntNode++;
#endif
                vec2 a0 = rca_unpack16(rca_word(Sampler0, sh, nb)), a1 = rca_unpack16(rca_word(Sampler0, sh, nb + 1)), a2 = rca_unpack16(rca_word(Sampler0, sh, nb + 2));
                vec2 b0 = rca_unpack16(rca_word(Sampler0, sh, nb + 3)), b1 = rca_unpack16(rca_word(Sampler0, sh, nb + 4)), b2 = rca_unpack16(rca_word(Sampler0, sh, nb + 5));
                vec2 ta = rca_slab(oL, invD, qlo + vec3(a0.x, a0.y, a1.x) * qs - boxPad, qlo + vec3(a1.y, a2.x, a2.y) * qs + boxPad);
                vec2 tb = rca_slab(oL, invD, qlo + vec3(b0.x, b0.y, b1.x) * qs - boxPad, qlo + vec3(b1.y, b2.x, b2.y) * qs + boxPad);
                float aIn = max(ta.x, tMin), aOut = min(ta.y, best);
                float bIn = max(tb.x, tMin), bOut = min(tb.y, best);
                bool hitA = aIn <= aOut, hitB = bIn <= bOut;
                uint refA = rca_word(Sampler0, sh, nb + 6), refB = rca_word(Sampler0, sh, nb + 7);
                if (hitA && hitB) {
                    bool aFirst = aIn <= bIn;
                    if (sp + 2 <= RCA_STACK) {
                        stack[sp++] = aFirst ? refB : refA;
                        stack[sp++] = aFirst ? refA : refB;
                    }
                } else if ((hitA || hitB) && sp < RCA_STACK) {
                    stack[sp++] = hitA ? refA : refB;
                }
                continue;
            }
            rca_leaf(ref, header.boxBase, sh, qlo, qs, hs, oL, dL, iDD, iLenD, tMin, best, found, hitTexel, hitNormal);
        }
    }
#ifdef RCA_PROFILE_STAGE
#if RCA_PROFILE_STAGE == 7
    if (best == -12345.0 || hitTexel.a == -1.0) { RCA_PROFILE_KEEP(); }
    discard;
#endif
#endif
#if defined(RCA_COUNT_WORK) && !defined(OIT_ALPHA_ONLY)
    fragColor = vec4(float(rcaCntNode), float(rcaCntBox), float(rcaCntRot), 255.0) / 255.0; gl_FragDepth = gl_FragCoord.z; return;
#endif
    if (!found) RCA_MISS();

    vec3 hitW = orgW + dirW * best;
    vec3 nW = detR * normalize(A * hitNormal);
    if (dot(nW, dirW) > 0.0) nW = -nW;

    #ifdef PER_FACE_LIGHTING
    vec4 tint = vertexPerFaceColorFront;
    #else
    vec4 tint = vertexColor;
    #endif
    vec3 dye = tint.rgb;
    vec3 lightW = vec3(1.0);
    #if defined(PER_FACE_LIGHTING) || !defined(NO_CARDINAL_LIGHTING)
    tint = minecraft_mix_light(Light0_Direction, Light1_Direction, nW, tint);
    lightW = minecraft_mix_light(Light0_Direction, Light1_Direction, nW, vec4(1.0)).rgb;
    #endif
    vec4 color = hitTexel * tint * ColorModulator;
    float depth = rca_device_depth(hitW);
// Test only.
#if defined(RCA_PROMISE_CHECK) && !defined(OIT_ALPHA_ONLY)
    fragColor = vec4(depth > gl_FragCoord.z ? 1.0 : 0.0, 1.0 / 255.0, max(depth - gl_FragCoord.z, 0.0), gl_FragCoord.z); gl_FragDepth = gl_FragCoord.z; return;
#endif
// Never closer than the window (early-depth promise).
#ifdef RCA_DEPTH_PROMISE
    depth = min(depth, gl_FragCoord.z);
#endif

    #ifdef OIT_ALPHA_ONLY
    executeAlphaOnlyPhase(depth, color.a);
    #else
    fragColor = calculateFinalColorAt(color, fog_spherical_distance(hitW), fog_cylindrical_distance(hitW));
    #endif
    gl_FragDepth = depth;
}
#endif // RCA_ARMOR_PIPELINE

void main() {
#ifdef RCA_ARMOR_PIPELINE
#ifdef RCA_PROFILE_STAGE
#if RCA_PROFILE_STAGE == 1
    if (dot(rcaSlotW, vec4(1.0)) > 0.5) {
        if (rcaSlotX.x == -12345.0) { RCA_PROFILE_KEEP(); }
        discard;
    }
#endif
#endif
    // Raycast work only for triangles whose vertices took the Raycast path
    // (rcaCamera.w, flat and the same on all three: one texture, and EMF-area
    // faces never straddle). Everything else - other entities, trims, vanilla
    // armor, EMF fallback models - goes straight to the normal path. The
    // condition is constant per triangle, so the derivatives below stay in
    // uniform control flow for the whole 2x2 quad.
    if (rcaCamera.w > 0.5) {
        // Faces stretched along with a carrier corner: the carrier flag varies
        // across them (linear on screen, so the same in every pixel of the
        // triangle) and they leave here together, before the derivative work.
        float cfx = dFdx(rcaNyz.z), cfy = dFdy(rcaNyz.z);
        if (dot(rcaSlotW, vec4(1.0)) > 0.5 && (rcaNyz.z < 0.5 || abs(cfx) + abs(cfy) > 1e-5)) discard;
        // Derivatives first, in uniform control flow.
        vec4 dWx = dFdx(rcaSlotW), dWy = dFdy(rcaSlotW);
        vec4 dCx = dFdx(rcaSlotC), dCy = dFdy(rcaSlotC);
        vec4 dXx = dFdx(rcaSlotX), dXy = dFdy(rcaSlotX);
        vec4 dYx = dFdx(rcaSlotY), dYy = dFdy(rcaSlotY);
        vec4 dZx = dFdx(rcaSlotZ), dZy = dFdy(rcaSlotZ);
        if (dot(rcaSlotW, vec4(1.0)) > 0.5) {
            // Test only.
            #if defined(RCA_OVERDRAW) && !defined(OIT_ALPHA_ONLY)
            fragColor = vec4(1.0 / 255.0); gl_FragDepth = gl_FragCoord.z; return;
            #endif
#if !defined(RCA_PROFILE_STAGE) || RCA_PROFILE_STAGE != 1
            rca_fragment(dWx, dWy, dCx, dCy, dXx, dXy, dYx, dYy, dZx, dZy);
#endif
            return;
        }
    }
#endif // RCA_ARMOR_PIPELINE

    vec4 color = texture(Sampler0, texCoord0);

    #ifdef OIT_ADDITIVE
    color.a = min(0.99, color.a);
    #endif

    #ifdef ALPHA_CUTOUT
    if (color.a < ALPHA_CUTOUT) {
        discard;
    }
    #endif

    #ifdef PER_FACE_LIGHTING
    vec4 faceVertexColor = gl_FrontFacing ? vertexPerFaceColorFront : vertexPerFaceColorBack;
    #else
    vec4 faceVertexColor = vertexColor;
    #endif

    #ifdef DISSOLVE
    if (faceVertexColor.a < texture(DissolveMaskSampler, texCoord0).a) {
        discard;
    }
    faceVertexColor.a = 1.0;
    #endif

    color *= faceVertexColor * ColorModulator;

    #ifdef GLINT
    color.a = max(color.a, GlintAlpha);
    #endif

    #ifdef OIT_ALPHA_ONLY
    executeAlphaOnlyPhase(gl_FragCoord.z, color.a);
    #else
    fragColor = calculateFinalColor(color);
    #endif
#ifdef RCA_ARMOR_PIPELINE
    gl_FragDepth = gl_FragCoord.z;   // every path must write depth
#endif
}
