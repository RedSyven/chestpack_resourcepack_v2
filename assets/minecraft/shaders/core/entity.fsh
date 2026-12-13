#version 330
#extension GL_ARB_separate_shader_objects : require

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
#include <minecraft:rta.glsl>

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

layout(location = 6) in vec4 rtaSlotW;
layout(location = 7) in vec4 rtaSlotU;
layout(location = 8) in vec4 rtaSlotV;
layout(location = 9) in vec4 rtaSlotX;
layout(location = 10) in vec4 rtaSlotY;
layout(location = 11) in vec4 rtaSlotZ;
layout(location = 12) in vec4 rtaProxyNx;
layout(location = 13) in vec2 rtaNyz;
layout(location = 14) flat in vec4 rtaCamPush;

#ifndef OIT_ALPHA_ONLY
layout(location = 0) out vec4 fragColor;
#endif

#ifdef ALPHA_CUTOUT
#define RTA_ALPHA_CUTOUT ALPHA_CUTOUT
#else
#define RTA_ALPHA_CUTOUT 0.1
#endif

// Barycentric tolerance: Moller-Trumbore is not watertight, so a ray through
// an edge shared by two triangles can miss both. Overlap is harmless (the
// nearest hit wins); cracks are not.
#define RTA_EDGE 1e-4

// Render-bounds debug: uncomment to see where the proxy ray casting runs.
// The armor model still draws normally; around it, dithered overlays show
//   grey dots        proxy fragments (every pixel the proxies rasterize; most
//                    stop at the cheap owner test)
//   sparse stripes   the box grown by the protrusion: pixels whose ray is
//                    searched, coloured by the owning face
//                    (DOWN white, UP grey, WEST red, NORTH green, EAST blue, SOUTH yellow)
//   dense stripes    rays that also hit the body part's model bounds and walk
//                    its BVH but find nothing
// Large striped areas around a model mean its protrusion (how far it reaches
// past the vanilla armor box) is making every one of those pixels pay.
#define RTA_DEBUG_BOUNDS

// Debug builds colour each rejected fragment by the stage that rejected it.
#if defined(RTA_DEBUG) && !defined(OIT_ALPHA_ONLY)
#define RTA_REJECT(r, g, b) { fragColor = vec4(r, g, b, 1.0); gl_FragDepth = gl_FragCoord.z; return; }
#elif defined(RTA_DEBUG_BOUNDS) && !defined(OIT_ALPHA_ONLY)
int rtaDbgStage = 0;       // 0 proxy, 1 owner (grown box), 2 model bounds
int rtaDbgFace = 0;
bool rta_debug_bounds() {
    ivec2 px = ivec2(gl_FragCoord.xy);
    vec3 faceColor = rtaDbgFace == 0 ? vec3(1.0) : rtaDbgFace == 1 ? vec3(0.5)
                   : rtaDbgFace == 2 ? vec3(0.95, 0.2, 0.2) : rtaDbgFace == 3 ? vec3(0.2, 0.85, 0.3)
                   : rtaDbgFace == 4 ? vec3(0.25, 0.45, 1.0) : vec3(0.95, 0.85, 0.1);
    bool on;
    vec3 c;
    if (rtaDbgStage == 0) { on = (px.x & 3) == 0 && (px.y & 3) == 0; c = vec3(0.6); }
    else if (rtaDbgStage == 1) { on = ((px.x + px.y) & 7) == 0; c = faceColor; }
    else { on = ((px.x + px.y) & 3) == 0 || ((px.x - px.y) & 7) == 0; c = faceColor; }
    if (!on) return false;
    fragColor = vec4(c, 1.0);
    gl_FragDepth = gl_FragCoord.z;
    return true;
}
#define RTA_REJECT(r, g, b) { if (rta_debug_bounds()) return; discard; }
#else
#define RTA_REJECT(r, g, b) discard
#endif
#if defined(RTA_DEBUG_BOUNDS) && !defined(RTA_DEBUG) && !defined(OIT_ALPHA_ONLY)
#define RTA_DBG(stmt) stmt;
#else
#define RTA_DBG(stmt)
#endif

// Upper bound on clusters (8 triangles each) scanned per part; loops must be bounded.
#define RTA_STACK 24          // BVH depth limit (1024 leaves per part need 10)

vec4 calculateFinalColorAt(vec4 color, float sphericalDistance, float cylindricalDistance) {
    #ifndef NO_OVERLAY
    color.rgb = mix(overlayColor.rgb, color.rgb, overlayColor.a);
    #endif

    #ifndef EMISSIVE
    color *= lightMapColor;
    #endif

    #ifdef GLINT
    vec4 glintColor = GlintAlpha * texture(GlintSampler, texCoordGlint);
    // Matches BlendFuntion.GLINT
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

float rta_device_depth(vec3 world) {
    vec4 clip = ProjMat * (ModelViewMat * vec4(world, 1.0));
    float ndc = clip.z / clip.w;
    #ifdef RENDERPEARL_DEPTH_IS_ZERO_TO_ONE
    return ndc;
    #else
    return ndc * 0.5 + 0.5;
    #endif
}

int rta_axis(vec3 v) {
    return abs(v.x) > 0.0 ? 0 : abs(v.y) > 0.0 ? 1 : 2;
}

// Columns of the local(model space)->world similarity for one face hypothesis.
mat3 rta_frame(vec3 JuT, vec3 JvT, vec3 Lu, vec3 Lv, float detR, out float scale) {
    int a = rta_axis(Lu), b = rta_axis(Lv), c = 3 - a - b;
    vec3 colA = JuT / Lu[a];
    vec3 colB = JvT / Lv[b];
    scale = 0.5 * (length(colA) + length(colB));
    // e_a x e_b = eps * e_c for the axis permutation (a, b, c).
    float eps = ((b - a + 3) % 3) == 1 ? 1.0 : -1.0;
    vec3 colC = detR * eps * cross(colA, colB) / scale;
    mat3 A;
    A[a] = colA; A[b] = colB; A[c] = colC;
    return A;
}

// Value of slot k at this pixel's triangle corner: slot == weight * value at
// every pixel (and helper pixel), so value = slot / weight; where the weight is
// ~0 (pixel near the opposite edge) the ratio of the per-pixel differences is
// used instead. Both are exact up to rounding of the slot itself.
float rta_corner(float w, float slot, float dwx, float dwy, float dsx, float dsy) {
    if (w > 0.05) return slot / w;
    return abs(dwx) >= abs(dwy) ? dsx / dwx : dsy / dwy;
}

void rta_fragment(vec4 dWx, vec4 dWy, vec4 dUx, vec4 dUy, vec4 dVx, vec4 dVy,
                  vec4 dXx, vec4 dXy, vec4 dYx, vec4 dYy, vec4 dZx, vec4 dZy) {
    // 1. The three corners of the vanilla face that this proxy triangle carries
    //    (a triangle has exactly three of the quad's four roles; the absent
    //    role's slots are identically zero). Armor UVs lie on the 64x32 grid.
    vec3 P[3]; vec2 T[3];
    int n = 0;
    for (int k = 0; k < 4; k++) {
        if (rtaSlotW[k] == 0.0 && dWx[k] == 0.0 && dWy[k] == 0.0) continue;
        if (n == 3) RTA_REJECT(1, 0, 0);
        float w = rtaSlotW[k];
        vec2 uv = vec2(rta_corner(w, rtaSlotU[k], dWx[k], dWy[k], dUx[k], dUy[k]),
                       rta_corner(w, rtaSlotV[k], dWx[k], dWy[k], dVx[k], dVy[k]));
        T[n] = floor(uv * vec2(64.0, 32.0) + 0.5);
        P[n] = vec3(rta_corner(w, rtaSlotX[k], dWx[k], dWy[k], dXx[k], dXy[k]),
                    rta_corner(w, rtaSlotY[k], dWx[k], dWy[k], dYx[k], dYy[k]),
                    rta_corner(w, rtaSlotZ[k], dWx[k], dWy[k], dZx[k], dZy[k]));
        n++;
    }
    if (n != 3) RTA_REJECT(1, 0.5, 0);
    bool ortho = ProjMat[3][3] == 1.0;
    vec3 camW = rtaCamPush.xyz;
    float push = rtaCamPush.w;
    vec4 rect = vec4(min(min(T[0], T[1]), T[2]), max(max(T[0], T[1]), T[2]));
    int kind, face;
    if (!rta_identify(rect, kind, face)) RTA_REJECT(1, 1, 0);
    RTA_DBG(rtaDbgFace = face)

    // 2. Exact texel -> world Jacobian of the vanilla face from its corners.
    vec2 dt1 = T[1] - T[0], dt2 = T[2] - T[0];
    float detT = dt1.x * dt2.y - dt2.x * dt1.y;
    if (detT == 0.0) RTA_REJECT(0, 1, 0);
    vec3 dp1 = P[1] - P[0], dp2 = P[2] - P[0];
    vec3 JuT = (dp1 * dt2.y - dp2 * dt1.y) / detT;   // world per texel along u
    vec3 JvT = (dp2 * dt1.x - dp1 * dt2.x) / detT;   // world per texel along v
    vec3 cornerWorld = P[0] + JuT * (rect.x - T[0].x) + JvT * (rect.y - T[0].y);

    // Cheap owner test (perspective). The proxy lies in this face's pushed
    // plane, so this fragment is where the view ray crosses that plane, and the
    // ray's EXIT face (the owner, step 5) is the face whose grown rectangle
    // contains the crossing. Most proxy fragments fail here, before any texture
    // read or frame construction. The exact test in step 5 still decides.
    if (!ortho) {
        // Faces with the camera outside their pushed plane are never an exit face
        // (margin below the vertex stage drop margin, so nothing it kept is lost).
        if (rta_camera_side(vec3(rtaProxyNx.w, rtaNyz), P[0], camW, push) > 0.01) RTA_REJECT(0.6, 0.2, 0.2);
        // The proxy plane is built from the 8-bit vertex normal, so intersect
        // the view ray with the exact pushed plane from the recovered corners.
        float lu = dot(JuT, JuT), lv = dot(JvT, JvT);
        vec3 nT = normalize(cross(JuT, JvT));
        if (dot(nT, vec3(rtaProxyNx.w, rtaNyz)) < 0.0) nT = -nT;
        vec3 ray = rtaProxyNx.xyz - camW;
        float denom = dot(ray, nT);
        if (denom > 1e-6 * length(ray)) {                              // grazing rays: leave it to step 5
            vec3 d = camW + ray * (dot(cornerWorld + nT * push - camW, nT) / denom) - cornerWorld;
            vec2 uvIn = vec2(dot(d, JuT) / lu, dot(d, JvT) / lv);     // texels from the rect corner
            vec2 margin = push * inversesqrt(vec2(lu, lv)) + 0.05;    // push in texels, plus slack
            if (any(lessThan(uvIn, -margin)) || any(greaterThan(uvIn, rect.zw - rect.xy + margin))) RTA_REJECT(0.9, 0.5, 0.1);
        }
    }
    RtaHeader header = rta_header(Sampler0);

    // 3. Box geometry and the local -> world similarity (rotation, uniform
    //    scale, translation; mirroring and reflection resolved below).
    vec2 boxOrigin; vec3 dims;
    rta_box(kind, boxOrigin, dims);
    // HumanoidArmorModel legs use deformation.extend(-0.1): 0.4 (leggings),
    // 0.9 (boots) where the layer header says 0.5 / 1.0.
    vec3 hb = (dims * 0.5 + header.inflation - (kind == 3 ? 0.1 : 0.0)) / 16.0;
    vec3 L0, Lu, Lv, N;
    rta_face_map(face, rect, hb, L0, Lu, Lv, N);

    // Inventory previews bake a reflection (scale(s, s, -s)) into positions.
    bool reflect = ortho;
    float scale;
    mat3 A = rta_frame(JuT, JvT, Lu, Lv, 1.0, scale);
    // Outward normal check: disagreement means mirrored UVs XOR reflection.
    bool flip = dot(A * N, vec3(rtaProxyNx.w, rtaNyz)) < 0.0;
    // Only limbs are ever built mirrored (CubeListBuilder.mirror()).
    bool mirror = kind >= 2 && (flip != reflect);
    if (mirror) {
        vec3 mx = vec3(-1.0, 1.0, 1.0);
        L0 *= mx; Lu *= mx; Lv *= mx; N *= mx;
    }
    float detR = reflect ? -1.0 : 1.0;
    A = rta_frame(JuT, JvT, Lu, Lv, detR, scale);
    if (!(scale > 0.0)) RTA_REJECT(0, 1, 1);

    vec3 center = cornerWorld - A * L0;
    mat3 Ainv = transpose(A) / (scale * scale);

    // 4. View ray through this pixel (the proxy point lies on it).
    vec3 orgW, dirW;
    float tFloor;
    if (ortho) {
        dirW = normalize((inverse(ModelViewMat) * vec4(0.0, 0.0, -1.0, 0.0)).xyz);
        orgW = rtaProxyNx.xyz;
        tFloor = -1e30;
    } else {
        orgW = camW;
        dirW = rtaProxyNx.xyz - orgW;
        tFloor = 0.0;
    }
    vec3 oL = Ainv * (orgW - center);
    vec3 dL = Ainv * dirW;
    dL += vec3(equal(dL, vec3(0.0))) * 1e-20;

    // 5. Exactly one fragment per ray and box shades. Perspective: the proxy
    //    faces enclose the box grown by the vertex stage's push. The ray's EXIT
    //    face owns the pixel: it lies beyond every model hit, so whenever a hit
    //    is visible the exit face survives near-plane clipping too (the entry
    //    face can be closer than the near plane when the camera nears the
    //    armor). Only if the exit point lies past the far plane does the entry
    //    face own it. Every face evaluates the same rule on the same box, so
    //    exactly one of them shades. Orthographic: every face covers the
    //    viewport; NORTH owns it.
    vec3 enterN, exitN;
    if (ortho) {
        if (face != 3) RTA_REJECT(0, 0, 1);
    } else {
        vec3 grow = hb + vec3(push / scale);
        vec2 tb = rta_slab(oL, dL, -grow, grow, enterN, exitN);
        if (tb.y < max(tb.x, 0.0)) RTA_REJECT(0.5, 0, 1);
        float exitDepth = rta_device_depth(orgW + dirW * tb.y);
        vec3 owner = (exitDepth >= 0.0 && exitDepth <= 1.0) || tb.x <= 0.0 ? exitN : enterN;
        if (dot(owner, N) < 0.5) RTA_REJECT(1, 0, 1);
    }
    RTA_DBG(rtaDbgStage = 1)

    // 6. Model part riding this box (left limbs are the mirrored ones).
    int part = kind == 0 ? 1 : kind == 1 ? 0
             : kind == 2 ? (mirror ? 3 : 2)
             : ((header.flags & 1) != 0 ? (mirror ? 7 : 6) : (mirror ? 5 : 4));
    int sh = header.shift;
    int tableAt = part * 8;
    uint ref = rta_word(Sampler0, sh, tableAt);
    if (ref == 0xFFFFFFFFu) RTA_REJECT(1, 1, 1);
    int triBase = int(rta_texel_float(Sampler0, ivec2(4, 0)));
    vec3 qlo = vec3(rta_word_float(Sampler0, sh, tableAt + 2), rta_word_float(Sampler0, sh, tableAt + 3), rta_word_float(Sampler0, sh, tableAt + 4));
    vec3 qhi = vec3(rta_word_float(Sampler0, sh, tableAt + 5), rta_word_float(Sampler0, sh, tableAt + 6), rta_word_float(Sampler0, sh, tableAt + 7));
    vec3 qs = (qhi - qlo) / 65535.0;                 // 16-bit step (BVH boxes)
    vec3 qv = (qhi - qlo) / 2097151.0;               // 21-bit step (vertices)
    // The bounds only reject rays early: model vertices lie ON them, so
    // clamping hits to the slab interval would drop rounding-edge hits.
    vec3 pad = vec3(1e-3 * (1.0 + length(qhi - qlo))) + qs;
    vec2 tp = rta_slab(oL, dL, qlo - pad, qhi + pad, enterN, exitN);
    if (tp.y < max(tp.x, tFloor)) RTA_REJECT(0.5, 0.5, 0.5);
    RTA_DBG(rtaDbgStage = 2)

    // 7. Nearest alpha-tested hit (Moller-Trumbore in model space), front to
    //    back through the part's BVH, skipping boxes that start behind the
    //    nearest hit so far. Hits are limited to the depth range the
    //    rasterizer keeps: clip(t) is linear in t, and near/far are the
    //    half-spaces z >= -w (GL) or z >= 0 (zero-to-one), and z <= w.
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
    else if (nearPlane.x < 0.0) RTA_REJECT(0.2, 0.2, 0.8);
    if (farPlane.y > 0.0) tMin = max(tMin, -farPlane.x / farPlane.y);
    else if (farPlane.y < 0.0) best = min(best, -farPlane.x / farPlane.y);
    else if (farPlane.x < 0.0) RTA_REJECT(0.2, 0.2, 0.8);
    bool found = false;
    vec4 hitTexel = vec4(0.0);
    vec3 hitNormal = vec3(0.0, 1.0, 0.0);
    vec3 invD = 1.0 / dL;
    vec3 boxPad = vec3(1e-4) + qs;
    uint stack[RTA_STACK];
    int sp = 0;
    stack[sp++] = ref;
    while (sp > 0) {
        ref = stack[--sp];
        if ((ref & 0x80000000u) == 0u) {
            // Inner node: test both children, visit the nearer first.
            int nb = 64 + int(ref) * 8;
            vec2 a0 = rta_unpack16(rta_word(Sampler0, sh, nb)), a1 = rta_unpack16(rta_word(Sampler0, sh, nb + 1)), a2 = rta_unpack16(rta_word(Sampler0, sh, nb + 2));
            vec2 b0 = rta_unpack16(rta_word(Sampler0, sh, nb + 3)), b1 = rta_unpack16(rta_word(Sampler0, sh, nb + 4)), b2 = rta_unpack16(rta_word(Sampler0, sh, nb + 5));
            vec3 aLo = qlo + vec3(a0.x, a0.y, a1.x) * qs - boxPad, aHi = qlo + vec3(a1.y, a2.x, a2.y) * qs + boxPad;
            vec3 bLo = qlo + vec3(b0.x, b0.y, b1.x) * qs - boxPad, bHi = qlo + vec3(b1.y, b2.x, b2.y) * qs + boxPad;
            vec3 ta0 = (aLo - oL) * invD, ta1 = (aHi - oL) * invD;
            vec3 tb0 = (bLo - oL) * invD, tb1 = (bHi - oL) * invD;
            vec3 an = min(ta0, ta1), af = max(ta0, ta1), bn = min(tb0, tb1), bf = max(tb0, tb1);
            float aIn = max(max(max(an.x, an.y), an.z), tMin), aOut = min(min(min(af.x, af.y), af.z), best);
            float bIn = max(max(max(bn.x, bn.y), bn.z), tMin), bOut = min(min(min(bf.x, bf.y), bf.z), best);
            bool hitA = aIn <= aOut, hitB = bIn <= bOut;
            uint refA = rta_word(Sampler0, sh, nb + 6), refB = rta_word(Sampler0, sh, nb + 7);
            if (hitA && hitB) {
                bool aFirst = aIn <= bIn;
                if (sp + 2 <= RTA_STACK) {
                    stack[sp++] = aFirst ? refB : refA;
                    stack[sp++] = aFirst ? refA : refB;
                }
            } else if ((hitA || hitB) && sp < RTA_STACK) {
                stack[sp++] = hitA ? refA : refB;
            }
            continue;
        }
        // Leaf: up to 8 consecutive triangles.
        int firstTri = int(ref & 0x0FFFFFFFu);
        int count = int((ref >> 28u) & 7u) + 1;
        for (int j = 0; j < count; j++) {
            int b = triBase + (firstTri + j) * 9;
            vec3 v0 = qlo + rta_unpack21(rta_word(Sampler0, sh, b), rta_word(Sampler0, sh, b + 1)) * qv;
            vec3 e1 = qlo + rta_unpack21(rta_word(Sampler0, sh, b + 2), rta_word(Sampler0, sh, b + 3)) * qv - v0;
            vec3 e2 = qlo + rta_unpack21(rta_word(Sampler0, sh, b + 4), rta_word(Sampler0, sh, b + 5)) * qv - v0;
            vec3 p = cross(dL, e2);
            float det = dot(e1, p);
            if (det == 0.0) continue;
            float inv = 1.0 / det;
            vec3 s = oL - v0;
            float u = dot(s, p) * inv;
            if (u < -RTA_EDGE || u > 1.0 + RTA_EDGE) continue;
            vec3 q = cross(s, e1);
            float v = dot(dL, q) * inv;
            if (v < -RTA_EDGE || u + v > 1.0 + RTA_EDGE) continue;
            float t = dot(e2, q) * inv;
            if (t <= tMin || t >= best) continue;
            vec2 uv0 = rta_unpack16(rta_word(Sampler0, sh, b + 6)) / 65535.0;
            vec2 uv1 = rta_unpack16(rta_word(Sampler0, sh, b + 7)) / 65535.0;
            vec2 uv2 = rta_unpack16(rta_word(Sampler0, sh, b + 8)) / 65535.0;
            vec4 texel = textureLod(Sampler0, uv0 * (1.0 - u - v) + uv1 * u + uv2 * v, 0.0);
            if (texel.a < RTA_ALPHA_CUTOUT) continue;
            best = t;
            found = true;
            hitTexel = texel;
            hitNormal = cross(e1, e2);
        }
    }
    if (!found) RTA_REJECT(0.3, 0.6, 0.1);

    vec3 hitW = orgW + dirW * best;
    vec3 nW = detR * normalize(A * hitNormal);
    if (dot(nW, dirW) > 0.0) nW = -nW;

    #ifdef PER_FACE_LIGHTING
    vec4 tint = vertexPerFaceColorFront;
    #else
    vec4 tint = vertexColor;
    #endif
    #if defined(PER_FACE_LIGHTING) || !defined(NO_CARDINAL_LIGHTING)
    tint = minecraft_mix_light(Light0_Direction, Light1_Direction, nW, tint);
    #endif
    vec4 color = hitTexel * tint * ColorModulator;
    float depth = rta_device_depth(hitW);

    #ifdef OIT_ALPHA_ONLY
    executeAlphaOnlyPhase(depth, color.a);
    #else
    fragColor = calculateFinalColorAt(color, fog_spherical_distance(hitW), fog_cylindrical_distance(hitW));
    #endif
    // After any OIT helper that resets it to the proxy's depth.
    gl_FragDepth = depth;
}

void main() {
    // Derivatives first, in uniform control flow: helper invocations must be
    // alive for them to be defined.
    vec4 dWx = dFdx(rtaSlotW), dWy = dFdy(rtaSlotW);
    vec4 dUx = dFdx(rtaSlotU), dUy = dFdy(rtaSlotU);
    vec4 dVx = dFdx(rtaSlotV), dVy = dFdy(rtaSlotV);
    vec4 dXx = dFdx(rtaSlotX), dXy = dFdy(rtaSlotX);
    vec4 dYx = dFdx(rtaSlotY), dYy = dFdy(rtaSlotY);
    vec4 dZx = dFdx(rtaSlotZ), dZy = dFdy(rtaSlotZ);
    if (dot(rtaSlotW, vec4(1.0)) > 0.5) {
        #if defined(RTA_OVERDRAW) && !defined(OIT_ALPHA_ONLY)
        fragColor = vec4(1.0 / 255.0); gl_FragDepth = gl_FragCoord.z; return;   // profiling: count proxy fragments
        #endif
        rta_fragment(dWx, dWy, dUx, dUy, dVx, dVy, dXx, dXy, dYx, dYy, dZx, dZy);
        return;
    }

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
    // The dissolve effect entirely replaces translucency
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
    // This shader writes gl_FragDepth on the RTA path, so every path must.
    gl_FragDepth = gl_FragCoord.z;
}
