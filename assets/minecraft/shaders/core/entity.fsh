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
#include <minecraft:rta3.glsl>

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
layout(location = 14) flat in vec4 rtaCamera;

#ifndef OIT_ALPHA_ONLY
layout(location = 0) out vec4 fragColor;
#endif

#ifdef ALPHA_CUTOUT
#define RTA_ALPHA_CUTOUT ALPHA_CUTOUT
#else
#define RTA_ALPHA_CUTOUT 0.1
#endif

// Carrier-window debug: uncomment to see the windows. Every carrier window
// pixel whose ray finds no cube is drawn as a dim grey checker instead of
// being discarded; the armor itself draws as usual. A window must enclose its
// part completely; grey area is pixels that paid for a ray and found nothing.
//#define RTA3_DEBUG_WINDOWS

#if defined(RTA3_DEBUG_WINDOWS) && !defined(OIT_ALPHA_ONLY)
#define RTA3_MISS() { ivec2 dp = ivec2(gl_FragCoord.xy); if (((dp.x + dp.y) & 1) != 0) discard; fragColor = vec4(0.33, 0.33, 0.33, 1.0); gl_FragDepth = gl_FragCoord.z; return; }
#else
#define RTA3_MISS() discard
#endif

#define RTA3_STACK 24          // BVH depth limit (the encoder refuses deeper trees)
#define RTA3_BOX_WORDS 24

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

int rta3_axis(vec3 v) {
    return abs(v.x) > 0.0 ? 0 : abs(v.y) > 0.0 ? 1 : 2;
}

// Columns of the local (model space) -> world similarity for a face.
mat3 rta3_frame(vec3 JuT, vec3 JvT, vec3 Lu, vec3 Lv, float detR, out float scale) {
    int a = rta3_axis(Lu), b = rta3_axis(Lv), c = 3 - a - b;
    vec3 colA = JuT / Lu[a];
    vec3 colB = JvT / Lv[b];
    scale = 0.5 * (length(colA) + length(colB));
    float eps = ((b - a + 3) % 3) == 1 ? 1.0 : -1.0;
    vec3 colC = detR * eps * cross(colA, colB) / scale;
    mat3 A;
    A[a] = colA; A[b] = colB; A[c] = colC;
    return A;
}

// Value of slot k at this pixel's triangle corner: value / weight, or the
// ratio of per-pixel differences where the weight is ~0. Exact both ways.
float rta3_corner(float w, float slot, float dwx, float dwy, float dsx, float dsy) {
    if (w > 0.05) return slot / w;
    return abs(dwx) >= abs(dwy) ? dsx / dwx : dsy / dwy;
}

void rta_fragment(vec4 dWx, vec4 dWy, vec4 dUx, vec4 dUy, vec4 dVx, vec4 dVy,
                  vec4 dXx, vec4 dXy, vec4 dYx, vec4 dYy, vec4 dZx, vec4 dZy) {
    // 1. UVs of the triangle's three corners (the fourth slot is absent), the
    //    face they span, and the bouncer: only carrier faces go further.
    vec2 T[3]; int S[3];
    int n = 0;
    for (int k = 0; k < 4; k++) {
        if (rtaSlotW[k] == 0.0 && dWx[k] == 0.0 && dWy[k] == 0.0) continue;
        if (n == 3) discard;
        float w = rtaSlotW[k];
        vec2 uv = vec2(rta3_corner(w, rtaSlotU[k], dWx[k], dWy[k], dUx[k], dUy[k]),
                       rta3_corner(w, rtaSlotV[k], dWx[k], dWy[k], dVx[k], dVy[k]));
        T[n] = floor(uv * vec2(64.0, 32.0) + 0.5);
        S[n] = k;
        n++;
    }
    if (n != 3) discard;
    vec4 rect = vec4(min(min(T[0], T[1]), T[2]), max(max(T[0], T[1]), T[2]));
    int kind, face;
    if (!rta3_identify(rect, kind, face) || !rta3_is_carrier(kind, face)) discard;
    #if defined(RTA_COUNT_CARRIER) && !defined(OIT_ALPHA_ONLY)
    fragColor = vec4(1.0 / 255.0); gl_FragDepth = gl_FragCoord.z; return;      // test harness: count carrier-window fragments
    #endif

    // 2. Corner positions and the exact texel -> world Jacobian of the face.
    vec3 P[3];
    for (int i = 0; i < 3; i++) {
        int k = S[i];
        float w = rtaSlotW[k];
        P[i] = vec3(rta3_corner(w, rtaSlotX[k], dWx[k], dWy[k], dXx[k], dXy[k]),
                    rta3_corner(w, rtaSlotY[k], dWx[k], dWy[k], dYx[k], dYy[k]),
                    rta3_corner(w, rtaSlotZ[k], dWx[k], dWy[k], dZx[k], dZy[k]));
    }
    vec2 dt1 = T[1] - T[0], dt2 = T[2] - T[0];
    float detT = dt1.x * dt2.y - dt2.x * dt1.y;
    if (detT == 0.0) discard;
    vec3 dp1 = P[1] - P[0], dp2 = P[2] - P[0];
    vec3 JuT = (dp1 * dt2.y - dp2 * dt1.y) / detT;
    vec3 JvT = (dp2 * dt1.x - dp1 * dt2.x) / detT;
    vec3 cornerWorld = P[0] + JuT * (rect.x - T[0].x) + JvT * (rect.y - T[0].y);

    // 3. Box frame: rotation, uniform scale, translation, mirroring.
    Rta3Header header = rta3_header(Sampler0);
    vec2 boxOrigin; vec3 dims;
    rta3_box(kind, boxOrigin, dims);
    // HumanoidArmorModel legs use deformation.extend(-0.1).
    vec3 hb = (dims * 0.5 + header.inflation - (kind == 3 ? 0.1 : 0.0)) / 16.0;
    vec3 L0, Lu, Lv, N;
    rta3_face_map(face, rect, hb, L0, Lu, Lv, N);
    bool ortho = ProjMat[3][3] == 1.0;
    bool reflect = ortho;                 // inventory previews bake scale(s, s, -s)
    float scale;
    mat3 A = rta3_frame(JuT, JvT, Lu, Lv, 1.0, scale);
    vec3 vNormal = vec3(rtaProxyNx.w, rtaNyz);
    bool flip = dot(A * N, vNormal) < 0.0;
    bool mirror = kind >= 2 && (flip != reflect);    // only limbs are ever mirrored
    if (mirror) {
        vec3 mx = vec3(-1.0, 1.0, 1.0);
        L0 *= mx; Lu *= mx; Lv *= mx; N *= mx;
    }
    float detR = reflect ? -1.0 : 1.0;
    A = rta3_frame(JuT, JvT, Lu, Lv, detR, scale);
    if (!(scale > 0.0)) discard;
    vec3 center = cornerWorld - A * L0;
    mat3 Ainv = transpose(A) / (scale * scale);

    // 4. This pixel's view ray (the window point lies on it).
    vec3 orgW, dirW;
    float tFloor;
    if (ortho) {
        dirW = normalize((inverse(ModelViewMat) * vec4(0.0, 0.0, -1.0, 0.0)).xyz);
        orgW = rtaProxyNx.xyz;
        tFloor = -1e30;
    } else {
        orgW = rtaCamera.xyz;
        dirW = rtaProxyNx.xyz - orgW;
        tFloor = 0.0;
    }
    vec3 oL = Ainv * (orgW - center);
    vec3 dL = Ainv * dirW;
    dL += vec3(equal(dL, vec3(0.0))) * 1e-20;
    vec3 invD = 1.0 / dL;

    // 5. The part this box carries (left limbs are the mirrored ones) and an
    //    early reject against its bounds: most window pixels end here.
    int part = kind == 0 ? 1 : kind == 1 ? 0
             : kind == 2 ? (mirror ? 3 : 2)
             : (header.piece == RTA3_BOOTS ? (mirror ? 7 : 6) : (mirror ? 5 : 4));
    int sh = header.shift;
    int tableAt = part * 8;
    uint ref = rta3_word(Sampler0, sh, tableAt);
    if (ref == 0xFFFFFFFFu) RTA3_MISS();
    vec3 qlo = vec3(rta3_word_float(Sampler0, sh, tableAt + 2), rta3_word_float(Sampler0, sh, tableAt + 3), rta3_word_float(Sampler0, sh, tableAt + 4));
    vec3 qhi = vec3(rta3_word_float(Sampler0, sh, tableAt + 5), rta3_word_float(Sampler0, sh, tableAt + 6), rta3_word_float(Sampler0, sh, tableAt + 7));
    vec3 ext = qhi - qlo;
    vec3 qs = ext / 65535.0;
    float hs = max(max(max(ext.x, ext.y), ext.z), 1e-6) / 65535.0;
    vec3 pad = vec3(1e-3 * (1.0 + length(ext))) + qs;
    vec2 tp = rta3_slab(oL, invD, qlo - pad, qhi + pad);
    if (tp.y < max(tp.x, tFloor)) RTA3_MISS();

    // 6. Hits are limited to the depth range the rasterizer keeps: clip(t) is
    //    linear in t; near/far are z >= -w (GL) or z >= 0 (zero-to-one), z <= w.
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
    else if (nearPlane.x < 0.0) RTA3_MISS();
    if (farPlane.y > 0.0) tMin = max(tMin, -farPlane.x / farPlane.y);
    else if (farPlane.y < 0.0) best = min(best, -farPlane.x / farPlane.y);
    else if (farPlane.x < 0.0) RTA3_MISS();

    // 7. Nearest visible cube face, front to back through the part's BVH,
    //    skipping nodes that start behind the nearest hit so far. A cube is hit
    //    on its entry face, or on its exit face (seen from inside) when the
    //    entry face is missing or transparent there.
    bool found = false;
    vec4 hitTexel = vec4(0.0);
    vec3 hitNormal = vec3(0.0, 1.0, 0.0);
    vec3 boxPad = vec3(1e-4) + qs;
    uint stack[RTA3_STACK];
    int sp = 0;
    stack[sp++] = ref;
    while (sp > 0) {
        ref = stack[--sp];
        if ((ref & 0x80000000u) == 0u) {
            int nb = 64 + int(ref) * 8;
            vec2 a0 = rta3_unpack16(rta3_word(Sampler0, sh, nb)), a1 = rta3_unpack16(rta3_word(Sampler0, sh, nb + 1)), a2 = rta3_unpack16(rta3_word(Sampler0, sh, nb + 2));
            vec2 b0 = rta3_unpack16(rta3_word(Sampler0, sh, nb + 3)), b1 = rta3_unpack16(rta3_word(Sampler0, sh, nb + 4)), b2 = rta3_unpack16(rta3_word(Sampler0, sh, nb + 5));
            vec2 ta = rta3_slab(oL, invD, qlo + vec3(a0.x, a0.y, a1.x) * qs - boxPad, qlo + vec3(a1.y, a2.x, a2.y) * qs + boxPad);
            vec2 tb = rta3_slab(oL, invD, qlo + vec3(b0.x, b0.y, b1.x) * qs - boxPad, qlo + vec3(b1.y, b2.x, b2.y) * qs + boxPad);
            float aIn = max(ta.x, tMin), aOut = min(ta.y, best);
            float bIn = max(tb.x, tMin), bOut = min(tb.y, best);
            bool hitA = aIn <= aOut, hitB = bIn <= bOut;
            uint refA = rta3_word(Sampler0, sh, nb + 6), refB = rta3_word(Sampler0, sh, nb + 7);
            if (hitA && hitB) {
                bool aFirst = aIn <= bIn;
                if (sp + 2 <= RTA3_STACK) {
                    stack[sp++] = aFirst ? refB : refA;
                    stack[sp++] = aFirst ? refA : refB;
                }
            } else if ((hitA || hitB) && sp < RTA3_STACK) {
                stack[sp++] = hitA ? refA : refB;
            }
            continue;
        }
        int first = int(ref & 0x0FFFFFFFu);
        int count = int((ref >> 28u) & 7u) + 1;
        for (int j = 0; j < count; j++) {
            int b = header.boxBase + (first + j) * RTA3_BOX_WORDS;
            vec2 w0 = rta3_unpack16(rta3_word(Sampler0, sh, b));
            vec2 w1 = rta3_unpack16(rta3_word(Sampler0, sh, b + 1));
            vec2 w2 = rta3_unpack16(rta3_word(Sampler0, sh, b + 2));
            vec3 c = qlo + vec3(w0.x, w0.y, w1.x) * qs;
            vec3 h = vec3(w1.y, w2.x, w2.y) * hs;
            mat3 R = rta3_quat_mat(vec4(rta3_unpack_s16(rta3_word(Sampler0, sh, b + 3)), rta3_unpack_s16(rta3_word(Sampler0, sh, b + 4))));
            mat3 Rt = transpose(R);
            vec3 o2 = Rt * (oL - c);
            vec3 d2 = Rt * dL;
            d2 += vec3(equal(d2, vec3(0.0))) * 1e-20;
            vec3 t0 = (-h - o2) / d2, t1 = (h - o2) / d2;
            vec3 tn = min(t0, t1), tf = max(t0, t1);
            float tIn = max(max(tn.x, tn.y), tn.z), tOut = min(min(tf.x, tf.y), tf.z);
            if (tIn > tOut || tOut <= tMin || tIn >= best) continue;
            int aIn = tIn == tn.x ? 0 : tIn == tn.y ? 1 : 2;
            int aOut = tOut == tf.x ? 0 : tOut == tf.y ? 1 : 2;
            uint mask = rta3_word(Sampler0, sh, b + 5);
            for (int pass = 0; pass < 2; pass++) {
                float t = pass == 0 ? tIn : tOut;
                if (t <= tMin || t >= best) continue;
                int a = pass == 0 ? aIn : aOut;
                float sgn = (pass == 0 ? -1.0 : 1.0) * sign(d2[a]);
                int f = 2 * a + (sgn > 0.0 ? 0 : 1);
                if (((mask >> uint(f)) & 1u) == 0u) continue;
                vec3 p = o2 + d2 * t;
                int sa = a == 0 ? 2 : 0;
                int ta2 = a == 1 ? 2 : 1;
                float s = h[sa] > 0.0 ? clamp((p[sa] + h[sa]) / (2.0 * h[sa]), 0.0, 1.0) : 0.5;
                float tt = h[ta2] > 0.0 ? clamp((p[ta2] + h[ta2]) / (2.0 * h[ta2]), 0.0, 1.0) : 0.5;
                int fw = b + 6 + 3 * f;
                vec2 uv = rta3_unpack16(rta3_word(Sampler0, sh, fw)) / 65535.0
                        + s * rta3_unpack_s16(rta3_word(Sampler0, sh, fw + 1))
                        + tt * rta3_unpack_s16(rta3_word(Sampler0, sh, fw + 2));
                vec4 texel = textureLod(Sampler0, uv, 0.0);
                if (texel.a < RTA_ALPHA_CUTOUT) continue;
                best = t;
                found = true;
                hitTexel = texel;
                vec3 nl = vec3(0.0);
                nl[a] = sgn;
                hitNormal = R * nl;
                break;
            }
        }
    }
    if (!found) RTA3_MISS();

    vec3 hitW = orgW + dirW * best;
    vec3 nW = detR * normalize(A * hitNormal);
    if (dot(nW, dirW) > 0.0) nW = -nW;      // a back face seen from inside faces the viewer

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
        fragColor = vec4(1.0 / 255.0); gl_FragDepth = gl_FragCoord.z; return;   // test harness: count window fragments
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
