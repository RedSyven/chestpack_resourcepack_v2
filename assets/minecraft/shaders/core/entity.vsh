#version 330
#extension GL_ARB_separate_shader_objects : require

// Largest wearer scale covered (window cost grows with it).
#define RCA_SCALE_BOUND 1.5
// Tighter chestplate windows. Cuts cubes off on wearers rolled past the tolerances.
// #define RCA_UPRIGHT
// #define RCA_UPRIGHT_BODY_TOLERANCE 10.0
// #define RCA_UPRIGHT_ARM_TOLERANCE 25.0
// Tighter still. Cuts cubes off on upside-down wearers (swimming down).
// #define RCA_UPRIGHT_NEVER_UPSIDE_DOWN

#if defined(PER_FACE_LIGHTING) || !defined(NO_CARDINAL_LIGHTING)
#include <minecraft:light.glsl>
#endif
#include <minecraft:fog.glsl>
#include <minecraft:dynamictransforms.glsl>
#include <minecraft:projection.glsl>
#include <minecraft:sample_lightmap.glsl>
#include <minecraft:raycast_armor.glsl>

// Raycast runs only in the armor pipelines (ARMOR_CUTOUT_NO_CULL,
// ARMOR_DECAL_CUTOUT_NO_CULL and WOLF_ARMOR_CRACKS all define these three).
// Every other entity program compiles without Raycast and without the
// gl_FragDepth write, so it keeps early depth testing.
#if defined(ALPHA_CUTOUT) && defined(NO_OVERLAY) && defined(PER_FACE_LIGHTING)
#define RCA_ARMOR_PIPELINE
#endif

layout(location = 0) in vec3 Position;
layout(location = 1) in vec4 Color;
layout(location = 2) in vec2 UV0;
layout(location = 3) in ivec2 UV1;
layout(location = 4) in ivec2 UV2;
layout(location = 5) in vec3 Normal;

uniform sampler2D Sampler0;

#if !defined(NO_OVERLAY) && !defined(OIT_ALPHA_ONLY)
uniform sampler2D Sampler1;
#endif

#if !defined(EMISSIVE) && !defined(OIT_ALPHA_ONLY)
uniform sampler2D Sampler2;
#endif

layout(location = 0) out vec4 packedDistTex;

#ifdef PER_FACE_LIGHTING
layout(location = 1) out vec4 vertexPerFaceColorBack;
layout(location = 2) out vec4 vertexPerFaceColorFront;
#else
layout(location = 1) out vec4 vertexColor;
#endif

#ifndef EMISSIVE
layout(location = 3) out vec4 lightMapColor;
#endif

#ifndef NO_OVERLAY
layout(location = 4) out vec4 overlayColor;
#endif

#ifdef GLINT
layout(location = 5) out vec2 texCoordGlint;
#endif

layout(location = 6) out vec4 rcaSlotW;
layout(location = 7) out vec4 rcaSlotC;   // rcaSlotW, carrier corners only
layout(location = 9) out vec4 rcaSlotX;
layout(location = 10) out vec4 rcaSlotY;
layout(location = 11) out vec4 rcaSlotZ;
layout(location = 12) out vec4 rcaProxyNx;
layout(location = 13) noperspective out vec3 rcaNyz;   // normal y, z; carrier region + 1 (0 if none)
layout(location = 14) flat out vec4 rcaCamera;

void main() {
    gl_Position = ProjMat * ModelViewMat * vec4(Position, 1.0);

    packedDistTex.x = fog_spherical_distance(Position);
    packedDistTex.y = fog_cylindrical_distance(Position);

#ifdef PER_FACE_LIGHTING
    vec2 light = minecraft_compute_light(Light0_Direction, Light1_Direction, Normal);
    vertexPerFaceColorBack = minecraft_mix_light_separate(-light, Color);
    vertexPerFaceColorFront = minecraft_mix_light_separate(light, Color);
#elif defined(NO_CARDINAL_LIGHTING)
    vertexColor = Color;
#else
    vertexColor = minecraft_mix_light(Light0_Direction, Light1_Direction, Normal, Color);
#endif

#if !defined(EMISSIVE) && !defined(OIT_ALPHA_ONLY)
    lightMapColor = sample_lightmap(Sampler2, UV2);
#endif

#if !defined(NO_OVERLAY) && !defined(OIT_ALPHA_ONLY)
    overlayColor = texelFetch(Sampler1, UV1, 0);
#endif

    packedDistTex.zw = UV0;

#ifdef APPLY_TEXTURE_MATRIX
    packedDistTex.zw = (TextureMat * vec4(UV0, 0.0, 1.0)).xy;
#endif

#ifdef GLINT
    texCoordGlint = (TextureMat * vec4(UV0, 0.0, 1.0)).xy;
#endif

    rcaSlotW = vec4(0.0);
    rcaSlotC = vec4(0.0);
    rcaSlotX = vec4(0.0);
    rcaSlotY = vec4(0.0);
    rcaSlotZ = vec4(0.0);
    rcaProxyNx = vec4(Position, Normal.x);
    rcaNyz = vec3(Normal.yz, 0.0);
    rcaCamera = vec4(0.0);   // .w = 1: this vertex took the Raycast path (flat; the fragment shader skips all Raycast work otherwise)

    // EMF fallback geometry (rca_emf.py) samples the "EMF area" of the same
    // texture: the 64x32 hat area, which no Raycast carrier uses. Leave it to
    // the normal path so EMF models draw as plain textured boxes.
    bool rcaRaycast = false;
#ifdef RCA_ARMOR_PIPELINE
    if (rca_is_marked(Sampler0)) {
        RcaHeader emfHeader = rca_header(Sampler0);
        bool rcaEmfArea = emfHeader.piece == RCA_CHESTPLATE && UV0.y < 0.49
                       && UV0.x > (emfHeader.baby ? 0.632 : 0.49);
        rcaRaycast = !rcaEmfArea;
    }
#endif

    if (rcaRaycast) {
        RcaHeader header = rca_header(Sampler0);
#ifdef RCA_SCALE_BOUND
        header.scaleBound = max(header.scaleBound, float(RCA_SCALE_BOUND));
#endif
        ivec2 t = rca_texel(UV0);
        int slot, babyId = 0;
        if (header.baby) {
            // Every baby armor vertex takes a slot (whole faces go the
            // raycast path); carrier corners also carry their part id.
            babyId = rca_baby_carrier(UV0 * 64.0, header.piece, slot);
            rcaNyz.z = babyId > 0 ? float(10 + babyId) : 0.0;
        } else {
            slot = rca_slot(t, header.piece);
            rcaNyz.z = float(rca_carrier_region(t, header.piece) + 1);
        }
        if (slot >= 0) {
            vec4 onehot = vec4(equal(ivec4(slot), ivec4(0, 1, 2, 3)));
            rcaSlotW = onehot;
            rcaSlotC = rcaNyz.z > 0.5 ? onehot : vec4(0.0);
            rcaSlotX = onehot * Position.x;
            rcaSlotY = onehot * Position.y;
            rcaSlotZ = onehot * Position.z;
        }
        vec4 tint = header.dyeable ? Color : vec4(1.0);
#ifdef PER_FACE_LIGHTING
        vertexPerFaceColorBack = tint;
        vertexPerFaceColorFront = tint;
#else
        vertexColor = tint;
#endif
        // Eye from the full matrix: view bobbing lives in ProjMat.
        if (ProjMat[3][3] == 1.0) {
            rcaCamera = vec4((inverse(ModelViewMat) * vec4(0.0, 0.0, 0.0, 1.0)).xyz, 1.0);
        } else {
            vec4 eye = inverse(ProjMat * ModelViewMat) * vec4(0.0, 0.0, 1.0, 0.0);
            rcaCamera = vec4(eye.xyz / eye.w, 1.0);
        }
        // Carrier corners move to the window bound in their quadrant; other corners stay.
        int babyRegion = babyId > 0 ? rca_baby_region(babyId) : 0;
        float reach = (header.baby ? (babyId > 0 ? rca_reach(Sampler0, babyRegion) : 0.0)
                                   : rca_corner_reach(Sampler0, t, header.piece)) * header.scaleBound;
        bool carrier = header.baby ? babyId > 0 : rca_carrier_corner(t, header.piece);
        if (slot >= 0 && reach > 0.0 && carrier) {
            mat4 M = ProjMat * ModelViewMat;
            vec4 rowX = vec4(M[0][0], M[1][0], M[2][0], M[3][0]);
            vec4 rowY = vec4(M[0][1], M[1][1], M[2][1], M[3][1]);
            vec4 rowW = vec4(M[0][3], M[1][3], M[2][3], M[3][3]);
            float r = reach * 1.001 + 1e-4;
            vec2 sgn = vec2((slot >> 1) == 1 ? 1.0 : -1.0, (slot & 1) == 1 ? 1.0 : -1.0);
            vec2 ndc;
            bool ortho = ProjMat[3][3] == 1.0;
            vec3 n = normalize(Normal);
            vec3 cy = (header.baby ? rca_cyl(Sampler0, babyRegion) : rca_corner_cyl(Sampler0, t, header.piece)) * header.scaleBound;
            bool hasCyl = cy.z > 0.0;
            float aPad = 0.02 * cy.z + 1e-4;
            float rho = cy.z * 1.001 + 0.02 * max(-cy.x, cy.y) + 1e-4;
            float hl = 0.5 * (cy.y - cy.x) + aPad;
            vec3 cm = Position + n * (0.5 * (cy.x + cy.y));
#ifdef RCA_UPRIGHT
            vec3 bc, bh;
            mat3 bE;
            bool hasBox = !header.baby && rca_upright_box(Sampler0, t, header.inflation, Position, n, header.scaleBound, bc, bE, bh);
#else
            bool hasBox = false;
            vec3 bc = vec3(0.0), bh = vec3(0.0);
            mat3 bE = mat3(1.0);
#endif
            int outside = 0;
            if (!ortho) {
                outside = rca_sphere_outside(rowX, rowY, rowW, Position, r);
                if (outside == 0 && hasCyl) outside = rca_cyl_outside(rowX, rowY, rowW, cm, n, hl, rho);
                if (outside == 0 && hasBox) outside = rca_obb_outside(rowX, rowY, rowW, bc, bE, bh);
            }
            if (ortho) {
                ndc = sgn * 2.0;
            } else if (outside != 0) {
                // Nothing visible: park the corner off-screen.
                const vec2 park[5] = vec2[5](vec2(-2.0, 0.0), vec2(2.0, 0.0), vec2(0.0, -2.0), vec2(0.0, 2.0), vec2(2.0, 2.0));
                ndc = park[outside - 1];
            } else {
                vec2 bx = rca_sphere_bounds_clipped(rowX, rowW, Position, r);
                vec2 by = rca_sphere_bounds_clipped(rowY, rowW, Position, r);
                if (hasCyl) {
                    vec2 cx = rca_cyl_bounds(rowX, rowW, cm, n, hl, rho), cyb = rca_cyl_bounds(rowY, rowW, cm, n, hl, rho);
                    bx = vec2(max(bx.x, cx.x), min(bx.y, cx.y)); by = vec2(max(by.x, cyb.x), min(by.y, cyb.y));
                }
                if (hasBox) {
                    vec2 ox = rca_obb_bounds(rowX, rowW, bc, bE, bh), oy = rca_obb_bounds(rowY, rowW, bc, bE, bh);
                    bx = vec2(max(bx.x, ox.x), min(bx.y, ox.y)); by = vec2(max(by.x, oy.x), min(by.y, oy.y));
                }
                ndc = vec2(sgn.x > 0.0 ? bx.y : bx.x, sgn.y > 0.0 ? by.y : by.x);
            }
            ndc = clamp(ndc, vec2(-2.0), vec2(2.0));
            // Window depth: nearest point of the bounds (for RCA_EARLY_DEPTH).
            float z = 0.99999;
            if (!ortho && outside == 0) {
                float wc = dot(rowW.xyz, Position) + rowW.w, er = r * length(rowW.xyz);
                float lo = wc - er, hi = wc + er;
                if (hasCyl) {
                    float wm = dot(rowW.xyz, cm) + rowW.w, e = rca_cyl_ext(rowW, n, hl, rho);
                    lo = max(lo, wm - e); hi = min(hi, wm + e);
                }
                if (hasBox) {
                    float wb = dot(rowW.xyz, bc) + rowW.w, e = rca_obb_ext(rowW, bE, bh);
                    lo = max(lo, wb - e); hi = min(hi, wb + e);
                }
                vec4 rowZ = vec4(M[0][2], M[1][2], M[2][2], M[3][2]);
                float za = dot(rowZ.xyz, rowW.xyz) / dot(rowW.xyz, rowW.xyz), zb = rowZ.w - za * rowW.w;
                float wEnd = zb > 0.0 ? lo * 0.9999 : hi * 1.0001;
                if (wEnd > 1e-5) z = min(za + zb / wEnd, 0.99999);
            }
            gl_Position = vec4(ndc, z, 1.0);
            // Constant-depth window point, so it interpolates onto each pixel's ray.
            vec4 wp = inverse(M) * vec4(ndc, 0.5, 1.0);
            rcaProxyNx.xyz = wp.xyz / wp.w;
        }
    }
}
