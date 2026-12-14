#version 330
#extension GL_ARB_separate_shader_objects : require

// ── Carrier window options (all off: windows hold for any pose) ─────────────
// Largest wearer scale (minecraft:scale) the windows cover, for every Raycast
// Armor texture: each texture's own export value is raised to at least this.
// Wearers scaled past the bound have their armor cut off at the window edge.
// Window cost grows with the bound for all wearers (about 2x at 1.5).
#define RTA3_SCALE_BOUND 1.5
// Upright windows for body and arm models: tighter windows, valid while the
// wearer is not rolled past the tolerances below (degrees). The death fall,
// posed armor stands and elytra banking can roll past them: geometry is then
// cut off for as long as the roll lasts. Helmets and leg pieces are unaffected.
// #define RTA3_UPRIGHT
// #define RTA3_UPRIGHT_BODY_TOLERANCE 10.0
// #define RTA3_UPRIGHT_ARM_TOLERANCE 25.0
// Tighter still (with RTA3_UPRIGHT): assume wearers are never upside down.
// Geometry is cut off while swimming downward, on Dinnerbone / Grumm mobs and
// on arms raised overhead (trident throw).
// #define RTA3_UPRIGHT_NEVER_UPSIDE_DOWN

#if defined(PER_FACE_LIGHTING) || !defined(NO_CARDINAL_LIGHTING)
#include <minecraft:light.glsl>
#endif
#include <minecraft:fog.glsl>
#include <minecraft:dynamictransforms.glsl>
#include <minecraft:projection.glsl>
#include <minecraft:sample_lightmap.glsl>
#include <minecraft:rta3.glsl>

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

// All varyings are packed so that vanilla + Raycast Armor fit the 15 locations
// / 60 components that GL 3.3 guarantees (Vulkan guarantees 16 / 64).
layout(location = 0) out vec4 packedDistTex;      // spherical, cylindrical distance, texCoord0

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

// Raycast Armor: every corner's ORIGINAL position and UV ride the window
// triangle in a one-hot slot (slot k = weight_k * value_k), slot k picked by
// the UV lattice. The fragment stage recovers the corners exactly.
// Vanilla vertices write zero slots: activity is sum(rtaSlotW) == 1.
layout(location = 6) out vec4 rtaSlotW;
layout(location = 7) out vec4 rtaSlotU;
layout(location = 8) out vec4 rtaSlotV;
layout(location = 9) out vec4 rtaSlotX;
layout(location = 10) out vec4 rtaSlotY;
layout(location = 11) out vec4 rtaSlotZ;
layout(location = 12) out vec4 rtaProxyNx;        // window point (world, on this pixel's view ray), normal.x
layout(location = 13) out vec2 rtaNyz;
layout(location = 14) flat out vec4 rtaCamera;    // camera position (world)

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

    rtaSlotW = vec4(0.0);
    rtaSlotU = vec4(0.0);
    rtaSlotV = vec4(0.0);
    rtaSlotX = vec4(0.0);
    rtaSlotY = vec4(0.0);
    rtaSlotZ = vec4(0.0);
    rtaProxyNx = vec4(Position, Normal.x);
    rtaNyz = Normal.yz;
    rtaCamera = vec4(0.0);

    if (rta3_is_marked(Sampler0)) {
        Rta3Header header = rta3_header(Sampler0);
#ifdef RTA3_SCALE_BOUND
        header.scaleBound = max(header.scaleBound, float(RTA3_SCALE_BOUND));
#endif
        ivec2 t = rta3_texel(UV0);
        int slot = rta3_slot(t, header.piece);
        if (slot >= 0) {
            vec4 onehot = vec4(equal(ivec4(slot), ivec4(0, 1, 2, 3)));
            rtaSlotW = onehot;
            rtaSlotU = onehot * UV0.x;
            rtaSlotV = onehot * UV0.y;
            rtaSlotX = onehot * Position.x;
            rtaSlotY = onehot * Position.y;
            rtaSlotZ = onehot * Position.z;
        }
        // The fragment stage lights the model itself: pass the raw tint
        // (dyeable models only; otherwise white).
        vec4 tint = header.dyeable ? Color : vec4(1.0);
#ifdef PER_FACE_LIGHTING
        vertexPerFaceColorBack = tint;
        vertexPerFaceColorFront = tint;
#else
        vertexColor = tint;
#endif
        rtaCamera = vec4((inverse(ModelViewMat) * vec4(0.0, 0.0, 0.0, 1.0)).xyz, 0.0);
        // Only carrier corners of regions with geometry move. Every other
        // corner stays where it is (never collapsed: a face whose corners
        // disagree must not stretch across the screen); the fragment stage
        // discards everything that is not a carrier face.
        float reach = rta3_corner_reach(Sampler0, t, header.piece) * header.scaleBound;
        if (slot >= 0 && reach > 0.0 && rta3_carrier_corner(t, header.piece)) {
            // Each corner bounds ALL of the part's geometry with a sphere of
            // radius reach around itself, takes that sphere's screen bounds and
            // sits at the bound in its slot's direction. All four corners lie
            // beyond the geometry's screen rectangle in their own quadrant, so
            // the window contains it, at any distance, angle or projection.
            mat4 M = ProjMat * ModelViewMat;
            vec4 rowX = vec4(M[0][0], M[1][0], M[2][0], M[3][0]);
            vec4 rowY = vec4(M[0][1], M[1][1], M[2][1], M[3][1]);
            vec4 rowW = vec4(M[0][3], M[1][3], M[2][3], M[3][3]);
            float r = reach * 1.001 + 1e-4;
            vec2 sgn = vec2((slot >> 1) == 1 ? 1.0 : -1.0, (slot & 1) == 1 ? 1.0 : -1.0);
            vec2 ndc;
            bool ortho = ProjMat[3][3] == 1.0;
            // Cylinder about this corner's normal (rotation about the normal
            // keeps its axial range and radius): padded for the 8-bit normal.
            vec3 n = normalize(Normal);
            vec3 cy = rta3_corner_cyl(Sampler0, t, header.piece) * header.scaleBound;
            bool hasCyl = cy.z > 0.0;
            float aPad = 0.02 * cy.z + 1e-4;
            float rho = cy.z * 1.001 + 0.02 * max(-cy.x, cy.y) + 1e-4;
            float hl = 0.5 * (cy.y - cy.x) + aPad;
            vec3 cm = Position + n * (0.5 * (cy.x + cy.y));
#ifdef RTA3_UPRIGHT
            vec3 bc, bh;
            mat3 bE;
            bool hasBox = rta3_upright_box(Sampler0, t, header.inflation, Position, n, header.scaleBound, bc, bE, bh);
#else
            bool hasBox = false;
            vec3 bc = vec3(0.0), bh = vec3(0.0);
            mat3 bE = mat3(1.0);
#endif
            int outside = 0;
            if (!ortho) {
                outside = rta3_sphere_outside(rowX, rowY, rowW, Position, r);
                if (outside == 0 && hasCyl) outside = rta3_cyl_outside(rowX, rowY, rowW, cm, n, hl, rho);
                if (outside == 0 && hasBox) outside = rta3_obb_outside(rowX, rowY, rowW, bc, bE, bh);
            }
            if (ortho) {
                ndc = sgn * 2.0;                    // GUI previews scale the wearer far past the bound: whole view
            } else if (outside != 0) {
                // Each shape holds all of the part's geometry, so none of it is
                // visible. Park the corner off-screen on that side; corners culled
                // by the same side meet at one point and the window has no area.
                const vec2 park[5] = vec2[5](vec2(-2.0, 0.0), vec2(2.0, 0.0), vec2(0.0, -2.0), vec2(0.0, 2.0), vec2(2.0, 2.0));
                ndc = park[outside - 1];
            } else {
                // Each shape's bound is valid alone: keep the tightest per side.
                // Only a side reaching toward the camera plane runs to the edge.
                vec2 bx = rta3_sphere_bounds_clipped(rowX, rowW, Position, r);
                vec2 by = rta3_sphere_bounds_clipped(rowY, rowW, Position, r);
                if (hasCyl) {
                    vec2 cx = rta3_cyl_bounds(rowX, rowW, cm, n, hl, rho), cyb = rta3_cyl_bounds(rowY, rowW, cm, n, hl, rho);
                    bx = vec2(max(bx.x, cx.x), min(bx.y, cx.y)); by = vec2(max(by.x, cyb.x), min(by.y, cyb.y));
                }
                if (hasBox) {
                    vec2 ox = rta3_obb_bounds(rowX, rowW, bc, bE, bh), oy = rta3_obb_bounds(rowY, rowW, bc, bE, bh);
                    bx = vec2(max(bx.x, ox.x), min(bx.y, ox.y)); by = vec2(max(by.x, oy.x), min(by.y, oy.y));
                }
                ndc = vec2(sgn.x > 0.0 ? bx.y : bx.x, sgn.y > 0.0 ? by.y : by.x);
            }
            ndc = clamp(ndc, vec2(-2.0), vec2(2.0));
            // Constant NDC depth inside both depth conventions; w = 1, so
            // varyings interpolate linearly on screen and the window point
            // below is exactly on each pixel's view ray.
            gl_Position = vec4(ndc, 0.5, 1.0);
            vec4 wp = inverse(M) * gl_Position;
            rtaProxyNx.xyz = wp.xyz / wp.w;
        }
    }
}
