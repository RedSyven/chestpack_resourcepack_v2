#version 330
#extension GL_ARB_separate_shader_objects : require

#if defined(PER_FACE_LIGHTING) || !defined(NO_CARDINAL_LIGHTING)
#include <minecraft:light.glsl>
#endif
#include <minecraft:fog.glsl>
#include <minecraft:dynamictransforms.glsl>
#include <minecraft:projection.glsl>
#include <minecraft:sample_lightmap.glsl>
#include <minecraft:rta.glsl>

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

// Raycast Armor: every corner's ORIGINAL position and UV ride the proxy
// triangle in a one-hot slot (slot k = weight_k * value_k). The fragment stage
// recovers the corners themselves, exactly, without small differences.
// Vanilla vertices write zero slots: activity is sum(rtaSlotW) == 1.
layout(location = 6) out vec4 rtaSlotW;
layout(location = 7) out vec4 rtaSlotU;
layout(location = 8) out vec4 rtaSlotV;
layout(location = 9) out vec4 rtaSlotX;
layout(location = 10) out vec4 rtaSlotY;
layout(location = 11) out vec4 rtaSlotZ;
layout(location = 12) out vec4 rtaProxyNx;        // proxy position, normal.x
layout(location = 13) out vec2 rtaNyz;
layout(location = 14) flat out vec4 rtaCamPush;   // camera position (world), proxy push

#ifdef VULKAN
#define RTA_VERTEX_ID gl_VertexIndex
#else
#define RTA_VERTEX_ID gl_VertexID
#endif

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
    rtaCamPush = vec4(0.0);

    if (rta_is_marked(Sampler0)) {
        RtaHeader header = rta_header(Sampler0);
        int role = int(RTA_VERTEX_ID) & 3;
        vec4 onehot = vec4(equal(ivec4(role), ivec4(0, 1, 2, 3)));
        rtaSlotW = onehot;
        rtaSlotU = onehot * UV0.x;
        rtaSlotV = onehot * UV0.y;
        rtaSlotX = onehot * Position.x;
        rtaSlotY = onehot * Position.y;
        rtaSlotZ = onehot * Position.z;
        // The fragment stage lights the model itself: pass the raw tint
        // (dyeable models only; otherwise white).
        vec4 tint = (header.flags & 2) != 0 ? Color : vec4(1.0);
#ifdef PER_FACE_LIGHTING
        vertexPerFaceColorBack = tint;
        vertexPerFaceColorFront = tint;
#else
        vertexColor = tint;
#endif
        vec3 proxy;
        if (ProjMat[3][3] == 1.0) {
            // Orthographic (inventory/GUI previews, small offscreen targets):
            // every carrier quad covers the viewport; one face per box shades.
            vec4 clip = vec4(rta_viewport_corner(role), 0.5, 1.0);
            vec4 world = inverse(ProjMat * ModelViewMat) * clip;
            proxy = world.xyz / world.w;
            gl_Position = clip;
        } else {
            vec3 camera = (inverse(ModelViewMat) * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
            float push = rta_push(header);
            rtaCamPush = vec4(camera, push);   // per draw: the fragment stage skips the matrix inverse
            proxy = rta_proxy_corner(Position, Normal, role, push, header.scaleBound, camera);
            gl_Position = ProjMat * ModelViewMat * vec4(proxy, 1.0);
            // Faces with the camera clearly outside their pushed plane never
            // own a ray: collapse the whole quad to one point outside the clip
            // volume (zero area, no fragments).
            if (rta_camera_side(Normal, Position, camera, push) > RTA_DROP_MARGIN(header.scaleBound))
                gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        }
        rtaProxyNx.xyz = proxy;
    }
}
