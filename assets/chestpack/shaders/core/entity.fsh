#version 330
#extension GL_ARB_separate_shader_objects : require

// Vanilla 26.3 entity.fsh + obj³ custom-armor lighting (armor only).

#ifdef GLINT
#include <minecraft:globals.glsl>
#endif
#if defined(PER_FACE_LIGHTING) || !defined(NO_CARDINAL_LIGHTING)
#include <minecraft:light.glsl>
#endif
#include <minecraft:fog.glsl>
#include <minecraft:dynamictransforms.glsl>
#include <minecraft:oit.glsl>

uniform sampler2D Sampler0;

#ifdef DISSOLVE
uniform sampler2D DissolveMaskSampler;
#endif

#ifdef GLINT
uniform sampler2D GlintSampler;
#endif

layout(location = 0) in float sphericalVertexDistance;
layout(location = 1) in float cylindricalVertexDistance;
#ifdef PER_FACE_LIGHTING
layout(location = 2) in vec4 vertexPerFaceColorBack;
layout(location = 3) in vec4 vertexPerFaceColorFront;
#else
layout(location = 2) in vec4 vertexColor;
#endif

#ifndef EMISSIVE
layout(location = 4) in vec4 lightMapColor;
#endif

#ifndef NO_OVERLAY
layout(location = 5) in vec4 overlayColor;
#endif

layout(location = 6) in vec2 texCoord0;
#ifdef GLINT
layout(location = 7) in vec2 texCoordGlint;
#endif

// obj³ armor inputs
layout(location = 8) in vec3 Pos;
layout(location = 9) flat in int isCustom;
layout(location = 10) flat in int noshadow;
layout(location = 11) in vec3 ocSmoothNormal;

#ifndef OIT_ALPHA_ONLY
layout(location = 0) out vec4 fragColor;
#endif

layout(location = 12) flat in vec4 ocTint;

// Vanilla calculateFinalColor, split so the armor path can do its own lighting.
vec4 finishColor(vec4 color) {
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

    return apply_fog(color, sphericalVertexDistance, cylindricalVertexDistance, FogEnvironmentalStart, FogEnvironmentalEnd, FogRenderDistanceStart, FogRenderDistanceEnd, fogColor);
}

vec4 calculateFinalColor(vec4 color) {
    #ifndef NO_OVERLAY
    color.rgb = mix(overlayColor.rgb, color.rgb, overlayColor.a);
    #endif

    #ifndef EMISSIVE
    color *= lightMapColor;
    #endif

    return finishColor(color);
}

void main() {
    // Face normal for decoded armor geometry. Taken before any discard so the
    // derivatives stay defined on small triangles.
    vec3 posDx = dFdx(Pos);
    vec3 posDy = dFdy(Pos);

    vec4 color = texture(Sampler0, texCoord0);

    #ifdef OIT_ADDITIVE
    color.a = min(0.99, color.a);
    #endif

    #ifdef ALPHA_CUTOUT
    if (color.a < ALPHA_CUTOUT) {
        discard;
    }
    #endif

    if (isCustom == 0) {
        // ---- vanilla path ----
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
    } else {
        // ---- obj³ armor path ----
        
        if (color.a < 0.999 && any(lessThan(ocTint.rgb, vec3(0.99)))) {
            vec3 b = color.rgb;     // grey metal
            vec3 t = ocTint.rgb;    // tint
            color.rgb = mix(2.0 * b * t, 1.0 - 2.0 * (1.0 - b) * (1.0 - t), step(0.5, b));
        }

        // The carrier's vertex color is meaningless for decoded geometry: light
        // from the real surface normal instead.
        if (noshadow == 0) {
            vec3 normal = normalize(cross(posDx, posDy));
            if (dot(ocSmoothNormal, ocSmoothNormal) > 1e-10) {
                vec3 smoothNormal = normalize(ocSmoothNormal);
                normal = dot(normal, smoothNormal) < 0.0 ? -smoothNormal : smoothNormal;
            }
            #if defined(PER_FACE_LIGHTING) || !defined(NO_CARDINAL_LIGHTING)
            color *= minecraft_mix_light(Light0_Direction, Light1_Direction, normal, vec4(1.0));
            #endif
        }
        color *= ColorModulator;

        #ifndef NO_OVERLAY
        color.rgb = mix(overlayColor.rgb, color.rgb, overlayColor.a);
        #endif

        #if !defined(EMISSIVE) && !defined(OIT_ALPHA_ONLY)
        // noshadow: 0 shaded, 2 ambient (world light only), 1 glow (fullbright)
        if (noshadow != 1) color *= lightMapColor;
        #endif

        #ifdef GLINT
        color.a = max(color.a, GlintAlpha);
        #endif

        #ifdef OIT_ALPHA_ONLY
        executeAlphaOnlyPhase(gl_FragCoord.z, color.a);
        #else
        fragColor = finishColor(color);
        #endif
    }
}
