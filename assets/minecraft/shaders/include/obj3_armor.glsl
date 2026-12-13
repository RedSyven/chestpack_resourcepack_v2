// obj³ armor-only decoder (stripped from obj³ 26.3v4, https://github.com/JagerMeistars/obj-cubed)
// Renders box-packed custom humanoid armor (marker 12,34,56,253) exported by the
// obj³ Blockbench plugin. Static only: geometry frame 0, texture frame 0. No item,
// block, mob-equipment, player-skin or animation support.
//
// Must be included in entity.vsh AFTER: Sampler0, Position, UV0, Normal, ProjMat,
// and the outputs Pos, texCoord0, noshadow, ocSmoothNormal.
#ifndef OBJ3_ARMOR_GLSL
#define OBJ3_ARMOR_GLSL

// ---- Carrier access ------------------------------------------------------
// 26.2+ compiles Vulkan-style GLSL -> SPIR-V -> SPIRV-Cross. Quad/shuffle ops are
// not translated; ballot broadcasts are. Assumes the 4 vertices of one carrier
// face occupy 4 consecutive subgroup lanes (true on tested NVIDIA hardware, not
// guaranteed by any spec).
void obj3_read_carrier(vec3 position, vec2 uv, out vec3 positions[4], out vec2 uvs[4]) {
    positions = vec3[4](position, position, position, position);
    uvs = vec2[4](uv, uv, uv, uv);
    uint ownBase = gl_SubgroupInvocationID & ~3u;
    // All broadcasts must execute BEFORE the per-quad selection. Source lanes
    // are compile-time constants: ARB readInvocation requires a uniform index,
    // and dynamic Vulkan broadcast IDs require an extra optional device feature.
#define OC_READ_GROUP(B) \
    if (gl_SubgroupSize >= (B) + 4u) { \
        vec3 p0 = subgroupBroadcast(position, (B) + 0u); \
        vec3 p1 = subgroupBroadcast(position, (B) + 1u); \
        vec3 p2 = subgroupBroadcast(position, (B) + 2u); \
        vec3 p3 = subgroupBroadcast(position, (B) + 3u); \
        vec2 t0 = subgroupBroadcast(uv, (B) + 0u); \
        vec2 t1 = subgroupBroadcast(uv, (B) + 1u); \
        vec2 t2 = subgroupBroadcast(uv, (B) + 2u); \
        vec2 t3 = subgroupBroadcast(uv, (B) + 3u); \
        if (ownBase == (B)) { \
            positions[0] = p0; positions[1] = p1; positions[2] = p2; positions[3] = p3; \
            uvs[0] = t0; uvs[1] = t1; uvs[2] = t2; uvs[3] = t3; \
        } \
    }
    OC_READ_GROUP(0u)
    OC_READ_GROUP(4u)
    OC_READ_GROUP(8u)
    OC_READ_GROUP(12u)
    OC_READ_GROUP(16u)
    OC_READ_GROUP(20u)
    OC_READ_GROUP(24u)
    OC_READ_GROUP(28u)
    OC_READ_GROUP(32u)
    OC_READ_GROUP(36u)
    OC_READ_GROUP(40u)
    OC_READ_GROUP(44u)
    OC_READ_GROUP(48u)
    OC_READ_GROUP(52u)
    OC_READ_GROUP(56u)
    OC_READ_GROUP(60u)
    OC_READ_GROUP(64u)
    OC_READ_GROUP(68u)
    OC_READ_GROUP(72u)
    OC_READ_GROUP(76u)
    OC_READ_GROUP(80u)
    OC_READ_GROUP(84u)
    OC_READ_GROUP(88u)
    OC_READ_GROUP(92u)
    OC_READ_GROUP(96u)
    OC_READ_GROUP(100u)
    OC_READ_GROUP(104u)
    OC_READ_GROUP(108u)
    OC_READ_GROUP(112u)
    OC_READ_GROUP(116u)
    OC_READ_GROUP(120u)
    OC_READ_GROUP(124u)
#undef OC_READ_GROUP
}

// ---- Data-texture readers --------------------------------------------------
ivec4 obj3_meta(ivec2 origin, int offset) {
    return ivec4(texelFetch(Sampler0, origin + ivec2(offset, 0), 0) * 255.0 + 0.5);
}
bool obj3_bit(int i, int b) { return ((i >> b) & 1) != 0; }
int obj3_model_flags(ivec2 origin) {
    int version = int(texelFetch(Sampler0, origin + ivec2(5, 1), 0).b * 255.0 + 0.5);
    return version == 2 || version == 3 ? int(texelFetch(Sampler0, origin + ivec2(0, 1), 0).b * 255.0 + 0.5) : 0;
}
// 0 = shaded, 1 = fullbright (glow / emissive), 2 = ambient (lightmap only)
int obj3_lighting_mode(int flags, bool glow) {
    return glow ? 1 : ((flags & 32) != 0 ? 2 : 0);
}
vec3 obj3_pos(ivec2 o, int w, int h, int index) {
    int i = index * 3;
    ivec3 x = ivec3(texelFetch(Sampler0, o + ivec2((i    ) % w, h + (i    ) / w), 0).rgb * 255.0 + 0.5);
    ivec3 y = ivec3(texelFetch(Sampler0, o + ivec2((i + 1) % w, h + (i + 1) / w), 0).rgb * 255.0 + 0.5);
    ivec3 z = ivec3(texelFetch(Sampler0, o + ivec2((i + 2) % w, h + (i + 2) / w), 0).rgb * 255.0 + 0.5);
    return vec3(x.r*65536 + x.g*256 + x.b - 8388608,
                y.r*65536 + y.g*256 + y.b - 8388608,
                z.r*65536 + z.g*256 + z.b - 8388608) / 65536.0;
}
ivec2 obj3_vert(ivec2 o, int w, int h, int index) {
    int i = index * 2;
    ivec4 a = ivec4(texelFetch(Sampler0, o + ivec2((i    ) % w, h + (i    ) / w), 0) * 255.0 + 0.5);
    ivec4 b = ivec4(texelFetch(Sampler0, o + ivec2((i + 1) % w, h + (i + 1) / w), 0) * 255.0 + 0.5);
    return ivec2(a.r*65536 + a.g*256 + a.b, b.r*65536 + b.g*256 + b.b);
}
vec3 obj3_unpack_normal(vec2 bytes) {
    int x = int(bytes.x) >> 1;
    if (x == 0) return vec3(0.0);
    vec2 xy = vec2(float(x - 1) / 126.0, bytes.y / 254.0) * 2.0 - 1.0;
    vec3 n = vec3(xy, 1.0 - abs(xy.x) - abs(xy.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * mix(vec2(-1.0), vec2(1.0), greaterThanEqual(xy, vec2(0.0)));
    return normalize(n);
}
// UV of an encoded vertex, plus its smooth normal when the model was exported
// with Smooth shading (flag 8).
vec2 obj3_surface_uv(ivec2 o, int flags, int w, int h, int index, out vec3 normal) {
    int i = index * 2;
    vec4 x = texelFetch(Sampler0, o + ivec2((i    ) % w, h + (i    ) / w), 0);
    vec4 y = texelFetch(Sampler0, o + ivec2((i + 1) % w, h + (i + 1) / w), 0);
    vec2 bytes = round(vec2(x.r, y.r) * 255.0);
    normal = (bytes.x < 2.0 || (flags & 8) == 0) ? vec3(0.0) : obj3_unpack_normal(bytes);
    return vec2(((x.g * 65280.0) + (x.b * 255.0)) / 65535.0,
                ((y.g * 65280.0) + (y.b * 255.0)) / 65535.0);
}
// Identify a carrier face from its UV rect in the fixed humanoid 64x32 armor layout.
// Returns ivec2(partKind 0 head / 1 body / 2 arm / 3 leg, f6 0 down / 1 up /
// 2 west / 3 north / 4 east / 5 south), or (-1,-1).
ivec2 obj3_armor_uvface(vec2 m) {
    for (int i = 0; i < 4; i++) {
        vec2 o  = (i == 0) ? vec2( 0.0,  0.0) : (i == 1) ? vec2(16.0, 16.0)
                : (i == 2) ? vec2(40.0, 16.0) : vec2( 0.0, 16.0);
        vec3 wh = (i == 0) ? vec3(8.0, 8.0, 8.0) : (i == 1) ? vec3(8.0, 12.0, 4.0)
                : vec3(4.0, 12.0, 4.0);
        float w = wh.x, h = wh.y, d = wh.z;
        vec2 r = m - o;
        if (r.x < 0.0 || r.y < 0.0 || r.x >= 2.0*(w + d) || r.y >= d + h) continue;
        int f6;
        if (r.y < d) {
            if (r.x < d || r.x >= d + 2.0*w) continue;
            f6 = (r.x < d + w) ? 1 : 0;
        } else {
            f6 = (r.x < d) ? 2 : (r.x < d + w) ? 3 : (r.x < d + w + d) ? 4 : 5;
        }
        return ivec2(i, f6);
    }
    return ivec2(-1, -1);
}

// ---- Decoder ---------------------------------------------------------------
// Returns false (and touches nothing) for any texture that is not an obj³ armor
// layer, so every other entity keeps the vanilla path.
bool obj3_decode_armor() {
    ivec4 am = ivec4(texelFetch(Sampler0, ivec2(0, 0), 0) * 255.0 + 0.5);
    if (am != ivec4(12, 34, 56, 253)) return false;

    ivec2 atlasSize = textureSize(Sampler0, 0);
    vec2 onepixel = 1.0 / vec2(atlasSize);
    vec3 oc_pos[4]; vec2 oc_uv[4];
    obj3_read_carrier(Position, UV0, oc_pos, oc_uv);

    ivec2 ao = ivec2(0);
    ivec4 t[16];
    for (int i = 1; i < 14; i++) t[i] = obj3_meta(ao, i); // t[8..10] north+part, t[11..13] south
    ivec2 as = ivec2(t[1].r*256 + t[1].g, t[1].b*256 + t[7].r);           // data width/height
    int anv  = t[2].r*16777216 + t[2].g*65536 + t[2].b*256 + t[7].g;      // vertices per frame
    int ant  = max(t[3].a, 1);                                            // texture frames (layout only)
    int avph = t[5].r*256 + t[5].g;                                       // position rows
    int avth = t[5].b*256 + t[7].b;                                       // uv rows
    int modelFlags = obj3_model_flags(ao);
    noshadow = obj3_lighting_mode(modelFlags, obj3_bit(t[6].r, 7));
    Pos = Position;

        int nboxes = max(t[8].a, 1);
        int abody; int ac; int f6;
        float ascale = 1.0; bool areflect = false;
        vec3 a0; vec3 a1; vec3 a2; vec3 a3;
        // 26.2+: identify the face by its UV rect in the fixed humanoid
        // 64x32 layout; corner roles by UV-corner quadrant (emission-order
        // equivalents c0=TR c1=TL c2=BL c3=BR in uv space); side (left
        // limbs are X-mirrored -> reversed winding) via the Normal.
        vec3 P0 = oc_pos[0];
        vec3 P1 = oc_pos[1];
        vec3 P2 = oc_pos[2];
        vec3 P3 = oc_pos[3];
        vec2 T0 = oc_uv[0];
        vec2 T1 = oc_uv[1];
        vec2 T2 = oc_uv[2];
        vec2 T3 = oc_uv[3];
        vec2 qmid = (min(min(T0,T1),min(T2,T3)) + max(max(T0,T1),max(T2,T3))) * 0.5;
        ivec2 pf = obj3_armor_uvface(qmid * vec2(64.0, 32.0));
        f6 = pf.y;
        a0 = ((T0.x>qmid.x)&&(T0.y<qmid.y))?P0:((T1.x>qmid.x)&&(T1.y<qmid.y))?P1:((T2.x>qmid.x)&&(T2.y<qmid.y))?P2:P3;
        a1 = ((T0.x<qmid.x)&&(T0.y<qmid.y))?P0:((T1.x<qmid.x)&&(T1.y<qmid.y))?P1:((T2.x<qmid.x)&&(T2.y<qmid.y))?P2:P3;
        a2 = ((T0.x<qmid.x)&&(T0.y>qmid.y))?P0:((T1.x<qmid.x)&&(T1.y>qmid.y))?P1:((T2.x<qmid.x)&&(T2.y>qmid.y))?P2:P3;
        a3 = ((T0.x>qmid.x)&&(T0.y>qmid.y))?P0:((T1.x>qmid.x)&&(T1.y>qmid.y))?P1:((T2.x>qmid.x)&&(T2.y>qmid.y))?P2:P3;
        ac = (UV0.x < qmid.x) ? ((UV0.y < qmid.y) ? 1 : 2) : ((UV0.y < qmid.y) ? 0 : 3);
        // Corner-role tables calibrated in-game (v7-v9 self-checks, 26.1.2):
        // unmirrored boxes: emission c0 = uv TOP-RIGHT quadrant, then CCW in
        // uv space (table above); mirrored (left-limb) boxes use the
        // point-reflected arrangement -> map roles 3-ac and swap positions
        // 0<->3, 1<->2. The winding sign below is for THIS ordering.
        bool amirror = dot(cross(a0 - a1, a0 - a3), Normal) < 0.0;
        // Wearer scale RELATIVE TO THE CALIBRATION WEARER: |a0-a3| is the box
        // HEIGHT edge (same for all 4 side faces); canonical = (8 head | 12
        // other + 2*inflation) * 0.9375 sixteenths. The 0.9375 is the player
        // model scale, baked into player carrier vertices (probed: player
        // chest 13.125, armor stand 14.0, both 26.1.x and 26.2) -- and AOFF
        // was calibrated raw on a player, so a 0.9375-player IS the unit
        // wearer: world players read ascale==1.0 exactly (the calibrated
        // look, untouched), the GUI preview reads ~80, stands 1.067.
        // Inner layer (leggings, CubeDeformation 0.5) iff the layer packs a leg;
        // pre-v0.7.0 exports zero empty boxes' part ids -> waist may read outer
        // (7% shrink); re-export fixes.
        float ainfl = 1.0;
        for (int b = 0; b < nboxes && b < 3; b++)
            if (t[8 + b].b == 4 || t[8 + b].b == 5) { ainfl = 0.5; break; }
        // 0.9235: theoretical 0.9375 (player bake) minus ~1.5% -- hand-calibrated
        // in-game 2026-07 (the probes saw the same ~1.5% on legs/feet; origin
        // unexplained, the knob absorbs it).
        ascale = length(a0 - a3) * 16.0 / (((pf.x == 0 ? 8.0 : 12.0) + 2.0 * ainfl) * 0.9235);
        // The inventory player preview (PiP) bakes a reflection (det<0,
        // vanilla scale(s,s,-s)) into Pos, but its Normals do NOT track the
        // pose (probed: body winding-vs-Normal flips with rotation), so the
        // winding test cannot detect the reflection. Infer it from scale
        // alone: the preview draws the player many-x scaled (~75 probed),
        // while world wearers cap at 15 (scale attr 16 * player 0.9375).
        // ponytail: ascale>20 heuristic -- a >20x-scaled world wearer on
        // 26.2 would decode inside-out.
        areflect = ascale > 20.0;
        // Head/body are NEVER mirrored by MC -- skip the winding test (it is
        // noise in the preview). Limb side-matching still needs it, and it
        // holds up there (probed: part ids land on the correct sides).
        bool amir = (pf.x < 2) ? false : (amirror != areflect);
        if (amir) {
            vec3 sw = a0; a0 = a3; a3 = sw;
            sw = a1; a1 = a2; a2 = sw;
            ac = 3 - ac;
        }
        // abody: the box in THIS layer whose part matches (kind, side).
        abody = -1;
        for (int b = 0; b < nboxes && b < 3; b++) {
            int pt = t[8 + b].b;
            int k2 = (pt == 1) ? 0 : (pt == 0) ? 1 : (pt <= 3) ? 2 : 3;
            bool lf = (pt == 3 || pt == 5 || pt == 7);
            if (k2 != pf.x || (k2 >= 2 && lf != amir)) continue;
            // Older exports zero the part id of boxes that pack no faces in
            // this layer (all 4 slots 65535) -- an empty box then reads as
            // "body" and shadows the real one. Skip fully-empty entries.
            if (t[8 + b].r * 256 + t[8 + b].g == 65535 && t[11 + b].r * 256 + t[11 + b].g == 65535) {
                ivec4 mw = obj3_meta(ao, 14 + b);
                ivec4 me = obj3_meta(ao, 17 + b);
                if (mw.r * 256 + mw.g == 65535 && me.r * 256 + me.g == 65535) continue;
            }
            abody = b; break;
        }
        // Pack rides 4 carrier faces per box: NORTH(3), SOUTH(5), WEST(2), EAST(4). Model-face
        // indices: t[8+abody] (north, .b = part), t[11+abody] (south), and -- read directly
        // since they overflow the t[16] array -- header texels 14+abody (west), 17+abody
        // (east). DOWN(0)/UP(1) are not packed (down is unrecoverable on square limb caps;
        // up/down anchors also depend on handedness, unlike the X/Z faces).
        int afk = 65535;
        int aemis = 0;                              // this carrier face's emissive level (0..15)
        if (abody >= 0 && abody < nboxes) {
            ivec4 em = obj3_meta(ao, 20 + abody);     // per-box emissive: r=N g=S b=W a=E
            if (f6 == 3) { afk = t[8 + abody].r * 256 + t[8 + abody].g; aemis = em.r; }
            else if (f6 == 5) { afk = t[11 + abody].r * 256 + t[11 + abody].g; aemis = em.g; }
            else if (f6 == 2) { ivec4 m = obj3_meta(ao, 14 + abody); afk = m.r * 256 + m.g; aemis = em.b; }
            else if (f6 == 4) { ivec4 m = obj3_meta(ao, 17 + abody); afk = m.r * 256 + m.g; aemis = em.a; }
        }
        int atarget = (abody >= 0 && abody < nboxes) ? t[8 + abody].b : 0;
        if (atarget < 0 || atarget > 7) atarget = 0;
        // MC renders left limbs (3/5/7) X-mirrored (CubeListBuilder.mirror); un-mirrored below.
        bool aleft = (atarget == 3 || atarget == 5 || atarget == 7);
        const vec3 AOFF[8] = vec3[8](
            // Per-part anchor offset, calibrated in-game (Y incl. the left-limb fudge).
            vec3(0.2925, -0.785,  -0.175),   // 0 chest
            vec3(0.2925, -0.045, -0.2925),  // 1 head
            vec3(0.2375,  -0.66,  -0.175),   // 2 right_arm
            vec3(0.2375,  0.16,   -0.175),   // 3 left_arm
            vec3(0.14,   -0.765,   -0.14),    // 4 right_leg
            vec3(0.14,   -0.015,   -0.14),    // 5 left_leg
            vec3(0.17,   -0.804, -0.17),    // 6 right_foot
            vec3(0.17,   0.004,  -0.17)     // 7 left_foot
        );
        // Perpendicular box dim as an inflation- & scale-robust linear combo of the carrier
        // quad's two measured edges |a0-a1|, |a0-a3|. Per part the coeffs are solved so
        // a+b=1 and a*inplane0 + b*inplane1 = perp (holds for any wearer scale AND any
        // armor-layer CubeDeformation grow). SOUTH needs depth (edges = W,H): body (2,-1),
        // square-section parts (1,0). EAST needs width (edges = depth,H): body (0.5,0.5),
        // square parts (1,0). NORTH/WEST need no perpendicular term.
        const float ADWs[8] = float[8]( 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 );
        const float ADHs[8] = float[8]( -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 );
        const float ADWe[8] = float[8]( 0.5, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 );
        const float ADHe[8] = float[8]( 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 );
        // A6 debug: OC_DBG_COLOR(vec4(float(abody)/3.0, float(f6)/5.0, 0.0, 1.0));
        // Keep NORTH(3)/SOUTH(5)/WEST(2)/EAST(4) of each packed box; cull DOWN(0)/UP(1)+empty.
        if (f6 < 2 || abody < 0 || abody >= nboxes || afk == 65535) {
            Pos = vec3(9999.0);
        } else {
            // Per-face emissive: a face marked light_emission in BB renders fullbright.
            // noshadow==1 makes objmc_light skip all shading/lightmap for this face (it is
            // flat + per-face, so the 4 corners agree). Whole-piece "No Shadow" already set it.
            if (aemis > 0) noshadow = 1;

            // Static decode: geometry frame 0, texture frame 0.
            int avid = (afk * 4 + ac) % anv;
            int ahh = 2 + int(ceil(float(anv)*0.25/float(as.x)));
            int ah = ahh + (as.y * ant);
            ivec2 ai = obj3_vert(ao, as.x, ah+avph+avth, avid);
            vec3 posoffset = obj3_pos(ao, as.x, ah, ai.x);
            // Undo the encoder's -0.5 Y re-anchor (item convention) in the model frame.
            posoffset.y += 0.5;
            vec2 auv = obj3_surface_uv(ao, modelFlags, as.x, ah+avph, ai.y, ocSmoothNormal);
            vec2 ajit = vec2(onepixel.x*0.0001*float(ac), onepixel.y*0.0001*float((ac+1)%4));
            texCoord0 = (vec2(0, ahh) + auv*vec2(as))/vec2(atlasSize) + ajit;
            // Un-mirror left limbs: flip model X about its centre (geometry is centred)
            // BEFORE the offset, so there is no lateral shift; combined with the det(-1)
            // left basis this cancels MC's X-mirror — left reads the same way as right.
            if (aleft) { posoffset.x = -posoffset.x; ocSmoothNormal.x = -ocSmoothNormal.x; }
            // WAIST: part-0 box on the LEGGINGS layer (this layer packs a leg).
            // AOFF[0] was calibrated on the chest-layer body box (CubeDeformation
            // 1.0); the leggings body box (0.5) has its anchor corner 0.5 model px
            // closer to the box centre on every axis. Model-frame signs (-x,+y,+z)
            // map through abasis to (+e1,+e2,-n) = toward centre. Theory value
            // 0.0293 = 0.5/16 * 0.9375; per-axis calibration knob.
            vec3 aoff = AOFF[atarget];
            if (atarget == 0) for (int b = 0; b < nboxes && b < 3; b++)
                if (t[8 + b].b == 4 || t[8 + b].b == 5) { aoff += vec3(-0.0293, 0.0293, 0.0293); break; }
            // ascale: model + AOFF are block units; the carrier (and thus the measured
            // anchor corners) is in wearer units. ==1.0 in world, no-op there.
            posoffset = (posoffset - aoff) * ascale;
            // Full 3D orientation from the carrier-quad corners (Der Discohund basis),
            // exactly like the world path above. This captures all THREE axes including
            // limb TWIST -- the 2-DOF normal method (ay/ap) lost the twist, so animated
            // arms/legs could not fully follow the swing.
            // (a0..a3 corner roles were resolved above: lane order on 26.1.x,
            // uv-quadrant roles on 26.2+ — both in the emission-order
            // arrangement the calibrated basis below expects.)
            vec3 e1 = normalize(a0 - a1);
            vec3 e2 = normalize(a0 - a3);
            e2 = normalize(e2 - dot(e2, e1) * e1);               // Gram-Schmidt
            // Left limbs (aleft) keep the negated up axis (e2) — the upright fix; the
            // X-mirror itself is cancelled by the posoffset.x flip above. Right/head/
            // chest use the calibrated basis unchanged.
            mat3 abasis = aleft
                ? mat3(-e1, -e2, -cross(e1, e2))   // left: up negated; X-mirror handled above
                : mat3(-e1,  e2, -cross(e1, e2));  // right/head/chest: calibrated, unchanged
            // Reflected pass: desired transform is R*abasis; R flips the measured
            // cross(e1,e2) sign, so R*abasis == the measured basis with column 2 negated.
            if (areflect) abasis[2] = -abasis[2];
            // STAGE 2: a model face can ride any of 4 carrier faces. Each needs (1) an
            // orientation correction C_F so it faces front like the north face, and (2) a
            // re-anchor onto the box's NORTH corner-2 so all overlay there. C_F and the
            // anchors are derived from MC's ModelPart$Cube geometry (jar-decoded) and
            // numerically verified to overlay north to ~1e-15 for every part, both
            // handedness, and any layer inflation. NORTH (f6==3) is byte-for-byte Stage 1.
            mat3 CF = (f6 == 5) ? mat3(-1.0, 0.0, 0.0,  0.0, 1.0, 0.0,  0.0, 0.0, -1.0)  // south
                    : (f6 == 2) ? mat3( 0.0, 0.0,-1.0,  0.0, 1.0, 0.0,  1.0, 0.0,  0.0)  // west
                    : (f6 == 4) ? mat3( 0.0, 0.0, 1.0,  0.0, 1.0, 0.0, -1.0, 0.0,  0.0)  // east
                    : mat3(1.0);                                                          // north
            mat3 abasisBox = abasis * CF;
            posoffset = abasisBox * posoffset;     // orient to carrier; faces front, upright
            ocSmoothNormal = abasisBox * ocSmoothNormal;
            vec3 n = cross(e1, e2);                 // outward face normal (unit)
            if (areflect) n = -n;                   // measured cross is inward under R
            vec3 anchor;
            if      (f6 == 3) anchor = a2;                          // north: the corner itself
            else if (f6 == 2) anchor = a2 + (a0 - a1);             // west:  +depth edge, no perp
            else if (f6 == 5) anchor = a2 + (a0 - a1)              // south: +width edge, -depth
                              - (ADWs[atarget]*length(a0 - a1) + ADHs[atarget]*length(a0 - a3)) * n;
            else              anchor = a2                          // east:  -width along normal
                              - (ADWe[atarget]*length(a0 - a1) + ADHe[atarget]*length(a0 - a3)) * n;
            Pos = anchor + posoffset;
        }
    return true;
}
#endif
