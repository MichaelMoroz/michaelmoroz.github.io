//light from above
#define LIGHT /*slider min=0 max=100*/ 30.0
//0 = white, 1 = a rainbow from 415 to 685 nm
#define RAINBOW /*slider min=0 max=1*/ 1.0

//white laser
#define LASER /*slider min=0 max=20*/ 16.0
#define BEAM_RADIUS /*slider min=0.001 max=0.012*/ 0.004

//water. The colors refract DISPERSION times more differently than in real water
#define DISPERSION /*slider min=0 max=60*/ 12.0
#define DROPS /*slider min=0 max=3*/ 1.6
#define SWELL /*slider min=0 max=2*/ 1.0
#define SPEED /*slider min=0 max=1.2*/ 0.7

//how much the fog scatters per metre, in the water and above it
#define FOG /*slider min=0 max=1*/ 0.5
#define AIR /*slider min=0 max=0.3*/ 0.04
#define ALBEDO /*slider min=0 max=1*/ 1.0
#define FLOOR /*slider min=0 max=1*/ 0.15

//camera
#define EXPOSURE /*slider min=0.1 max=10*/ 0.35
#define FOV /*slider min=0.3 max=2.5*/ 0.9

//Fork of "Laser Fog, No Noise" Ncjfzz: caustics in foggy water, without noise
//
//R3V, ray-ray ray-voxel. IntegrateRay goes through the voxels along the camera ray, and in each one adds up two parts:
//  grid:     smooth light is a linear function in each voxel
//  analytic: sharp light is split into light volumes, the light between 4 light rays.
//            Their integral along the camera ray has a closed form, AnalyticVolume, so there are no samples and no noise
//The light volumes are in a secondary grid, the beam list grid. A voxel only lists the ones that are too sharp for it,
//so the ones at a fold, and at the edge of the light. All others are in the linear function of the voxel
//The laser is one light volume for each color. How much of its light the camera ray gets, and where, is the same in all voxels,
//so LaserAlongRay finds that before the loop, and each voxel adds its part of it with its own fog
//
//Buffer A: camera, laser, waves
//Buffer B: light rays, 4 of them are a light volume
//Buffer C: beam list grid: smooth light and lists
//Buffer D: grid of the scattered light, one more bounce each frame
//Image: light along the camera ray, and along the refracted and reflected one
//
//Controls: WASD, QE, mouse = camera, N = laser from the camera, B = drop, P = stop the waves
//
//Made from
// "Mesh caustics" 4XjGRt, "Spectral mesh caustic" l3SGDG: light as a mesh, a wavelength for every vertex
// "Reintegration tracking" 3cyGWG: overlap of a square with a voxel
// "Cubic volume DDA integrator" t3lSzf: IntegrateRay
// "DDA water example" WfScW3: DDA, 3d grid in a buffer
// "Bidirectional Laser Tracer" 7tjSDh: controller, closest points
// "3D Water Box" dscfRf: iBox
// "Molecular dynamics 3D v2" 3l3GDs: ACESFilm, HDRmapping
// "Voxel fractal" dtBSRz: getRay

#define ch0 iChannel0
#define ch1 iChannel1
#define ch2 iChannel2
#define ch3 iChannel3

#define R iResolution.xy
#define LOAD(ch, pos) texelFetch(ch, ivec2(pos), 0)
#define loop(i,x) for(int i = 0; i < x; i++)
#define range(i,a,b) for(int i = a; i <= b; i++)
#define PI 3.14159265359
#define MAX_DIST 100.0

//everything is in metres, the floor is at y = 0
#define WATER_LEVEL 1.6
#define WATER_IOR 1.3343
//the mist above the water gets thinner with height
#define MIST_HEIGHT 0.7
//half of the width of the light from above
#define LIGHT_SIZE 0.7

//the light from above is VOLUMES x VOLUMES light volumes. On the floor each one is split into PARTS x PARTS
#define VOLUMES 45
#define VOLUME_SIZE (2.0*LIGHT_SIZE/float(VOLUMES))
#define PARTS 4
//pixels of the wave simulation, one for each light ray, and some more around them
#define WAVE_RES (PARTS*VOLUMES + 60)
//half of the width of the waves. The water can't tilt at the walls, so the edges of the light would always stay straight there
#define WAVE_SIZE (LIGHT_SIZE*float(WAVE_RES)/float(PARTS*VOLUMES))
//the waves can't move the light further than this
#define REACH 0.35

//the laser: the beam, its reflection, and a light volume for each color of the refracted one
#define COLORS 16
#define LASERS (2 + COLORS)
//the glow around the laser: the beam, its reflection, and one for each 4 colors. In Buffer B they are beside the others
#define GLOWS (2 + COLORS/4)
//rows of Buffer B with the laser, above the light from above
#define LASER_ROW (PARTS*VOLUMES + 2)
//columns of Buffer B with how sharp the light volumes are and their bounds on the floor, beside the light from above
#define SHARP_COLUMN (PARTS*VOLUMES + 2)
//columns of Buffer B with how large the light gets on the floor, beside that
#define AREA_COLUMN (SHARP_COLUMN + VOLUMES)
//above that are the light volumes, one pixel for each, and beside them the light rays in the middle of them
#define VOLUME_ROW (PARTS*VOLUMES)
#define MIDDLE_COLUMN (AREA_COLUMN + VOLUMES)

//beam list grid
#define beams3d vec3(36, 36, 10)
//pixels with the list of a voxel, there are 8 light volumes in each. MAX_LIST_SIZE only if the buffer is large enough
//after the last layer is the floor. It is visible directly, so its lists have all of the light volumes
#define MAX_LIST_SIZE 16
#define MIN_FLOOR_LIST_SIZE 13
#define MAX_FLOOR_LIST_SIZE 32

//grid of the scattered light, the last layer is the light on the floor
#define VOXEL_SIZE (WATER_LEVEL/8.0)
#define grid3d vec3(40, 40, 13)
//the glow around the laser is blurred by this in the grid
#define GLOW_RAD 0.45

//specific controller buffer Addresses
const float CamP = 0.,     //camera position
            CamA = 1.,     //camera rotation quaternion
            CamV = 2.,     //camera velocity
            PrevMouse = 3.,//previous mouse pos
            Time = 4.,     //time of the waves
            RayO = 5.,     //laser origin
            RayD = 6.,     //laser direction
            NAddr = 7.;    //max address count

#define get(i) LOAD(ch0, ivec2(i,0))

vec2 size2d, columns; //size of the buffers, and how many layers of both grids are beside each other
int listSize, floorListSize;

void InitGrid(vec2 iR)
{
    size2d = iR;
    columns = floor(size2d.x/vec2(beams3d.x, grid3d.x));
    
    //the lists use the space that is left
    ivec2 layers = ivec2(size2d/beams3d.xy);
    int n = int(beams3d.z), space = layers.x*layers.y - n;
    listSize = clamp((space - MIN_FLOOR_LIST_SIZE)/n, 1, MAX_LIST_SIZE);
    floorListSize = clamp(space - n*listSize, MIN_FLOOR_LIST_SIZE, MAX_FLOOR_LIST_SIZE);
}

float sqr(float x)
{
    return x*x;
}


float sum(vec3 x) { return x.x + x.y + x.z; }
float avg(vec4 x) { return 0.25*(x.x + x.y + x.z + x.w); }
float minv(vec4 x) { return min(min(x.x, x.y), min(x.z, x.w)); }
float maxv(vec4 x) { return max(max(x.x, x.y), max(x.z, x.w)); }

//internal RNG state 
uvec4 s0; 

void rng_initialize(vec2 p, int frame)
{
    //white noise seed
    s0 = uvec4(p, uint(frame), uint(p.x) + uint(p.y));
}

// https://www.pcg-random.org/
uvec4 pcg4d(inout uvec4 v)
{
	v = v * 1664525u + 1013904223u;
    v.x += v.y*v.w; v.y += v.z*v.x; v.z += v.x*v.y; v.w += v.y*v.z;
    v = v ^ (v>>16u);
    v.x += v.y*v.w; v.y += v.z*v.x; v.z += v.x*v.y; v.w += v.y*v.z;
    return v;
}

vec2 rand2(){ return vec2(pcg4d(s0).xy)/float(0xffffffffu); }

//return quaternion from axis and angle
vec4 aa2q(vec3 axis, float ang) 
{
    vec2 g = vec2(sin(ang), cos(ang)) * 0.5;
    return normalize(vec4(axis * g.x, g.y));
}

//return q2, rotated by q1, order matters (is non commutative) : (aka quaternion multiplication == AxisAngleRotation)
vec4 qq2q(vec4 q1, vec4 q2) 
{
    return vec4(q1.xyz * q2.w + q2.xyz * q1.w + cross(q1.xyz, q2.xyz), (q1.w * q2.w) - dot(q1.xyz, q2.xyz));
}

//return mat3 of quaternion (rotation matrix without translation)
//https://www.shadertoy.com/view/WsGfWm
mat3 q2m(vec4 q) 
{
    vec3 a = vec3(-1, 1, 1);
    vec3 u = q.zyz * a, v = q.xyx * a.xxy;
    mat3 m = mat3(0.5) + mat3(0, u.x,u.y,u.z, 0, v.x,v.y,v.z, 0) * q.w + matrixCompMult(outerProduct(q.xyz, q.xyz), 1. - mat3(1));
    q *= q; 
    m -= mat3(q.y + q.z, 0, 0, 0, q.x + q.z, 0, 0, 0, q.x + q.y);
    return m * 2.0;
}

mat3 getCam(vec4 q) 
{
    return q2m(q);
}

void getRay(sampler2D ch, vec2 uv, out vec3 ro, out vec3 rd)
{
    mat3 cam = getCam(LOAD(ch, vec2(CamA, 0)));
    
    ro = LOAD(ch, vec2(CamP, 0)).xyz;
    rd = normalize(cam*vec3(FOV*uv, 1.0));
}

vec2 iBox( in vec3 ro, in vec3 rd, in vec3 boxSize ) 
{
    vec3 m = sign(rd)/max(abs(rd), 1e-8);
    vec3 n = m*ro;
    vec3 k = abs(m)*boxSize;
	
    vec3 t1 = -n - k;
    vec3 t2 = -n + k;

	float tN = max( max( t1.x, t1.y ), t1.z );
	float tF = MAX_DIST;
    if(rd.x != 0.0) tF = min(tF, t2.x);
    if(rd.y != 0.0) tF = min(tF, t2.y);
    if(rd.z != 0.0) tF = min(tF, t2.z);
	
    if (tN > tF || tF <= 0.) {
        return vec2(MAX_DIST);
    } else {
        return vec2(tN, tF);
    }
}

vec3 bump3y (vec3 x, vec3 yoffset)
{
	vec3 y = vec3(1.,1.,1.) - x * x;
	return clamp(y-yoffset, 0.0, 1.0);
}

// --- Spectral Zucconi 6 --------------------------------------------
// Based on GPU Gems
// Optimised by Alan Zucconi
vec3 spectral_zucconi6 (float x)
{
	// w: [400, 700]
	// x: [0,   1]
	const vec3 c1 = vec3(3.54585104, 2.93225262, 2.41593945);
	const vec3 x1 = vec3(0.69549072, 0.49228336, 0.27699880);
	const vec3 y1 = vec3(0.02312639, 0.15225084, 0.52607955);

	const vec3 c2 = vec3(3.90307140, 3.21182957, 3.96587128);
	const vec3 x2 = vec3(0.11748627, 0.86755042, 0.66077860);
	const vec3 y2 = vec3(0.84897130, 0.88445281, 0.73949448);

	return
		bump3y(c1 * (x - x1), y1) +
		bump3y(c2 * (x - x2), y2) ;
}

float fresnelFull(vec3 Refl, vec3 Refr, vec3 Norm, float n1, float n2)
{
    float cosRefl = abs(dot(Refl, Norm));
    float cosRefr = abs(dot(Refr, Norm));
    float Rpar = (n1*cosRefl - n2*cosRefr) / (n1*cosRefl + n2*cosRefr);
    float Rper = (n1*cosRefr - n2*cosRefl) / (n1*cosRefr + n2*cosRefl);
    return 0.5*(Rpar*Rpar + Rper*Rper);
}

//color of a wavelength, the whole spectrum is white
vec3 spectrum(float w)
{
    vec3 s = spectral_zucconi6(w);
    return s*s*vec3(3.148, 3.711, 11.676);
}

#define PHASE (ALBEDO/(4.0*PI))

//index of refraction of the water, w = 0 for 400 nm and 1 for 700 nm
float DispersionLaw(float w)
{
    return WATER_IOR + DISPERSION*0.0031*(1.0/sqr(0.4 + 0.3*w) - 3.3058);
}

//the light from above has a wavelength for each x
float getWavelength(float x)
{
    return mix(0.5, clamp(0.5 + 0.45*x/LIGHT_SIZE, 0.05, 0.95), RAINBOW);
}

vec3 LightColor(float x)
{
    return LIGHT*mix(vec3(1.0), spectrum(getWavelength(x)), RAINBOW);
}

//light from above in the mist, before the waves. Average of a part of a ray, p = its middle, w = its size along x and z
vec3 LightAbove(vec3 p, vec2 w)
{
    vec2 edge = clamp((LIGHT_SIZE - abs(p.xz))/w + 0.5, 0.0, 1.0);
    if(edge.x*edge.y == 0.0) return vec3(0.0);
    return edge.x*edge.y*LightColor(p.x);
}

//light from above in the water, after the mist, the reflection at the surface and the fog
vec3 LightInWater(float x, float depth)
{
    return 0.98*LightColor(x)*exp(-AIR*MIST_HEIGHT - FOG*depth);
}

float FogDensity(vec3 p, bool inWater)
{
    return inWater ? FOG : AIR*exp((WATER_LEVEL - p.y)/MIST_HEIGHT);
}

//the mist is too thin to absorb much
float Absorption(float td, bool inWater)
{
    return inWater ? exp(-FOG*td) : 1.0;
}

// --- water surface ---

float WaveHeight(sampler2D ch, vec2 x)
{
    //the simulation, mirrored at its walls
    vec2 p = 2.0*WAVE_SIZE - abs(mod(x + WAVE_SIZE, 4.0*WAVE_SIZE) - 2.0*WAVE_SIZE);
    p = clamp(p/(2.0*WAVE_SIZE)*float(WAVE_RES), 0.5, float(WAVE_RES) - 0.5);
    float h = texture(ch, (p + vec2(0, 1))/size2d).x;

    //long standing waves
    float t = LOAD(ch, vec2(Time, 0)).x;
    const vec3 modes[6] = vec3[6](vec3(2, 1, 0.020), vec3(1, 3, 0.016), vec3(4, 2, 0.012), vec3(3, 5, 0.010), vec3(6, 1, 0.008), vec3(5, 6, 0.006));
    loop(i, 6)
    {
        vec2 k = modes[i].xy*PI/(2.0*LIGHT_SIZE);
        vec2 wave = cos(k*(x + WAVE_SIZE));
        h += 0.35*SWELL*modes[i].z*wave.x*wave.y*cos(0.5*sqrt(9.8*length(k))*t + float(i*i));
    }
    
    //they fade out behind the walls
    vec2 outside = max(abs(x) - WAVE_SIZE, 0.0);
    return h*exp(-4.0*dot(outside, outside));
}

vec3 WaveNormal(sampler2D ch, vec2 x)
{
    vec2 dx = vec2(2.0*WAVE_SIZE/float(WAVE_RES), 0);
    float hx = WaveHeight(ch, x + dx.xy) - WaveHeight(ch, x - dx.xy);
    float hy = WaveHeight(ch, x + dx.yx) - WaveHeight(ch, x - dx.yx);
    return normalize(vec3(-hx, 2.0*dx.x, -hy));
}

//first intersection with the waves after mint
float iWater(sampler2D ch, vec3 ro, vec3 rd, float mint)
{
    //starts 0.2 above, the waves are not higher. The steps are long if the ray is far from the waves
    float side = sign(-rd.y), speed = 1.0/(abs(rd.y) + 0.5*length(rd.xz));
    float td = min((WATER_LEVEL - ro.y)/rd.y, MAX_DIST);
    float t = max(td - min(0.2/abs(rd.y), 1.5), mint), dt = 0.0, last = 0.0;
    loop(i, 32)
    {
        vec3 p = ro + t*rd;
        float h = (p.y - WATER_LEVEL - WaveHeight(ch, p.xz))*side;
        if(h < 0.0) return t - dt*h/(h - last);
        last = h;
        dt = max(h*speed, 0.03);
        t += dt;
    }
    return t;
}

//splits a ray into a reflected and a refracted one, returns how much is reflected
float HitWater(vec3 normal, vec3 rd, float ior, out vec3 refl, out vec3 refr)
{
    //side = where the ray comes from, 1 = above the water
    float side = rd.y < 0.0 ? 1.0 : -1.0;
    float eta = rd.y < 0.0 ? 1.0/ior : ior;
    vec3 n = side*normal;
    n = normalize(n - rd*max(dot(n, rd) + 0.02, 0.0));
    refl = reflect(rd, n);
    refr = refract(rd, n, eta);
    float kS = 1.0;
    if(refr != vec3(0.0)) kS = fresnelFull(refl, refr, n, eta, 1.0);
    
    //one has to stay on this side, and the other one has to leave
    refl.y = side*max(side*refl.y, 0.01);
    refr.y = -side*max(-side*refr.y, 0.01);
    refl = normalize(refl);
    refr = normalize(refr);
    return kS;
}

// --- 3d grids in 2d buffers ---

vec2 dim2from3(vec3 p3d, vec3 size3d)
{
    float n = size3d == beams3d ? columns.x : columns.y, y = floor((p3d.z + 0.5)/n);
    return vec2(p3d.z - n*y, y)*size3d.xy + p3d.xy;
}

vec3 dim3from2(vec2 p2d, vec3 size3d)
{
    float n = floor(size2d.x/size3d.x);
    vec2 tile = floor(p2d/size3d.xy);
    return tile.x < n ? vec3(p2d - size3d.xy*tile, tile.x + n*tile.y) : vec3(-1.0);
}

vec4 voxel(sampler2D ch, vec3 p3d, vec3 size3d)
{
    return texture(ch, (dim2from3(vec3(0, 0, p3d.z), size3d) + p3d.xy + 0.5)/size2d);
}

//trilinear interpolation = linear interp between layers
vec4 trilinear(sampler2D ch, vec3 p3d, vec3 size3d)
{
    p3d = clamp(p3d, vec3(0.0), size3d - 1.0);
    return mix(voxel(ch, vec3(p3d.xy, floor(p3d.z)), size3d), voxel(ch, vec3(p3d.xy, ceil(p3d.z)), size3d), fract(p3d.z));
}

// --- beam list grid ---

//integers = centers of the voxels. The first layer is at the surface and the last one at the floor
#define BEAM_VOXEL vec3(2.0*(LIGHT_SIZE + REACH)/beams3d.xy, WATER_LEVEL/(beams3d.z - 1.0))
vec3 toBeams(vec3 p) { return vec3(p.xz + LIGHT_SIZE + REACH, WATER_LEVEL - p.y)/BEAM_VOXEL - vec3(0.5, 0.5, 0); }
vec3 fromBeams(vec3 v)
{
    v = (v + vec3(0.5, 0.5, 0))*BEAM_VOXEL;
    return vec3(v.xy - LIGHT_SIZE - REACH, WATER_LEVEL - v.z).xzy;
}

vec3 toGrid(vec3 p) { return (p/VOXEL_SIZE - 0.5 + vec3(0.5, 0, 0.5)*grid3d.xzy).xzy; }
vec3 fromGrid(vec3 v) { return (v.xzy + 0.5 - vec3(0.5, 0, 0.5)*grid3d.xzy)*VOXEL_SIZE; }

//light that scattered more than once, there is no interpolation between water and air
vec3 GridLight(sampler2D ch, vec3 p, bool inWater)
{
    vec3 v = toGrid(p);
    vec2 edge = smoothstep(0.0, 3.0, 0.5*grid3d.xy - abs(p.xz)/VOXEL_SIZE);
    float surface = WATER_LEVEL/VOXEL_SIZE;
    v.z = inWater ? min(v.z, surface - 1.0) : clamp(v.z, surface, grid3d.z - 2.0);
    return edge.x*edge.y*trilinear(ch, v, grid3d).xyz;
}

vec3 GridFloor(sampler2D ch, vec3 p)
{
    vec2 edge = smoothstep(0.0, 3.0, 0.5*grid3d.xy - abs(p.xz)/VOXEL_SIZE);
    return edge.x*edge.y*trilinear(ch, vec3(toGrid(p).xy, grid3d.z - 1.0), grid3d).xyz;
}

// --- light volumes ---

//4 light rays. x and y = where they go through the surface, dx and dy = how much they move aside per metre of depth
struct LightVolume
{
    vec4 x, y, dx, dy;
};

//how much the light rays move aside is less than 0.25, see REACH. So each one is 2 numbers of 16 bits
vec4 packVolume(vec4 dx, vec4 dy)
{
    return uintBitsToFloat(uvec4(round(131070.0*(dx + 0.25))) + (uvec4(round(131070.0*(dy + 0.25))) << 16));
}

//light volume number id from above
LightVolume getVolume(sampler2D ch, ivec2 id)
{
    uvec4 v = floatBitsToUint(LOAD(ch, ivec2(AREA_COLUMN, VOLUME_ROW) + id));
    vec2 x = VOLUME_SIZE*vec2(id) - LIGHT_SIZE;
    vec4 dx = vec4(v & 65535u)/131070.0 - 0.25, dy = vec4(v >> 16)/131070.0 - 0.25;
    return LightVolume(x.x + VOLUME_SIZE*vec4(0, 1, 1, 0), x.y + VOLUME_SIZE*vec4(0, 0, 1, 1), dx, dy);
}

//the light ray in the middle of light volume number id: xy = how much it moves aside, z = radius of a circle around all of them on the floor
vec3 getMiddle(sampler2D ch, ivec2 id) { return LOAD(ch, ivec2(MIDDLE_COLUMN, VOLUME_ROW) + id).xyz; }

//part i of PARTS x PARTS. A pixel has its light ray and the next one
LightVolume getPart(sampler2D ch, ivec2 id, ivec2 i)
{
    ivec2 p = PARTS*id + i;
    vec2 x = VOLUME_SIZE/float(PARTS)*vec2(p) - LIGHT_SIZE, y = x + VOLUME_SIZE/float(PARTS);
    vec4 a = LOAD(ch, p), d = LOAD(ch, p + ivec2(0, 1));
    return LightVolume(vec4(x.x, y.x, y.x, x.x), vec4(x.y, x.y, y.y, y.y), vec4(a.xz, d.zx), vec4(a.yw, d.wy));
}

//smallest square around all rays of light volume number id at some depth, xy = min, zw = max
vec4 getBounds(sampler2D ch, ivec2 id, float depth)
{
    vec2 x = VOLUME_SIZE*vec2(id) - LIGHT_SIZE;
    vec4 onFloor = LOAD(ch, ivec2(SHARP_COLUMN, 3*VOLUMES) + id);
    return mix(vec4(x, x + VOLUME_SIZE), onFloor, depth/WATER_LEVEL);
}

//How much of light volume number id is integrated analytically, the rest is in the linear functions of the voxels. z = layer
//Both are interpolated between the layers, so together they are always all of the light
float getSharpness(sampler2D ch, ivec2 id, float z)
{
    int i = int(min(z/3.0, 2.0)); //a pixel has 4 layers, the last one is also the first one of the next pixel
    vec4 sharp = LOAD(ch, ivec2(SHARP_COLUMN, i*VOLUMES) + id);
    return dot(sharp, max(1.0 - abs(z - float(3*i) - vec4(0, 1, 2, 3)), 0.0));
}

//The smooth light in a voxel is a linear function: light*(1 + dot(slope, x)), x = from -0.5 to 0.5
//Both slopes are in one number, and its sign is if the voxel has a list
float packSlope(vec2 slope, bool hasList)
{
    return (hasList ? 1.0 : -1.0)*uintBitsToFloat(packHalf2x16(clamp(slope, -2.0, 2.0) + 3.0));
}

vec2 unpackSlope(float w) { return unpackHalf2x16(floatBitsToUint(abs(w))) - 3.0; }

vec4 LinearLight(sampler2D ch, vec3 v, vec2 x)
{
    vec4 light = LOAD(ch, dim2from3(v, beams3d));
    light.xyz *= max(1.0 + dot(unpackSlope(light.w), x), 0.0);
    return light;
}

//smooth light, there is no interpolation between voxels in the same layer. w > 0 if the voxel has a list
vec4 VoxelLight(sampler2D ch, vec3 p)
{
    p = clamp(p, vec3(0.0), beams3d - 1.0);
    vec2 v = floor(p.xy + 0.5), x = p.xy - v;
    vec4 a = LinearLight(ch, vec3(v, floor(p.z)), x);
    vec4 b = LinearLight(ch, vec3(v, ceil(p.z)), x);
    return vec4(mix(a.xyz, b.xyz, fract(p.z)), fract(p.z) < 0.5 ? a.w : b.w);
}

//lists of light volumes: 8 in each pixel, 2 in each number
#define NO_VOLUME 4095

int volumeNumber(ivec2 id) { return id.x + 64*id.y; }
ivec2 getNumber(int n) { return ivec2(n & 63, n >> 6); }

//the first 4 are the lower half of each number
vec4 packList(int k[8])
{
    return vec4(k[0] + 4096*k[4], k[1] + 4096*k[5], k[2] + 4096*k[6], k[3] + 4096*k[7]);
}

//the lists are behind the layers with the smooth light
ivec4 getList(sampler2D ch, vec3 p, int i)
{
    return ivec4(LOAD(ch, dim2from3(vec3(p.xy, beams3d.z + float(listSize)*p.z + float(i)), beams3d)));
}

// --- laser ---

//middle of a light volume of the laser
struct Beam
{
    vec3 ro;
    vec3 rd;
    vec3 light;
    bool inWater;
};

//each one is a column in Buffer B: the light volume, then the beam
Beam getBeam(sampler2D ch, int i)
{
    vec4 ro = LOAD(ch, vec2(i, LASER_ROW + 4));
    vec4 rd = LOAD(ch, vec2(i, LASER_ROW + 5));
    vec4 light = LOAD(ch, vec2(i, LASER_ROW + 6));
    return Beam(ro.xyz, rd.xyz, light.xyz, light.w > 0.5);
}

//to the floor or to the surface
float getLength(Beam b)
{
    return (b.rd.y < 0.0 ? -b.ro.y : WATER_LEVEL - b.ro.y)/b.rd.y;
}

//The light that the fog around a thin beam scatters falls off as 1/h with the distance
//The grid is too coarse for that, so like in P3M it only has the blurred K(h), and 1/h - K(h) is added in Image
float K(float h)
{
    float x = sqr(h/GLOW_RAD);
    return x < 1.0 ? (3.75 - 5.0*x + 2.25*x*x)/GLOW_RAD : 1.0/h;
}

//integral of 1/h - K(h) with h^2 = d2 + x^2
float IntegralGlow(float x, float d2)
{
    float e = d2/sqr(GLOW_RAD), y = sqr(x/GLOW_RAD);
    return sign(x)*log((abs(x) + sqrt(d2 + x*x))/sqrt(d2)) - x/GLOW_RAD*(3.75 - 5.0*(e + y/3.0) + 2.25*(e*e + y*(e*2.0/3.0 + y/5.0)));
}

//integral of y/r^3 along a line, r^2 = d2 + x^2, y = height at x = 0, dy = slope of the line
float IntegralSpot(float x0, float x1, float y, float dy, float d2)
{
    return (y*x1/d2 - dy)/sqrt(d2 + x1*x1) - (y*x0/d2 - dy)/sqrt(d2 + x0*x0);
}

//light between a line and a point on the floor: the glow of the laser's spot along the camera ray, or the glow of the beam on the floor
//p = from the point to the start of the line. The grid has it blurred by a voxel, and the rest is added in Image
float SpotLight(vec3 p, vec3 rd, float x0, float x1, bool blurred)
{
    float t = -dot(p, rd);
    p += t*rd;
    float d2 = dot(p, p) + sqr(BEAM_RADIUS);
    float light = IntegralSpot(x0 - t, x1 - t, p.y, rd.y, d2 + sqr(VOXEL_SIZE));
    return blurred ? light : IntegralSpot(x0 - t, x1 - t, p.y, rd.y, d2) - light;
}
