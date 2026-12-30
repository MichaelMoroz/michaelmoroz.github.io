// ================= SETTINGS =================
// ---- light, from above ----
#define LIGHT /*slider min=0 max=100*/ 30.0
// 0 = white, 1 = every vertex of the light has its own wavelength, 415 to 685 nm across it
#define RAINBOW /*slider min=0 max=1*/ 1.0

// ---- white laser ----
#define LASER /*slider min=0 max=20*/ 16.0
#define BEAM_RADIUS /*slider min=0.001 max=0.012*/ 0.004

// ---- water. The index changes with the wavelength DISPERSION times as much as in real water ----
#define DISPERSION /*slider min=0 max=60*/ 12.0
#define DROPS /*slider min=0 max=3*/ 1.6
#define SWELL /*slider min=0 max=2*/ 1.0
#define SPEED /*slider min=0 max=1.2*/ 0.7

// ---- fog, for a metre ----
#define FOG /*slider min=0 max=1*/ 0.5
#define ALBEDO /*slider min=0 max=1*/ 1.0
// mist above the water
#define AIR /*slider min=0 max=0.3*/ 0.04

// ---- floor ----
#define FLOOR /*slider min=0 max=1*/ 0.15

// ---- camera ----
#define EXPOSURE /*slider min=0.1 max=10*/ 0.35
#define FOV /*slider min=0.3 max=2.5*/ 0.9
// ============================================

// Fork of "Laser Fog, No Noise" Ncjfzz: light from above and a laser go through waves and make caustics in the fog of the water. No noise, no steps
// along the ray.
//
// The light is a mesh of CELLS x CELLS squares. Every corner is a ray that the waves bend, so below it a square is a prism with twisted sides
// that ends on the floor. The light in the fog is the sum of these prisms, for every pixel in closed form:
//  In the plane of the floor, as seen from the ray of the camera, a ray of the light moves along a line: a + t b, and it meets the ray of the
//  camera when that is 0. So X = a x b has to be 0. It is as good as linear over a square, so the light with X = 0 is a line through it, and how
//  much of the light has X = 0 is a trapezoid over the X of the corners. There is no area to divide by: it stays finite in a caustic, and a gaussian
//  as wide as the pixel blurs it in closed form. Along the line t is a ratio of linear functions, so it is cut off exactly at the ends of a voxel.
//  The rainbow: every corner has its own wavelength, so its own color and index of refraction. Where the light that a ray meets went through the
//  surface is known, and that is its color.
//
// Which prisms are near: without a scatter every voxel has to find them. The light goes aside just a bit, so only the squares of the mesh around
// the voxel come into question. Those that touch it make windows in the mesh: a texel has the place of one and a bit for each square.
// Only the squares at a crease, or at the end of the mesh, have to be there. Between them the light changes slowly, also where several sheets of it cross,
// and a linear function says the same: the one that is closest to it at 32 points, with all of its light. So a voxel has up to LAYERS texels: windows
// around its creases, and the linear function. Without a crease that is a single fetch.
//
// On the floor every triangle of light counts as much as the part of the pixel that it covers, which is exact.
//
// Compared with 750 000 single rays of the light through the same waves: 1 to 7 % rms, the sum within 1.5 %. The waves change the grid of scattered
// light by about 4 % rms and .3 % in total, so it takes the light of a flat surface.
//
// Light that is scattered more often: no random numbers and no mean over frames. The light that was scattered once comes from the laser in closed form, and
// from the light above along 96 fixed directions. The same directions gather the grid of the last frame, so every frame adds one more time that the light is
// scattered, and after 10 frames nothing is missing. Compared with 1024 directions: 2.3 % rms.
// Close to the laser that light goes with 1/h, which no grid can show: there the rest, 1/h - K(h), is added for every pixel in closed form.
//
// The surface is flat, only its normals are those of the waves, with parallax: 4 heights along the ray make a cubic, and its first root is the hit.
// The ray of the camera has three parts: up to it, through it, and back from it. The prisms and the laser are added up on each of them.
//
// The laser: a gaussian beam. Two more rays a radius away say how the waves focus it, so its width is known everywhere, and the light on a ray of the
// camera is a closed form. In the water it is a fan of 24 wavelengths, all from one point. Between two of them the gaussian is integrated over the angle.
// Compared with 400 000 single rays: 4 to 10 % rms in the fog, the sum within .3 %.
// On a very steep wave the 4 heights are not enough, and the laser can go 1 degree aside. A beam that is wide for the waves gets a simpler shape on the floor.
//
// Buffer A  the camera, the place of the laser, and the waves: a wave equation with drops
// Buffer B  the mesh of light, one that is twice as fine for the floor, and a map of the waves
// Buffer C  voxels with the squares of the mesh that go through them. In the last row the way of the laser
// Buffer D  grid of fluence from light that was scattered at least once, the same light on the floor, and the light in the fog for a quarter of the pixels
// Image     takes that where it is smooth, does its own pixel where it is not, and adds the floor
//
// WASD, QE, mouse: camera. N: the laser is at the camera. B: a drop where the camera looks. P: stops the waves
//
// Put together from older shaders
//  "Mesh caustics"                4XjGRt  the wave equation, a wavelength for every vertex, the idea to loop over the triangles around
//  "Spectral mesh caustic"        l3SGDG  light concentration in the corners
//  "Bidirectional Laser Tracer"   7tjSDh  controller, closest points
//  "DDA water example"            WfScW3  3d grid in a buffer, DDA, loops, udir
//  "3D Water Box"                 dscfRf  iBox
//  "Marble Marcher: SE"           3lKyDR  cosineHemisphere, mat3FromNormal
//  "Trilinear Surface Intersect Fast"  WXS3Rm  the first root of a cubic through 4 samples
//  "Molecular dynamics 3D v2"     3l3GDs  ACESFilm, HDRmapping
//  "Voxel fractal"                dtBSRz  getRay

#define TWO_PI 6.28318530718
#define PI 3.14159265359
#define MAX_DIST 500.0

#define LOAD(ch, pos) texelFetch(ch, ivec2(pos), 0)

#define loop(i,x) for(int i = 0; i < x; i++)
#define range(i,a,b) for(int i = a; i <= b; i++)
#define KEEP(n) ((n) + min(iFrame, 0))   // a number of steps that the compiler does not know, so it does not unroll the loop

// The water is flat at the height TOP, the floor is at 0. There are waves and light from above from -SIDE to SIDE.
// The grid of scattered light is larger, and TOP is between two of its layers
const float SIDE = .7, TOP = 1.6;
const vec3 LO = vec3(-2.4, 0, -2.4), HI = vec3(2.4, 2.56, 2.4);
const float MIST = .7;       // the mist gets thinner with the height
const float WATER = 1.3343;  // index of refraction for 550 nm
const float CALM = .5;       // the waves fade out that far beside the light

//specific controller buffer Addresses
const float CamP = 0.,     //camera position
            CamA = 1.,     //camera rotation quaternion
            CamV = 2.,     //camera velocity
            PrevMouse = 3.,//previous mouse pos
            Time = 4.,     //time of the waves
            RayO = 5.,     //the laser: where it starts
            RayD = 6.,     //and its direction
            NAddr = 7.;    //max address count

#define get(i) texelFetch(iChannel0,ivec2(i,0),0)

float sqr(float x)
{
    return x*x;
}

float cross2d( in vec2 a, in vec2 b ) { return a.x*b.y - a.y*b.x; }

// the picture calculates a pixel on its own where the light in the fog bends more than this between the pixels of Buffer D, as a part of the light
const float BENT = .15;

// ---------------------------------------------------------------- sizes, and where things are in the buffers

vec2 size2d;
int CELLS, EDGE, WAVES;     // squares of the mesh, how many of them the light can go aside, points of the waves
int WIDE;                   // squares in the width of a voxel
float CELL;                 // size of a square
ivec3 VOXELS;               // Below the last one is one more: just the floor
int FLOORROW;               // where the light on the floor is in Buffer D
int MAPS;                   // size of the map of the waves in Buffer B
const ivec3 GRID = ivec3(32, 32, 16);
const int FLOORMAP = 64;
const int LAYERS = 6;       // texels of a voxel
const float CREASE = .1;    // a square that is smaller than this is a crease, and goes into the list

void InitGrid(vec2 iR)
{
    size2d = iR;
    float n2 = iR.x*iR.y;
    CELLS = n2 > 3e5 ? 72 : n2 > 2e5 ? 56 : n2 > 1e5 ? 40 : 24;
    EDGE = CELLS/4;
    WIDE = n2 > 1.4e6 ? 1 : 2;
    WAVES = 128;
    MAPS = CELLS < 56 ? 128 : 256;
    CELL = 2.0*SIDE/float(CELLS);
    VOXELS = ivec3((CELLS + 2*EDGE)/WIDE, (CELLS + 2*EDGE)/WIDE, 16);
    int n = int(iR.x)/GRID.x;
    FLOORROW = (GRID.z + n - 1)/n*GRID.y;
}

// The slices of a 3d grid lie side by side
ivec2 dim2from3(ivec3 p, ivec3 size)
{
    int n = int(size2d.x)/size.x;
    return ivec2(p.z % n, p.z/n)*size.xy + p.xy;
}

ivec3 dim3from2(ivec2 p, ivec3 size)
{
    int n = int(size2d.x)/size.x;
    ivec2 tile = p/size.xy;
    return tile.x >= n ? ivec3(-1) : ivec3(p - tile*size.xy, tile.x + n*tile.y);
}

// A corner of the mesh, in squares: xy = where its ray comes from the surface, zw = how far aside it is on the floor
vec4 getCorner(sampler2D ch, ivec2 i)
{
    return vec4(i, texelFetch(ch, i, 0).xy);
}

// At the depth s, 0 = surface, 1 = floor: xy = place, z = area there of what was a square, so 1/z is how dense the light is. Below 0 it is turned over
vec3 getArea(sampler2D ch, ivec2 i, float s)
{
    vec4 t = texelFetch(ch, i, 0);
    return vec3(vec2(i) + s*t.xy, 1.0 + s*(t.z + s*t.w));
}

// The same on the floor for a mesh that is twice as fine, on the right of the other in Buffer B
int fineAt() { return CELLS + CELLS/4 + 4; }
vec3 getFine(sampler2D ch, ivec2 i)
{
    vec4 t = texelFetch(ch, i + ivec2(fineAt(), 0), 0);
    return vec3(.5*vec2(i) + t.xy, 1.0 + t.z + t.w);
}

vec3 toCells(vec3 p)
{
    return vec3((p.xz + SIDE)/CELL, (TOP - p.y)/TOP);
}

// ---------------------------------------------------------------- the windows of Buffer C

// The squares of the mesh in a voxel, one after the other
struct Window
{
    uvec3 bits;
    ivec2 first;
    int scale, sub;
    bool more; // the voxel has another texel
};

Window getWindow(vec4 t)
{
    int w = int(t.w);
    return Window(uvec3(t.xyz), ivec2(w & 511, w >> 9 & 511), max(1, 2*(w >> 18 & 7)), 0, (w >> 21) == 1);
}

bool nextSquare(inout Window w, out ivec2 square)
{
    int k = w.bits.x != 0u ? 0 : w.bits.y != 0u ? 1 : 2;
    uint mask = w.bits[k];
    if(mask == 0u) return false;
    uint low = mask & (~mask + 1u);
    int i = 24*k + int(log2(float(low)) + .5);
    square = w.first + w.scale*ivec2(i % 8, i/8) + ivec2(w.sub % w.scale, w.sub/w.scale);
    w.sub++;
    if(w.sub == w.scale*w.scale)
    {
        w.sub = 0;
        w.bits[k] ^= low;
    }
    return true;
}

// Three numbers from -1 to 1 as one below 0
float packSlopes(vec3 g)
{
    ivec3 q = ivec3(round((clamp(g, -1.0, 1.0) + 1.0)*vec3(127, 127, 63)));
    return -1.0 - float(q.x + 256*q.y + 65536*q.z);
}

vec3 unpackSlopes(float w)
{
    int n = int(-w) - 1;
    return vec3(n & 255, n >> 8 & 255, n >> 16)/vec3(127, 127, 63) - 1.0;
}

// The texel of a voxel in one of its layers
vec4 getVoxel(sampler2D ch, ivec3 v, int layer)
{
    return LOAD(ch, dim2from3(v + ivec3(0, 0, layer*(VOXELS.z + 1)), VOXELS));
}

// ---------------------------------------------------------------- the light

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

// Which wavelength there is at x, in squares of the mesh: 0 = 400 nm, 1 = 700 nm
float wavelengthAt(float x) { return mix(.05, .95, clamp(x/float(CELLS), 0.0, 1.0)); }

// Its color. All of them together are white with a brightness of 1
vec3 spectrum(float w)
{
    vec3 s = spectral_zucconi6(w);
    return s*s*vec3(3.148, 3.711, 11.676);
}

// The index of water
float waterIOR(float w)
{
    return WATER + DISPERSION*.0031*(1.0/sqr(.4 + .3*w) - 3.3058);
}

vec3 lightColor(float x) { return mix(vec3(1.0), spectrum(wavelengthAt(x)), RAINBOW); }
float sheetIOR(float x) { return waterIOR(mix(.5, wavelengthAt(x), RAINBOW)); }

// What is left of it at the height y, without the waves
float lightAt(float y)
{
    return LIGHT*exp(-FOG*(TOP - y));
}

// The grid fades out at its sides
float inGrid(vec3 p)
{
    vec2 q = smoothstep(0.0, 1.0, 2.5 - 2.5*abs(p.xz - .5*(LO + HI).xz)/(.5*(HI - LO).xz));
    return q.x*q.y;
}

// Fluence of scattered light, from Buffer D
vec3 Fluence(sampler2D ch, vec3 p, bool wet)
{
    float top = TOP/HI.y*float(GRID.z); // the first layer above the water
    vec3 v = clamp((p - LO).xzy/(HI - LO).xzy*vec3(GRID) - .5, vec3(0, 0, wet ? 0.0 : top), vec3(GRID.xy - 1, wet ? top - 1.0 : float(GRID.z) - 1.0));
    ivec2 a = dim2from3(ivec3(0, 0, floor(v.z)), GRID), b = dim2from3(ivec3(0, 0, ceil(v.z)), GRID);
    return inGrid(p)*mix(textureLod(ch, (vec2(a) + v.xy + .5)/size2d, 0.0).xyz, textureLod(ch, (vec2(b) + v.xy + .5)/size2d, 0.0).xyz, fract(v.z));
}

// Scattered light that falls on the floor
vec3 FloorLight(sampler2D ch, vec2 x)
{
    vec2 p = (x - LO.xz)/(HI - LO).xz*float(FLOORMAP), q = clamp(p, .5, float(FLOORMAP) - .5);
    return textureLod(ch, (vec2(0, FLOORROW) + q)/size2d, 0.0).xyz*exp(-.1*distance(p, q));
}

// ---------------------------------------------------------------- DDA

struct VoxelRayProps
{
    vec3 rayInv;
    vec3 rayMask;
    vec3 rayStep;
};

VoxelRayProps CreateVoxelRayProps(vec3 rd)
{
    VoxelRayProps props;
    props.rayInv = sign(rd) / max(abs(rd), vec3(1e-6));
    props.rayMask = step(vec3(0.0), rd);
    props.rayStep = props.rayMask * 2.0 - 1.0;
    return props;
}

struct VoxelRay
{
    vec3 voxelPos;
    vec3 offset;
    float curTraveled;
    VoxelRayProps props;
};

VoxelRay CreateVoxelRay(vec3 ro, VoxelRayProps props)
{
    VoxelRay ray;
    ray.voxelPos = floor(ro);
    ray.offset = (props.rayMask - ro - props.rayStep*3e-6) * props.rayInv;
    ray.curTraveled = 0.0;
    ray.props = props;
    return ray;
}

vec4 ComputeNextVoxel(in VoxelRay ray)
{
    vec3 planeDistances = ray.voxelPos * ray.props.rayInv + ray.offset;
    float nextDistance = min(min(planeDistances.x, planeDistances.y), planeDistances.z); 
    vec3 nextVoxel = ray.voxelPos + vec3(equal(planeDistances, vec3(nextDistance))) * ray.props.rayStep;
    return vec4(nextVoxel, nextDistance);
}

void StepVoxelRay(inout VoxelRay ray, vec4 next)
{
    ray.voxelPos = next.xyz;
    ray.curTraveled = next.w;
}

// ---------------------------------------------------------------- random numbers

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

void basis(in vec3 n, out vec3 f, out vec3 r)
{
    if(n.z < -0.999999) {
        f = vec3(0 , -1, 0);
        r = vec3(-1, 0, 0);
    } else {
    	float a = 1./(1. + n.z);
    	float b = -n.x*n.y*a;
    	f = vec3(1. - n.x*n.x*a, b, -n.x);
    	r = vec3(b, 1. - n.y*n.y*a , -n.y);
    }
}

mat3 mat3FromNormal(in vec3 n)
{
    vec3 x; vec3 y;
    basis(n, x, y);
    return mat3(x,y,n);
}

// ---------------------------------------------------------------- ollj quaternionRotation math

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

// ---------------------------------------------------------------- scene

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

// From where to where the ray is in the box
vec2 inBox(vec3 ro, vec3 rd, vec3 lo, vec3 hi)
{
    vec2 t = iBox(ro - .5*(lo + hi), rd, .5*(hi - lo));
    return t.x >= MAX_DIST ? vec2(0.0) : max(t, 0.0);
}

void getRay(sampler2D ch, vec2 uv, out vec3 ro, out vec3 rd)
{
    mat3 cam = getCam(LOAD(ch, vec2(CamA, 0)));
    
    ro = LOAD(ch, vec2(CamP, 0)).xyz;
    rd = normalize(cam*vec3(FOV*uv, 1.0));
}

// ---------------------------------------------------------------- closed forms

float cdf(float x)
{
    float e = sqrt(1.0 - exp(-x*x*.6366*(1.0 + .0277*x*x)/(1.0 + .0302*x*x)));
    return 0.5 + 0.5*sign(x)*e;
}

// The gaussian, integrated twice
float ramp(float x) { return abs(x) > 4.0 ? max(x, 0.0) : x*cdf(x) + exp(-.5*x*x)/sqrt(TWO_PI); }
float slope(float a, float b) { return b - a < .02 ? cdf(.5*(a + b)) : (ramp(b) - ramp(a))/(b - a); }

// A unit of light, spread evenly over a square with x in its corners, and blurred by a gaussian with sigma w, at 0
float tent(vec4 x, float w)
{
    // in order: at a crease a square is twisted, and any corner can be the lowest
    vec2 lo = min(x.xz, x.yw), hi = max(x.xz, x.yw), m = vec2(max(lo.x, lo.y), min(hi.x, hi.y));
    x = vec4(min(lo.x, lo.y), min(m.x, m.y), max(m.x, m.y), max(hi.x, hi.y))/w;
    float e = .5*(x.z + x.w - x.x - x.y);
    return (e < .2 ? exp(-.5*sqr(dot(x, vec4(.25))))/sqrt(TWO_PI) : (slope(x.z, x.w) - slope(x.x, x.y))/e)/w;
}

// Keeps the part of x to y where the line from f.x to f.y is positive
void keep(inout vec2 l, vec2 f)
{
    if(f.x < 0.0 && f.y < 0.0) l = vec2(1, 0);
    else if(f.x < 0.0) l.x = max(l.x, f.x/(f.x - f.y));
    else if(f.y < 0.0) l.y = min(l.y, f.x/(f.x - f.y));
}

// ---------------------------------------------------------------- the prisms

float crossing(float x, float y) { return clamp(x/(x - y), 0.0, 1.0); }

// A prism on the part T of the ray, for a light of 1. In each corner xy = a, zw = b, see above.
// x = integral, y = t in the middle of what is lit, z = where in the square that light is from a to b
//  c e
//  a b
vec3 connectPrism(vec4 a, vec4 b, vec4 c, vec4 e, vec4 x, vec2 T, float w)
{
    bool turned = x.y + x.w < x.x + x.z;
    // so that a is the lowest and e the highest
    vec4 i;
    if(turned) { x = x.yxwz; i = a; a = b; b = i; i = c; c = e; e = i; }
    if(x.z + x.w < x.x + x.y) { x = x.zwxy; i = a; a = c; c = i; i = b; b = e; e = i; }
    
    // the ends of the line where X = 0
    vec4 P, Q;
    vec2 at = vec2(1, 0); // from a to b
    if(x.y > 0.0) { at.x = crossing(min(x.x, -1e-12), x.y); P = mix(a, b, at.x); }
    else P = mix(b, e, crossing(x.y, max(x.w, 1e-12)));
    if(x.z > 0.0) Q = mix(a, c, crossing(min(x.x, -1e-12), x.z));
    else { at.y = crossing(x.z, max(x.w, 1e-12)); Q = mix(c, e, at.y); }
    
    // t = u/v there
    vec2 m = P.zw + Q.zw, u = -vec2(dot(P.xy, m), dot(Q.xy, m)), v = vec2(dot(P.zw, m), dot(Q.zw, m)), l = vec2(0, 1);
    keep(l, u - T.x*v);
    keep(l, T.y*v - u);
    if(l.y <= l.x) return vec3(0.0);
    float k = .5*(l.x + l.y), f = mix(at.x, at.y, k);
    return vec3(tent(x, w)*(l.y - l.x), clamp(mix(u.x, u.y, k)/mix(v.x, v.y, k), T.x, T.y), turned ? 1.0 - f : f);
}

// Light that the fog scatters to ro, straight from the light, for a light and fog of 1. pixel = its width for a distance of 1,
// steps = not known to the compiler, so that it does not unroll the loop
vec3 connectLight(sampler2D mesh, sampler2D voxels, vec3 ro, vec3 rd, float td, float pixel, int steps)
{
    float side = SIDE + float(EDGE)*CELL;
    vec3 col = vec3(0.0), part = col;
    vec2 T = inBox(ro, rd, vec3(-side, 0, -side), vec3(side, TOP, side));
    td = min(td, T.y);
    if(td <= T.x) return col;
    
    vec3 o = toCells(ro), d = vec3(rd.xz/CELL, -rd.y/TOP), scale = vec3(1.0/float(WIDE), 1.0/float(WIDE), VOXELS.z), shift = vec3(EDGE, EDGE, 0);
    d = mix(d, vec3(1e-6), lessThan(abs(d), vec3(1e-6)));
    VoxelRay ray = CreateVoxelRay(clamp((o + T.x*d + shift)*scale, vec3(1e-4), vec3(VOXELS) - 1e-4), CreateVoxelRayProps(d*scale));
    Window win = Window(uvec3(0u), ivec2(0), 1, 0, false);
    vec2 sum = vec2(0.0);
    float start = T.x;
    T.y = T.x;
    ivec3 v = ivec3(0);
    int layer = 0;
    
    // one flat loop for the voxels and what is in them
    loop(i, steps)
    {
        ivec2 square;
        if(!nextSquare(win, square))
        {
            layer++;
            if(!win.more)
            {
                if(sum.x > 0.0)
                {
                    float t = sum.y/sum.x;
                    col += part*exp(-FOG*(t + TOP - ro.y - t*rd.y));
                    sum = vec2(0.0);
                    part = vec3(0.0);
                }
                v = ivec3(ray.voxelPos);
                if(T.y >= td || any(lessThan(v, ivec3(0))) || any(greaterThanEqual(v, VOXELS))) break;
                StepVoxelRay(ray, ComputeNextVoxel(ray));
                T = vec2(T.y, min(start + ray.curTraveled, td));
                layer = 0;
            }
            vec4 s = getVoxel(voxels, v, layer);
            win = getWindow(s.w < 0.0 ? vec4(0.0) : s);
            if(s.w < 0.0)
            {
                // slow changes: a linear function
                float t = .5*(T.x + T.y);
                vec3 p = (o + t*d + shift)*scale - vec3(v) - .5;
                float y = max(1.0 + dot(unpackSlopes(s.w)*2.0, p), 0.0)*(T.y - T.x);
                part += s.xyz*y;
                y *= s.x + s.y + s.z;
                sum += vec2(y, y*t);
            }
            continue;
        }
        if(square.x >= CELLS || square.y >= CELLS) continue;
        vec4 a = getCorner(mesh, square), b = getCorner(mesh, square + ivec2(1, 0)), c = getCorner(mesh, square + ivec2(0, 1)), e = getCorner(mesh, square + 1);
        a = vec4(a.xy + o.z*a.zw - o.xy, d.z*a.zw - d.xy);
        b = vec4(b.xy + o.z*b.zw - o.xy, d.z*b.zw - d.xy);
        c = vec4(c.xy + o.z*c.zw - o.xy, d.z*c.zw - d.xy);
        e = vec4(e.xy + o.z*e.zw - o.xy, d.z*e.zw - d.xy);
        vec4 x = vec4(cross2d(a.xy, a.zw), cross2d(b.xy, b.zw), cross2d(c.xy, c.zw), cross2d(e.xy, e.zw));
        float w = .5*pixel*max(T.x, 1e-3)/CELL*length(a.zw) + 1e-9;
        if(min(min(x.x, x.y), min(x.z, x.w)) > 2.5*w || max(max(x.x, x.y), max(x.z, x.w)) < -2.5*w) continue;
        vec3 p = connectPrism(a, b, c, e, x, T, w), y = p.x*lightColor(float(square.x) + p.z);
        part += y;
        p.x = y.x + y.y + y.z;
        sum += vec2(p.x, p.x*p.y);
    }
    return col;
}

// ---------------------------------------------------------------- the surface of the water

// Four samples of a function at equal distances make a cubic, its first root is where it is 0: "Trilinear Surface Intersect Fast"
float EvalCubic(float x, vec4 k)
{
    return ((k.x * x + k.y) * x + k.z) * x + k.w;
}

float EvalQuadratic(float x, vec3 k)
{
    return (k.x * x + k.y) * x + k.z;
}

float NewtonIteration(float x, vec4 k3, vec3 k2)
{
    return x - EvalCubic(x, k3) / EvalQuadratic(x, k2);
}

float LinearSolve(float x1, float x2, float y1, float y2)
{
    return x1 + (x2 - x1) * (0.0 - y1) / (y2 - y1);
}

vec2 SolveSegment(vec4 k3, vec3 k2, float mint, float maxt, float c0, float c1)
{
    float x = LinearSolve(mint, maxt, c0, c1);
    x = clamp(NewtonIteration(x, k3, k2), mint, maxt);
    x = clamp(NewtonIteration(x, k3, k2), mint, maxt);
    return vec2(x, 1.0);
}

vec2 solveCubicFirstRootApprox(vec4 k3, float mint, float maxt, float cmin, float cmax)
{
    vec3 k2 = vec3(3.0 * k3.x, 2.0 * k3.y, k3.z); // 3ax^2 + 2bx + c, derivative of cubic
    float D = k2.y * k2.y - 4.0 * k2.x * k2.z;
    vec4 segment = vec4(0.0);

    if(D <= 0.0 || abs(k2.x) < 1e-9) { // one potential segment with root
        if(cmin * cmax > 0.0) return vec2(0.0); // no root in this segment
        segment = vec4(mint, maxt, cmin, cmax);
    } else { // 3 potential segments with roots
        float r = 1.0 / (2.0 * k2.x);
        float b = sqrt(D) * r;
        float xa = - k2.y * r - b;
        float xb = - k2.y * r + b;
        float xmin = clamp(min(xa, xb), mint, maxt);
        float xmax = clamp(max(xa, xb), mint, maxt);

        float cmin0 = EvalCubic(xmin, k3);
        float cmax0 = EvalCubic(xmax, k3);
        
        if(cmin * cmin0 < 0.0) segment = vec4(mint, xmin, cmin, cmin0); //root in first segment
        else if(cmin0 * cmax0 < 0.0) segment = vec4(xmin, xmax, cmin0, cmax0); //root in second segment
        else if(cmax0 * cmax < 0.0) segment = vec4(xmax, maxt, cmax0, cmax); //root in third segment
        else return vec2(0.0); //no roots in any segment
    }

    return SolveSegment(k3, k2, segment.x, segment.y, segment.z, segment.w);
}

// Intersection from 4 samples along the ray
vec2 iIsoSurf4Samples(float mint, float deltat, vec4 ys)
{
    //get cubic from 4 samples along ray (at equal intervals)
    float t1 = 3.0 * ys.y + ys.w;
    float t2 = 3.0 * ys.z + ys.x;
    float c3 = (t1 - t2) / 6.0;
    float c2 = (ys.z + ys.x) / 2.0 - ys.y;
    float c1 = (ys.z - ys.x) / 2.0 - c3;
    float c0 = ys.y;
    vec2 sol = solveCubicFirstRootApprox(vec4(c3, c2, c1, c0), -1.0, 2.0, ys.x, ys.w);
    sol.x = (sol.x + 1.0) * deltat + mint; //remap sol.x to [mint, maxt]
    return sol;
}

int mapAt() { return fineAt() + 2*CELLS + 3; }

// The waves at x: x = height, yz = slope. The walls are mirrors, so they go on outside, and fade
vec3 waterAt(sampler2D ch, vec2 x)
{
    vec2 o = max(abs(x) - SIDE, 0.0), q = mod(x + SIDE, 4.0*SIDE), s = step(q, vec2(2.0*SIDE));
    float a = exp(-dot(o, o)/(CALM*CALM));
    if(a < 1e-3) return vec3(0.0);
    q = mix(4.0*SIDE - q, q, s);
    q = clamp(q/(2.0*SIDE)*float(MAPS), .5, float(MAPS) - .5) + vec2(mapAt(), 0);
    return a*vec3(1, 2.0*s - 1.0)*textureLod(ch, q/size2d, 0.0).xyz;
}

// Parallax: the ray meets the waves, a bit lower than they are, at t, where the normal is n. All that happens there happens on the flat surface
void hitWater(sampler2D ch, vec3 ro, vec3 rd, out float t, out vec3 n)
{
    const float H = .08;
    t = (TOP - ro.y)/rd.y;
    float l = min(H/abs(rd.y), .15), flatter = l*abs(rd.y)/H, a = max(t - l, 0.0), dt = (t + l - a)/3.0;
    vec4 ys;
    loop(i, 4)
    {
        vec3 p = ro + (a + float(i)*dt)*rd;
        ys[i] = p.y - TOP - flatter*H*tanh(waterAt(ch, p.xz).x/H);
    }
    vec2 s = iIsoSurf4Samples(a, dt, ys);
    if(s.y > 0.0) t = s.x;
    vec3 h = waterAt(ch, ro.xz + t*rd.xz);
    n = normalize(vec3(-h.y, 1, -h.z))*(rd.y < 0.0 ? 1.0 : -1.0);
    n = normalize(n - rd*max(dot(n, rd) + .02, 0.0)); // never from behind
}

float fresnelFull(vec3 Refl, vec3 Refr, vec3 Norm, float n1, float n2)
{
    float cosRefl = abs(dot(Refl, Norm));
    float cosRefr = abs(dot(Refr, Norm));
    float Rpar = (n1*cosRefl - n2*cosRefr) / (n1*cosRefl + n2*cosRefr);
    float Rper = (n1*cosRefr - n2*cosRefl) / (n1*cosRefr + n2*cosRefl);
    return 0.5*(Rpar*Rpar + Rper*Rper);
}

// Both ways at the surface, eta = index here / index there. Returns the part that is reflected, 1 = all of it
float splitRay(vec3 rd, vec3 n, float eta, out vec3 refl, out vec3 refr)
{
    refl = reflect(rd, n);
    refr = refract(rd, n, eta);
    float side = rd.y < 0.0 ? 1.0 : -1.0;
    refl.y = side*max(refl.y*side, .01);
    refl = normalize(refl);
    if(dot(refr, refr) < .5) { refr = rd; return 1.0; }
    float F = fresnelFull(refl, refr, n, eta, 1.0);
    refr.y = -side*max(-refr.y*side, .01);
    refr = normalize(refr);
    return F;
}

// ---------------------------------------------------------------- the ray of the camera: up to the surface, what goes through and what comes back

// t goes on from the camera, so ro is not where it starts, that is T.x. w = how much of its light arrives at the camera
struct Part
{
    vec3 ro, rd;
    vec2 T;
    float w;
    bool wet;
};

float mist(float y) { return AIR*exp(-max(y - TOP, 0.0)/MIST); }

// Optical depth of the mist from p on
float mistDepth(vec3 p, vec3 rd, float t)
{
    float x = t*rd.y/MIST;
    return mist(p.y)*t*(abs(x) < 1e-3 ? 1.0 - .5*x : (1.0 - exp(-x))/x);
}

// What is left from its start to t
float through(Part p, float t)
{
    return exp(-(p.wet ? FOG*(t - p.T.x) : mistDepth(p.ro + p.T.x*p.rd, p.rd, t - p.T.x)));
}

void viewPath(sampler2D map, vec3 ro, vec3 rd, out Part part[3])
{
    bool wet = ro.y < TOP;
    part[0] = Part(ro, rd, vec2(0, MAX_DIST), 1.0, wet);
    part[1] = part[0];
    part[1].w = 0.0;
    part[2] = part[1];
    if(wet && rd.y < 0.0) part[0].T.y = max(ro.y, 0.0)/-rd.y;
    if(wet == (rd.y < 0.0) || abs(TOP - ro.y) > 100.0*abs(rd.y)) return;
    
    float t;
    vec3 n, refl, refr;
    hitWater(map, ro, rd, t, n);
    part[0].T.y = t;
    float F = splitRay(rd, n, wet ? WATER : 1.0/WATER, refl, refr), a = through(part[0], t);
    vec3 x = ro + t*rd;
    x.y = TOP;
    part[1] = Part(x - t*refr, refr, vec2(t, wet ? MAX_DIST : t - TOP/refr.y), a*(1.0 - F), !wet);
    part[2] = Part(x - t*refl, refl, vec2(t, wet ? t - TOP/refl.y : MAX_DIST), a*F, wet);
}

// The prisms on all of its parts, for a light and fog of 1
vec3 connectPrisms(sampler2D mesh, sampler2D voxels, Part part[3], float pixel, int steps)
{
    vec3 col = vec3(0.0);
    loop(i, 3)
    {
        Part p = part[i];
        if(i == 2) p.w = max(p.w - .01, 0.0)/.99; // not worth it
        if(p.wet && p.w > 0.0) col += p.w*exp(FOG*p.T.x)*connectLight(mesh, voxels, p.ro, p.rd, p.T.y, pixel, steps);
    }
    return col;
}

// Light that was scattered more often: changes slowly, a few points are enough. And in the mist the light from above
vec3 connectGrid(sampler2D ch, Part p)
{
    vec3 sum = vec3(0.0);
    const int N = 16;
    vec3 lo = LO, hi = HI;
    if(p.wet) hi.y = TOP; else lo.y = TOP;
    vec2 T = inBox(p.ro, p.rd, lo, hi), S = inBox(p.ro, p.rd, vec3(-SIDE, TOP, -SIDE), vec3(SIDE, TOP + 5.0, SIDE));
    T = clamp(T, p.T.x, p.T.y);
    S = clamp(S, p.T.x, p.T.y);
    loop(i, N)
    {
        float t = mix(T.x, T.y, (float(i) + .5)/float(N));
        vec3 x = p.ro + t*p.rd;
        sum += Fluence(ch, x, p.wet)*through(p, t)*(p.wet ? FOG : mist(x.y))*(T.y - T.x);
        if(p.wet || S.y <= S.x) continue;
        t = mix(S.x, S.y, (float(i) + .5)/float(N));
        x = p.ro + t*p.rd;
        sum += LIGHT*lightColor((x.x + SIDE)/CELL)*through(p, t)*mist(x.y)*(S.y - S.x);
    }
    return sum/float(N);
}

// ---------------------------------------------------------------- the laser. It is in the last row of Buffer C

// 0 = the laser, 1 = what the surface reflects, 2 = what goes through it: a fan with all the wavelengths
struct Beam
{
    vec3 o, d;              // start and direction
    vec3 a1, a2, b1, b2;    // two rays beside it, a radius away: a + s b from it after the distance s. So the waves can focus it
    float p;                // power, 0 = there is none
    bool wet;
};

const int BEAMTEXELS = 5, SPECTRUM = 24;

Beam getBeam(sampler2D ch, int k)
{
    vec4 t[BEAMTEXELS];
    loop(i, BEAMTEXELS) t[i] = LOAD(ch, ivec2(BEAMTEXELS*k + i, size2d.y - 1.0));
    return Beam(t[0].xyz, t[1].xyz, t[2].xyz, vec3(t[2].w, t[3].xy), t[4].xyz, vec3(t[3].zw, t[4].w), t[0].w, t[1].w > .5);
}

// direction and power of a wavelength of the fan
vec4 getRayOfFan(sampler2D ch, int i)
{
    return LOAD(ch, ivec2(3*BEAMTEXELS + i, size2d.y - 1.0));
}

float gauss(float x) { return exp(-.5*x*x)/sqrt(TWO_PI); }

// The mean of the gaussian from a to b
float gaussMean(float a, float b)
{
    return abs(b - a) < .1 ? gauss(.5*(a + b)) : (cdf(b) - cdf(a))/(b - a);
}

// Color of the wavelengths between two rays of the fan
vec3 fanColor(int i) { return spectrum(mix(.05, .95, (float(i) + .5)/float(SPECTRUM)))/float(SPECTRUM); }

// Where the line x + s d is closest to a ray rd: x = how far beside it, y = 1/sin of the angle between them, z = where on the ray
vec3 closest(vec3 x, vec3 rd, vec3 d)
{
    vec3 n = cross(rd, d);
    float k = 1.0/max(dot(n, n), 1e-8), q = sqrt(k);
    return vec3(dot(x, n)*q, q, (dot(x, rd) - dot(rd, d)*dot(x, d))*k);
}

// The laser for the light that is scattered more often: the fan as a few beams. c = its power
const int FANS = 6;
Beam getStrand(sampler2D ch, int k, out vec3 c)
{
    Beam b = getBeam(ch, min(k, 2));
    c = vec3(b.p);
    if(k < 2) return b;
    const int PER = SPECTRUM/FANS;
    int i = PER*(k - 2);
    vec4 r = getRayOfFan(ch, i + PER/2);
    b.d = r.xyz;
    c = vec3(0.0);
    loop(j, PER) c += fanColor(i + j);
    c *= b.p*r.w;
    return b;
}

// How far it goes in the water
float lengthOf(Beam b) { return b.d.y < 0.0 ? -b.o.y/b.d.y : (TOP - b.o.y)/max(b.d.y, 1e-3); }

// The light at the distance h from a beam is 1/h = K(h) + (1/h - K(h)), split as in P3M: K is smooth and goes to the grid, the rest is added in the
// picture. Beyond RAD it is 0, and both have as much light
const float RAD = .45; // 3 cells of the grid

float K(float h)
{
    float x = sqr(h/RAD);
    return x < 1.0 ? (3.75 - 5.0*x + 2.25*x*x)/RAD : 1.0/h;
}

// the same for 1/d^3, for a spot on the floor: y / d^3
float Q(float d)
{
    float x = sqr(d/RAD);
    return x < 1.0 ? (17.5 - 31.5*x + 15.0*x*x)/(RAD*RAD*RAD) : 1.0/(d*d*d);
}

float asinhSafe(float a) { return (a < 0.0 ? -1.0 : 1.0)*log(abs(a) + sqrt(a*a + 1.0)); }

// The integrals of f and x f, up to x, for f = 1/h - K(h) with h^2 = d2 + x^2
vec2 sumNear(float x, float d2)
{
    float h = sqrt(d2 + x*x), e = d2/(RAD*RAD), y = sqr(x/RAD), z = e + y;
    return vec2(asinhSafe(x/sqrt(d2)) - x/RAD*(3.75 - 5.0*(e + y/3.0) + 2.25*(e*e + y*(e*2.0/3.0 + y/5.0))),
                h - RAD*z*(1.875 - 1.25*z + .375*z*z));
}

// The integral of (y + s b) (1/d^3 - Q(d)) with d^2 = d2 + s^2, up to s
float sumSpot(float s, float y, float b, float d2)
{
    float d = sqrt(d2 + s*s), i = 1.0/(RAD*RAD), e = d2*i, x = s*s*i, z = e + x;
    return y*s/(d2*d) - b/d - i/RAD*(y*s*(17.5 - 31.5*(e + x/3.0) + 15.0*(e*e + x*(e*2.0/3.0 + x/5.0))) + b*.5*RAD*RAD*z*(17.5 - 15.75*z + 5.0*z*z));
}

// What the fog scatters once more close to the laser and to its spot on the floor, as it comes to the camera: the integral of 1/h - K(h) over the ray,
// times what changes slowly, the angle of the beam and the fog. That is a line between points on the ray
vec3 connectGlow(sampler2D ch, Part p)
{
    vec3 col = vec3(0.0);
    vec2 T = clamp(inBox(p.ro, p.rd, LO, HI), p.T.x, p.T.y); // only where the grid has the rest of it
    if(!p.wet || p.w <= 0.0 || T.y <= T.x) return col;
    loop(k, KEEP(2 + FANS))
    {
        vec3 c;
        Beam b = getStrand(ch, k, c);
        if(b.p <= 0.0 || !b.wet) continue;
        float l = lengthOf(b), sum = 0.0, gap = 0.0, wide = 0.0;
        vec3 y = closest(b.o - p.ro, p.rd, b.d), e = b.o + l*b.d;
        if(k > 1)
        {
            // the distance to the next one, as one sees it and on the floor
            const int PER = SPECTRUM/FANS;
            vec3 f = getRayOfFan(ch, PER*(k - 2)).xyz, g = getRayOfFan(ch, PER*(k - 1)).xyz;
            gap = closest(b.o - p.ro, p.rd, f).x - closest(b.o - p.ro, p.rd, g).x;
            wide = b.o.y*distance(f/f.y, g/g.y);
        }
        float d2 = y.x*y.x + sqr(BEAM_RADIUS) + gap*gap/30.0;
        if(d2 < RAD*RAD)
        {
            float r = sqrt(RAD*RAD - d2), sn = 1.0/y.y, x0 = max(-r, (T.x - y.z)*sn), x1 = min(r, (T.y - y.z)*sn), z0 = dot(p.ro + y.z*p.rd - b.o, b.d), cs = dot(p.rd, b.d), lastA = 0.0, lastx = 0.0;
            vec2 last = vec2(0.0);
            float u0 = sign(x0)*sqrt(abs(x0)), u1 = sign(x1)*sqrt(abs(x1)); // closer together near the beam
            const int n = 4;
            if(x1 > x0 + 1e-5) range(i, 0, n)
            {
                float u = mix(u0, u1, float(i)/float(n)), x = u*abs(u), h = sqrt(d2 + x*x), t = y.z + x*y.y, z = z0 + cs*x*y.y;
                float A = (atan((l - z)/h) + atan(z/h))*exp(-FOG*(clamp(z, 0.0, l) + 1.6*h))*through(p, t)*inGrid(p.ro + t*p.rd);
                vec2 v = sumNear(x, d2);
                float a = (A - lastA)/(x - lastx);
                if(i > 0) sum += (A - a*x)*(v.x - last.x) + a*(v.y - last.y);
                lastA = A; lastx = x; last = v;
            }
            sum *= y.y*FOG*ALBEDO/(4.0*PI);
        }
        if(b.d.y < 0.0)
        {
            vec3 u = p.ro - e;
            float t = -dot(u, p.rd), h = u.y + t*p.rd.y;
            d2 = dot(u, u) - t*t + sqr(BEAM_RADIUS) + wide*wide/30.0;
            float r = sqrt(max(RAD*RAD - d2, 0.0)), x0 = max(-r, T.x - t), x1 = min(r, T.y - t), lastx = x0, last = sumSpot(x0, h, p.rd.y, d2);
            if(d2 < RAD*RAD && x1 > x0) range(i, 1, 3)
            {
                float x = mix(x0, x1, float(i)/3.0), v = sumSpot(x, h, p.rd.y, d2);
                sum += FLOOR/PI*inGrid(e)*exp(-FOG*(l + sqrt(d2 + .25*sqr(x + lastx))))*(v - last)*through(p, t + .5*(x + lastx));
                lastx = x; last = v;
            }
        }
        col += c*sum;
    }
    return p.w*FOG*ALBEDO/(4.0*PI)*col;
}

// And what falls from the fog around the laser on the floor at x
vec3 glowOnFloor(sampler2D ch, vec3 x)
{
    vec3 col = vec3(0.0);
    loop(k, KEEP(2 + FANS))
    {
        vec3 c;
        Beam b = getStrand(ch, k, c);
        if(b.p <= 0.0 || !b.wet || b.d.y >= 0.0) continue;
        float l = lengthOf(b);
        vec3 v = b.o + l*b.d - x;
        float s = dot(v, b.d), h = sqrt(max(dot(v, v) - s*s, 0.0) + sqr(BEAM_RADIUS));
        if(h < RAD) col += inGrid(x)*c*FOG*ALBEDO/(4.0*PI)*exp(-FOG*(l + h))*-b.d.y*(length(v) + s)/h*(1.0/h - K(h));
    }
    return col;
}

// Light that comes from a beam to the camera, in closed form: a gaussian across it, focused by the waves
vec3 connectBeam(sampler2D ch, Beam b, bool fan, bool first, Part p, float pixel, int steps)
{
    if(b.p <= 0.0 || b.wet != p.wet || p.w <= 0.0) return vec3(0.0);
    
    // where the two lines are closest
    vec3 x = b.o - p.ro, n = cross(p.rd, b.d);
    float sn = max(length(n), 1e-4), c = dot(p.rd, b.d), t = (dot(x, p.rd) - c*dot(x, b.d))/(sn*sn), s = clamp(t*c - dot(x, b.d), 0.0, 30.0);
    n /= sn;
    
    // how wide it is there: nn towards the ray of the camera, uu along it
    vec3 u = cross(b.d, n), a1 = b.a1 + s*b.b1, a2 = b.a2 + s*b.b2;
    vec2 N = vec2(dot(a1, n), dot(a2, n)), U = vec2(dot(a1, u), dot(a2, u));
    float w = sqr(.4*pixel*clamp(t, p.T.x, p.T.y)) + 1e-8, nn = dot(N, N) + w, uu = dot(U, U) + w, nu = dot(N, U), r = sqrt(nn), h = dot(x, n);
    
    // the gaussian along the ray, for the part of it that is in this medium
    float l = sqrt(max(uu - nu*nu/nn, 1e-8)), lean = nu/nn;
    vec3 col = vec3(0.0);
    if(fan)
    {
        vec4 f = getRayOfFan(ch, 0), g = getRayOfFan(ch, SPECTRUM);
        vec3 y0 = closest(x, p.rd, f.xyz), y1 = closest(x, p.rd, g.xyz);
        if(min(y0.x, y1.x) > 5.0*r || max(y0.x, y1.x) < -5.0*r) return col;
        loop(i, steps)
        {
            g = getRayOfFan(ch, i + 1);
            y1 = closest(x, p.rd, g.xyz);
            // every wavelength ends at its own depth: the one between the two that is closest to the ray says where
            float e = y1.x - y0.x;
            vec3 y = mix(y0, y1, abs(e) < 1e-7 ? .5 : clamp(-y0.x/e, 0.0, 1.0));
            vec2 k = ((p.T - y.z)/y.y + y.x*lean)/l;
            col += min(f.w, g.w)*fanColor(i)*gaussMean(y0.x/r, y1.x/r)*(cdf(k.y) - cdf(k.x))*y.y;
            y0 = y1;
            f = g;
        }
        col /= r;
    }
    else
    {
        if(abs(h) > 5.0*r) return col;
        vec2 k = ((p.T - t)*sn + h*lean)/l;
        col = vec3(gauss(h/r)*(cdf(k.y) - cdf(k.x))/(r*sn));
    }
    if(first) col *= cdf((t*c - dot(x, b.d))/r);
    
    vec3 y = b.o + s*b.d;
    float dense = b.wet ? FOG : mist(y.y), depth = b.wet ? FOG*s : mistDepth(b.o, b.d, s);
    return b.p*p.w*ALBEDO/(4.0*PI)*dense*exp(-depth)*through(p, clamp(t, p.T.x, p.T.y))*col;
}

// Light of a beam on the floor at x, w = size of the pixel
vec3 beamOnFloor(sampler2D ch, Beam b, bool fan, vec2 x, vec2 w, int steps)
{
    if(b.p <= 0.0 || !b.wet || b.d.y > -.02) return vec3(0.0);
    float s = -b.o.y/b.d.y;
    
    // the gaussian on the floor, and what makes it round with a radius of 1
    vec3 a1 = b.a1 + s*b.b1, a2 = b.a2 + s*b.b2;
    vec2 k = b.d.xz/b.d.y, g1 = a1.xz - k*a1.y, g2 = a2.xz - k*a2.y;
    float A = g1.x*g1.x + g2.x*g2.x + .16*w.x*w.x + 1e-8, B = g1.x*g1.y + g2.x*g2.y, C = g1.y*g1.y + g2.y*g2.y + .16*w.y*w.y + 1e-8, l0 = sqrt(A), l1 = B/l0, l2 = sqrt(max(C - l1*l1, 1e-10));
    mat2 round1 = mat2(1.0/l0, -l1/(l0*l2), 0.0, 1.0/l2);
    
    vec3 col = vec3(0.0);
    x -= b.o.xz;
    if(fan)
    {
        vec4 f = getRayOfFan(ch, 0), g = getRayOfFan(ch, SPECTRUM);
        vec2 y0 = round1*(x + b.o.y/f.y*f.xz), y1 = round1*(x + b.o.y/g.y*g.xz), e = y1 - y0;
        if(length(y0 + clamp(-dot(y0, e)/max(dot(e, e), 1e-9), 0.0, 1.0)*e) > 6.0) return col;
        loop(i, steps)
        {
            g = getRayOfFan(ch, i + 1);
            y1 = round1*(x + b.o.y/g.y*g.xz);
            e = y1 - y0;
            float l = length(e);
            e = l < 1e-4 ? vec2(1, 0) : e/l;
            col += min(f.w, g.w)*fanColor(i)*gauss(cross2d(e, y0))*gaussMean(dot(y0, e), dot(y0, e) + l);
            y0 = y1;
            f = g;
        }
    }
    else
    {
        x = round1*(x - s*b.d.xz);
        col = vec3(gauss(x.x)*gauss(x.y));
    }
    return b.p*exp(-FOG*s)*col/(l0*l2);
}
