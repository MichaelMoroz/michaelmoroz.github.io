//light along the camera ray, and along the refracted and reflected one

vec3 ACESFilm(vec3 x)
{
    float a = 2.51;
    float b = 0.03;
    float c = 2.43;
    float d = 0.59;
    float e = 0.14;
    return (x*(a*x+b))/(x*(c*x+d)+e);
}

vec3 HDRmapping(vec3 color, float exposure)
{
	// Exposure tone mapping
    vec3 mapped = ACESFilm(color * exposure);
    // Gamma correction 
    return pow(mapped, vec3(1.0 / 2.2));
}

float IGN(vec2 p)
{
    return fract(52.9829189f * fract(0.06711056f*p.x + 0.00583715f*p.y));  
}

//part of a camera ray, from mint to maxt. The light is blurred by w + pix*t
struct Ray
{
    vec3 ro;
    vec3 rd;
    float mint;
    float maxt;
    float w;
    float pix;
    bool inWater;
};

// ############ analytic ############

//average of the sign of x between a and b, with a blur of the size w
vec2 BlurredSign(vec2 a, vec2 b, float w)
{
    vec2 da = sqrt(a*a + w*w), db = sqrt(b*b + w*w);
    return (a + b)/(da + db)*(1.0 + 0.5*w*w/(da*db));
}

//Seen from the camera ray, a light ray is a point: X = how far it passes the camera ray, t = where
//The amount of light at each X is a trapezoid, and this is its height at X = 0, blurred by w
float Trapezoid(vec4 X, float w)
{
    //sorted corners, x and z are opposite, y and w too
    vec2 a = min(X.xy, X.zw), b = max(X.xy, X.zw);
    vec2 m = vec2(max(a.x, a.y), min(b.x, b.y));
    X = vec4(min(a.x, a.y), min(m.x, m.y), max(m.x, m.y), max(b.x, b.y));
    vec2 side = BlurredSign(X.xz, X.yw, w);
    return (side.y - side.x)/(X.z + X.w - X.x - X.y + 1e-7);
}

//The light rays that hit the camera ray are on the line X = 0. This is how much of it is between mint and maxt
float LinePart(vec4 X, vec4 t, float mint, float maxt)
{
    //where the edges cross it
    vec4 k = X/(X - X.yzwx + 1e-12), tk = mix(t, t.yzwx, k);
    bvec4 hit = equal(k, clamp(k, 0.0, 1.0));
    float t0 = minv(mix(vec4(1e6), tk, hit)), t1 = maxv(mix(vec4(-1e6), tk, hit));
    
    //only the blur hits it
    if(t0 >= t1) return avg(t) > mint && avg(t) < maxt ? 1.0 : 0.0;
    return max(min(t1, maxt) - max(t0, mint), 0.0)/(t1 - t0);
}

//where the camera ray goes through it, from 0 = the side with the rays a and d, to 1 = b and c
float LineSide(vec4 X)
{
    float dx = X.y + X.z - X.x - X.w, dy = X.z + X.w - X.x - X.y;
    return clamp(0.5 - 2.0*avg(X)*dx/(dx*dx + dy*dy + 1e-12), 0.0, 1.0);
}

//The middle of a light volume as seen from the camera ray: ro = where it goes through the surface, rd = how much it moves aside per metre
//of depth. Returns how fast it passes the camera ray, and td = the closest point. If they are parallel that's the middle of the ray
vec2 ClosestPoint(vec2 ro, vec2 rd, Ray ray, out float td)
{
    vec2 x = ro + (WATER_LEVEL - ray.ro.y)*rd - ray.ro.xz, dx = -ray.rd.y*rd - ray.rd.xz;
    float mid = 0.5*(ray.mint + ray.maxt), len = ray.maxt - ray.mint;
    td = clamp(mid - dot(x + mid*dx, dx)/(dot(dx, dx) + sqr(0.04/len)), ray.mint, ray.maxt);
    return dx;
}

//integral of a light volume along the camera ray, if all of its light is 1. dx and td = ClosestPoint
//tail = how many times its size the blur is still visible, side = LineSide
float AnalyticVolume(LightVolume v, Ray ray, vec2 dx, float td, float tail, out float side)
{
    //the 4 light rays at this depth, X = beside the camera ray, t = along it
    vec3 p = ray.ro + td*ray.rd;
    vec4 x = v.x + (WATER_LEVEL - p.y)*v.dx - p.x, y = v.y + (WATER_LEVEL - p.y)*v.dy - p.z;
    float k = inversesqrt(dot(dx, dx) + 1e-8), w = ray.w + ray.pix*td;
    dx *= k;
    vec4 X = x*dx.y - y*dx.x;
    side = LineSide(X);
    if(minv(X) > tail*w || maxv(X) < -tail*w) return 0.0; //too far away
    
    vec4 t = td - k*(x*dx.x + y*dx.y);
    return Trapezoid(X, w)*LinePart(X, t, ray.mint, ray.maxt)*k;
}

//light of a light volume, only the part that is too sharp for the voxel. fog = at both ends of the ray
vec3 AnalyticLight(ivec2 id, Ray ray, vec2 fog)
{
    //most of them don't hit the camera ray, for these it's enough to test a circle around the light volume
    vec3 mid = getMiddle(ch1, id);
    vec2 ro = VOLUME_SIZE*(vec2(id) + 0.5) - LIGHT_SIZE;
    float td, side;
    vec2 dx = ClosestPoint(ro, mid.xy, ray, td);
    float depth = WATER_LEVEL - ray.ro.y - td*ray.rd.y;
    vec2 x = ro + depth*mid.xy - ray.ro.xz - td*ray.rd.xz;
    float r = mix(0.71*VOLUME_SIZE, mid.z, depth/WATER_LEVEL) + 3.0*(ray.w + ray.pix*td);
    if(dot(x, x) > r*r) return vec3(0.0);
    
    float light = AnalyticVolume(getVolume(ch1, id), ray, dx, td, 3.0, side);
    if(light == 0.0) return vec3(0.0);
    light *= sqr(VOLUME_SIZE)*getSharpness(ch1, id, depth/BEAM_VOXEL.z)*mix(fog.x, fog.y, (td - ray.mint)/(ray.maxt - ray.mint));
    return light*LightInWater(ro.x + (side - 0.5)*VOLUME_SIZE, depth);
}

//how much of a blurred point at 0 is in a triangle, also a sum over the edges. x = that, y = area*2
vec2 PointInTriangle(vec3 x, vec3 y, float w)
{
    vec3 dx = x.yzx - x, dy = y.yzx - y;
    vec3 len = sqrt(dx*dx + dy*dy) + 1e-9;
    
    //distance to the edge, and both ends along it
    vec3 h = (x*dy - y*dx)/len;
    vec3 a = (x*dx + y*dy)/len, b = a + len;
    vec3 q2 = h*h + w*w, q = sqrt(q2), k = 0.5*w*w/q2;
    vec3 angle = (1.0 + k)*(atan(b/q) - atan(a/q))/q + k*(b/(b*b + q2) - a/(a*a + q2));
    return abs(vec2(dot(h, angle)/(2.0*PI), dx.x*dy.y - dy.x*dx.y));
}

//light volume at a point on the floor, dir = direction of the camera ray, w = size of the pixel along dir and beside it
//side.xy = where the point is in it, from the ray a = (0, 0) to c = (1, 1), z = its area
float AnalyticPoint(LightVolume v, vec3 p, vec2 dir, vec2 w, out vec3 side)
{
    vec4 x = v.x + (WATER_LEVEL - p.y)*v.dx - p.x, y = v.y + (WATER_LEVEL - p.y)*v.dy - p.z;
    
    //rotated and squeezed along dir, so that the pixel is round
    float k = w.y/w.x;
    vec4 X = k*(x*dir.x + y*dir.y), Y = y*dir.x - x*dir.y;
    side = vec3(0.5, 0.5, 0.0);
    float r = 4.0*w.y;
    if(minv(X) > r || maxv(X) < -r || minv(Y) > r || maxv(Y) < -r) return 0.0;
    vec2 dx = vec2(X.y + X.z - X.x - X.w, Y.y + Y.z - Y.x - Y.w);
    vec2 dy = vec2(X.z + X.w - X.x - X.y, Y.z + Y.w - Y.x - Y.y);
    float area = dx.x*dy.y - dx.y*dy.x;
    vec2 mid = vec2(avg(X), avg(Y));
    side.xy = clamp(0.5 - 2.0*vec2(mid.x*dy.y - mid.y*dy.x, mid.y*dx.x - mid.x*dx.y)/(area + 1e-12), 0.0, 1.0);
    side.z = 0.25*area/k;
    vec2 light = PointInTriangle(X.xyz, Y.xyz, w.y) + PointInTriangle(X.xzw, Y.xzw, w.y);
    return 2.0*k*light.x/(light.y + 1e-12);
}

//brightness at a point of a part on the floor, on average it is 1. side = from AnalyticPoint
//At a corner it only depends on the light around the ray there, so there is no step to the next part
float Brightness(vec4 corners, vec3 side)
{
    //1/area, but not infinite at the folds
    float area = side.z/sqr(VOLUME_SIZE/float(PARTS));
    vec4 light = 1.1*area*corners/(corners*corners + 0.1*area*area + 1e-9);
    vec2 x = mix(light.xw, light.yz, side.x);
    return max(1.0 + mix(x.x, x.y, side.y) - avg(light), 0.0);
}

//all light volumes that hit the floor there, each one split into PARTS x PARTS
vec3 AnalyticFloor(vec3 p, vec2 dir, vec2 w)
{
    vec3 col = vec3(0.0), v = floor(toBeams(p) + 0.5);
    if(max(abs(p.x), abs(p.z)) > LIGHT_SIZE + REACH) return col;
    ivec4 list;
    loop(i, 8*floorListSize)
    {
        if((i & 7) == 0) list = getList(ch2, vec3(v.xy, beams3d.z), i >> 3);
        int n = list.x & 4095;
        if(n == NO_VOLUME) break;
        list = ivec4(list.yzw, list.x >> 12);
        
        ivec2 id = getNumber(n);
        vec4 bounds = getBounds(ch1, id, WATER_LEVEL);
        float r = 2.0*w.x;
        if(any(lessThan(p.xz + r, bounds.xy)) || any(greaterThan(p.xz - r, bounds.zw))) continue;
        float light = 0.0, x = 0.0;
        vec3 side;
        loop(j, PARTS) loop(k, PARTS)
        {
            LightVolume v = getPart(ch1, id, ivec2(j, k));
            float part = AnalyticPoint(v, p, dir, w, side);
            if(part == 0.0) continue;
            part *= Brightness(LOAD(ch1, PARTS*id + ivec2(AREA_COLUMN + j, k)), side);
            light += part;
            x += part*(float(j) + side.x);
        }
        if(light == 0.0) continue;
        x = VOLUME_SIZE*(float(id.x) + x/(light*float(PARTS))) - LIGHT_SIZE;
        col += light*LightInWater(x, WATER_LEVEL);
    }
    return sqr(VOLUME_SIZE/float(PARTS))*col;
}

// ############ laser ############

LightVolume getLaser(int i)
{
    return LightVolume(LOAD(ch1, vec2(i, LASER_ROW)), LOAD(ch1, vec2(i, LASER_ROW + 1)), LOAD(ch1, vec2(i, LASER_ROW + 2)), LOAD(ch1, vec2(i, LASER_ROW + 3)));
}

//distance between two lines, where that is on the first one, sine of the angle between them
vec3 getClosestPointPair(vec3 r0, vec3 rd1, vec3 r1, vec3 rd2)
{
    vec3 delta3 = r0 - r1, n = cross(rd1, rd2);
    float d1d2 = dot(rd1, rd2);
    float d1de = dot(rd1, delta3);
    float d2de = dot(rd2, delta3);
    float k = max(length(n), 1e-4);
    return vec3(abs(dot(delta3, n))/k, (d1d2*d2de - d1de)/(k*k), k);
}

//angle of the beam as seen from a point next to it, s = closest point on the beam
float BeamAngle(Beam b, float s, float h)
{
    return max(atan(getLength(b) - s, h) + atan(s, h), 0.0);
}

//1/h - K(h) around the beam
float AnalyticGlow(Beam b, Ray ray, vec3 c)
{
    float d2 = c.x*c.x + sqr(BEAM_RADIUS);
    if(d2 > sqr(GLOW_RAD)) return 0.0;
    
    //part of the ray that is closer than GLOW_RAD
    float x = sqrt(sqr(GLOW_RAD) - d2);
    float x0 = clamp((ray.mint - c.y)*c.z, -x, x);
    float x1 = clamp((ray.maxt - c.y)*c.z, -x, x);
    
    //the rest changes slowly, so it is taken at the closest point of the ray
    //for a parallel ray that is in the middle, like in AnalyticVolume
    float mid = 0.5*(ray.mint + ray.maxt), len = ray.maxt - ray.mint;
    float t = mix(mid, c.y, sqr(c.z)/(sqr(c.z) + sqr(GLOW_RAD/len)));
    vec3 p = ray.ro + clamp(t, ray.mint, ray.maxt)*ray.rd - b.ro;
    float s = dot(p, b.rd), h = distance(p, s*b.rd) + BEAM_RADIUS;
    float light = FOG*PHASE*BeamAngle(b, s, h)*Absorption(max(s, 0.0) + h, true);
    return light*(IntegralGlow(x1, d2) - IntegralGlow(x0, d2))/c.z;
}

//glow around the spot of the beam on the floor
float AnalyticSpot(Beam b, Ray ray)
{
    float len = getLength(b);
    vec3 p = ray.ro - b.ro - len*b.rd;
    float t = clamp(-dot(p, ray.rd), ray.mint, ray.maxt);
    return FLOOR/PI*SpotLight(p, ray.rd, ray.mint, ray.maxt, false)*Absorption(len + length(p + t*ray.rd), true);
}

//light of the laser along the whole camera ray, before the fog scatters it
//0 = the beam, or the refracted ones with all colors, 1 = the beam reflected at the surface, 2 = the glow around them and their spots on the floor
struct LaserLight
{
    mat3 light;
    vec3 middle; //where it is
    vec3 scale;  //1/how far it reaches along the camera ray
};

void AddLight(inout LaserLight l, int i, vec3 light, float middle, float scale)
{
    float weight = sum(light);
    l.light[i] += light;
    l.middle[i] += weight*middle;
    l.scale[i] += weight*scale;
}

//how much of it is before t, from -1 to 1
vec3 LaserBefore(LaserLight l, float t)
{
    vec3 x = (t - l.middle)*l.scale;
    return x*inversesqrt(1.0 + x*x);
}

LaserLight LaserAlongRay(Ray ray)
{
    LaserLight l = LaserLight(mat3(0.0), vec3(0.0), vec3(0.0));
    loop(i, GLOWS)
    {
        Beam b = getBeam(ch1, LASERS + i);
        if(b.inWater != ray.inWater || b.light == vec3(0.0)) continue;
        
        //glow
        vec3 c = getClosestPointPair(ray.ro, ray.rd, b.ro, b.rd);
        if(ray.inWater)
        {
            AddLight(l, 2, b.light*AnalyticGlow(b, ray, c), c.y, c.z*inversesqrt(GLOW_RAD*(c.x + BEAM_RADIUS)));
            vec3 spot = b.ro + getLength(b)*b.rd - ray.ro;
            float t = dot(spot, ray.rd);
            if(b.rd.y < 0.0) AddLight(l, 2, b.light*AnalyticSpot(b, ray), t, 1.0/distance(spot, t*ray.rd));
        }
        
        //light volumes, 4 colors have the same glow
        if(length(vec2(c.x, (clamp(c.y, ray.mint, ray.maxt) - c.y)*c.z)) > 0.2) continue;
        int first = i < 2 ? i : 4*i - 6, last = i < 2 ? i : 4*i - 3;
        range(j, first, last)
        {
            LightVolume v = getLaser(j);
            Beam b = getBeam(ch1, j);
            Ray blurred = ray;
            blurred.w += 0.5*BEAM_RADIUS;
            float td, side;
            vec2 dx = ClosestPoint(vec2(avg(v.x), avg(v.y)), vec2(avg(v.dx), avg(v.dy)), blurred, td);
            float light = AnalyticVolume(v, blurred, dx, td, 16.0, side), s = dot(ray.ro + td*ray.rd - b.ro, b.rd);
            if(s < -0.02) continue; //behind the laser
            AddLight(l, i == 1 ? 1 : 0, light*Absorption(max(s, 0.0), ray.inWater)/abs(b.rd.y)*b.light, td, c.z/BEAM_RADIUS);
        }
    }
    vec3 weight = vec3(sum(l.light[0]), sum(l.light[1]), sum(l.light[2])) + 1e-9;
    l.middle = clamp(l.middle/weight, ray.mint, ray.maxt);
    l.scale = l.scale/weight + 1e-3;
    
    //the camera ray only has a part of it
    vec3 all = LaserBefore(l, ray.maxt) - LaserBefore(l, ray.mint) + 1e-9;
    l.light = mat3(l.light[0]/all.x, l.light[1]/all.y, l.light[2]/all.z);
    return l;
}

// ############ both ############

//light in the fog. In each voxel along the ray it is the laser, the smooth light, and all light volumes in the list of this voxel
//w = how much of the light behind the fog is still visible
vec4 IntegrateRay(Ray ray)
{
    vec3 box = 0.5*grid3d.xzy*VOXEL_SIZE;
    vec2 td = iBox(ray.ro - vec3(0, box.y, 0), ray.rd, box);
    float mint = max(td.x, ray.mint), maxt = min(td.y, ray.maxt);
    if(mint >= maxt) return vec4(vec3(0.0), Absorption(ray.maxt - ray.mint, ray.inWater));
    
    LaserLight laser = LaserAlongRay(ray);
    vec3 col = vec3(0.0);
    float absorption = Absorption(mint - ray.mint, ray.inWater), density = FogDensity(ray.ro + mint*ray.rd, ray.inWater);
    Ray part = ray; //the part of the ray in this voxel
    part.maxt = mint;
    loop(i, 1024)
    {
        //next voxel. Around the beam list grid they are bigger
        part.mint = part.maxt;
        if(part.mint >= maxt) break;
        vec3 p = toBeams(ray.ro + (part.mint + 1e-4)*ray.rd) + 0.5, dx = vec3(ray.rd.xz, -ray.rd.y)/BEAM_VOXEL + 1e-6;
        bool inBeams = ray.inWater && min(p.x, p.y) > 0.0 && max(p.x, p.y) < beams3d.x;
        vec3 size = inBeams ? vec3(1.0) : vec3(4.0, 4.0, 1.0);
        vec3 next = ((floor(p/size) + step(0.0, dx))*size - p)/dx;
        part.maxt = min(part.mint + 1e-4 + min(min(next.x, next.y), next.z), maxt);
        float len = part.maxt - part.mint;
        
        //how much light the fog scatters to the camera, at both ends of the voxel
        vec2 fog = vec2(density*absorption);
        float last = density;
        density = FogDensity(ray.ro + part.maxt*ray.rd, ray.inWater);
        if(ray.inWater) absorption *= exp(-0.5*(last + density)*len);
        fog.y = density*absorption;
        
        //laser
        vec3 amount = LaserBefore(laser, part.maxt) - LaserBefore(laser, part.mint);
        col += laser.light*(amount*mix(fog.xxx, fog.yyy, clamp((laser.middle - part.mint)/len, 0.0, 1.0)));
        
        //ray-voxel
        vec3 mid = ray.ro + 0.5*(part.mint + part.maxt)*ray.rd;
        if(!inBeams)
        {
            vec3 light = GridLight(ch3, mid, ray.inWater);
            if(!ray.inWater) light += LightAbove(mid, BEAM_VOXEL.x);
            col += 0.5*(fog.x + fog.y)*len*light;
            continue;
        }
        vec4 light = VoxelLight(ch2, toBeams(mid));
        col += 0.5*(fog.x + fog.y)*len*light.xyz;
        if(light.w < 0.0) continue;
        
        //ray-ray
        vec3 voxel = clamp(floor(p), vec3(0.0), beams3d - 1.0);
        loop(j, listSize)
        {
            ivec4 list = getList(ch2, voxel, j);
            loop(k, 8)
            {
                int n = list.x & 4095;
                if(n == NO_VOLUME) break;
                col += AnalyticLight(getNumber(n), part, fog);
                list = ivec4(list.yzw, list.x >> 12);
            }
            if((list.x & 4095) == NO_VOLUME) break;
        }
    }
    return vec4(col, absorption);
}

//light on the floor, w = size of the pixel
vec3 FloorLight(vec3 p, vec3 rd, float pix)
{
    vec2 dir = normalize(rd.xz + 1e-6);
    vec2 w = vec2(min(pix/max(-rd.y, 0.05), 0.75*VOLUME_SIZE/float(PARTS)), pix);
    vec3 col = GridFloor(ch3, p) + AnalyticFloor(p, dir, w);
    
    //the spot of the laser, and the light that the fog scatters from the beam to the floor
    w = sqrt(w*w + sqr(0.5*BEAM_RADIUS));
    loop(i, GLOWS)
    {
        Beam b = getBeam(ch1, LASERS + i);
        if(!b.inWater || b.rd.y >= 0.0) continue;
        float len = getLength(b), r = distance(p, b.ro + len*b.rd);
        col += b.light*FOG*PHASE*SpotLight(b.ro - p, b.rd, 0.0, len, false)*Absorption(len + r, true);
        if(r > 0.1) continue;
        loop(j, COLORS/4)
        {
            if(i < 2 && j > 0) break;
            int n = i < 2 ? i : 4*i - 6 + j;
            vec3 side;
            col += getBeam(ch1, n).light*AnalyticPoint(getLaser(n), p, dir, w, side)*Absorption(len, true);
        }
    }
    return col;
}

//w = how much of the light behind the fog is still visible
vec4 TraceRay(Ray ray)
{
    vec4 col = IntegrateRay(ray);
    col.xyz *= PHASE;
    
    if(ray.inWater && ray.rd.y < 0.0)
    {
        vec3 p = ray.ro + ray.maxt*ray.rd;
        col.xyz += FLOOR/PI*FloorLight(p, ray.rd, ray.pix*ray.maxt)*col.w;
    }
    return col;
}

void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    InitGrid(R);
    vec3 col = vec3(0.0);
    float absorption = 1.0;
    
    //0 = camera ray up to the surface or the floor, 1 = refracted there, 2 = reflected
    //They don't share anything, because the GPU is slow if it has to keep too many numbers in the loop over the voxels
    loop(i, 3 + min(iFrame, 0)) //no unrolling
    {
        vec3 ro, rd;
        getRay(ch0, (fragCoord - 0.5*R)/iResolution.y, ro, rd);
        float pix = 0.7*FOV/iResolution.y, td = (WATER_LEVEL - ro.y)/rd.y, k = 1.0;
        bool hit = td > 0.0 && td < MAX_DIST;
        if(i > 0 && !hit) break;
        
        //the camera can be under the floor, then the ray starts at the floor
        float floorDist = -ro.y/rd.y, end = hit ? td : rd.y < 0.0 ? min(floorDist, MAX_DIST) : MAX_DIST;
        Ray ray = Ray(ro, rd, ro.y < 0.0 ? floorDist : 0.0, end, 1e-5, pix, ro.y < WATER_LEVEL);
        if(i > 0)
        {
            //the surface itself is flat, only its normals come from the waves
            vec3 p = ro + td*rd, wave = ro + iWater(ch0, ro, rd, td)*rd, refl, refr;
            p.y = WATER_LEVEL; //without rounding error
            float kS = HitWater(ch0, wave.xz, rd, WATER_IOR, refl, refr);
            k = i == 1 ? 1.0 - kS : kS;
            rd = i == 1 ? refr : refl;
            bool down = rd.y < 0.0;
            ray = Ray(p - td*rd, rd, td, down ? td - WATER_LEVEL/rd.y : MAX_DIST, 1e-5, pix, down);
        }
        if(k < 0.002 || ray.mint >= ray.maxt) continue;
        vec4 light = TraceRay(ray);
        col += k*absorption*light.xyz;
        if(i == 0) absorption = light.w;
    }
    col = max(col, 0.0); //rounding errors
    fragColor = vec4(HDRmapping(col, EXPOSURE) + (IGN(fragCoord) - 0.5)/255.0, 1.0); //half a step of 8 bits against banding
}
