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

//integral of a light volume along the camera ray, if all of its light is 1
//tail = how many times its size the blur is still visible, td = distance to it, side = LineSide
float AnalyticVolume(LightVolume v, Ray ray, float tail, out float td, out float side)
{
    //position and velocity of the light rays relative to the camera ray
    float depth = WATER_LEVEL - ray.ro.y;
    mat4 rays = transpose(mat4(v.a, v.b, v.c, v.d));
    vec4 x = rays[0] + depth*rays[2] - ray.ro.x, dx = -ray.rd.y*rays[2] - ray.rd.x;
    vec4 y = rays[1] + depth*rays[3] - ray.ro.z, dy = -ray.rd.y*rays[3] - ray.rd.z;
    vec2 avgv = vec2(avg(dx), avg(dy));
    float v2 = dot(avgv, avgv) + 1e-8;
    
    //closest point, if the light volume is parallel to the camera ray it is in the middle
    float mid = 0.5*(ray.mint + ray.maxt), len = ray.maxt - ray.mint;
    td = mid - dot(vec2(avg(x), avg(y)) + mid*avgv, avgv)/(v2 + sqr(0.04/len));
    td = clamp(td, ray.mint, ray.maxt);
    x += td*dx;
    y += td*dy;
    
    //too far away
    vec4 X = (x*avgv.y - y*avgv.x)/sqrt(v2);
    float w = ray.w + ray.pix*td;
    if(minv(X) > tail*w || maxv(X) < -tail*w) return 0.0;
    
    side = LineSide(X);
    vec4 t = td - (x*avgv.x + y*avgv.y)/v2;
    return Trapezoid(X, w)*LinePart(X, t, ray.mint, ray.maxt)/sqrt(v2);
}

//light of a light volume, only the part that is too sharp for the voxel
vec3 AnalyticLight(ivec2 id, Ray ray)
{
    LightVolume v = getVolume(ch1, id);
    float td, side;
    float light = AnalyticVolume(v, ray, 3.0, td, side);
    if(light == 0.0) return vec3(0.0);
    float depth = WATER_LEVEL - ray.ro.y - td*ray.rd.y;
    return sqr(VOLUME_SIZE)*light*getSharpness(ch1, id, depth/BEAM_VOXEL.z)*LightInWater(v.a.x + side*VOLUME_SIZE, depth);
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
//side = where the point is in it, from the ray a = (0, 0) to c = (1, 1)
float AnalyticPoint(LightVolume v, vec3 p, vec2 dir, vec2 w, out vec2 side)
{
    mat4 rays = transpose(mat4(v.a, v.b, v.c, v.d));
    vec4 x = rays[0] + (WATER_LEVEL - p.y)*rays[2] - p.x;
    vec4 y = rays[1] + (WATER_LEVEL - p.y)*rays[3] - p.z;
    
    //rotated and squeezed along dir, so that the pixel is round
    float k = w.y/w.x;
    vec4 X = k*(x*dir.x + y*dir.y), Y = y*dir.x - x*dir.y;
    side = vec2(0.5);
    float r = 4.0*w.y;
    if(minv(X) > r || maxv(X) < -r || minv(Y) > r || maxv(Y) < -r) return 0.0;
    vec2 dx = vec2(X.y + X.z - X.x - X.w, Y.y + Y.z - Y.x - Y.w);
    vec2 dy = vec2(X.z + X.w - X.x - X.y, Y.z + Y.w - Y.x - Y.y);
    float area = dx.x*dy.y - dx.y*dy.x;
    vec2 mid = vec2(avg(X), avg(Y));
    side = clamp(0.5 - 2.0*vec2(mid.x*dy.y - mid.y*dy.x, mid.y*dx.x - mid.x*dx.y)/(area + 1e-12), 0.0, 1.0);
    vec2 light = PointInTriangle(X.xyz, Y.xyz, w.y) + PointInTriangle(X.xzw, Y.xzw, w.y);
    return 2.0*k*light.x/(light.y + 1e-12);
}

//brightness at a point of a part on the floor, on average it is 1
//At a corner it only depends on the light around the ray there, so there is no step to the next part
float Brightness(LightVolume v, vec4 corners, vec2 side)
{
    vec2 ac = v.c.xy - v.a.xy + WATER_LEVEL*(v.c.zw - v.a.zw), bd = v.d.xy - v.b.xy + WATER_LEVEL*(v.d.zw - v.b.zw);
    float area = 0.5*(ac.x*bd.y - ac.y*bd.x)/sqr(VOLUME_SIZE/float(PARTS));
    
    //1/area, but not infinite at the folds
    vec4 light = 1.1*area*corners/(corners*corners + 0.1*area*area + 1e-9);
    vec2 x = mix(light.xw, light.yz, side.x);
    return max(1.0 + mix(x.x, x.y, side.y) - avg(light), 0.0);
}

//all light volumes that hit the floor there, each one split into PARTS x PARTS
vec3 AnalyticFloor(vec3 p, vec2 dir, vec2 w)
{
    vec3 col = vec3(0.0), v = floor(toBeams(p) + 0.5);
    if(max(abs(p.x), abs(p.z)) > LIGHT_SIZE + REACH) return col;
    vec4 list;
    ivec2 id;
    loop(i, 8*floorListSize)
    {
        if((i & 7) == 0) list = getList(ch2, vec3(v.xy, beams3d.z), i >> 3);
        if(!unpackList(list, i & 7, id)) break;
        
        vec4 bounds = getBounds(ch1, id, WATER_LEVEL);
        float r = 2.0*w.x;
        if(any(lessThan(p.xz + r, bounds.xy)) || any(greaterThan(p.xz - r, bounds.zw))) continue;
        float light = 0.0, x = 0.0;
        vec2 side;
        loop(j, PARTS*PARTS)
        {
            LightVolume v = getPart(ch1, id, j);
            float part = AnalyticPoint(v, p, dir, w, side);
            if(part == 0.0) continue;
            ivec2 i = PARTS*id + ivec2(j % PARTS, j/PARTS);
            part *= Brightness(v, LOAD(ch1, i + ivec2(AREA_COLUMN, 0)), side);
            light += part;
            x += part*(float(j % PARTS) + side.x);
        }
        if(light == 0.0) continue;
        x = VOLUME_SIZE*(float(id.x) + x/(light*float(PARTS))) - LIGHT_SIZE;
        col += light*LightInWater(x, WATER_LEVEL);
    }
    return sqr(VOLUME_SIZE/float(PARTS))*col;
}

//light in the fog. In each voxel along the ray it is the smooth light, and then all light volumes in the list of this voxel
//A voxel is too small for its fog to absorb much, so the density and the absorption are the same in all of it
vec3 IntegrateRay(Ray ray)
{
    vec3 box = 0.5*grid3d.xzy*VOXEL_SIZE;
    vec2 td = iBox(ray.ro - vec3(0, box.y, 0), ray.rd, box);
    float mint = max(td.x, ray.mint), maxt = min(td.y, ray.maxt);
    if(mint >= maxt) return vec3(0.0);
    
    vec3 ro = toBeams(ray.ro) + 0.5, rd = toBeams(ray.ro + ray.rd) + 0.5 - ro + 1e-6;
    VoxelRayProps props = CreateVoxelRayProps(rd);
    Ray part = ray; //the part of the ray in this voxel
    part.maxt = mint;
    
    vec3 col = vec3(0.0), voxel;
    vec4 list;
    ivec2 id;
    float fog;
    int n = 8*listSize; //where in the list
    loop(i, 4096)
    {
        //ray-ray
        if(n < 8*listSize)
        {
            if((n & 7) == 0) list = getList(ch2, voxel, n >> 3);
            if(unpackList(list, n & 7, id))
            {
                col += fog*AnalyticLight(id, part);
                n++;
                continue;
            }
        }
        
        //next voxel. Around the beam list grid they are bigger
        part.mint = part.maxt;
        if(part.mint >= maxt) break;
        vec3 p = ro + (part.mint + 1e-4)*rd;
        bool inBeams = ray.inWater && min(p.x, p.y) > 0.0 && max(p.x, p.y) < beams3d.x;
        vec3 size = inBeams ? vec3(1.0) : vec3(4.0, 4.0, 1.0);
        vec3 next = ((floor(p/size) + props.rayMask)*size - p)*props.rayInv;
        part.maxt = min(part.mint + 1e-4 + min(min(next.x, next.y), next.z), maxt);
        voxel = clamp(floor(p), vec3(0.0), beams3d - 1.0);
        
        //ray-voxel
        float t = 0.5*(part.mint + part.maxt);
        p = ray.ro + t*ray.rd;
        vec4 light = inBeams ? VoxelLight(ch2, toBeams(p)) : vec4(GridLight(ch3, p, ray.inWater), 0);
        if(!ray.inWater) light.xyz += LightAbove(p, BEAM_VOXEL.x);
        fog = FogDensity(p, ray.inWater)*Absorption(t - ray.mint, ray.inWater);
        col += fog*light.xyz*(part.maxt - part.mint);
        n = light.w > 0.0 ? 0 : 8*listSize;
    }
    return col;
}

LightVolume getLaser(int i)
{
    LightVolume v;
    v.a = LOAD(ch1, vec2(i, LASER_ROW));
    v.b = LOAD(ch1, vec2(i, LASER_ROW + 1));
    v.c = LOAD(ch1, vec2(i, LASER_ROW + 2));
    v.d = LOAD(ch1, vec2(i, LASER_ROW + 3));
    return v;
}

//light volume of the laser along the camera ray
vec3 LaserVolume(int i, Beam b, Ray ray)
{
    float td, side;
    ray.w += 0.5*BEAM_RADIUS;
    float light = AnalyticVolume(getLaser(i), ray, 16.0, td, side);
    vec3 p = ray.ro + td*ray.rd;
    float s = dot(p - b.ro, b.rd);
    if(light == 0.0 || s < -0.02) return vec3(0.0); //not visible, or behind the laser
    return b.light*light*Absorption(max(s, 0.0) + td - ray.mint, ray.inWater)*FogDensity(p, ray.inWater)/abs(b.rd.y);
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
    t = clamp(t, ray.mint, ray.maxt);
    vec3 p = ray.ro + t*ray.rd - b.ro;
    float s = dot(p, b.rd), h = distance(p, s*b.rd) + BEAM_RADIUS;
    float light = FOG*PHASE*BeamAngle(b, s, h)*Absorption(max(s, 0.0) + h + t - ray.mint, true);
    return light*(IntegralGlow(x1, d2) - IntegralGlow(x0, d2))/c.z;
}

//glow around the spot of the beam on the floor
float AnalyticSpot(Beam b, Ray ray)
{
    float len = getLength(b);
    vec3 p = ray.ro - b.ro - len*b.rd;
    float t = clamp(-dot(p, ray.rd), ray.mint, ray.maxt);
    float light = SpotLight(p, ray.rd, ray.mint, ray.maxt, false);
    return FLOOR/PI*light*Absorption(len + length(p + t*ray.rd) + t - ray.mint, true);
}

//laser in the fog, and the glow around it and its spot
vec3 AnalyticLaser(Ray ray)
{
    vec3 col = vec3(0.0);
    loop(i, LASERS + min(iFrame, 0)) //no unrolling
    {
        Beam b = getBeam(ch1, i);
        if(b.inWater != ray.inWater || b.light == vec3(0.0)) continue;
        vec3 c = getClosestPointPair(ray.ro, ray.rd, b.ro, b.rd);
        if(c.x < 0.2) col += LaserVolume(i, b, ray);
        if(ray.inWater) col += FOG*b.light*AnalyticGlow(b, ray, c);
        if(ray.inWater && b.rd.y < 0.0) col += FOG*b.light*AnalyticSpot(b, ray);
    }
    return col;
}

// ############ both ############

//light on the floor, w = size of the pixel
vec3 FloorLight(vec3 p, vec3 rd, float pix)
{
    vec2 dir = normalize(rd.xz + 1e-6);
    vec2 w = vec2(min(pix/max(-rd.y, 0.05), 0.25*VOLUME_SIZE), pix);
    vec3 col = GridFloor(ch3, p) + AnalyticFloor(p, dir, w);
    
    w = sqrt(w*w + sqr(0.5*BEAM_RADIUS));
    loop(i, LASERS + min(iFrame, 0))
    {
        Beam b = getBeam(ch1, i);
        if(!b.inWater || b.rd.y >= 0.0) continue;
        
        //the spot of the beam, and the light that the fog scatters from the beam to the floor
        float len = getLength(b), r = distance(p, b.ro + len*b.rd);
        float light = FOG*PHASE*SpotLight(b.ro - p, b.rd, 0.0, len, false)*Absorption(r, true);
        vec2 side;
        if(r < 0.1) light += AnalyticPoint(getLaser(i), p, dir, w, side);
        col += b.light*light*Absorption(len, true);
    }
    return col;
}

vec3 TraceRay(Ray ray)
{
    vec3 col = PHASE*(IntegrateRay(ray) + AnalyticLaser(ray));
    
    if(ray.inWater && ray.rd.y < 0.0)
    {
        vec3 p = ray.ro + ray.maxt*ray.rd;
        vec3 light = FloorLight(p, ray.rd, ray.pix*ray.maxt);
        col += FLOOR/PI*light*Absorption(ray.maxt - ray.mint, true);
    }
    return col;
}

void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    InitGrid(R);
    vec3 ro, rd;
    getRay(ch0, (fragCoord - 0.5*R)/iResolution.y, ro, rd);
    float pix = 0.7*FOV/iResolution.y;
    bool inWater = ro.y < WATER_LEVEL;
    
    //up to the surface, or to the floor
    float td = (WATER_LEVEL - ro.y)/rd.y;
    bool hit = td > 0.0 && td < MAX_DIST;
    float maxt = MAX_DIST;
    if(rd.y < 0.0) maxt = min(-ro.y/rd.y, MAX_DIST);
    if(hit) maxt = td;
    
    //the camera can be under the floor, then the ray starts at the floor
    float mint = ro.y < 0.0 ? -ro.y/rd.y : 0.0;
    vec3 col = vec3(0.0);
    if(mint < maxt) col = TraceRay(Ray(ro, rd, mint, maxt, 1e-5, pix, inWater));
    
    if(hit)
    {
        //the surface itself is flat, only its normals come from the waves
        vec3 p = ro + td*rd;
        p.y = WATER_LEVEL; //without rounding error
        vec3 wave = ro + iWater(ch0, ro, rd, td)*rd;
        vec3 refl, refr;
        float kS = HitWater(ch0, wave.xz, rd, WATER_IOR, refl, refr);
        float absorption = Absorption(td - mint, inWater);
        loop(i, 2)
        {
            vec3 rd2 = i == 0 ? refr : refl;
            float k = i == 0 ? 1.0 - kS : kS;
            if(k < 0.002) continue;
            bool down = rd2.y < 0.0;
            float maxt = down ? td - WATER_LEVEL/rd2.y : MAX_DIST;
            col += absorption*k*TraceRay(Ray(p - td*rd2, rd2, td, maxt, 1e-5, pix, down));
        }
    }
    col = max(col, 0.0); //rounding errors
    fragColor = vec4(HDRmapping(col, EXPOSURE) + (IGN(fragCoord) - 0.5)/255.0, 1.0); //half a step of 8 bits against banding
}
