//grid of the scattered light. Each frame adds one more bounce, no random numbers

#define DIRECTIONS 64
#define STEPS 12
#define RANGE 8.0

//light from above, without the waves
vec3 Light(vec3 p)
{
    if(max(abs(p.x), abs(p.z)) > LIGHT_SIZE) return vec3(0.0);
    return LightInWater(p.x, WATER_LEVEL - p.y);
}

//how much of a ray from below is reflected at the surface, for flat ones it's everything
float Reflected(float y)
{
    return mix(1.0, 0.04, smoothstep(0.62, 0.72, abs(y)));
}

//light that comes back along the ray
vec3 TraceRay(vec3 ro, vec3 rd)
{
    bool up = rd.y > 0.0, inWater = ro.y < WATER_LEVEL;
    if(up && !inWater) return vec3(0.0);
    
    //to the floor, for rays that go up in the mirror image above the surface
    float td = up ? (2.0*WATER_LEVEL - ro.y)/rd.y : -ro.y/rd.y;
    float maxt = min(td, RANGE), kS = up ? Reflected(rd.y) : 1.0;
    
    vec3 col = vec3(0.0);
    loop(i, STEPS)
    {
        //the steps get longer with the distance
        float x = (float(i) + 0.5)/float(STEPS), t = maxt*x*x, dt = 2.0*maxt*x/float(STEPS);
        vec3 p = ro + t*rd;
        bool mirror = p.y > WATER_LEVEL;
        if(mirror && !inWater) continue;
        if(mirror) p.y = 2.0*WATER_LEVEL - p.y;
        col += (mirror ? kS : 1.0)*dt*exp(-FOG*t)*FOG*PHASE*(Light(p) + GridLight(ch3, p, true));
    }
    if(td > RANGE) return col;
    vec3 p = vec3(ro.x + td*rd.x, 0.0, ro.z + td*rd.z);
    return col + kS*exp(-FOG*td)*FLOOR/PI*(Light(p) + GridFloor(ch3, p));
}

//light of the laser: the blurred glow around the beams, and the light from their spots on the floor
//if p is above the surface it's their mirror image
vec3 Glow(vec3 p, bool isFloor)
{
    vec3 col = vec3(0.0);
    bool mirror = p.y > WATER_LEVEL;
    loop(i, GLOWS)
    {
        Beam b = getBeam(ch1, LASERS + i);
        if(!b.inWater) continue;
        float s = dot(p - b.ro, b.rd), h = distance(p, b.ro + s*b.rd);
        float len = getLength(b);
        float a0 = atan(-s, h), a1 = atan(len - s, h);
        float light = isFloor ? abs(SpotLight(b.ro - p, b.rd, 0.0, len, true)) : (a1 - a0)*K(h);
        
        //seen from p the beam goes from angle a0 to a1. Each part of it has another way to p, and to the surface
        float n = (b.ro.y + s*b.rd.y - p.y)/max(h, 1e-3), kS = 0.0;
        loop(j, 4)
        {
            float a = mix(a0, a1, 0.25*(float(j) + 0.5));
            float way = max(s + h*(tan(a) + 1.0/cos(a)), 0.0);
            kS += 0.25*Absorption(way, true)*(mirror ? Reflected(cos(a)*n + sin(a)*b.rd.y) : 1.0);
        }
        light *= FOG*PHASE*kS;
        if(b.rd.y < 0.0) //its spot
        {
            vec3 dir = p - b.ro - len*b.rd;
            float r = length(dir);
            light += (mirror ? Reflected(dir.y/r) : 1.0)*FLOOR/PI*p.y/pow(r*r + sqr(VOXEL_SIZE), 1.5)*Absorption(len + r, true);
        }
        col += b.light*light;
    }
    return col;
}

void mainImage( out vec4 col, in vec2 p2d )
{
    InitGrid(R);
    col = vec4(0.0);
    vec3 p3d = dim3from2(floor(p2d), grid3d);
    if(p3d.x < 0.0 || p3d.z >= grid3d.z || iFrame < 2) return;
    
    vec3 p = fromGrid(p3d);
    bool isFloor = p3d.z == grid3d.z - 1.0;
    if(isFloor) p.y = 0.0;
    loop(i, DIRECTIONS)
    {
        //fibonacci sphere
        float y = 1.0 - (2.0*float(i) + 1.0)/float(DIRECTIONS), phi = 2.39996323*float(i);
        vec3 rd = vec3(sqrt(1.0 - y*y)*vec2(cos(phi), sin(phi)), y).xzy;
        col.xyz += 4.0*PI/float(DIRECTIONS)*TraceRay(p, rd)*(isFloor ? max(rd.y, 0.0) : 1.0);
    }
    if(p.y > WATER_LEVEL) return;
    
    //the beams, and their mirror image at the surface
    col.xyz += Glow(p, isFloor) + Glow(vec3(p.x, 2.0*WATER_LEVEL - p.y, p.z), isFloor);
}
