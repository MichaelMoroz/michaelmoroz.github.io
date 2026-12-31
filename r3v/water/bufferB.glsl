//light rays. xy = where it goes through the surface, zw = how much it moves aside per metre of depth
//4 of them are a light volume. Above them is a column for each one of the laser: 4 light rays, and the beam in the middle
//Beside them is how sharp the light volumes are at each layer of the beam list grid, their bounds on the floor, and the area
//that the light around the 4 rays of each part has on the floor

vec4 LightRay(vec3 p, vec3 rd)
{
    vec2 dir = -rd.xz/rd.y;
    return vec4(p.xz - (WATER_LEVEL - p.y)*dir, dir);
}

//how much a ray from above moves aside per metre of depth, refracted by the waves
vec2 RayFromAbove(ivec2 i)
{
    vec2 x = VOLUME_SIZE/float(PARTS)*vec2(i) - LIGHT_SIZE;
    vec3 refl, refr;
    HitWater(ch0, x, vec3(0, -1, 0), DispersionLaw(getWavelength(x.x)), refl, refr);
    vec2 dir = -refr.xz/refr.y;
    return dir/max(length(dir)*WATER_LEVEL/REACH, 1.0);
}

//where it hits the floor
vec2 FloorHit(ivec2 i)
{
    return VOLUME_SIZE/float(PARTS)*vec2(i) - LIGHT_SIZE + WATER_LEVEL*RayFromAbove(i);
}

//area of the light around a ray on the floor, if it is 1 at the surface
float FloorArea(ivec2 i)
{
    const ivec2 k = ivec2(1, 0);
    vec2 dx = FloorHit(i + k.xy) - FloorHit(i - k.xy), dy = FloorHit(i + k.yx) - FloorHit(i - k.yx);
    return (dx.x*dy.y - dx.y*dy.x)/sqr(2.0*VOLUME_SIZE/float(PARTS));
}

//i: 0 = laser, 1 = reflected at the surface, 2... = refracted. side = where in the beam
Beam TraceLaser(int i, vec2 side)
{
    vec3 ro = get(RayO).xyz, rd = get(RayD).xyz, refl, refr;
    bool inWater = ro.y < WATER_LEVEL;
    if(abs(rd.y) < 1e-3) rd = normalize(vec3(rd.x, 1e-3, rd.z)); //its depth can't stay the same
    
    //the colors spread along dx
    vec3 dy = normalize(cross(rd, vec3(1e-4, 1, 0))), dx = cross(dy, rd);
    ro += BEAM_RADIUS*(side.x*dx + side.y*dy);
    if(i == 0) return Beam(ro, rd, vec3(LASER), inWater);
    
    float td = (WATER_LEVEL - ro.y)/rd.y;
    if(td < 0.0) return Beam(ro, rd, vec3(0.0), inWater);
    ro += td*rd;
    vec3 light = vec3(LASER)*Absorption(td, inWater);
    if(!inWater) light *= exp(-AIR*MIST_HEIGHT*(1.0 - exp(td*rd.y/MIST_HEIGHT))/abs(rd.y));
    
    //each color goes from one wavelength to the next
    float w = i == 1 ? 0.5 : mix(0.05, 0.95, (float(i) - 1.5 + 0.5*side.x)/float(COLORS));
    float kS = HitWater(ch0, ro.xz, rd, DispersionLaw(w), refl, refr);
    if(i == 1) return Beam(ro, refl, kS*light, inWater);
    return Beam(ro, refr, (1.0 - kS)*light*spectrum(w)/float(COLORS), !inWater);
}

//area at the 4 corners of a light volume
vec4 Area(LightVolume v, float depth)
{
    mat4 rays = transpose(mat4(v.a, v.b, v.c, v.d));
    vec4 x = rays[0] + depth*rays[2], y = rays[1] + depth*rays[3];
    return (x.yzwx - x)*(y.wxyz - y) - (y.yzwx - y)*(x.wxyz - x);
}

//1 = the light has an edge here that is sharper than a voxel. That's where the light volumes fold over, or where the light ends
//This has to be smooth, or you would see the single light volumes
float Sharpness(LightVolume v, float depth)
{
    vec4 area = Area(v, depth);
    if(avg(area) < 0.0) area = -area;
    if(minv(area) <= 0.0) return 1.0; //turned inside out
    
    //the width goes down to 0 at the fold, so this is how far away it is
    float a = minv(area)/VOLUME_SIZE, b = maxv(area)/VOLUME_SIZE;
    float fold = 0.5*a*a/(b - a + 1e-6);
    vec2 side = LIGHT_SIZE - 0.5*abs(v.a.xy + v.c.xy);
    float edge = min(side.x, side.y);
    return max(1.0 - smoothstep(0.01, 0.05, fold/BEAM_VOXEL.x), 1.0 - smoothstep(0.5, 2.5, edge/VOLUME_SIZE));
}

LightVolume TraceVolume(ivec2 id)
{
    vec2 x = VOLUME_SIZE*vec2(id) - LIGHT_SIZE, y = x + VOLUME_SIZE;
    LightVolume v;
    v.a = vec4(x, RayFromAbove(PARTS*id));
    v.b = vec4(y.x, x.y, RayFromAbove(PARTS*(id + ivec2(1, 0))));
    v.c = vec4(y, RayFromAbove(PARTS*(id + 1)));
    v.d = vec4(x.x, y.y, RayFromAbove(PARTS*(id + ivec2(0, 1))));
    return v;
}

//of 4 layers of the beam list grid
vec4 LayerSharpness(LightVolume v, float layer)
{
    //also between the layers, so that no fold is missed
    vec4 sharp = vec4(0.0);
    range(i, -4, 16)
    {
        float z = 0.25*float(i);
        vec4 weight = max(1.0 - abs(z - vec4(0, 1, 2, 3)), 0.0);
        sharp = max(sharp, weight*Sharpness(v, max(layer + z, 0.0)*BEAM_VOXEL.z));
    }
    return sharp;
}

//smallest square around all light rays, also the ones of the parts
vec4 FloorBounds(ivec2 id)
{
    vec4 bounds = vec4(1e6, 1e6, -1e6, -1e6);
    range(i, 0, PARTS) range(j, 0, PARTS)
    {
        vec2 x = FloorHit(PARTS*id + ivec2(i, j));
        bounds = vec4(min(bounds.xy, x), max(bounds.zw, x));
    }
    return bounds;
}

void mainImage( out vec4 o, in vec2 fragCoord )
{
    InitGrid(R);
    ivec2 p = ivec2(fragCoord);
    o = vec4(0.0);
    if(p.x >= AREA_COLUMN + PARTS*VOLUMES || p.y >= 4*VOLUMES) return;
    if(p.x <= PARTS*VOLUMES && p.y <= PARTS*VOLUMES) o = vec4(RayFromAbove(p), RayFromAbove(p + ivec2(PARTS, 0)));
    if(p.x >= AREA_COLUMN && p.y < PARTS*VOLUMES)
    {
        ivec2 i = p - ivec2(AREA_COLUMN, 0);
        o = vec4(FloorArea(i), FloorArea(i + ivec2(1, 0)), FloorArea(i + 1), FloorArea(i + ivec2(0, 1)));
    }
    ivec2 id = p - ivec2(SHARP_COLUMN, 0);
    int part = id.y/VOLUMES;
    id.y %= VOLUMES;
    if(id.x >= 0 && id.x < VOLUMES)
    {
        if(part < 3) o = LayerSharpness(TraceVolume(id), float(3*part));
        if(part == 3) o = FloorBounds(id);
    }
    int row = p.y - LASER_ROW;
    if(p.x >= LASERS || row < 0 || row > 6) return;
    
    vec2 side = vec2(0.0);
    if(row < 4) side = vec2(row == 1 || row == 2 ? 1.0 : -1.0, row >= 2 ? 1.0 : -1.0);
    Beam b = TraceLaser(p.x, side);
    if(row < 4) o = LightRay(b.ro, b.rd);
    if(row == 4) o.xyz = b.ro;
    if(row == 5) o.xyz = b.rd;
    if(row == 6) o = vec4(b.light, b.inWater);
}
