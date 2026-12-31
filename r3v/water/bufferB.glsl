//light rays: how much they move aside per metre of depth. A pixel has its light ray and the next one
//Above them is a column for each light volume of the laser: x, y, dx and dy, and the beam in the middle
//Beside them is how sharp the light volumes from above are at each layer of the beam list grid, their bounds on the floor, the area
//that the light around the 4 rays of each part has on the floor, and the light volumes in one pixel each

//xy = where it goes through the surface, zw = how much it moves aside per metre of depth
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
    HitWater(WaveNormal(ch0, x), vec3(0, -1, 0), DispersionLaw(getWavelength(x.x)), refl, refr);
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
    float kS = HitWater(WaveNormal(ch0, ro.xz), rd, DispersionLaw(w), refl, refr);
    if(i == 1) return Beam(ro, refl, kS*light, inWater);
    return Beam(ro, refr, (1.0 - kS)*light*spectrum(w)/float(COLORS), !inWater);
}

//area at the 4 corners of a light volume
vec4 Area(LightVolume v, float depth)
{
    vec4 x = v.x + depth*v.dx, y = v.y + depth*v.dy;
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
    vec2 side = LIGHT_SIZE - abs(vec2(avg(v.x), avg(v.y)));
    float edge = min(side.x, side.y);
    return max(1.0 - smoothstep(0.01, 0.05, fold/BEAM_VOXEL.x), 1.0 - smoothstep(0.5, 2.5, edge/VOLUME_SIZE));
}

LightVolume TraceVolume(ivec2 id)
{
    vec2 x = VOLUME_SIZE*vec2(id) - LIGHT_SIZE;
    vec2 a = RayFromAbove(PARTS*id), b = RayFromAbove(PARTS*(id + ivec2(1, 0)));
    vec2 c = RayFromAbove(PARTS*(id + 1)), d = RayFromAbove(PARTS*(id + ivec2(0, 1)));
    return LightVolume(x.x + VOLUME_SIZE*vec4(0, 1, 1, 0), x.y + VOLUME_SIZE*vec4(0, 0, 1, 1), vec4(a.x, b.x, c.x, d.x), vec4(a.y, b.y, c.y, d.y));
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

//middle of 4 colors, the first two are only one beam
Beam TraceGlow(int i)
{
    if(i < 2) return TraceLaser(i, vec2(0.0));
    Beam b = TraceLaser(4*i - 6, vec2(0.0));
    range(j, 1, 3)
    {
        Beam c = TraceLaser(4*i - 6 + j, vec2(0.0));
        b.ro += c.ro;
        b.rd += c.rd;
        b.light += c.light;
    }
    b.ro *= 0.25;
    b.rd = normalize(b.rd);
    return b;
}

void mainImage( out vec4 o, in vec2 fragCoord )
{
    InitGrid(R);
    ivec2 p = ivec2(fragCoord);
    o = vec4(0.0);
    if(p.x >= AREA_COLUMN + PARTS*VOLUMES || p.y >= (PARTS + 1)*VOLUMES) return;
    if(p.x <= PARTS*VOLUMES && p.y <= PARTS*VOLUMES) o = vec4(RayFromAbove(p), RayFromAbove(p + ivec2(1, 0)));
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
    if(p.x >= AREA_COLUMN && p.x < MIDDLE_COLUMN + VOLUMES && p.y >= VOLUME_ROW)
    {
        id = p - ivec2(AREA_COLUMN, VOLUME_ROW);
        bool isMiddle = id.x >= VOLUMES;
        if(isMiddle) id.x -= VOLUMES;
        LightVolume v = TraceVolume(id);
        vec4 x = v.x + WATER_LEVEL*v.dx, y = v.y + WATER_LEVEL*v.dy;
        x -= avg(x);
        y -= avg(y);
        o = isMiddle ? vec4(avg(v.dx), avg(v.dy), sqrt(maxv(x*x + y*y)), 0) : packVolume(v.dx, v.dy);
    }
    int row = p.y - LASER_ROW;
    if(p.x >= LASERS + GLOWS || row < 0 || row > 6) return;
    
    Beam b;
    if(p.x < LASERS) b = TraceLaser(p.x, vec2(0.0));
    else b = TraceGlow(p.x - LASERS);
    if(row == 4) o.xyz = b.ro;
    if(row == 5) o.xyz = b.rd;
    if(row == 6) o = vec4(b.light, b.inWater);
    if(row > 3 || p.x >= LASERS) return;
    
    //x, y, dx or dy of the light volume
    loop(i, 4)
    {
        b = TraceLaser(p.x, vec2(i == 1 || i == 2 ? 1.0 : -1.0, i >= 2 ? 1.0 : -1.0));
        o[i] = LightRay(b.ro, b.rd)[row];
    }
}
