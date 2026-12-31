//light rays. xy = where it goes through the surface, zw = how much it moves aside per metre of depth
//4 of them are a light volume. Above them is a column for each one of the laser: 4 light rays, and the beam in the middle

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

void mainImage( out vec4 o, in vec2 fragCoord )
{
    InitGrid(R);
    ivec2 p = ivec2(fragCoord);
    o = vec4(0.0);
    if(p.x <= PARTS*VOLUMES && p.y <= PARTS*VOLUMES) o = vec4(RayFromAbove(p), RayFromAbove(p + ivec2(PARTS, 0)));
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
