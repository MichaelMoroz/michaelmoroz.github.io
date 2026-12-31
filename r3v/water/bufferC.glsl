//beam list grid. The first layers are the smooth light in the voxels
//after them are the lists of the light volumes that are too sharp for that

//how much of the light is in the voxel, as in reintegration tracking
float Overlap(vec4 bounds, vec4 box)
{
    vec2 size = max(bounds.zw - bounds.xy, 1e-5);
    vec2 x = clamp((min(bounds.zw, box.zw) - max(bounds.xy, box.xy))/size, 0.0, 1.0);
    return x.x*x.y;
}

vec4 AreaAt(LightVolume v, float depth)
{
    mat4 rays = transpose(mat4(v.a, v.b, v.c, v.d));
    return Area(rays[0] + depth*rays[2], rays[1] + depth*rays[3]);
}

//somewhere between top and bottom
bool isSharp(LightVolume v, float top, float bottom)
{
    vec4 a = AreaAt(v, top), b = AreaAt(v, bottom), c = AreaAt(v, 0.5*(top + bottom));
    return avg(a)*avg(b) < 0.0 || Sharpness(v, a) + Sharpness(v, b) + Sharpness(v, c) > 0.0;
}

void mainImage( out vec4 o, in vec2 fragCoord )
{
    InitGrid(R);
    vec3 p = dim3from2(floor(fragCoord), beams3d);
    o = vec4(0.0);
    if(p.x < 0.0) return;
    
    //which pixel of the list this is, -1 = smooth light
    int layer = int(p.z - beams3d.z), n = -1;
    if(layer >= 0)
    {
        p.z = min(float(layer/LIST_SIZE), beams3d.z);
        n = layer - LIST_SIZE*int(p.z);
    }
    bool isFloor = p.z == beams3d.z;
    int size = isFloor ? FLOOR_LIST_SIZE : LIST_SIZE;
    if(n >= size) return;
    
    //most lists only need their first pixel. The next one is only filled if the one before it was nearly full in the last frame
    int list[8] = int[8](NO_VOLUME, NO_VOLUME, NO_VOLUME, NO_VOLUME, NO_VOLUME, NO_VOLUME, NO_VOLUME, NO_VOLUME);
    ivec2 id;
    if(n >= 0) o = packList(list);
    if(n > 0 && !unpackList(getList(ch2, p, n - 1), 4, id)) return;

    vec3 pos = fromBeams(p);
    vec4 box = vec4(pos.xz - 0.5*BEAM_VOXEL.xy, pos.xz + 0.5*BEAM_VOXEL.xy);
    if(isFloor) box += 0.5*VOLUME_SIZE*vec4(-1, -1, 1, 1); //a pixel can be partly in the next voxel
    float depth = min(WATER_LEVEL - pos.y, WATER_LEVEL);
    float top = isFloor ? depth : max(depth - 0.5*BEAM_VOXEL.z, 0.0), bottom = min(depth + 0.5*BEAM_VOXEL.z, WATER_LEVEL);

    vec3 light = vec3(0.0), moment = vec3(0.0);
    int count = 0;

    //all light volumes that the waves could have moved here
    ivec2 center = ivec2(floor((pos.xz + LIGHT_SIZE)/VOLUME_SIZE));
    int r = int(REACH*bottom/WATER_LEVEL/VOLUME_SIZE) + 3;
    range(i, -r, r) range(j, -r, r)
    {
        id = center + ivec2(i, j);
        if(min(id.x, id.y) < 0 || max(id.x, id.y) >= VOLUMES) continue;
        vec2 x = VOLUME_SIZE*(vec2(id) + 0.5) - LIGHT_SIZE;
        vec2 dx = abs(x + depth*LOAD(ch1, PARTS*id + PARTS/2).xy - pos.xz);
        if(max(dx.x, dx.y) > 5.0*VOLUME_SIZE) continue;

        LightVolume v = getVolume(ch1, id);
        vec4 b0 = Bounds(v, top), b1 = Bounds(v, bottom);
        if(Overlap(vec4(min(b0.xy, b1.xy), max(b0.zw, b1.zw)), box) == 0.0) continue;
        
        float sharp = isFloor ? 1.0 : Sharpness(v, AreaAt(v, depth));
        if(isFloor || isSharp(v, top, bottom))
        {
            int k = count - 8*n;
            if(n >= 0 && k >= 0 && k < 8) list[k] = volumeNumber(id);
            if(count < 8*size) count++;
            else sharp = 0.0; //no space left, so it gets blurred
            if(n >= 0 && k >= 7) break;
        }
        
        //how much of the rest is in the voxel, and where, x and y = -0.5 to 0.5
        vec4 b = Bounds(v, depth);
        float amount = (1.0 - sharp)*Overlap(b, box);
        vec2 middle = 0.5*(max(b.xy, box.xy) + min(b.zw, box.zw)) - pos.xz;
        light += amount*LightInWater(v.a.x + 0.5*VOLUME_SIZE, 0.0);
        moment += amount*vec3(middle/BEAM_VOXEL.xy, 1.0);
    }
    light *= sqr(VOLUME_SIZE)/(BEAM_VOXEL.x*BEAM_VOXEL.y)*exp(-FOG*depth);
    
    //linear function with the same moment, and the slope of the scattered light
    vec2 slope = 12.0*moment.xy/max(moment.z, 1e-6)*sum(light), dx = vec2(0.5*BEAM_VOXEL.x, 0);
    slope.x += sum(GridLight(ch3, pos + dx.xyy, true) - GridLight(ch3, pos - dx.xyy, true));
    slope.y += sum(GridLight(ch3, pos + dx.yyx, true) - GridLight(ch3, pos - dx.yyx, true));
    light += GridLight(ch3, pos, true);
    slope /= sum(light) + 1e-6;
    o = n < 0 ? vec4(light, packSlope(slope, count > 0)) : packList(list);
}
