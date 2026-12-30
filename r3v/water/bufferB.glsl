//the waves: a map of them, and the mesh of light below. iChannel0 = Buffer A

float sim(ivec2 p)
{
    // the wall is a mirror
    p = max(p, -1 - p);
    p = min(p, 2*WAVES - 1 - p);
    return LOAD(iChannel0, p + ivec2(0, 1)).x;
}

// Long waves that stand between the walls: x = height, yz = slope
vec3 swell(vec2 x)
{
    vec3 h = vec3(0.0);
    float t = get(Time).x;
    const vec3 modes[6] = vec3[6](vec3(2, 1, .020), vec3(1, 3, .016), vec3(4, 2, .012), vec3(3, 5, .010), vec3(6, 1, .008), vec3(5, 6, .006));
    loop(i, 6)
    {
        vec2 k = modes[i].xy*PI/(2.0*SIDE), a = k*(x + SIDE);
        float w = sqrt(9.8*length(k)), c = modes[i].z*cos(.5*w*t + float(i*i));
        h += c*vec3(cos(a.x)*cos(a.y), -k*vec2(sin(a.x)*cos(a.y), cos(a.x)*sin(a.y)));
    }
    return .35*SWELL*h;
}

// x = height, yz = slope
vec3 surfaceAt(vec2 x)
{
    // cubic B-spline of the simulated waves: their slope is smooth
    vec2 p = (x + SIDE)/(2.0*SIDE)*float(WAVES) - .5, f = fract(p);
    ivec2 i = ivec2(floor(p));
    vec4 wx = vec4(pow(1.0 - f.x, 3.0), 3.0*f.x*f.x*f.x - 6.0*f.x*f.x + 4.0, 0, f.x*f.x*f.x)/6.0, wy = vec4(pow(1.0 - f.y, 3.0), 3.0*f.y*f.y*f.y - 6.0*f.y*f.y + 4.0, 0, f.y*f.y*f.y)/6.0,
         dx = vec4(-.5*sqr(1.0 - f.x), 1.5*f.x*f.x - 2.0*f.x, 0, .5*f.x*f.x), dy = vec4(-.5*sqr(1.0 - f.y), 1.5*f.y*f.y - 2.0*f.y, 0, .5*f.y*f.y);
    wx.z = 1.0 - wx.x - wx.y - wx.w; wy.z = 1.0 - wy.x - wy.y - wy.w;
    dx.z = -dx.x - dx.y - dx.w; dy.z = -dy.x - dy.y - dy.w;
    vec3 h = vec3(0.0);
    loop(k, 4) loop(j, 4)
    {
        float s = sim(i + ivec2(j, k) - 1);
        h += s*vec3(wx[j]*wy[k], dx[j]*wy[k], wx[j]*dy[k]);
    }
    h.yz *= float(WAVES)/(2.0*SIDE);
    return h + swell(x);
}

// How far the light is aside on the floor when it comes through the surface at x, in squares
vec2 bend(vec2 x)
{
    vec3 h = surfaceAt(x), r = refract(vec3(0, -1, 0), normalize(vec3(-h.y, 1, -h.z)), 1.0/sheetIOR((x.x + SIDE)/CELL));
    vec2 s = TOP/CELL*r.xz/-r.y;
    float l = length(s), most = float(EDGE) - 1.5;
    return l > 0.0 ? s/l*most*tanh(l/most) : s; // never more than the voxels know
}

void mainImage( out vec4 o, in vec2 p )
{
    InitGrid(iResolution.xy);
    ivec2 i = ivec2(p);
    o = vec4(0.0);
    
    // blocks of 4 x 4 squares: xy = least, zw = most that the light goes aside
    ivec2 k = i - ivec2(CELLS + 2, 0);
    if(k.x >= 0 && k.x < CELLS/4 && k.y < CELLS/4)
    {
        o = vec4(1e9, 1e9, -1e9, -1e9);
        loop(y, 5) loop(x, 5)
        {
            vec2 a = bend(vec2(4*k + ivec2(x, y))*CELL - SIDE);
            o = vec4(min(o.xy, a), max(o.zw, a));
        }
        return;
    }
    // the map of the waves for the surface that one sees
    k = i - ivec2(mapAt(), 0);
    if(k.x >= 0)
    {
        if(k.x < MAPS && k.y < MAPS) o.xyz = surfaceAt((vec2(k) + .5)/float(MAPS)*2.0*SIDE - SIDE);
        return;
    }
    float h = 1.0;
    if(i.x >= fineAt()) { i.x -= fineAt(); h = .5; } // the mesh for the floor
    if(float(max(i.x, i.y))*h > float(CELLS)) return;
    vec2 x = h*vec2(i)*CELL - SIDE, e = vec2(h*CELL, 0);
    
    // the area of a square at the depth s is 1 + s z + s^2 w
    vec2 a = .5/h*(bend(x + e) - bend(x - e)), b = .5/h*(bend(x + e.yx) - bend(x - e.yx));
    o = vec4(bend(x), a.x + b.y, cross2d(a, b));
}
