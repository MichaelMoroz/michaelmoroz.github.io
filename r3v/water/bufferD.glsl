//light that was scattered at least once: fluence in the fog, and what falls on the floor. iChannel0 = Buffer A, 3 = Buffer D (linear)
//The waves change it so little that it is the one of a flat surface. No random numbers: each frame is complete but for the light that is scattered very often.
//And the light in the fog for a quarter of the pixels. iChannel1 = Buffer B (linear), 2 = Buffer C

// Light at x that the fog or the floor scatters from the beams. n = 0: from all sides, else what falls on the floor
vec3 connectPoint(vec3 x, vec3 n)
{
    vec3 col = vec3(0.0);
    if(x.y > TOP) return col;
    loop(k, 2 + FANS)
    {
        vec3 c;
        Beam b = getStrand(iChannel2, k, c);
        if(b.p <= 0.0 || !b.wet) continue;
        // from the fog, all along the beam: the angle it takes up as seen from x. The rest changes slowly, 3 points are enough
        vec3 o = b.o - x;
        float s = -dot(o, b.d), l = lengthOf(b);
        vec3 h = o + s*b.d;
        float q = max(length(h), 1e-4), c0 = atan(-s/q), c1 = atan((l - s)/q), sum = 0.0;
        loop(j, 3)
        {
            float a = mix(c0, c1, .5 + .3873*float(j - 1));
            sum += (j == 1 ? 8.0 : 5.0)/18.0*exp(-FOG*(clamp(s + q*tan(a), 0.0, l) + q/cos(a)))*(n == vec3(0.0) ? 1.0 : max(dot(n, cos(a)*h/q + sin(a)*b.d), 0.0));
        }
        col += c*FOG*ALBEDO/(4.0*PI)*(c1 - c0)*K(q)*sum;
        // from its spot on the floor
        if(n == vec3(0.0) && b.d.y < 0.0)
        {
            float r = distance(x, b.o + l*b.d);
            col += c*FLOOR/PI*x.y*Q(r)*exp(-FOG*(l + r));
        }
    }
    return col;
}

// WAYS directions, spread evenly over the sphere. Or over the floor, as likely as its light counts
const int WAYS = 96;
vec3 way(int i, bool floorOnly)
{
    float y = (float(i) + .5)/float(WAYS), a = 2.39996323*float(i), z = floorOnly ? sqrt(1.0 - y) : 1.0 - 2.0*y;
    return vec3(sqrt(1.0 - z*z)*vec2(cos(a), sin(a)), z).xzy;
}

// Light that comes to ro from the direction rd: straight from the light and scattered by the fog, and what the grid of the last frame has. So every
// frame adds one more time that the light is scattered, and each is much weaker than the one before
vec3 gather(vec3 ro, vec3 rd)
{
    vec3 col = vec3(0.0);
    bool wet = ro.y < TOP;
    float att = 1.0;
    loop(k, 2)
    {
        float td = inBox(ro, rd, LO, HI).y, top = (TOP - ro.y)/rd.y;
        bool hit = top > 0.0 && top < td;
        if(hit) td = top;
        if(wet)
        {
            // straight from the light: steps where the ray is in it
            vec2 T = inBox(ro, rd, vec3(-SIDE, 0, -SIDE), vec3(SIDE, TOP, SIDE));
            const int N = 4;
            vec3 sum = vec3(0.0);
            loop(i, N)
            {
                float t = mix(T.x, T.y, (float(i) + .5)/float(N));
                sum += lightAt(ro.y + t*rd.y)*lightColor((ro.x + t*rd.x + SIDE)/CELL)*exp(-FOG*t)*(T.y - T.x);
                t = td*(float(i) + .5)/float(N);
                sum += Fluence(iChannel3, ro + t*rd, true)*exp(-FOG*t)*td;
            }
            col += att*FOG*ALBEDO/(4.0*PI)*sum/float(N);
            att *= exp(-FOG*td);
        }
        ro += td*rd;
        if(!hit)
        {
            if(rd.y < 0.0 && ro.y < 1e-3)
                col += att*FLOOR/PI*((max(abs(ro.x), abs(ro.z)) < SIDE ? lightAt(0.0)*lightColor((ro.x + SIDE)/CELL) : vec3(0.0)) + FloorLight(iChannel3, ro.xz));
            break;
        }
        // the surface, flat: from below nothing comes in where it does not reflect all
        if(wet)
        {
            if(rd.y > sqrt(1.0 - 1.0/(WATER*WATER))) break;
            rd.y = -rd.y;
        }
        else rd = refract(rd, vec3(0, 1, 0), 1.0/WATER);
        wet = true;
        ro.y = TOP - 1e-4;
    }
    return col;
}

void mainImage( out vec4 o, in vec2 fragCoord )
{
    InitGrid(iResolution.xy);
    ivec2 i = ivec2(fragCoord);
    ivec3 v = dim3from2(i, GRID);
    o = vec4(0.0);
    
    ivec2 q = i - ivec2(iResolution.xy) + ivec2(iResolution.xy)/2;
    if(q.x >= 0 && q.y >= 0)
    {
        vec3 ro, rd;
        getRay(iChannel0, (2.0*vec2(q) + 1.0 - .5*iResolution.xy)/iResolution.y, ro, rd);
        Part part[3];
        viewPath(iChannel1, ro, rd, part);
        o.xyz = connectPrisms(iChannel1, iChannel2, part, 2.0*FOV/iResolution.y, KEEP(30000));
        return;
    }
    if(iFrame < 2) return;
    if(v.x >= 0 && v.z < GRID.z)
    {
        vec3 p = mix(LO.xzy, HI.xzy, (vec3(v) + .5)/vec3(GRID)).xzy;
        loop(k, KEEP(WAYS)) o.xyz += gather(p, way(k, false));
        o.xyz = 4.0*PI/float(WAYS)*o.xyz + connectPoint(p, vec3(0.0));
    }
    i.y -= FLOORROW;
    if(i.x < FLOORMAP && i.y < FLOORMAP && i.y >= 0)
    {
        vec3 p = vec3(mix(LO.xz, HI.xz, (vec2(i) + .5)/float(FLOORMAP)), 1e-3).xzy;
        loop(k, KEEP(WAYS)) o.xyz += gather(p, way(k, true));
        o.xyz = PI/float(WAYS)*o.xyz + connectPoint(p, vec3(0, 1, 0));
    }
    if(!(o.x + o.y + o.z < 1e6)) o = vec4(0.0); // the next frame takes this again
}
