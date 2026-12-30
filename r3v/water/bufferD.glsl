//light that was scattered at least once: fluence in the fog, and what falls on the floor. iChannel0 = Buffer A, 3 = Buffer D (linear)
//The waves change it so little that it is the one of a flat surface, a mean over all frames.
//And the light in the fog for a quarter of the pixels, without random numbers. iChannel1 = Buffer B (linear), 2 = Buffer C

// How a beam is split for the grid: "Laser Fog, No Noise". The grid has it with the smooth K instead of 1/h. Both have as much light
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

// Light at x that the fog or the floor scatters from the beams. n = 0: from all sides, else what falls on the floor
vec3 connectPoint(vec3 x, vec3 n)
{
    vec3 col = vec3(0.0);
    if(x.y > TOP) return col;
    const int M = 4, PER = SPECTRUM/M;
    loop(k, 2 + M)
    {
        Beam b = getBeam(iChannel2, min(k, 2));
        if(b.p <= 0.0 || !b.wet) continue;
        vec3 c = vec3(b.p);
        if(k > 1)
        {
            // the fan is a few beams
            int i = PER*(k - 2);
            vec4 r = getRayOfFan(iChannel2, i + PER/2);
            b.d = r.xyz;
            c = vec3(0.0);
            loop(j, PER) c += fanColor(i + j);
            c *= b.p*r.w;
        }
        // from the fog, all along the beam: a random point of it, as likely as it lights x
        vec3 o = b.o - x;
        float s = -dot(o, b.d), l = b.d.y < 0.0 ? -b.o.y/b.d.y : (TOP - b.o.y)/max(b.d.y, 1e-3);
        vec3 h = o + s*b.d;
        float q = max(length(h), 1e-4), c0 = atan(-s/q), c1 = atan((l - s)/q), a = rand(c0, c1), angle = c1 - c0;
        if(n != vec3(0.0)) angle *= max(dot(n, cos(a)*h/q + sin(a)*b.d), 0.0);
        col += c*FOG*ALBEDO/(4.0*PI)*angle*K(q)*exp(-FOG*(clamp(s + q*tan(a), 0.0, l) + q/cos(a)));
        // from its spot on the floor
        if(n == vec3(0.0) && b.d.y < 0.0)
        {
            float r = distance(x, b.o + l*b.d);
            col += c*FLOOR/PI*x.y*Q(r)*exp(-FOG*(l + r));
        }
    }
    return col;
}

// Light that comes to ro from the direction rd
vec3 gather(vec3 ro, vec3 rd)
{
    vec3 col = vec3(0.0);
    bool wet = ro.y < TOP;
    float att = 1.0, r = rand();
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
                float t = mix(T.x, T.y, (float(i) + r)/float(N));
                sum += lightAt(ro.y + t*rd.y)*lightColor((ro.x + t*rd.x + SIDE)/CELL)*exp(-FOG*t)*(T.y - T.x);
                t = td*(float(i) + r)/float(N);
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
    float m = get(Samples).x;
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
    rng_initialize(vec2(i), iFrame);
    if(v.x >= 0 && v.z < GRID.z)
    {
        vec3 p = mix(LO.xzy, HI.xzy, (vec3(v) + rand3())/vec3(GRID)).xzy;
        loop(k, 4) o.xyz += PI*gather(p, udir(rand2()));
        o.xyz += connectPoint(p, vec3(0.0));
    }
    i.y -= FLOORROW;
    if(i.x < FLOORMAP && i.y < FLOORMAP && i.y >= 0)
    {
        vec2 x = mix(LO.xz, HI.xz, (vec2(i) + rand2())/float(FLOORMAP));
        loop(k, 4) o.xyz += .25*PI*gather(vec3(x.x, 1e-3, x.y), cosineHemisphere(rand2()).xzy);
        o.xyz += connectPoint(vec3(x.x, 1e-3, x.y), vec3(0, 1, 0));
    }
    if(m >= 1.0) o = mix(LOAD(iChannel3, fragCoord), o, 8.0/(8.0 + min(m, 4000.0)));
}
