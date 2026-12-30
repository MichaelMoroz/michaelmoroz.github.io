//the picture: no random numbers. iChannel0 = Buffer A, 1 = Buffer B (linear), 2 = Buffer C, 3 = Buffer D (linear)
//
//R3V, for ray-ray ray-voxel
//
//The idea is to also store the "high intensity rays" in a secondary grid, where they can be sampled analytically
//(connectPrisms, connectBeam). You split the light into prisms. These are approximations, but they are not Monte
//Carlo. They need to be non-random, such that the contribution from those isn't jittering between frames, because we
//are not using Monte Carlo for the main camera. We can use Monte Carlo for the grid (connectGrid), but not for this.
//Of course, that means that we are limited to the resolution of this discretization into parts: where the light goes
//through the waves, it is interpolated between the traced rays. But that's a good trade-off.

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

// ---------------------------------------------------------------- the floor

// Area between the line from p to q and the x axis, within the square 0 to 1
float areaBelow(vec2 p, vec2 q)
{
    float d = q.x - p.x;
    if(abs(d) < 1e-7) return 0.0;
    vec2 x = clamp(vec2(p.x, q.x), 0.0, 1.0), y = p.y + (x - p.x)*(q.y - p.y)/d, h = clamp(y, 0.0, 1.0), f = .5*h*h + max(y - 1.0, 0.0);
    d = y.y - y.x;
    return (x.y - x.x)*(abs(d) < 1e-3 ? .5*(h.x + h.y) : (f.y - f.x)/d);
}

// Light on the floor at x, w = size of the pixel there. Each triangle of light counts as much as the part of the pixel that it covers, which is exact
vec3 connectFloor(vec2 x, vec2 w)
{
    vec2 p = toCells(vec3(x.x, 0, x.y)).xy;
    ivec2 v = ivec2(floor((p + float(EDGE))/float(WIDE))), at = WIDE*v - EDGE;
    if(any(lessThan(v, ivec2(0))) || any(greaterThanEqual(v, VOXELS.xy))) return vec3(0.0);
    vec2 lo = max(p - .5*w/CELL, vec2(at)), size = min(p + .5*w/CELL, vec2(at + WIDE)) - lo;
    size = max(size, 1e-4);
    p = (p - lo)/size;
    Window win = getWindow(getVoxel(iChannel2, ivec3(v, VOXELS.z), 0));
    vec3 sum = vec3(0.0);
    int layer = 0;
    ivec2 square;
    loop(i, KEEP(30000))
    {
        if(!nextSquare(win, square))
        {
            if(!win.more) break;
            win = getWindow(getVoxel(iChannel2, ivec3(v, VOXELS.z), ++layer));
            continue;
        }
        if(square.x >= CELLS || square.y >= CELLS) continue;
        vec2 A = getArea(iChannel1, square, 1.0).xy, B = getArea(iChannel1, square + ivec2(1, 0), 1.0).xy, C = getArea(iChannel1, square + ivec2(0, 1), 1.0).xy, D = getArea(iChannel1, square + 1, 1.0).xy;
        if(any(greaterThan(min(min(A, B), min(C, D)), lo + size + .15)) || any(lessThan(max(max(A, B), max(C, D)), lo - .15))) continue;
        
        // 4 small squares
        loop(j, 4)
        {
            ivec2 s = 2*square + ivec2(j & 1, j >> 1);
            vec3 a = getFine(iChannel1, s), b = getFine(iChannel1, s + ivec2(1, 0)), c = getFine(iChannel1, s + ivec2(0, 1)), d = getFine(iChannel1, s + 1);
            float turned = min(min(a.z*b.z, a.z*c.z), min(a.z*d.z, 1.0)) < 0.0 ? 0.0 : min(min(abs(a.z), abs(b.z)), min(abs(c.z), abs(d.z)));
            a.xy = (a.xy - lo)/size; b.xy = (b.xy - lo)/size; c.xy = (c.xy - lo)/size; d.xy = (d.xy - lo)/size;
            vec4 box = vec4(min(min(a.xy, b.xy), min(c.xy, d.xy)), max(max(a.xy, b.xy), max(c.xy, d.xy)));
            if(any(greaterThan(box.xy, vec2(1.0))) || any(lessThan(box.zw, vec2(0.0)))) continue;
            float bc = areaBelow(b.xy, c.xy);
            loop(k, 2)
            {
                float part = abs(bc + areaBelow(c.xy, a.xy) + areaBelow(a.xy, b.xy)), area = .5*abs(cross2d(b.xy - a.xy, c.xy - a.xy));
                if(area > 1e-5 && part > 0.0)
                {
                    // it changes from corner to corner. Where the mesh turns over that goes to infinity, and there the light of the triangle is kept instead
                    vec3 y = clamp(vec3(cross2d(b.xy - p, c.xy - p), cross2d(c.xy - p, a.xy - p), cross2d(a.xy - p, b.xy - p))/cross2d(b.xy - a.xy, c.xy - a.xy), 0.0, 1.0),
                         z = abs(vec3(a.z, b.z, c.z)), r = 1.0/(z + .1);
                    y /= y.x + y.y + y.z;
                    float kept = .125*min(part/area, 1.0)*dot(y, r)*3.0/(r.x + r.y + r.z), even = part*size.x*size.y/max(dot(y, z), 1e-3);
                    sum += mix(kept, even, smoothstep(.2, .5, turned))*lightColor(.5*(float(s.x) + y.y + float(k)*y.x));
                }
                else if(area <= 1e-5 && all(greaterThan(a.xy, vec2(0))) && all(lessThan(a.xy, vec2(1)))) sum += .125*lightColor(.5*float(s.x));
                a = d;
            }
        }
    }
    return sum/(size.x*size.y);
}

// Straight from the light through the fog. Buffer D has every second pixel aside and up: a line between them is enough where it is straight
vec3 fogLight(vec2 p, Part part[3], float pixel)
{
    ivec2 n = ivec2(iResolution.xy)/2, first = ivec2(iResolution.xy) - n;
    p = .5*p - .5;
    vec2 f = fract(p);
    vec4 row[4];
    vec3 col = vec3(0.0);
    loop(j, 4)
    {
        ivec2 k = ivec2(floor(p)) + ivec2(-1, j - 1);
        loop(i, 4)
        {
            vec3 s = LOAD(iChannel3, first + clamp(k + ivec2(i, 0), ivec2(0), n - 1)).xyz;
            row[j][i] = dot(s, vec3(.3333));
            if(i == 1 || i == 2) col += (j == 1 ? 1.0 - f.y : j == 2 ? f.y : 0.0)*(i == 1 ? 1.0 - f.x : f.x)*s;
        }
    }
    vec4 a = row[1], b = row[2], u = abs(row[0] - 2.0*a + b), v = abs(a - 2.0*b + row[3]);
    float bent = max(max(abs(a.x - 2.0*a.y + a.z), abs(a.y - 2.0*a.z + a.w)), max(abs(b.x - 2.0*b.y + b.z), abs(b.y - 2.0*b.z + b.w))) + max(max(u.y, u.z), max(v.y, v.z));
    if(bent > BENT*(dot(col, vec3(.3333)) + .02)) col = connectPrisms(iChannel1, iChannel2, part, pixel, KEEP(30000));
    return LIGHT*col;
}

void mainImage( out vec4 fragColor, in vec2 fragCoord )
{
    InitGrid(iResolution.xy);
    vec3 ro, rd;
    getRay(iChannel0, (fragCoord - 0.5*iResolution.xy)/iResolution.y, ro, rd);
    float pixel = FOV/iResolution.y;
    
    // up to the surface, through it, and back from it
    Part part[3];
    viewPath(iChannel1, ro, rd, part);
    
    vec3 col = FOG*ALBEDO/(4.0*PI)*fogLight(fragCoord, part, pixel);
    loop(i, KEEP(3))
    {
        Part p = part[i];
        if(p.w < 1e-3) continue;
        col += p.w*ALBEDO/(4.0*PI)*connectGrid(iChannel3, p) + connectGlow(iChannel2, p);
        vec2 x = vec2(0.0), w = x;
        vec3 light = vec3(0.0);
        bool atFloor = p.wet && p.rd.y < 0.0;
        if(atFloor)
        {
            x = p.ro.xz + p.T.y*p.rd.xz;
            w = pixel*p.T.y*(1.0 + abs(p.rd.xz)*(1.0/max(-p.rd.y, .02) - 1.0));
            light = lightAt(0.0)*connectFloor(x, w) + FloorLight(iChannel3, x) + glowOnFloor(iChannel2, vec3(x, 0).xzy);
        }
        loop(k, KEEP(3))
        {
            Beam b = getBeam(iChannel2, k);
            col += connectBeam(iChannel2, b, k == 2, k == 0, p, pixel, KEEP(SPECTRUM));
            if(atFloor) light += beamOnFloor(iChannel2, b, k == 2, x, w, KEEP(SPECTRUM));
        }
        if(atFloor) col += FLOOR/PI*p.w*through(p, p.T.y)*light;
    }
    
    fragColor = vec4(HDRmapping(col, EXPOSURE) + (IGN(fragCoord) - 0.5)/255.0, 1.0); // half a step of 8 bits, against bands
}
