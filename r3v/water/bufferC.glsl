//voxels: which squares of the mesh of light go through them. And the way of the laser. iChannel0 = Buffer A, 1 = Buffer B (linear)
// Each has up to LAYERS texels. A window of 8 x 9 bits, 24 in each of xyz. w = its first square and what one bit stands for: 1, 2, 4 or 8 squares a side.
// Or a linear function: xyz = how dense the light is in the middle for red, green, blue, w < 0: how it changes aside and with the depth, as a part

// 16 points of a voxel at one depth, from the middle. Tilted, so that they are not on the edges of a flat mesh
const vec4 GX = vec4(-.75, -.25, .25, .75), GY = .11*GX;

// How dense the light of a triangle is at these points, 0 outside. z = density in the corners, it is scaled so that no light gets lost
void addTriangle(vec2 a, vec2 b, vec2 c, vec3 z, vec3 color, inout mat4 r, inout vec3 all)
{
    float area = cross2d(b - a, c - a), s = sign(area), sum = 0.0;
    if(any(lessThan(max(a, max(b, c)), vec2(-.84))) || any(greaterThan(min(a, min(b, c)), vec2(.84)))) return;
    area = max(s*area, 1e-6);
    z *= 12.0/(float(WIDE*WIDE)*area*(z.x + z.y + z.z));
    loop(i, 4)
    {
        vec4 px = GX + GY[i], py = GX[i] - GY, u = s*((b.x - px)*(c.y - py) - (b.y - py)*(c.x - px)), v = s*((c.x - px)*(a.y - py) - (c.y - py)*(a.x - px)), w = area - u - v;
        u = step(0.0, min(u, min(v, w)))*(u*z.x + v*z.y + w*z.z)/area;
        r[i] += u;
        sum += dot(u, vec4(1.0/32.0));
    }
    all += sum*color;
}

// The linear function that is closest to the density at the 16 points of two depths
vec4 fit(mat4 r0, mat4 r1, vec3 color)
{
    vec4 s = vec4(0.0); // sum at both depths, slope aside
    loop(i, 4)
    {
        vec4 r = r0[i] + r1[i];
        s += vec4(dot(r0[i], vec4(1.0)), dot(r1[i], vec4(1.0)), dot(r, GX + GY[i]), dot(r, GX[i] - GY));
    }
    float y = max(s.x + s.y, 1e-6);
    return vec4(color, packSlopes(vec3(s.zw/(.3125*1.0121), s.y - s.x)/y));
}

// The squares that touch the voxel, a bit for each, 64 x 64
uvec2 rows[64], folds[64], left[64];

// The 8 bits from x on
uint eight(uvec2 r, int x)
{
    return (x > 31 ? r.y >> (x - 32) : r.x >> x | (x > 24 ? r.y << (32 - x) : 0u)) & 255u;
}

// Moves the squares of left into windows of 8 x 9. How many it needs, LAYERS + 1 = too many
int cover(int most, ivec2 a, ivec2 b, out ivec2 win[LAYERS])
{
    int n = 0;
    range(y, a.y, b.y) loop(g, LAYERS + 1)
    {
        uvec2 r = left[y];
        if((r.x | r.y) == 0u) break;
        if(n == most) return LAYERS + 1;
        uint low = r.x != 0u ? r.x : r.y;
        int x = int(log2(float(low & (~low + 1u))) + .5) + (r.x != 0u ? 0 : 32), start = max(x - 7, 0);
        // as far left as there is something in the rows below
        uint all8 = 0u;
        loop(j, 9) if(y + j < 64) all8 |= eight(left[y + j], start);
        low = all8 & (~all8 + 1u);
        x = min(start + int(log2(float(low)) + .5), x);
        loop(j, 9) if(y + j < 64) left[y + j] &= ~(x > 31 ? uvec2(0u, 255u << (x - 32)) : uvec2(255u << x, x > 24 ? 255u >> (32 - x) : 0u));
        win[n++] = ivec2(x, y);
    }
    return n;
}

// The laser: what the surface reflects of it, and what goes through
vec4 traceLaser(int k)
{
    vec3 S = get(RayO).xyz, d = get(RayD).xyz, e[3], x[3], refl[3], refr[3], n;
    Beam b;
    bool wet = S.y < TOP;
    int id = k/BEAMTEXELS;
    e[0] = vec3(0.0);
    basis(d, e[1], e[2]);
    b = Beam(S, d, BEAM_RADIUS*e[1], BEAM_RADIUS*e[2], vec3(0.0), vec3(0.0), LASER, wet);
    if(id > 0)
    {
        if(wet == (d.y < 0.0) || abs(d.y) < 1e-3) return vec4(0.0);
        
        // two more rays a radius away say how the waves focus it
        float F, t, eta;
        loop(i, 3)
        {
            vec3 ro = S + BEAM_RADIUS*e[i];
            hitWater(iChannel1, ro, d, t, n);
            x[i] = ro + (TOP - ro.y)/d.y*d;
            if(i == 0)
            {
                b.p *= exp(-(wet ? FOG*t : mistDepth(S, d, t)));
                float ior = waterIOR(mix(.05, .95, k < 3*BEAMTEXELS ? .5 : float(k - 3*BEAMTEXELS)/float(SPECTRUM)));
                eta = wet ? ior : 1.0/ior;
            }
            float f = splitRay(d, n, eta, refl[i], refr[i]);
            if(k >= 3*BEAMTEXELS) return vec4(refr[0], 1.0 - f);
            if(i == 0) F = f;
            else if(f == 1.0) refr[i] = refr[0];
        }
        b.o = x[0];
        b.a1 = x[1] - x[0];
        b.a2 = x[2] - x[0];
        if(id == 1) { b.d = refl[0]; b.b1 = refl[1] - b.d; b.b2 = refl[2] - b.d; b.p *= F; }
        else { b.d = refr[0]; b.b1 = refr[1] - b.d; b.b2 = refr[2] - b.d; b.wet = !wet; if(F == 1.0) b.p = 0.0; }
    }
    k -= id*BEAMTEXELS;
    return k == 0 ? vec4(b.o, b.p) : k == 1 ? vec4(b.d, b.wet) : k == 2 ? vec4(b.a1, b.a2.x) : k == 3 ? vec4(b.a2.yz, b.b2.xy) : vec4(b.b1, b.b2.z);
}

void mainImage( out vec4 o, in vec2 fragCoord )
{
    InitGrid(iResolution.xy);
    o = vec4(0.0);
    if(fragCoord.y > iResolution.y - 1.0)
    {
        if(fragCoord.x < float(3*BEAMTEXELS + SPECTRUM + 1)) o = traceLaser(int(fragCoord.x));
        return;
    }
    ivec3 v = dim3from2(ivec2(fragCoord), VOXELS);
    int layer = v.z/(VOXELS.z + 1);
    if(v.x < 0 || layer >= LAYERS) return;
    v.z -= layer*(VOXELS.z + 1);
    bool atFloor = v.z == VOXELS.z;
    
    ivec2 at = WIDE*v.xy - EDGE;
    float more = atFloor ? .15 : .02;
    vec2 lo = vec2(at) - more, hi = lo + float(WIDE) + 2.0*more, s = min(vec2(v.z, v.z + 1)/float(VOXELS.z), 1.0);
    
    // a crease is where a square turns over, and the light also ends at the edge of the mesh. The floor has just windows
    int reach = int(ceil(float(EDGE)*s.y)); // how far a ray can go aside down to here
    ivec2 first = max(at - reach, ivec2(0))/4*4, last = min(at + WIDE + reach, ivec2(CELLS))/4;
    loop(i, 64) { rows[i] = uvec2(0u); left[i] = uvec2(0u); }
    ivec2 a = ivec2(999), b = ivec2(-1);
    range(y, first.y/4, last.y) range(x, first.x/4, last.x)
    {
        if(x >= CELLS/4 || y >= CELLS/4) continue;
        vec4 t = LOAD(iChannel1, ivec2(CELLS + 2 + x, y));
        vec4 way = vec4(min(s.x*t.xy, s.y*t.xy), max(s.x*t.zw, s.y*t.zw)) + vec4(4*x, 4*y, 4*x + 4, 4*y + 4);
        if(any(greaterThan(way.xy, hi)) || any(lessThan(way.zw, lo))) continue;
        loop(i, 16)
        {
            ivec2 k = 4*ivec2(x, y) + ivec2(i & 3, i >> 2);
            vec4 c = vec4(9e9, 9e9, -9e9, -9e9), z = vec4(0.0), w = z;
            loop(j, 4)
            {
                vec3 e = getArea(iChannel1, k + ivec2(j & 1, j >> 1), s.x), f = getArea(iChannel1, k + ivec2(j & 1, j >> 1), s.y);
                c = vec4(min(c.xy, min(e.xy, f.xy)), max(c.zw, max(e.xy, f.xy)));
                z[j] = e.z; w[j] = f.z;
            }
            if(any(greaterThan(c.xy, hi)) || any(lessThan(c.zw, lo))) continue;
            float side = sign(z.x);
            bool crease = atFloor || any(lessThan(min(z*side, w*side), vec4(CREASE))) || any(lessThan(k, ivec2(1))) || any(greaterThan(k, ivec2(CELLS - 2)));
            k -= first;
            uvec2 bit = k.x < 32 ? uvec2(1u << k.x, 0u) : uvec2(0u, 1u << (k.x - 32));
            rows[k.y] |= bit;
            if(crease) left[k.y] |= bit;
            a = min(a, k); b = max(b, k);
        }
    }
    if(b.x < 0) return;
    range(y, a.y, b.y) folds[y] = left[y];
    
    ivec2 size = b - a, win[LAYERS];
    int n = cover(atFloor ? LAYERS : LAYERS - 1, a, b, win), scale = 1;
    if(n > LAYERS)
    {
        // too many creases: one window for all, a bit stands for several squares
        n = 1;
        win[0] = a;
        scale = size.x < 8 && size.y < 9 ? 1 : size.x < 16 && size.y < 18 ? 2 : size.x < 32 && size.y < 36 ? 4 : 8;
    }
    else if(!atFloor)
    {
        if(layer == n)
        {
            // all that is not in a crease changes slowly: a linear function
            mat4 r0 = mat4(0.0), r1 = r0;
            vec3 all = vec3(0.0);
            vec2 mid = vec2(at) + .5*float(WIDE);
            range(y, a.y, b.y) loop(h, 2)
            {
                uint row = rows[y][h] & ~folds[y][h];
                loop(g, 32)
                {
                    if(row == 0u) break;
                    uint low = row & (~row + 1u);
                    row ^= low;
                    ivec2 k = first + ivec2(int(log2(float(low)) + .5) + 32*h, y);
                    vec3 A = getArea(iChannel1, k, s.x), B = getArea(iChannel1, k + ivec2(1, 0), s.x), C = getArea(iChannel1, k + ivec2(0, 1), s.x), D = getArea(iChannel1, k + 1, s.x),
                         E = getArea(iChannel1, k, s.y), F = getArea(iChannel1, k + ivec2(1, 0), s.y), G = getArea(iChannel1, k + ivec2(0, 1), s.y), H = getArea(iChannel1, k + 1, s.y);
                    vec4 z0 = 1.0/abs(vec4(A.z, B.z, C.z, D.z)), z1 = 1.0/abs(vec4(E.z, F.z, G.z, H.z));
                    A.xy = (A.xy - mid)*2.0/float(WIDE); B.xy = (B.xy - mid)*2.0/float(WIDE); C.xy = (C.xy - mid)*2.0/float(WIDE); D.xy = (D.xy - mid)*2.0/float(WIDE);
                    E.xy = (E.xy - mid)*2.0/float(WIDE); F.xy = (F.xy - mid)*2.0/float(WIDE); G.xy = (G.xy - mid)*2.0/float(WIDE); H.xy = (H.xy - mid)*2.0/float(WIDE);
                    vec3 color = lightColor(float(k.x) + .5);
                    addTriangle(A.xy, B.xy, C.xy, z0.xyz, color, r0, all);
                    addTriangle(D.xy, C.xy, B.xy, z0.wzy, color, r0, all);
                    addTriangle(E.xy, F.xy, G.xy, z1.xyz, color, r1, all);
                    addTriangle(H.xy, G.xy, F.xy, z1.wzy, color, r1, all);
                }
            }
            o = fit(r0, r1, all);
            return;
        }
        range(y, a.y, b.y) rows[y] = folds[y];
        n++;
    }
    if(layer >= n) return;
    
    ivec2 w = win[layer];
    uvec3 bits = uvec3(0u);
    loop(j, 9*scale)
    {
        if(w.y + j > b.y) break;
        uvec2 r = rows[w.y + j];
        // what a window before has does not count again
        if(scale == 1) loop(k, layer) if(w.y + j >= win[k].y && w.y + j < win[k].y + 9)
        {
            int x = win[k].x;
            r &= ~(x > 31 ? uvec2(0u, 255u << (x - 32)) : uvec2(255u << x, x > 24 ? 255u >> (32 - x) : 0u));
        }
        loop(k, scale)
        {
            if(w.x + 8*k > 63) break;
            uint e = eight(r, w.x + 8*k);
            if(e == 0u) continue;
            loop(x, 8) if((e >> x & 1u) == 1u)
            {
                int i = (8*k + x)/scale + 8*(j/scale);
                bits[i/24] |= 1u << (i % 24);
            }
        }
    }
    w += first;
    o = vec4(vec3(bits), w.x + 512*w.y + 262144*(scale/2) + (layer < n - 1 ? 1 << 21 : 0));
}
