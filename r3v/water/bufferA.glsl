//controller, laser and waves. iChannel0 = Buffer A, 3 = Keyboard

//Keyboard constants
const int keyLe = 37, keyUp = 38, keyRi = 39, keyDn = 40, keyA = 65, keyB = 66, keyC = 67, keyD = 68, keyE = 69, keyF = 70, keyG = 71, keyH = 72, keyI = 73, keyJ = 74, keyK = 75, keyL = 76, keyM = 77, keyN = 78, keyO = 79, keyP = 80, keyQ = 81, keyR = 82, keyS = 83, keyT = 84, keyU = 85, keyV = 86, keyW = 87, keyX = 88, keyY = 89, keyZ = 90;

bool pressed(int k) 
{
    return texelFetch(iChannel3, ivec2(k, 0), 0).x > 0.5;
}

const float force =25.0;
const float mouse_sens = 100.0;
const float roll_speed = 0.5;

void controller( out vec4 o, in vec2 p )
{
    o = get(p.x);

    //get camera data
    vec3 cp = get(CamP).xyz;
    vec4 ca = get(CamA);
    
    float mode = 0.0;
    if(pressed(keyN) || get(Key).x != lightKey()) mode = 1.0;
    if(pressed(keyR) || get(PrevMouse).zw != iResolution.xy) mode = 2.0;
    
    //initialization
    bool start = iFrame < 10;
    if(start)
    {
        cp = vec3(-1.415, .593, 2.523);
        vec3 z = normalize(vec3(.508, .074, -.858));
        ca = aa2q(vec3(0,1,0), -.5*atan(z.x, z.z));
        ca = qq2q(ca, aa2q(getCam(ca)*vec3(1,0,0), .5*asin(z.y)));
        mode = 2.0;
        
        //laser
        vec3 rd = normalize(vec3(.555, -.8, .23));
        if(p.x == RayO) o = vec4(vec3(-.672, TOP, -.151) - 2.2*rd, 0);
        if(p.x == RayD) o = vec4(rd, 0);
    }
    
    mat3 cam = getCam(ca);
    
    //get velocities
    vec3 cv = start ? vec3(0.0) : get(CamV).xyz;
    
    float dt = 1./60.0;
    //update position
    if(pressed(keyW)) cv += force*dt*cam*vec3(0,0,1);
    if(pressed(keyS)) cv += force*dt*cam*vec3(0,0,-1);
    if(pressed(keyA)) cv += force*dt*cam*vec3(-1,0,0);
    if(pressed(keyD)) cv += force*dt*cam*vec3(1,0,0);
    
    cp += dt*cv;
    cv += -cv*tanh(10.0*dt);
    
    //update camera orientation
    vec2 dmouse = dt*mouse_sens*(iMouse.xy - get(PrevMouse).xy)/iResolution.x;
    
    if(length(dmouse) < 0.1)
    {
        //rotate around y ax
        ca = qq2q(ca, aa2q(cam*vec3(0,1,0), -dmouse.x)); 
        //rotate around x ax
        ca = qq2q(ca, aa2q(cam*vec3(1,0,0), dmouse.y));
    }
    
    //roll camera
    if(pressed(keyQ)) ca = qq2q(ca, aa2q(cam*vec3(0,0,1), -roll_speed*dt)); 
    if(pressed(keyE)) ca = qq2q(ca, aa2q(cam*vec3(0,0,1), roll_speed*dt)); 
    
    //N: the laser is at the camera
    if(pressed(keyN))
    {
        vec3 ro = cp + 0.05*cam*vec3(1,1,0);
        if(p.x == RayO) o = vec4(ro.x, max(ro.y, .02), ro.z, 0);
        if(p.x == RayD) o = vec4(cam*vec3(0,0,1), 0);
    }
    
    if(p.x == CamP) o = vec4(cp, mode);
    if(p.x == CamA) o = ca;
    if(p.x == CamV) o = vec4(cv, 0.0);
    if(p.x == PrevMouse) o = vec4(iMouse.xy, iResolution.xy);
    if(p.x == Key) o = vec4(lightKey());
    
    //frames in the grid
    mode = get(CamP).w;
    float m = get(Samples).x + 1.0;
    if(p.x == Samples) o = vec4(iFrame == 0 || mode == 2.0 ? 0.0 : mode == 1.0 ? min(m, 8.0) : m);
    
    //P stops the waves
    vec4 t = get(Time);
    bool key = pressed(keyP);
    if(p.x == Time) o = iFrame == 0 ? vec4(0) : vec4(t.x + (t.y > .5 ? 0.0 : SPEED/60.0), key && t.z < .5 ? 1.0 - t.y : t.y, key, 0);
}

//waves. x = height, y = its speed, both in metres and seconds

float height(ivec2 p)
{
    p = clamp(p, ivec2(0), ivec2(WAVES - 1)); // the wall reflects them
    return LOAD(iChannel0, p + ivec2(0, 1)).x;
}

const float WAVE_SPEED = .28;

// x = to its middle, s = size
void drop(inout vec2 field, vec2 x, float s, float speed)
{
    float q = dot(x, x)/(s*s);
    field.y -= speed*(1.0 - .5*q)*exp(-.5*q);     // nothing comes in: the mean is 0
}

vec2 waves(ivec2 p)
{
    vec2 field = LOAD(iChannel0, p + ivec2(0, 1)).xy;
    float dt = SPEED/60.0, size = 2.0*SIDE/float(WAVES);
    if(get(Time).y > .5) return field;
    
    //average of the neighbor pixels
    float avg = 0.25*(height(p + ivec2(0,1)) + height(p - ivec2(0,1)) + height(p + ivec2(1,0)) + height(p - ivec2(1,0)));
    
    // the average of the amplitude around minus the amplitude here is the force acting on this pixel amplitude
    field.y += dt*(4.0*sqr(WAVE_SPEED/size)*(avg - field.x) - .25*field.y - .5*field.x); // and a weak spring keeps the mean at 0
    field.x += dt*field.y;
    
    //drops
    vec2 x = (vec2(p) + .5)*size - SIDE;
    int beat = int(get(Time).x*2.2);
    if(beat != int((get(Time).x - dt)*2.2) || iFrame < 4)
    {
        rng_initialize(vec2(77, 7), iFrame < 4 ? iFrame : beat + 10);
        vec4 r = vec4(rand2(), rand2());
        drop(field, x - (2.0*r.xy - 1.0)*SIDE, mix(.076, .13, r.z), .35*DROPS);
    }
    
    //B: a drop where the camera looks
    if(pressed(keyB))
    {
        vec3 ro, rd;
        getRay(iChannel0, vec2(0.0), ro, rd);
        float t = (TOP - ro.y)/rd.y;
        vec3 q = ro + t*rd;
        if(t < 0.0 || any(greaterThan(abs(q.xz), vec2(SIDE)))) q = ro - ro.y/rd.y*rd;
        drop(field, x - q.xz, .08, .02);
    }
    return field;
}

void mainImage( out vec4 o, in vec2 p )
{
    InitGrid(iResolution.xy);
    p = floor(p);
    o = vec4(0.0);
    if(p.y == 0.0)
    {
        if(p.x < NAddr) controller(o, p);
        return;
    }
    ivec2 i = ivec2(p) - ivec2(0, 1);
    if(iFrame > 0 && i.x < WAVES && i.y < WAVES) o.xy = waves(i);
}
