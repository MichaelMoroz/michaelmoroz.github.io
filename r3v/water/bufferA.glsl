//controller and waves. The first row has the controller, and the waves are over it

//Keyboard constants
const int keyLe = 37, keyUp = 38, keyRi = 39, keyDn = 40, keyA = 65, keyB = 66, keyC = 67, keyD = 68, keyE = 69, keyF = 70, keyG = 71, keyH = 72, keyI = 73, keyJ = 74, keyK = 75, keyL = 76, keyM = 77, keyN = 78, keyO = 79, keyP = 80, keyQ = 81, keyR = 82, keyS = 83, keyT = 84, keyU = 85, keyV = 86, keyW = 87, keyX = 88, keyY = 89, keyZ = 90;

bool pressed(int k) 
{
    return texelFetch(ch3, ivec2(k, 0), 0).x > 0.5;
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
    
    //initialization
    bool start = iFrame < 10;
    if(start)
    {
        cp = vec3(-1.415, 0.593, 2.523);
        vec3 z = normalize(vec3(0.508, 0.074, -0.858));
        ca = aa2q(vec3(0,1,0), -0.5*atan(z.x, z.z));
        ca = qq2q(ca, aa2q(getCam(ca)*vec3(1,0,0), 0.5*asin(z.y)));
        
        //laser
        vec3 rd = normalize(vec3(0.555, -0.8, 0.23));
        if(p.x == RayO) o = vec4(vec3(-0.672, WATER_LEVEL, -0.151) - 2.2*rd, 0);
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
    
    //laser from the camera
    if(pressed(keyN))
    {
        vec3 ro = cp + 0.05*cam*vec3(1,1,0);
        if(p.x == RayO) o = vec4(ro.x, max(ro.y, 0.02), ro.z, 0);
        if(p.x == RayD) o = vec4(cam*vec3(0,0,1), 0);
    }
    
    if(p.x == CamP) o = vec4(cp, 0.0);
    if(p.x == CamA) o = ca;
    if(p.x == CamV) o = vec4(cv, 0.0);
    if(p.x == PrevMouse) o = vec4(iMouse.xy, 0.0, 0.0);
    
    //P stops the waves. x = time, y = is it stopped, z = was the key pressed
    if(p.x == Time)
    {
        bool key = pressed(keyP);
        if(key && o.z < 0.5) o.y = 1.0 - o.y;
        if(o.y < 0.5) o.x += SPEED/60.0;
        o.z = float(key);
        if(iFrame == 0) o = vec4(0.0);
    }
}

//unstable if the waves move more than 0.7 pixels per frame
const float wave_speed = 0.27;

//waves, x = height, y = velocity
float getWave(ivec2 p)
{
    return LOAD(ch0, clamp(p, ivec2(0), ivec2(WAVE_RES - 1)) + ivec2(0, 1)).x;
}

//x = distance from the center, s = size. The average is 0, so there is no water added
float Drop(vec2 x, float s)
{
    float q = dot(x, x)/(s*s);
    return (1.0 - 0.5*q)*exp(-0.5*q);
}

vec2 Waves(ivec2 p)
{
    vec2 field = LOAD(ch0, p + ivec2(0, 1)).xy;
    vec4 time = get(Time);
    if(time.y > 0.5) return field;

    //average of the neighbor pixels
    float avg = 0.25*(getWave(p + ivec2(0,1)) + getWave(p - ivec2(0,1)) + getWave(p + ivec2(1,0)) + getWave(p - ivec2(1,0)));

    // the average of the amplitude around minus the amplitude here is the force acting on this pixel amplitude
    float dt = SPEED/60.0, size = 2.0*LIGHT_SIZE/float(WAVE_RES);
    float force = 4.0*sqr(wave_speed/size)*(avg - field.x);
    field.y += dt*(force - 0.25*field.y - 0.5*field.x); //with damping, and a weak spring
    field.x += dt*field.y;

    //drops
    vec2 x = (vec2(p) + 0.5)*size - LIGHT_SIZE;
    int beat = int(time.x*2.2);
    if(beat != int((time.x - dt)*2.2) || iFrame < 4)
    {
        rng_initialize(vec2(77, 7), iFrame < 4 ? iFrame : beat + 10);
        vec2 pos = (2.0*rand2() - 1.0)*LIGHT_SIZE;
        field.y -= 0.35*DROPS*Drop(x - pos, mix(0.076, 0.13, rand2().x));
    }

    //drop where the camera looks, at the surface or at the floor
    if(pressed(keyB))
    {
        vec3 ro, rd;
        getRay(ch0, vec2(0.0), ro, rd);
        float t = (WATER_LEVEL - ro.y)/rd.y;
        vec2 pos = ro.xz + t*rd.xz;
        if(t < 0.0 || any(greaterThan(abs(pos), vec2(LIGHT_SIZE)))) pos = ro.xz - ro.y/rd.y*rd.xz;
        field.y -= 0.02*Drop(x - pos, 0.08);
    }
    return field;
}

void mainImage( out vec4 o, in vec2 p )
{
    InitGrid(R);
    p = floor(p);
    o = vec4(0.0);
    if(p.y == 0.0)
    {
        if(p.x < NAddr) controller(o, p);
        return;
    }
    ivec2 i = ivec2(p) - ivec2(0, 1);
    if(iFrame > 0 && i.x < WAVE_RES && i.y < WAVE_RES) o.xy = Waves(i);
}
