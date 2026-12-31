// Runs a multipass Shadertoy shader in the page: <div class="toy" data-src="folder with the .glsl tabs">
// Each frame draws Buffer A, B, C, D and then the image. Inputs of each tab, iChannel0 to 3:
const PASSES = {
  bufferA: ['bufferA', null, null, 'keyboard'],
  bufferB: ['bufferA'],
  bufferC: ['bufferA', 'bufferB', 'bufferC', 'bufferD'],
  bufferD: ['bufferA', 'bufferB', 'bufferC', 'bufferD'],
  image: ['bufferA', 'bufferB', 'bufferC', 'bufferD']
};
const BUFFERS = Object.keys(PASSES).filter(name => name != 'image');
const KEYS = 'WASDQENBPR', STEP = 1000 / 60, MIN_WIDTH = 640, START_WIDTH = 1280, MAX_WIDTH = 2560;
const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
uniform vec3 iResolution; uniform float iTime; uniform int iFrame; uniform vec4 iMouse;
uniform sampler2D iChannel0, iChannel1, iChannel2, iChannel3;
out vec4 outColor;
`;
const VERTEX = `#version 300 es
void main() { gl_Position = vec4(vec2(gl_VertexID % 2, gl_VertexID / 2)*4.0 - 1.0, 0, 1); }`;

class Toy {
  constructor(root) {
    this.root = root;
    this.canvas = root.querySelector('canvas');
    this.status = root.querySelector('.toy-status');
    this.sliders = {};
    this.keys = new Uint8Array(256*3);
    this.mouse = [0, 0];
    this.frame = 0;
    this.visible = false;
    // it never starts by itself: it needs all of the GPU, and most people are here to read
    this.wanted = false;
    this.root.classList.add('toy-waiting');

    this.pause = root.querySelector('.toy-pause') ?? document.createElement('button');
    root.querySelector('.toy-play').onclick = () => { root.classList.remove('toy-waiting'); this.play(true); };
    this.pause.onclick = () => this.play(!this.wanted);
    root.querySelector('.toy-full').onclick = () => { this.canvas.requestFullscreen?.(); this.canvas.focus(); };
    // a third of it has to be visible, or it has to fill half of a small window
    new IntersectionObserver(e => { const { intersectionRatio, intersectionRect } = e[e.length - 1]; this.visible = intersectionRatio > .33 || intersectionRect.height > innerHeight/2; this.update(); },
      { threshold: [...Array(21).keys()].map(i => i/20) }).observe(this.canvas);
    for (const event of ['visibilitychange', 'fullscreenchange']) document.addEventListener(event, () => this.update());
    this.input();
  }

  play(on) { this.wanted = on; this.pause.textContent = on ? 'Pause' : 'Play'; if (on) this.canvas.focus({ preventScroll: true }); this.update(); }

  // loads it the first time, afterwards it only runs while it can be seen
  update() {
    const run = this.wanted && (this.visible || document.fullscreenElement == this.canvas) && !document.hidden;
    if (run && !this.loading) this.loading = this.load().catch(e => { console.error(e); this.fail(); });
    if (run && this.ready && !this.running) { this.running = true; this.last = performance.now(); this.due = 0; const id = this.id = (this.id ?? 0) + 1; requestAnimationFrame(t => this.loop(t, id)); }
    if (!run) this.running = false;
  }

  fail() { this.running = false; this.ready = false; this.wanted = false; this.root.classList.remove('toy-live', 'toy-waiting'); this.root.querySelector('.toy-buttons')?.remove(); this.status.textContent = 'The demo could not start: it needs WebGL 2 with float textures'; }

  async load() {
    this.status.textContent = 'Compiling the shaders…';
    const gl = this.gl = this.canvas.getContext('webgl2', { antialias: false, alpha: false, powerPreference: 'high-performance' });
    if (!gl || !gl.getExtension('EXT_color_buffer_float') || !gl.getExtension('OES_texture_float_linear')) return this.fail();
    this.canvas.addEventListener('webglcontextlost', () => this.fail());
    this.parallel = gl.getExtension('KHR_parallel_shader_compile');

    const text = async name => { const r = await fetch(`${this.root.dataset.src}/${name}.glsl`, { cache: 'no-cache' }); if (!r.ok) throw new Error(`${name}: ${r.status}`); return r.text(); };
    const names = Object.keys(PASSES), [common, ...tabs] = await Promise.all(['common', ...names].map(text));
    // "#define NAME /*slider min=0 max=1*/ 0.5" becomes a uniform with a slider
    const shared = common.replace(/^(#define (\w+)\b[^\n]*?)\/\*slider min=(\S+) max=(\S+?)\*\/\s*([\d.]+)/gm, (_, define, name, min, max, value) => { this.addSlider(name, +min, +max, +value); return `${define}u_${name}`; });
    const uniforms = Object.keys(this.sliders).map(name => `uniform float u_${name};\n`).join('');
    const programs = await Promise.all(tabs.map((tab, i) => this.program(names[i], `${HEAD}${uniforms}#line 1 1\n${shared}\n#line 1 0\n${tab}\nvoid main() { mainImage(outColor, gl_FragCoord.xy); }`)));
    this.programs = Object.fromEntries(names.map((name, i) => [name, programs[i]]));

    this.keyboard = gl.createTexture();
    this.uploadKeys();
    this.resize(Math.min(this.screenWidth(), START_WIDTH));
    this.ready = true;
    this.status.textContent = '';
    this.update();
  }

  async program(name, source) {
    const gl = this.gl, program = gl.createProgram(), shaders = [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, source]].map(([type, src]) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(program, s); return s; });
    gl.linkProgram(program);
    if (this.parallel) while (!gl.getProgramParameter(program, this.parallel.COMPLETION_STATUS_KHR) && !gl.isContextLost()) await new Promise(r => setTimeout(r, 20));
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(`${name}: ${gl.getShaderInfoLog(shaders[1])}${gl.getProgramInfoLog(program)}`);
    const at = u => gl.getUniformLocation(program, u);
    return { program, resolution: at('iResolution'), time: at('iTime'), frame: at('iFrame'), mouse: at('iMouse'), channels: [0, 1, 2, 3].map(i => at(`iChannel${i}`)), sliders: Object.keys(this.sliders).map(k => [k, at(`u_${k}`)]) };
  }

  // of the canvas, in pixels of the screen
  screenWidth() { return Math.min(MAX_WIDTH, Math.max(MIN_WIDTH, Math.round(this.canvas.clientWidth*devicePixelRatio))); }

  // two textures for each buffer: the last frame is read while the new one is drawn
  resize(width) {
    const gl = this.gl, height = Math.round(width*9/16), last = this.buffers;
    this.canvas.width = width; this.canvas.height = height;
    const create = () => {
      const texture = gl.createTexture(), target = gl.createFramebuffer();
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, texture); gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, width, height);
      for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, filter, gl.LINEAR);
      for (const wrap of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, wrap, gl.CLAMP_TO_EDGE);
      gl.bindFramebuffer(gl.FRAMEBUFFER, target); gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, texture, 0);
      return { texture, target };
    };
    this.buffers = Object.fromEntries(BUFFERS.map(name => [name, [create(), create()]]));
    if (!last) return;

    // Buffer A has the camera and the waves, always at the same pixels. The light is computed from them again, a bounce in each step
    gl.bindFramebuffer(gl.READ_FRAMEBUFFER, last.bufferA[0].target); gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, this.buffers.bufferA[0].target);
    gl.blitFramebuffer(0, 0, MIN_WIDTH, MIN_WIDTH*9/16, 0, 0, MIN_WIDTH, MIN_WIDTH*9/16, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    for (const b of Object.values(last)) for (const t of b) { gl.deleteTexture(t.texture); gl.deleteFramebuffer(t.target); }
    this.drawBuffer('bufferB');
    for (let i = 0; i < 10; i++) this.drawBuffer('bufferD');
  }

  draw(name, target) {
    const gl = this.gl, p = this.programs[name], { width, height } = this.canvas;
    gl.useProgram(p.program); gl.bindFramebuffer(gl.FRAMEBUFFER, target); gl.viewport(0, 0, width, height);
    gl.uniform3f(p.resolution, width, height, 1); gl.uniform1f(p.time, this.frame/60); gl.uniform1i(p.frame, this.frame); gl.uniform4f(p.mouse, ...this.mouse, 0, 0);
    for (const [k, at] of p.sliders) gl.uniform1f(at, this.sliders[k]);
    PASSES[name].forEach((input, i) => { if (!input) return; gl.activeTexture(gl.TEXTURE0 + i); gl.bindTexture(gl.TEXTURE_2D, input == 'keyboard' ? this.keyboard : this.buffers[input][0].texture); gl.uniform1i(p.channels[i], i); });
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  drawBuffer(name) { this.draw(name, this.buffers[name][1].target); this.buffers[name].reverse(); }

  step() {
    for (const name of BUFFERS) this.drawBuffer(name);
    this.draw('image', null);
    this.frame++;
  }

  // 60 steps per second at most, since the waves and the camera move by a fixed amount in each frame
  loop(now, id) {
    if (!this.running || id != this.id) return;
    requestAnimationFrame(t => this.loop(t, id));
    const passed = now - this.last;
    this.last = now; this.due += passed;
    if (this.due < STEP - 1) return;
    this.due = Math.min(this.due - STEP, STEP);
    this.step();
    if (this.frame == 3) this.root.classList.add('toy-live');
    if (this.frame % 30 == 10) this.measure();
  }

  // how long the GPU needs for a frame. The time between frames would also count when the browser holds them back
  measure() {
    const gl = this.gl, start = performance.now(), sync = gl.fenceSync(gl.SYNC_GPU_COMMANDS_COMPLETE, 0);
    gl.flush();
    const check = () => {
      if (gl.isContextLost()) return;
      if (gl.clientWaitSync(sync, 0, 0) == gl.TIMEOUT_EXPIRED) return void setTimeout(check, 1);
      gl.deleteSync(sync);
      if (this.running) this.adapt(performance.now() - start);
    };
    setTimeout(check, 1);
  }

  // the resolution of the screen if the GPU is fast enough, or as much of it as fits in 16 ms
  adapt(time) {
    const last = this.canvas.width, most = this.screenWidth();
    let width = Math.min(last, most);
    if (time < 10 || time > 28) width = Math.min(most, Math.max(MIN_WIDTH, Math.round(last*Math.min(2, Math.max(.5, Math.sqrt(16/time))))));
    if (width != last) { this.resize(width); this.step(); }
  }

  uploadKeys() {
    const gl = this.gl; if (!this.keyboard) return;
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.keyboard); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 1); gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, 256, 3, 0, gl.RED, gl.UNSIGNED_BYTE, this.keys);
    for (const filter of [gl.TEXTURE_MIN_FILTER, gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D, filter, gl.NEAREST);
  }

  // keys only work after a click on the picture, so the page still scrolls and its shortcuts still work
  input() {
    const c = this.canvas, key = (e, on) => {
      const code = e.code.startsWith('Key') ? e.code.charCodeAt(3) : 0;
      if (!KEYS.includes(String.fromCharCode(code)) || (on && (e.ctrlKey || e.metaKey || e.altKey))) return;
      this.keys[code] = on ? 255 : 0; this.uploadKeys(); e.preventDefault();
    };
    c.addEventListener('keydown', e => key(e, true));
    c.addEventListener('keyup', e => key(e, false));
    c.addEventListener('blur', () => { this.keys.fill(0); this.uploadKeys(); });
    c.addEventListener('pointerdown', e => { c.setPointerCapture(e.pointerId); this.drag = [e.clientX, e.clientY]; });
    c.addEventListener('pointermove', e => {
      if (!this.drag || !e.buttons) return;
      const scale = c.width/c.clientWidth;
      this.mouse[0] += (e.clientX - this.drag[0])*scale; this.mouse[1] -= (e.clientY - this.drag[1])*scale; this.drag = [e.clientX, e.clientY];
    });
    for (const end of ['pointerup', 'pointercancel']) c.addEventListener(end, () => { this.drag = null; });
  }

  addSlider(name, min, max, value) {
    const label = document.createElement('label'), input = document.createElement('input'), title = document.createElement('span'), output = document.createElement('output');
    this.sliders[name] = value;
    title.textContent = name.length < 4 && name != 'AIR' && name != 'FOG' ? name : name[0] + name.slice(1).toLowerCase().replace('_', ' ');
    Object.assign(input, { type: 'range', min, max, step: 'any', value });
    const show = () => { output.textContent = String(+(+input.value).toPrecision(3)); };
    input.oninput = () => { this.sliders[name] = +input.value; show(); };
    label.ondblclick = () => { input.value = value; input.oninput(); };
    show(); label.append(title, input, output); this.root.querySelector('.toy-sliders').append(label);
  }
}

document.querySelectorAll('.toy').forEach(root => { root.toy = new Toy(root); });
