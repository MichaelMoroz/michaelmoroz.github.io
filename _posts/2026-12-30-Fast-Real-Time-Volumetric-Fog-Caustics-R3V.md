---
layout: post
title: "Fast real-time volumetric fog caustics: R3V"
image: r3v-cover.jpg
---

I'm currently investigating a way of how to make volumetric rendering of caustics an order of magnitude faster. Voxel grids seemed very promising, with them we can do everything in world space, and its much easier to denoise and render like that!

Examples of shadertoys using the tech from this article:

- [Water caustics shadertoy](https://www.shadertoy.com/view/7c2fzR)
- [Laser caustics shadertoy](https://www.shadertoy.com/view/Ncjfzz)

<style>
.toy { margin: 25px 0; }
.toy-view { position: relative; aspect-ratio: 16/9; background: #111 center/cover; overflow: hidden; }
.toy-view canvas { display: block; width: 100%; height: 100%; opacity: 0; transition: opacity .6s; cursor: grab; touch-action: pan-y; outline: none; }
.toy-view canvas:active { cursor: grabbing; }
.toy-view canvas:focus-visible { box-shadow: inset 0 0 0 2px #4183C4; }
.toy-view canvas:fullscreen { object-fit: contain; background: #000; }
.toy-live canvas { opacity: 1; }
.toy-play { display: none; position: absolute; left: 50%; top: 50%; transform: translate(-50%, -50%); padding: 12px 26px; border: 0; border-radius: 5px; background: #4183C4; color: #fff; font: inherit; cursor: pointer; }
.toy-waiting .toy-play { display: block; }
.toy-waiting .toy-full { display: none; }
.toy-status { position: absolute; left: 12px; bottom: 10px; color: #fff; font-size: 15px; text-shadow: 0 0 4px #000; pointer-events: none; }
.toy-full { position: absolute; right: 10px; bottom: 10px; padding: 4px 10px; border: 0; border-radius: 5px; background: rgba(0, 0, 0, .45); color: #fff; font: 15px Helvetica, Arial, sans-serif; cursor: pointer; }
.toy-caption { margin: 10px 0 4px; text-align: center; font-style: italic; color: #666; }
.toy-keys { margin: 4px 0; text-align: center; font-size: 15px; color: #666; }
.toy details { margin-top: 8px; font-size: 15px; color: #666; }
.toy summary { cursor: pointer; color: #4183C4; text-align: center; }
.toy-sliders { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 4px 30px; margin-top: 10px; }
.toy-sliders label { display: grid; grid-template-columns: 95px 1fr 50px; align-items: center; gap: 8px; }
.toy-sliders input { width: 100%; min-width: 0; accent-color: #4183C4; }
.entry .MJXp-display, .entry .MJXc-display, .entry .MathJax_Display { overflow-x: auto; overflow-y: hidden; }
</style>

<div class="toy" data-src="{{ site.baseurl }}/r3v/water">
  <div class="toy-view" style="background-image: url({{ site.baseurl }}/images/r3v-water.jpg)">
    <canvas tabindex="0" aria-label="Wave simulation driving the caustics"></canvas>
    <div class="toy-status"></div>
    <button type="button" class="toy-play">Start the demo</button>
    <button type="button" class="toy-full">Fullscreen</button>
  </div>
  <p class="toy-caption">Wave simulation driving the caustics with a white "laser" shining inside as well</p>
  <p class="toy-keys">Drag to look around. Click on it for the keys: WASD moves, Q and E roll, N shines the laser from the camera, B makes a drop, P stops the waves</p>
  <details><summary>Settings</summary><div class="toy-sliders"></div></details>
</div>
<script type="module" src="{{ site.baseurl }}/r3v/player.js"></script>

The idea is to also store the "high intensity high contrast rays" in a secondary grid, where they can be sampled analytically and correct the error that storing the light in the grid creates. This is similar to [P3M](https://en.wikipedia.org/wiki/P3M), where you compute the forces between particles by first summing the contributions from neighboring particles and then adding the contribution from the grid for all the far-away particles. That's why I call this method R3V, for ray-ray ray-voxel: P3M stands for particle-particle particle-mesh, but here we have the view ray and the beams instead of the particles, and the voxel grid instead of the mesh.

To make this nearly exact, we store only the blurred version of the illumination. To reconstruct the actual signal, we sum it together with the difference: the analytical contribution from the beam minus the analytical blurred version of it.

The signal here is the light that the fog scatters at a distance $$h$$ from a thin beam. It falls off as $$1/h$$, so this is what gets split:

$$\frac{1}{h} = K(h) + \left(\frac{1}{h} - K(h)\right)$$

$$K$$ goes to the grid, and the part in the brackets is added analytically. $$K$$ is a polynomial inside of the blur radius $$R$$, and exactly $$1/h$$ beyond it:

$$K(h) = \frac{1}{R}\left(\frac{15}{4} - 5\,\frac{h^2}{R^2} + \frac{9}{4}\,\frac{h^4}{R^4}\right), \quad h < R$$

This is not a Gaussian, because a Gaussian never ends. At $$R$$ the polynomial has the same value and the same slope as $$1/h,$$ and its integral over the disk is the same too. So the grid has all of the energy, and the analytical correction is exactly zero beyond $$R$$.

<center><img src="{{ site.baseurl }}/images/r3v-split.svg" alt="The 1/h falloff of a thin beam split into a blurred part in the grid and an analytic difference"></center>

<center><img src="{{ site.baseurl }}/images/r3v-parts.png" alt="The grid, the difference, the beams, and their sum"></center>

To make sure that there are no visible aliasing artifacts, I am using a blur kernel with a radius of 3 cells, such that the voxel size doesn't have much of an influence. Of course, in that case, you need to go over the entire neighborhood of voxels, so each beam is stored in every block that is closer than 3 cells to it, and the loop only goes over the blocks along the view ray. But since the contribution in the grid is blurred, it is sufficient to simply reconstruct an approximate cubic fit to more widely distributed samples, such that the performance is quite good.

<center><img src="{{ site.baseurl }}/images/r3v-lookup.svg" alt="Blocks along the view ray and blocks that list the beam"></center>

This volumetric grid does not need reprojection, because it is fixed in the world, and everything is static in this scene. And even if the scene were moving, it would be significantly easier to reproject, because in that case you would simply need to advect the signal. If you need to, you can decompose it into multiple channels, where each channel is attached to one or many changing lights. And those can be advected separately and then added together.

That grid is also used as a radiance cache, so the convergence is faster, and we can get "infinite" bounces.

<center><img src="{{ site.baseurl }}/images/r3v-frames.jpg" alt="The same view after 1, 8, 64 and 1024 frames"></center>

I suspect this should be fast enough to run in VR. Though ideally I would also potentially use this with a sparse voxel grid, such that it's more localized where you need it.

Another thing that I'm currently working on is trying to get solid angle beams into the grid as well. Of course, if they're too large, then we can simply skip them and put them in the voxel grid. The analytical part is only required for the parts of the solid beam where it's sharp: at its edges, and where it's narrower than the 3 voxel limit.

<center><img src="{{ site.baseurl }}/images/r3v-solid.svg" alt="A wide beam is only sharp at its edges, a narrow one everywhere"></center>

An appendix I forgot about: for this to work correctly, we need to trace a single path for the light, which in the case of laser beams is just a segmented path. If it's a line source, like a sweeping laser, then we trace a segmented beam, which consists of these segments, or beamlets, basically. And for actual normal light sources (by normal, I mean the ones that you usually see in real life, like a light bulb), you split the light into solid angle triangles, like prisms that go out of the light source.

These are approximations, but they are not Monte Carlo. They need to be non-random, such that the contribution from those isn't jittering between frames, because we are not using Monte Carlo for the main camera. We can use Monte Carlo for the grid, but not for this. Of course, that means that we are limited to the resolution of this discretization into parts: where the light goes through curved glass, it is interpolated between the traced rays. But that's a good trade-off.

## The math

You need to compute 3 integrals for each pixel: the direct light that comes from the beam, the light that scatters one more time around the beam, and the grid itself. All of this is deterministic, so it doesn't require Monte Carlo.

### Why 1/h?

The $$1/h$$ comes from integrating over a segment of a beam, assuming that the segment doesn't decrease in amplitude. We can estimate it as a simple radial integral, which is simply $$\theta/h$$, where $$\theta$$ is the angle that the beam takes up as seen from a point:

$$\int_0^L \frac{dt}{h^2 + (t - z)^2} = \frac{1}{h}\left(\arctan\frac{L - z}{h} + \arctan\frac{z}{h}\right) = \frac{\theta}{h}$$

$$h$$ is the distance to the beam, $$L$$ is the length of the segment, and $$z$$ is the closest point on it. $$\theta$$ changes slowly if the beam is long enough compared to $$h$$, so $$1/h$$ is the only part that we're interested in.

### The scattered light

The scattered light from the beam itself is slightly more complicated. For this, we need to integrate over the view ray.

<center><img src="{{ site.baseurl }}/images/r3v-viewray.svg" alt="The integral over the view ray inside of the blur radius"></center>

$$d$$ is the distance between the view ray and the beam at their closest points, and $$\alpha$$ is the angle between them. With $$s$$ being the distance along the view ray from the closest point, $$x = s \sin\alpha$$, and the distance to the beam is:

$$h(x) = \sqrt{d^2 + x^2}$$

Assuming that everything else in here changes slowly, the angle, the density of the fog, and how much light is passing through, we can just approximate their product as a simple linear relationship, $$A + Bx$$. Then we integrate over the segment:

$$\int \frac{A + B x}{\sqrt{d^2 + x^2}}\,dx = A\,\operatorname{arsinh}\frac{x}{d} + B\,\sqrt{d^2 + x^2}$$

The blurred version $$K(h)$$ is already in the grid, so we integrate the difference:

$$\int (A + B x)\left(\frac{1}{h} - K(h)\right) dx = A\,F_0(x) + B\,F_1(x)$$

$$F_0 = \operatorname{arsinh}\frac{x}{d} - \frac{x}{R}\left[\frac{15}{4} - 5\left(e + \frac{y}{3}\right) + \frac{9}{4}\left(e^2 + \frac{2ey}{3} + \frac{y^2}{5}\right)\right]$$

$$F_1 = h - R\,u\left(\frac{15}{8} - \frac{5}{4}\,u + \frac{3}{8}\,u^2\right)$$

Here $$e = d^2/R^2$$, $$y = x^2/R^2$$ and $$u = e + y$$. We do this for a few segments of the view ray inside of the blur radius $$R$$, and divide the sum by $$\sin\alpha$$. The squared width of the beam is added to $$d^2$$, so that this doesn't become infinite.

### The beam itself

And lastly, we need to compute the integral of the camera ray through the beam. Assuming the beam is just a Gaussian, a radial, cylindrical Gaussian, we can just integrate over that, and that is a known integral with the error function:

$$\int_{x_0}^{x_1} \frac{e^{-(d^2 + x^2)/2w^2}}{2\pi w^2}\,\frac{dx}{\sin\alpha} = \frac{e^{-d^2/2w^2}}{\sqrt{2\pi}\,w\,\sin\alpha}\cdot\frac{1}{2}\left[\operatorname{erf}\frac{x_1}{\sqrt{2}\,w} - \operatorname{erf}\frac{x_0}{\sqrt{2}\,w}\right]$$

$$w$$ is the width of the Gaussian, and $$x_0$$ and $$x_1$$ are the ends of the camera ray. If the ray goes all the way through the beam, the part with the error function is just 1, and the light that comes to the camera is:

$$\frac{\sigma_s\,\Phi\,T}{4\pi\,\sin\alpha}\;\frac{1}{\sqrt{2\pi}\,w}\,e^{-d^2/2w^2}$$

$$\Phi$$ is the power of the beam, $$\sigma_s$$ is the scattering coefficient of the fog, and $$T$$ is how much light is passing through. If the light is spread out between two neighboring rays, like in the rainbow, then we also integrate the Gaussian between their distances $$d_1$$ and $$d_2$$, which is the error function again:

$$\frac{1}{2\,(d_1 - d_2)}\left[\operatorname{erf}\frac{d_1}{\sqrt{2}\,w} - \operatorname{erf}\frac{d_2}{\sqrt{2}\,w}\right]$$

### The grid

That was all that is required for the beam. Now we also need to integrate over the grid, for which we simply fit a cubic over each segment and sum up the integrals of those. That is just simply Simpson's 3/8 rule:

$$\int_0^{3\Delta} f\,dt \approx \frac{3\Delta}{8}\left(f_0 + 3f_1 + 3f_2 + f_3\right)$$

$$\Delta$$ is the distance between the samples.
