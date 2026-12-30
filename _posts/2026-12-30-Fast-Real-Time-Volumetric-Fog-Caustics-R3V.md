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
.toy-waiting .toy-buttons { display: none; }
.toy-status { position: absolute; left: 12px; bottom: 10px; color: #fff; font-size: 15px; text-shadow: 0 0 4px #000; pointer-events: none; }
.toy-buttons { position: absolute; right: 10px; bottom: 10px; display: flex; gap: 6px; }
.toy-buttons button { padding: 4px 10px; border: 0; border-radius: 5px; background: rgba(0, 0, 0, .45); color: #fff; font: 15px Helvetica, Arial, sans-serif; cursor: pointer; }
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
    <div class="toy-buttons"><button type="button" class="toy-pause">Pause</button><button type="button" class="toy-full">Fullscreen</button></div>
  </div>
  <p class="toy-caption">Wave simulation driving the caustics with a white "laser" shining inside as well</p>
  <p class="toy-keys">Drag to look around. Click on it for the keys: WASD moves, Q and E roll, N shines the laser from the camera, B makes a drop, P stops the waves</p>
  <details><summary>Settings</summary><div class="toy-sliders"></div></details>
</div>
<script type="module" src="{{ site.baseurl }}/r3v/player.js?v=2"></script>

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

$$\Phi$$ is the power of the beam, $$\sigma_s$$ is the scattering coefficient of the fog, and $$T$$ is how much light is passing through.

### Beamlets

If it's a line source, like a sweeping laser, then the light is spread out between neighboring rays, and each pair of them is a beamlet. The rainbow behind the prism is the same thing, there every ray has its own wavelength.

<center><img src="{{ site.baseurl }}/images/r3v-beamlet.svg" alt="A beamlet between two rays, and the distances of the camera ray to both of them"></center>

First we need the distance between the camera ray and each of the two rays. The camera is at $$\mathbf{o}$$ and looks along $$\mathbf{v}$$, the ray of light starts at $$\mathbf{a}$$ and goes along $$\mathbf{u}$$:

$$d = \frac{(\mathbf{a} - \mathbf{o})\cdot(\mathbf{v}\times\mathbf{u})}{\lvert\mathbf{v}\times\mathbf{u}\rvert}$$

This distance has a sign, which is the side on which the ray passes. If $$d_1$$ and $$d_2$$ have different signs, then the camera ray goes through the beamlet, and it does that at $$d_1/(d_1 - d_2)$$ of the way from the first ray to the second one. The light is spread out evenly between the two, so we also integrate the Gaussian between their distances $$d_1$$ and $$d_2$$, which is the error function again:

$$\frac{1}{2\,(d_1 - d_2)}\left[\operatorname{erf}\frac{d_1}{\sqrt{2}\,w} - \operatorname{erf}\frac{d_2}{\sqrt{2}\,w}\right]$$

This replaces the Gaussian in the equation above. If the rays are far apart, it is simply $$1/\lvert d_1 - d_2\rvert$$, and if they are at the same place, it is the Gaussian of a single beam again. So it doesn't become infinite in a caustic, where the rays cross.

### Solid angle triangles

For actual normal light sources, you split the light into solid angle triangles, like prisms that go out of the light source. We trace the 3 rays at the corners of each triangle, $$\mathbf{D}_0$$, $$\mathbf{D}_1$$ and $$\mathbf{D}_2$$, and every ray between them is a mix of those:

$$\mathbf{D} = b_0\mathbf{D}_0 + b_1\mathbf{D}_1 + b_2\mathbf{D}_2, \quad b_0 + b_1 + b_2 = 1$$

<center><img src="{{ site.baseurl }}/images/r3v-triangle.svg" alt="The camera ray goes through a prism of light, and the rays of light that it meets are a line across the triangle"></center>

A ray of the light only meets the camera ray if both are in one plane with the light, which is at $$\mathbf{a}$$:

$$X = (\mathbf{a} - \mathbf{o})\cdot(\mathbf{v}\times\mathbf{D}) = 0$$

$$X$$ is linear over the triangle, so we only need to compute it for the 3 corners. All of the light that the camera ray sees is on the line where $$X = 0$$, and the integral over the camera ray becomes an integral over that line:

$$\int \frac{dt}{r^2} = \iint \delta(X)\,\frac{\Delta}{\lvert\mathbf{D}\rvert^2}\,db_1\,db_2, \quad \Delta = \lvert\mathbf{D}_0\cdot(\mathbf{D}_1\times\mathbf{D}_2)\rvert$$

$$r$$ is the distance to the light, and $$\Delta/\lvert\mathbf{D}\rvert^3$$ is how much solid angle there is for each part of the triangle. Now we need to know how much of the triangle has $$X = 0$$. If we sort the corners, so that $$X_0 \le X_1 \le X_2$$, then it's just a tent:

$$P(0) = \frac{2}{X_2 - X_0}\cdot\begin{cases}\dfrac{-X_0}{X_1 - X_0}, & X_1 > 0 \\[2ex] \dfrac{X_2}{X_2 - X_1}, & X_1 \le 0\end{cases}$$

If $$X_0$$ and $$X_2$$ have the same sign, then the camera ray misses the prism, and it's zero. To get rid of the aliasing, we can also blur the tent with a Gaussian that is as wide as the pixel, and that is a closed form as well:

$$P_w = \frac{2}{X_2 - X_0}\left[\frac{G(X_2) - G(X_1)}{X_2 - X_1} - \frac{G(X_1) - G(X_0)}{X_1 - X_0}\right]$$

$$G(x) = \frac{x}{2}\left(1 + \operatorname{erf}\frac{x}{\sqrt{2}\,w}\right) + \frac{w}{\sqrt{2\pi}}\,e^{-x^2/2w^2}$$

$$G$$ is the Gaussian integrated twice, and $$w$$ is the width of the pixel in units of $$X$$. We also need to know where the two rays meet, $$t$$ is the distance along the camera ray, and $$s$$ is the part of the way along the ray of light:

$$t = \frac{((\mathbf{a} - \mathbf{o})\times\mathbf{D})\cdot\mathbf{n}}{\mathbf{n}\cdot\mathbf{n}}, \quad s = \frac{((\mathbf{a} - \mathbf{o})\times\mathbf{v})\cdot\mathbf{n}}{\mathbf{n}\cdot\mathbf{n}}, \quad \mathbf{n} = \mathbf{v}\times\mathbf{D}$$

We only keep the part of the line where $$t$$ is between the camera and the surface behind the fog, and $$s$$ is between 0 and 1, which is where the ray of light hits something. Everything else changes slowly along the line, so 3 points on it are enough, with the weights $$g_k$$ of the Gaussian quadrature, 5/18, 8/18 and 5/18:

$$\frac{\sigma_s\,I}{4\pi}\cdot\frac{P_w}{2}\,\ell\,\sum_{k=1}^{3} g_k\,\frac{\Delta\,T_k}{\lvert\mathbf{D}_k\rvert^2}$$

$$I$$ is the intensity of the light, $$\ell$$ is how much of the line is left, from 0 to 1, and $$T_k$$ is how much light is passing through, both from the light to that point and from there to the camera.

Behind curved glass, the 3 rays don't start at the same point anymore, so each corner uses its own $$\mathbf{a}$$, and $$X$$ is interpolated between them.

### Light volume propagation

Beamlets and solid angle triangles are special cases of the same thing. In the general case, we emit an n-gon of light: every corner of it is a ray, and the rays in between are interpolated. What they go through is a light volume. This is also a good way to represent light fields.

<center><img src="{{ site.baseurl }}/images/r3v-volume.svg" alt="The camera ray enters and leaves a light volume with 5 corners, and the light that it meets is on the line from P to Q"></center>

Each corner has its own starting point $$\mathbf{a}_i$$ and its own direction $$\mathbf{D}_i$$, and we compute $$X$$ for all of them, the same as for the triangles:

$$X_i = (\mathbf{a}_i - \mathbf{o})\cdot(\mathbf{v}\times\mathbf{D}_i)$$

The camera ray goes in through one side and out through another, and the light that it meets in between is on the line from $$P$$ to $$Q$$, where $$X = 0$$. If we integrated along the camera ray, we would need to divide by the area of the volume's cross-section, and that is zero in a caustic. So we integrate over the line between those two points instead:

$$\int \text{density}\;dt = \iint \delta(X)\,\varphi\,\lvert\mathbf{D}\rvert\,dA \approx \frac{\lvert PQ\rvert}{\lvert\nabla X\rvert}\;\overline{\varphi\,\lvert\mathbf{D}\rvert}$$

$$\varphi$$ is the power of the light for each part of the n-gon, and the line over it is the average between $$P$$ and $$Q$$.

For more than 3 corners, the interpolation needs to be [generalized for an n-gon](https://en.wikipedia.org/wiki/Barycentric_coordinate_system#Generalized_barycentric_coordinates). But we don't need it to find $$P$$ and $$Q$$, because on the edges it is always linear. And for $$\nabla X$$, we can simply fit a linear function to the values in the corners.

To get rid of the aliasing, we can blur this with the Gaussian as well. Then $$\lvert PQ\rvert/\lvert\nabla X\rvert$$ becomes a sum over the edges of the n-gon:

$$\frac{1}{\lvert\nabla X\rvert^2}\sum_{i=1}^{n}\left(\nabla X\cdot\mathbf{N}_i\right)\frac{G(X_{i+1}) - G(X_i)}{X_{i+1} - X_i}$$

$$\mathbf{N}_i$$ is the normal of the edge from corner $$i$$ to the next one, it points out of the n-gon and is as long as the edge. $$G$$ is the same function as for the triangles. This doesn't become infinite, even if $$\nabla X$$ goes to zero.

<center><img src="{{ site.baseurl }}/images/r3v-emit.svg" alt="Light volumes with 4 and 3 corners, from a point source, from an area source, and a light field volume element with 5 rays"></center>

#### Volumetric trapezoid

With 4 corners, it is a volumetric trapezoid, and that is what the caustics in the demo at the top use. The light there is parallel, and it is split into a regular grid of squares at the surface, so each of them starts with the same amount of light. The waves refract every corner in a different direction, so below the surface each square becomes a volumetric trapezoid, and where it is squeezed together, we get a caustic.

<center><img src="{{ site.baseurl }}/images/r3v-square.svg" alt="The camera ray enters and leaves a volumetric trapezoid, and the light that it meets is on the line from P to Q"></center>

$$\varphi$$ is the same everywhere here, and all of the rays are close to vertical, so only $$\lvert PQ\rvert/\lvert\nabla X\rvert$$ is left.

#### Triangle

With 3 corners, you don't need the generalized interpolation, it's just the mix with $$b_0$$, $$b_1$$ and $$b_2$$ from above, and $$\lvert PQ\rvert/\lvert\nabla X\rvert$$ is the same as $$P(0)/2$$. Any n-gon can also be split into triangles.

#### Point source

If all of the vertices coincide at one of the ends, it is a point source, and the n-gon is a solid angle. With 3 corners, those are the solid angle triangles from above. The light is not spread out evenly over the n-gon anymore, so every point on the line needs the same weight as for the triangles:

$$\varphi\,\lvert\mathbf{D}\rvert = \frac{I\,\Delta}{\lvert\mathbf{D}\rvert^2}, \quad \Delta = \lvert\mathbf{D}\cdot(\partial_u\mathbf{D}\times\partial_v\mathbf{D})\rvert$$

$$u$$ and $$v$$ are the coordinates on the n-gon. And if the 4 rays of a trapezoid are the same in pairs, it is a beamlet, and if all of them are the same, it is a single beam.

#### Area source

For an area source, you just emit those directly from its surface. But one light volume only has a single direction for each point of the surface, so if the light goes in all directions, you need to emit many of them, each one for a part of the directions. So you can emit general light sources using this method.

#### Light field volume element

This is the full version, for light that goes in all directions from every point: 5 rays, and each of them has its own starting point and its own direction. It's the 4-dimensional version of the triangle, the math for it is in the [appendix](#appendix-light-field-volume-element).

#### Beam list grid

Let's call the secondary grid, the one that stores which beams are in which block, the beam list grid. Not all of the light volumes need to be in it. If there is a mesh of quads that all have the same brightness, and it doesn't crease, then you don't need the edges that are common between two volumes, you only need the edge of the entire mesh. In the sum above, a common edge is there twice, with opposite normals, so if $$\nabla X$$ is the same on both sides, it cancels out. If it is only a bit different, what is left is smooth.

A crease is where the mesh folds over itself, so that two neighbors are on the same side of their common edge. The area of the cross-section changes its sign there, because the volume is turned inside out. If two meshes just intersect, that is not a crease, because their light simply adds up.

The demo at the top does this for entire squares: a voxel lists the ones that are close to a crease or to the edge of the mesh, and for the others it has a linear function, where that is accurate enough.

#### Order of summation

There is one obvious question regarding the order of summation, because we are integrating over the entire segment of the camera ray inside of a cell, but the fog on that segment can also occlude itself. We're just skipping this self-occlusion, and assuming that it is negligible for this small $$\Delta x$$. In that case, we can just add the contributions $$L_i$$ from each of the light sources for this segment separately, and only then multiply the sum by how much light is passing through, once for the entire cell:

$$L_{\text{cell}} \approx T(\bar{t})\,\sum_i L_i, \quad \bar{t} = \frac{\sum_i L_i\,t_i}{\sum_i L_i}$$

$$t_i$$ is the distance to each contribution, so $$\bar{t}$$ is the average distance of the light in this cell. Note that this only works correctly for fogs where the exponential decay is negligible over the distance of a single cell. If $$\tau$$ is the optical depth of a cell, then the error is about $$\tau^2/24$$ for evenly spread light: 0.04% for $$\tau = 0.1$$, but already 4% for $$\tau = 1$$. For a denser fog, every contribution needs its own $$T(t_i)$$, or the cells need to be smaller.

### The grid

That was all that is required for the beam. Now we also need to integrate over the grid, for which we simply fit a cubic over each segment and sum up the integrals of those. That is just simply Simpson's 3/8 rule:

$$\int_0^{3\Delta} f\,dt \approx \frac{3\Delta}{8}\left(f_0 + 3f_1 + 3f_2 + f_3\right)$$

$$\Delta$$ is the distance between the samples.

## Appendix: light field volume element

A point source only has directions, and parallel light only has positions, so both of them are 2-dimensional, and you can split them into triangles with 3 rays. But if the light goes in all directions from every point of a surface, there are 2 dimensions for the position and 2 for the direction. So the light field is 4-dimensional, and with the distance along the rays, its volume element is a 5-dimensional solid.

### 5 rays instead of 3

The 4-dimensional version of a quad is a tesseract: a square of positions times a square of directions, so it has 16 rays. But the simplest element is the 4-dimensional version of the triangle, the [5-cell](https://en.wikipedia.org/wiki/5-cell). It has 5 corners, so 5 rays, and you can split a tesseract into those.

$$X = 0$$ is still a single equation, so the math stays the same. The tent of the triangle can also be written as a sum over its corners:

$$P(0) = 2\sum_{i=0}^{2}\frac{\max(X_i, 0)}{\prod_{j\ne i}(X_i - X_j)}$$

And for 5 rays, it's a cubic B-spline:

$$P(0) = 4\sum_{i=0}^{4}\frac{\max(X_i, 0)^3}{\prod_{j\ne i}(X_i - X_j)}$$

To blur it with the Gaussian, $$\max(x, 0)$$ becomes $$G(x)$$ for the triangle, and $$\max(x, 0)^3$$ becomes:

$$G_3(x) = \frac{x^3 + 3xw^2}{2}\left(1 + \operatorname{erf}\frac{x}{\sqrt{2}\,w}\right) + \frac{w\,(x^2 + 2w^2)}{\sqrt{2\pi}}\,e^{-x^2/2w^2}$$

If $$\Phi$$ is the power of the light in the element, then the integral over the camera ray is $$\Phi\,\lvert\mathbf{D}\rvert\,P(0)$$. The tricky part is that you need a lot of these elements to fill a 4-dimensional space.

<center><img src="{{ site.baseurl }}/images/r3v-field.svg" alt="The tent of 3 rays and the cubic B-spline of 5 rays, and a point source with a wider blur compared with a soft light source"></center>

### Soft light sources

For a soft light source there is a simpler way: a point source with a wider blur. If the light goes from a point $$\mathbf{a}$$ on the source to a vertex $$\mathbf{q}$$ of the mesh, then $$\mathbf{D} = \mathbf{q} - \mathbf{a}$$, and $$X$$ becomes:

$$X = (\mathbf{a} - \mathbf{o})\cdot(\mathbf{v}\times(\mathbf{q} - \mathbf{o}))$$

This is linear in $$\mathbf{a}$$, so moving the light source only shifts $$X$$. If the source is a Gaussian with the width $$\sigma$$, then $$X$$ is just blurred with a Gaussian as well, and that is already in the formula. We only need a larger $$w$$:

$$w^2 = w_{\text{pixel}}^2 + \sigma^2\,\lvert\mathbf{v}\times(\mathbf{q} - \mathbf{o})\rvert_\parallel^2$$

$$\parallel$$ is the part along the surface of the source. This costs the same as a point source, and the edges of the shadows become soft.

It ignores that not all points of the source are at the same distance, so it gets less accurate for a large source: compared with the average of 1600 points, the error is 0.4% of the peak if $$\sigma$$ is a tenth of the distance, and 1.3% if it is a fifth, and at worst 4% and 8%. But the light is smooth there anyway, so it can go to the voxel grid.
