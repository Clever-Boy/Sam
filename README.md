# Sam

Sam is a small game engine being built in modern C++17, integrating the
systems from a 16-lesson study series into one running engine.

**Sam is inspired by the [Wicked Engine](https://github.com/turanszkij/WickedEngine)**
by János Turánszki — its architecture (graphics-device abstraction →
renderer/scene → Forward+ and visibility buffer → shadows → environment
probes → terrain → ocean) is the blueprint this project follows, system by
system. Sam is a learning project, not a fork of Wicked Engine and not
affiliated with it; where the implementation simplifies (a software
rasterizer backend instead of a real GPU, for now), the code and notes say
so explicitly.

## Roadmap

Built in six phases, each verified with numeric checks before it lands:

1. **Core** — math, `GraphicsDevice` + software backend, per-thread command
   lists, resources with deferred destroy, bindless index table, PSO cache
2. **Scene** — ECS + job system, frustum/occlusion culling, render-queue
   sorting with 64-bit keys, instanced draws
3. **Lighting** — Forward+ tiled light culling, visibility-buffer path,
   materials as bindless index bundles
4. **Shadows + probes** — shadow atlas (cascades, spot, point faces),
   capsule and transparent shadows, environment probes
5. **Terrain + ocean** — virtual-texture paging, FFT ocean on a
   screen-space grid, wetmaps, underwater effects
6. **Capstone** — one island scene running every system together

## Status

Phase 1 (core) is in progress. Code lands here phase by phase.

## Building

C++17, no dependencies beyond the standard library for the software
backend:

```sh
g++ -std=c++17 -O2 -Wall -Wextra <sources> -o sam
```

Exact build commands arrive with Phase 1.
