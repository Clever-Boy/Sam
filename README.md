# Sam

Sam is a small game engine being built in modern C++17, integrating the
systems from a 16-lesson study series into one running engine.

**Sam is inspired by the [Wicked Engine](https://github.com/turanszkij/WickedEngine)**
by János Turánszki — its architecture (graphics-device abstraction →
renderer/scene → Forward+ and visibility buffer → shadows → environment
probes → terrain → ocean) is the blueprint this project follows, system by
system. Sam is a learning project, not a fork of Wicked Engine and not
affiliated with it; Sam runs on a real GPU through Vulkan (Windows/Linux)
and native Metal (macOS) backends — the same API families Wicked Engine
itself targets — so its compute systems (Forward+ light
culling, visibility buffer, FFT ocean) run as GPU compute, not CPU
approximations. Where the implementation simplifies relative to Wicked,
the code and notes say so explicitly.

## Roadmap

Built in seven phases, each verified with numeric checks before it lands:

1. **Core** — math, `GraphicsDevice` + Vulkan backend, per-thread command
   lists, resources with deferred destroy, bindless index table, PSO cache
2. **Metal backend** — native macOS support behind the same device
   interface, so Sam runs on Apple Silicon early; later phases land on
   both backends together
3. **Scene** — ECS + job system, frustum/occlusion culling, render-queue
   sorting with 64-bit keys, instanced draws
4. **Lighting** — Forward+ tiled light culling in compute (4a, done),
   visibility-buffer path (4b), materials as bindless index bundles
5. **Shadows + probes** — shadow atlas (cascades, spot, point faces),
   capsule and transparent shadows, environment probes
6. **Terrain + ocean** — virtual-texture paging, FFT ocean on a
   screen-space grid, wetmaps, underwater effects
7. **Capstone** — one island scene running every system together

## Status

Phase 1 (core) built Dec 15, 2026: shared math, backend-agnostic
`GraphicsDevice`, Vulkan backend (instance/device/swapchain/render pass,
startup capability check with driver guidance, bindless table clamped to
queried device limits, PSO cache with JIT compile at first draw,
deferred destroy), GLFW window with three lit rotating cubes, CMake
build with GLSL→SPIR-V shader compilation.

Phase 2 (Metal backend) built Dec 18, 2026: native `MetalDevice`
(Objective-C++) behind the same interface — CAMetalLayer presentation,
argument-buffer bindless (8-byte `gpuResourceID` entries, index 0 =
dummy, residency via `useResources`), PSO JIT-at-draw through the shared
cache, startup GPU-family/OS capability check with plain macOS-update
guidance (baseline macOS 13 + argument buffers tier 2), a compute smoke
test at startup, MSL shaders compiled to a precompiled `.metallib`.
The same three cubes render through either backend; only the device
type and clip-space y flip differ. CPU-side checks
(`tests/cpu_checks.cpp`, 19 checks) pass. The Metal backend is
verified on real hardware: on Dec 20, 2026 it built and ran on an
Apple M6 (macOS 27.3, Apple GPU family 9+, argument buffers tier 2),
reporting bindless capacity 65,536 (512 KB argument buffer) and a
passing compute smoke test. Vulkan GPU verification on the Windows
target machine is still pending.

Phase 3 (scene) built Dec 22, 2026: ECS (`ComponentManager<T>` flat
arrays, atomic `CreateEntity`) + job system (`Dispatch`/`Wait`,
per-group shared memory) extracted from Lesson 6; frustum culling
(p-vertex `CheckBoxFast`, parallel stream compaction with one atomic
per 63-object group into `visibleObjects`) and the 32-frame
`OcclusionResult` history + draw skip from Lesson 7 (the GPU occlusion
query pass itself is deferred until the device gains a query-heap API;
history starts visible, so nothing is wrongly culled); render queue
with 64-bit sort keys (`sort_bits` > mesh > lod > half-float distance
for opaque, distance on top back-to-front for transparent) and
instanced batches from Lesson 8. The demo scene is 576 ECS objects
(cubes + pyramids, every 11th transparent) under a slow-orbit camera;
at the checked pose 506 are visible and draw as 460 opaque instances
in 2 batches + 46 transparent in 23 batches = 25 draw calls instead of
506. Per-instance data (96-byte `InstanceData`: MVP, color/alpha,
bindless texture index) rides instanced vertex attributes from a
double-buffered dynamic instance buffer on both backends — Wicked
indirects through `ShaderMeshInstancePointer` into a 256-byte
`ShaderMeshInstance` array instead; Sam builds the same pointer array
on the CPU and gathers in pointer order (named simplification).
CPU-side checks: 37 pass.

Phase 4a (lighting, part 1) built Dec 25, 2026: Forward+ tiled light
culling in GPU compute on both backends (`lightculling.comp` /
MSL `lightCulling` — one 8x8-thread group per 32x32 tile, up to 256
lights into 8 uint32 buckets per tile, opaque + transparent blocks in
one `entityTiles` buffer, Wicked's `lightCullingCS` shape and
constants) over the Phase 3 scene: 128 animated point lights + a
never-culled directional sun, fragment shader iterates only its own
tile's buckets (`findLSB`/`ctz` firstbitlow loop), Wicked's
`attenuation_pointlight` window/d^2 falloff, spot-cone support in the
light record. Materials are bindless index bundles (`ShaderMaterial`:
baseColor + albedo/emissive/normal bindless indices + roughness);
per-instance data now carries model matrix + material index, camera
moved to a `FrameParams` storage buffer. Press T for the tile-heatmap
debug view (lights binned per tile). At the checked pose the CPU
mirror of the kernel (`Lighting.h CullLightsCPU`, also printed once a
second at runtime) bins an average of 28.3 of 128 lights per tile
(max 64) — 26,078 tile-light entries vs 117,760 naive. Named
simplifications vs Wicked: lights only in the buckets (no
probes/decals/forces yet), no 2.5D depth mask (no depth prepass yet),
opaque/transparent blocks identical, per-instance material index
(Wicked: per-subset). The visibility-buffer GPU path is Phase 4b —
its CPU reference core (PrimitiveID pack, 8x8 analyze) is integrated
and checked now rather than faked as a debug toggle. CPU-side checks:
49 pass. Next: Phase 4b, visibility buffer (ID prepass + analyze /
resolve / shade compute, toggleable against Forward+).

## Platforms

Windows and Linux via Vulkan (baseline Vulkan 1.2, runtime feature
detection with fallbacks); macOS via a native Metal backend (baseline
macOS 13, argument buffers tier 2 — every Apple Silicon Mac).
Shaders ship precompiled — end users need a GPU driver, not an SDK.
At startup Sam checks your GPU and driver, adapts to their limits and
features automatically, and tells you plainly if a driver update is
needed instead of crashing.

## Building

Windows/Linux need CMake, a C++17 compiler, and the Vulkan SDK (which
provides `glslangValidator` for the GLSL→SPIR-V step); GLFW is fetched
automatically if not installed. First update your graphics driver —
Sam needs Vulkan 1.2 with descriptor indexing and will say so plainly
at startup if your driver is too old. macOS needs CMake and Xcode;
shaders compile to a `.metallib` at build time. Two macOS gotchas,
both hit on the first real M6 build: Xcode does not ship CMake
(install it with `brew install cmake`), and current Xcode ships the
Metal compiler as a separate downloadable component — if the build
fails with "missing Metal Toolchain", run
`xcodebuild -downloadComponent MetalToolchain` once, then rebuild.

Windows (PowerShell, from the repo root):

```powershell
cmake -B build -S .
cmake --build build --config Release
.\build\Release\sam.exe
```

Linux:

```sh
cmake -B build -S .
cmake --build build -j
./build/sam
```

macOS (Apple Silicon, macOS 13+):

```sh
cmake -B build -S .
cmake --build build -j
./build/sam
```

CPU-side checks only (no GPU or Vulkan headers needed):

```sh
g++ -std=c++17 -O2 -Wall -Wextra tests/cpu_checks.cpp -o cpu_checks -pthread
./cpu_checks
```
