# Atlas Suite (Material & Gradient)

A combined Blender 5.0+ extension uniting **Roblox Material Atlas Generator** and **Gradient Atlas** into a single add-on under one **Atlas** tab in the 3D Viewport sidebar (`N`), with built-in Ambient Occlusion baking, Edge Highlighting, and Hard-Surface / Roblox preparation tools.

## Features

### 1. Roblox Material Atlas (`material/`)
- **Unified Material & Image Packing:** Consolidates solid-color materials, image-textured materials, and **Gradient Atlas** materials from one or multiple selected meshes into a single square texture atlas (`256×256` to `2048×2048`) and a single shared material.
- **Smart UV Unwrap Solid Materials:** Optionally runs Blender's default Smart UV Project on solid-color faces before packing so UVs are non-overlapping and proportional, while preserving existing `[0, 1]` UVs on gradient/image-textured faces.
- **Ambient Occlusion & Edge Highlight:**
  - **Apply Ambient Occlusion:** Bakes Cycles Ambient Occlusion (**AO Strength**, **AO Distance**, **AO Samples**) and multiplies it into the final `_Albedo` atlas image so low-poly crevices and edges are easy to read in Roblox.
  - **Edge Highlight:** Uses Cycles bevel-normal detection (**Edge Highlight**, **Edge Width**) to brighten convex hard-surface edges in the baked atlas.
- **Roblox `SurfaceAppearance` PBR Support:** Optionally generates `_Roughness` and `_Metallic` atlas maps alongside `_Albedo`.
- **Optional Region Labels:** Renders material names inside solid-color tiles for quick visual verification.
- **Non-Destructive Backup & Restore:** Stores original material slots, polygon assignments, and UVs on the mesh so you can click **Undo Atlas / Restore Originals** at any time.
- **Roblox FBX Export:** Checks Roblox's 20,000-triangle limit per `MeshPart`, optionally applies scale and recalculates normals, and exports with Roblox-compatible settings (`0.01` scale, `-Z` forward, `Y` up, embedded textures).

### 2. Roblox & Hard-Surface Tools (`material/`)
Located in the collapsible **Roblox & Hard-Surface Tools** subpanel:
- **Clean & Auto-Smooth:** Merges duplicate vertices, removes loose vertices/wire edges, recalculates outside normals (prevents backface-culling invisible faces in Roblox), and applies smooth-by-angle shading (**Smooth Angle**, default `35°`).
- **Origin to Bottom Center:** Moves each selected mesh's origin to its world-space bounding-box bottom center for flush floor placement in Roblox Studio.
- **Split Loose Parts:** Separates disconnected mesh islands into individual objects with centered origins for multi-part `MeshPart` imports.
- **Fit Under 20k Tris:** Decimates selected meshes exceeding 20,000 triangles down to ~19,500 triangles while preserving UVs.

### 3. Gradient Atlas (`gradient/`)
- **Color Ramp Atlas:** Bakes multiple color ramps side by side into a shared atlas texture and projects UVs onto them along **X**, **Y**, **Z**, **View**, or a dragged **Line**.
- **Texture & Vertex Color Modes:** Supports both shared atlas **Texture** mode (which can also be combined into the Roblox Material Atlas) and **Vertex Colors** mode (`GradientColor` attribute).
- **Direct Export:** Includes **Export FBX for Roblox** and **Export Atlas PNG**.

## Installation

1. Install the `atlas_suite-x.x.x.zip` (latest version) from the [release page](https://github.com/Aryan15-r/atlas_suite/releases).
2. In Blender 5.0+, go to **Edit > Preferences > Get Extensions**.
3. Click the top-right dropdown arrow (`⌄`) and choose **Install from Disk...**.
4. Select `atlas_suite-x.x.x.zip` (do not extract it first). If updating an existing install, restart Blender afterward.
5. Press `N` in the **3D Viewport** and switch to the **Atlas** tab.

## Automated Release Packaging

Pushing to `main` or pushing a `v*` tag triggers [build-release.yml](.github/workflows/build-release.yml) to package `<id>-<version>.zip` from `blender_manifest.toml`, upload it as a workflow artifact, and publish a GitHub Release on `v*` tags.
