# Atlas Suite (Material & Gradient)

A combined Blender 5.0+ extension uniting **Roblox Material Atlas Generator** and **Gradient Atlas** into a single add-on under one **Atlas** tab in the 3D Viewport sidebar (`N`).

## Included Tools

1. **Roblox Material Atlas** (`material/`)
   - Consolidates multi-material meshes into a single square texture atlas (`256×256` to `2048×2048`).
   - Remaps UV islands per material while preserving relative scale.
   - Optional region labels, `_Roughness` / `_Metallic` PBR maps (`SurfaceAppearance`), non-destructive backup & restore, and Roblox FBX export (`0.01` scale, `-Z` forward, `Y` up, 20,000-triangle check).

2. **Gradient Atlas** (`gradient/`)
   - Bakes multiple color ramps side by side into a shared atlas texture and projects UVs onto them (along X, Y, Z, View, or a dragged Line).
   - Supports **Texture** mode (shared atlas image) and **Vertex Colors** mode (`GradientColor` attribute).
   - Includes **Export FBX for Roblox** and **Export Atlas PNG**.

## Installation

1. In Blender 5.0+, go to **Edit > Preferences > Get Extensions**.
2. Click the top-right dropdown arrow and choose **Install from Disk...**.
3. Select `atlas_suite-1.0.0.zip` (do not extract it first).
4. Open the **3D Viewport** sidebar (`N`) and switch to the **Atlas** tab.
