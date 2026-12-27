# Attribution: mouse-ccf.glb (mouse brain outline and regions)

## Source

- Allen Institute for Brain Science, Allen Mouse Brain Common Coordinate Framework (CCFv3).
  Wang, Q. et al. (2020), *The Allen Mouse Brain Common Coordinate Framework: A 3D Reference Atlas*, Cell 181(4), 936-953.
- The region mesh file is distributed by the International Brain Laboratory:
  https://ibl-brain-wide-map-public.s3.amazonaws.com/atlas/meshes.glb
  (SHA-256 `487a72172249acd4dba5b40c392fa8eb065b09bc8638f3195163c4cbf8f569db`).
- Structure names and colours come from the Allen structure tree (`allen_structure_tree.csv`, as shipped with the IBL atlas code).

## Terms

The Allen Institute Terms of Use (https://alleninstitute.org/terms-of-use/) apply: non-commercial use with attribution.

## Modifications

The asset is derived from the source meshes and is not the original data. The build script
`viz/tools/build_mouse_ccf.py` made these changes:

- selected 67 structures (the Neuropixels-relevant list in the build script) plus the whole-brain outline (Allen id 997);
- welded vertices, removed degenerate triangles, and decimated each mesh (fast_simplification) to 800-1500 triangles per region and 12,000 triangles for the outline;
- applied light Taubin smoothing;
- merged descendant meshes for any structure without its own mesh (none were needed for this list);
- re-oriented the meshes into a viewer frame in millimetres: x = (ml - 5739) / 1000 (right positive), y = -(dv - 3800) / 1000 (dorsal up), z = (ap - 6600) / 1000 (posterior positive);
- used atlas colours for the regions; the outline is recoloured and translucent for display.

## Scope and use

- The asset is a reference atlas model (CCFv3, built from adult C57BL/6J mice). It is not a human brain and not a human neuron coordinate.
- Probe positions drawn over this model come from the simulator's trajectories. They are not histology of a synthetic animal.
