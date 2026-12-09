# raytatouille – compact reference for language models and agents

Version 1.1.0. Read this first; then `help(obj)` for details (all docstrings are English) and
`raytatouille/_core.pyi` for exact types. Everything below works with the installed wheel alone.
The code blocks run in order as one session (a test checks that).

## What it is

Sequential raytracing engine for optical design (C++20 core, NumPy results): lenses, mirrors,
prisms, gratings, crystals, coatings, polarization, paraxial optics, aberrations, wavefront,
PSF/MTF, optimization (Levenberg-Marquardt) and tolerancing (sensitivity, Monte Carlo).
Headless and deterministic; a `CompiledSystem` is immutable and may be shared between threads, and
analyses parallelise internally (`threads=`). `import raytatouille as rt`.

## Lifecycle (always the same)

1. **Describe** an `rt.System`: `rt.load(path)`, or `rt.System.from_json(text)` from a dict.
2. **Check**: `rt.validate(system)` → list of `Diagnostic` (`severity`, `code`, `location` =
   JSON pointer, `message`). Never raises.
3. **Compile**: `cs = rt.compile(system, materials, coatings, configuration=0)` →
   immutable `CompiledSystem` (raises `rt.CompileError` with `.diagnostics`).
4. **Analyse** with `rt.paraxial`, `rt.analysis`, `rt.trace`, `rt.polar` on `cs` (most also
   accept a `System` plus `materials=` and compile it themselves; compile once for many calls).
5. **Change** with JSON Patch on the edit form: `rt.apply_patch(system, patch)` or `rt.Editor`
   (undo/redo); results have `to_dict()` / `to_json()`.

## Conventions

| Topic | Rule |
| --- | --- |
| Units | mm, µm (vacuum wavelength), °C, atm; names ending in `_deg` are degrees, every other angle (Zernike θ, retardance, phases) is rad |
| Axes | right-handed, optical axis +z, y meridional |
| Pose | `position` [x, y, z] is a location in the frame of the parent node (`reference: absolute`, default), not a thickness; `relative_to_preceding` places after the last surface before it, so one value is an air gap |
| Rotation | `rotation_deg` [a, b, c], intrinsic X→Y→Z, R = Rx·Ry·Rz, about the optional `pivot`; `order`: `translate_first` (default) or `rotate_first` (a coordinate break). +a about x turns local +z towards −y |
| Radius sign | R > 0 if the centre of curvature lies at +z of the vertex; `plane` has no radius |
| Indices | absolute; `AIR` = Ciddor air at 20 °C, 1 atm (environment). EFL in AIR is n_air times smaller than in tools that set n_air = 1 (Zemax); to compare, set `environment.medium` to `VACUUM` |
| Fields | `angle_deg` (direction ∝ (tan θx, tan θy, 1)), `object_height` mm, `paraxial_image_height` mm |
| Pupil | unit circle = rim of the paraxial entrance pupil, +py meridional |
| OPD | W = OPL_ref − OPL, positive = leading, in waves at the reference wavelength |
| Ray weight | power for an unpolarized source, starts at 1 |
| Indices of lists | `field`, `wavelength` are 0-based indices; `path` is an index or a name |
| Determinism | bitwise equal for any thread count; randomness only with a seed |

## Minimal system file (schema 0.18.0)

```python
import json
import raytatouille as rt

SINGLET = {
    "schema_version": "0.18.0",
    "name": "Singlet",
    "units": {"length": "mm", "wavelength": "um"},
    "wavelengths": [{"um": 0.4861}, {"um": 0.5876, "reference": True}, {"um": 0.6563}],
    "aperture": {"type": "epd", "value": 20.0},
    "fields": {"type": "angle_deg", "points": [{}, {"y": 3.5}, {"y": 5.0}]},
    "root": {"type": "assembly", "name": "system", "children": [
        {"type": "stop", "name": "stop",
         "surfaces": [{"id": "STO", "aperture": {"type": "circular", "radius": 10.0}}]},
        {"type": "lens", "name": "L1", "pose": {"position": [0.0, 0.0, 5.0]},
         "material": "CONST:1.5168",
         "surfaces": [
             {"id": "L1.S1", "shape": {"base": {"type": "conic", "radius": 51.68}},
              "aperture": {"type": "circular", "radius": 12.7}},
             {"id": "L1.S2", "pose": {"position": [0.0, 0.0, 4.0]},
              "aperture": {"type": "circular", "radius": 12.7}}]},
        {"type": "detector", "name": "image", "pose": {"position": [0.0, 0.0, 106.442]},
         "surfaces": [{"id": "IMG"}]}]},
    "paths": [{"name": "main", "events": "auto"}],
}
s = rt.System.from_json(json.dumps(SINGLET))
assert not [d for d in rt.validate(s) if d.severity == rt.Severity.ERROR]
cs = rt.compile(s)                      # CONST:, AIR, VACUUM need no catalog
```

Format essentials (`rt.schema("system")` returns the full JSON schema as a dict):
- Top level: `schema_version`, `name`, `units`, `environment` (`temperature_c`, `pressure_atm`,
  `medium`), `object` (`{"at_infinity": true}` default, or `{"at_infinity": false, "distance": d,
  "reference": {"surface": id}, "medium": m, "slope": [sx, sy]}`; `slope` tilts the object
  plane to z = z_obj + sx x + sy y, not with paraxial image heights, Seidel or prescription),
  `wavelengths` (exactly one `reference`),
  `aperture` (`type`: `epd` | `image_fnumber` | `object_na` | `stop_size`; optional
  `"stop": {"surface": id}`, `"reading": "real"` for `object_na`), `fields`, `configurations`,
  `parameters`, `root`, `paths`, `optimization`, `tolerances`.
- Tree: `assembly` (`children`) and elements `lens` (N surfaces, N−1 materials: string or list),
  `plate`, `mirror`, `thin_element` (one surface: polarizer, retarder, beam splitter, grating,
  ideal lens), `stop`, `detector`. Names and surface `id`s are unique. `"active": false` takes a
  node out of the computation. `pose`: `position` [x, y, z] mm, `rotation_deg`, `reference`
  (`absolute` | `relative_to_preceding` | `relative_to_sibling`), `order`.
- Surface `shape.base`: `plane`, `conic` (`radius`, `conic`), `even_asphere` (+ `coefficients`
  A4, A6, …), `odd_asphere` (`curvature`, `conic`, A1, A2, …), `axicon` (`angle_deg`), `qcon` /
  `qbfs` (`curvature`, `conic`, `normalization_radius`, `coefficients`), `biconic`, `toroid`,
  `cylinder`. `aperture`: `circular` (`radius`, `inner_radius`), `rectangular` (`half_width_x`,
  `half_width_y`), `elliptical` (`semi_axis_x`, `semi_axis_y`), `regular_polygon` (`sides`,
  `circumradius`, `rotation_deg`: first vertex at that angle from +x towards +y) or `polygon`
  (`vertices` [[x, y], ...], simple, may be concave); since schema 0.11 the lengths are
  Params (a stop radius can be variable with `stop_size`; never toleranced). `obscurations`
  (schema 0.11): a list of `circular` (`radius`), `rectangular` (`half_width_x`,
  `half_width_y`) or `elliptical` (`semi_axis_x`, `semi_axis_y`), each with optional
  `decenter_x`, `decenter_y` and (not the circle) `rotation_deg`; a ray inside ends VIGNETTED,
  e.g. a spider or a secondary mirror shadow. `phases`: `linear_grating`
  (`lines_per_mm`, `orientation_deg`), `radial_phase` (`normalization_radius`, `coefficients`
  in rad), `chirped_grating` (schema 0.15: `lines_per_mm` [G0, G1, ...] in 1/mm for (u/R)^k,
  `normalization_radius` R, `orientation_deg`; u along the grating vector), with optional
  `diffraction_efficiency`. `shape.terms` adds to the base: `zernike_sag`
  (Noll, orthonormal as `analysis.zernike`, `coefficients[0]` is j = 1, up to 231) and
  `zernike_fringe_sag` (Fringe set, 1 at the rim, `coefficients[k]` is term k + 1, up to 37) and
  `xy_polynomial` (sum of c_k (x/R)^i (y/R)^j in the order x, y, x^2, xy, y^2, x^3, ..., up to
  230), all with `normalization_radius`, coefficients in mm; `grid_sag` (`nx` x `ny` sag values
  in mm with `spacing_x`, `spacing_y`, `decenter_x`, `decenter_y`, value k = j nx + i, optional
  `dz_dx`, `dz_dy`, `d2z_dxdy` together, else finite differences; bicubic Hermite; rays outside
  the grid miss; no paraxial model). Terms that are not rotationally symmetric need
  a nominal reference for aiming (CLI `rtt analyze spot|opd --reference`; in Python start rays
  yourself).
  `interaction`: `fresnel` (default), `ideal_mirror`, `absorber`, `ideal_beam_splitter`,
  `ideal_polarizer`, `ideal_retarder`, `ideal_lens`, `coating` (`"name": "CAT:NAME"`), … .
- Materials: `CONST:n` or `CONST:n,k`, `AIR`, `VACUUM`, `CATALOG:NAME` from a loaded AGF file
  (catalog name = file stem upper-case, or `add_catalog(path, name=…)`). No glass catalogs ship
  with the package; AGF files come from the glass makers' web sites. Uniaxial crystals:
  `"material": {"ordinary": "CAT:X", "extraordinary": "CAT:X-E"}` plus `"optic_axis": [x, y, z]`
  on the element.
- Numbers that may vary are Params: `51.68`, `{"value": 51.68, "variable": true, "min": 40}`
  or `{"param": "ROW"}` (row of the parameter table). Configurations (zoom):
  `"configurations": [{"name": "wide"}, {"name": "tele"}]`, `"parameters": [{"name": "D",
  "values": [10.0, 25.0]}]` and `{"param": "D"}` at a Param; rows may also be
  `{"name": …, "value": v}` or `{"name": …, "expression": "2*D"}`.
- Paths: `{"name": "main", "events": "auto"}` (all active surfaces in tree order: lenses and
  plates refract, mirrors reflect, thin elements, stops and detectors transmit) or explicit
  events `{"surface": id, "kind": "refract" | "reflect" | "transmit" | "ordinary" |
  "extraordinary", "order": m}`.

## Recipes

### Paraxial data, spot, wavefront

```python
fo = rt.paraxial.first_order(cs, path="main")          # FirstOrder
print(round(fo.efl, 4), round(fo.bfl, 4), fo.entrance_pupil.diameter)
spot = rt.analysis.spot(cs, field=2, rays="hexapolar:8")  # all wavelengths, weighted
print(spot.rays_arrived, spot.stats.rms_centroid)        # mm
opd = rt.analysis.opd_map(cs, field=0, grid=33)          # waves
print(round(opd.rms, 3), round(opd.pv, 3))
seidel = rt.paraxial.seidel(cs)                          # .sum.s1 … .s5, .surfaces
fan = rt.analysis.ray_fan(cs, field=1)                   # .tangential, .sagittal
pres = rt.paraxial.prescription(cs)                      # surface table, total track, F#
```

Other analyses in `rt.analysis`: `opd_fan`, `opd_points`, `distortion`, `field_curvature`,
`longitudinal_colour`, `lateral_colour`, `pupil_function`, `zernike_fit` (Noll), `psf`,
`psf_at`, `through_focus`, `mtf`, `encircled_energy`, `jones_pupil`, `stokes_pupil`,
`path_transmission`, `opl_difference`, `interferogram`, `ghost_ranking`, `irradiance_map`,
reports `system_report`, `raytrace_report`, `dimension_report`. Rays are given as a string
(`"hexapolar:N"` = 1+3N(N+1) rays, `"grid:N"`, `"fan_x:N"`, `"fan_y:N"`, `"random:N:SEED"`,
`"single:PX,PY"`) or a sampling object from `rt.trace`.

### Diffraction

```python
psf = rt.analysis.psf(cs, field=0, grid=64)              # .intensity (L, L), .strehl
mtf = rt.analysis.mtf(cs, field=0, grid=64)              # .tangential, .sagittal (MtfCurve)
ee = rt.analysis.encircled_energy(cs, [0.005, 0.01, 0.02], field=0)   # radii in mm
print(round(psf.strehl, 3), ee.energy.shape)
```

This singlet (1.4 waves RMS on axis) warns `psf.pupil_undersampled` and `psf.aliasing` (raise
`grid`) and `pupil.mapping_nonlinear` (a fast system; the pupil-to-image mapping is not linear).
Warnings say how far to trust a result; they never stop a run.

### Rays

```python
rays = rt.trace.make_rays(cs, rt.trace.HexapolarPupil(rings=6), fields=[0, 1])  # RayBatch
rt.trace.trace(cs, rays)                    # in place; columns are NumPy views
ok = rays.status == rt.trace.RayStatus.ALIVE
print(int(ok.sum()), rays.size, float(rays.pos_y[ok].max()))
stats, paths = rt.trace.trace(cs, rt.trace.make_rays(cs, rt.trace.FanYPupil(n=5)),
                              record_path=True)  # RayPaths: .position (ray, slot, 3), slot 0 = start
```

`make_rays` without `wavelength` makes rays at the reference wavelength only and without `fields`
for all fields; `spot` without `wavelength` uses all wavelengths (`hexapolar:N` counts per field
and wavelength). `RayBatch` columns: `pos_x/y/z`, `dir_x/y/z`, `wl` (index), `opl`, `weight`, `field`,
`pupil_x/y`, `status`, `last_surface`. Ray problems are status values (`MISSED`, `VIGNETTED`,
`TIR`, `NO_CONVERGENCE`, `ABSORBED`, `EVENT_IMPOSSIBLE`, `EVANESCENT`), never exceptions. Own
start rays: fill a `rt.trace.RayBatch(n)` and call `trace`; needed for tilted or decentred
paths and for an axicon, where automatic aiming raises `rt.ParaxialError`. Paths folded by plane
mirrors aim automatically: their paraxial positions lie along the unfolded axis, and
`first_order(...).image_space` (`to_global`, `to_unfolded`) maps image space to global.

### Read and change the model

```python
ptr = s.locate_surface("L1.S1") + "/shape/base/radius"   # a Param: {"value": …, "variable": …}
print(s.root.children[1].name, s.json_at(ptr + "/value"))
s2 = rt.apply_patch(s, [{"op": "replace", "path": ptr, "value": 50.0}])   # new System
ed = rt.Editor(s)
ed.apply([{"op": "replace", "path": ptr, "value": 52.0}])
ed.undo()
assert ed.system.to_json() == s.to_json()
rt.save(s2, "singlet.rtt.json")            # canonical text; rt.load reads it back
assert rt.load("singlet.rtt.json").to_json() == s2.to_json()
```

The edit form (`s.to_dict()`, pointers from `locate_surface`, `locate_node`, `locate_path`,
`locate_parameter`) writes every Param as an object, so values sit at `…/value`. Read-only typed
views: `s.root`, `s.paths`, `s.fields`, `s.aperture`, `s.object_space` (classes in `rt.model`).

### Starting systems and lens catalogues

```python
achromat = rt.design.doublet((61.5, -35.2, -136.9), (6.0, 3.0), ("SCHOTT:N-BK7", "SCHOTT:F2"),
                             epd=20.0, stop_distance=5.0, semi_diameter=12.7,
                             fields_y=(0.0, 3.5, 5.0), image_distance=96.614)
print([n.name for n in achromat.root.children])   # ['stop', 'L1', 'image']
catalog = rt.design.parse_lens_catalog("""{"format": "raytatouille-lenses",
  "schema_version": "0.1.0", "catalog": "MY", "lenses": [{"name": "PCX-25-100",
  "kind": "singlet", "radii": [51.68, null], "thicknesses": [4.0],
  "materials": ["CONST:1.5168"], "diameter": 25.4}]}""")   # file: rt.design.load_lens_catalog
pcx = rt.design.from_catalog(catalog["PCX-25-100"], epd=20.0, stop_distance=5.0,
                             image_distance=97.363)
print(pcx.name, rt.paraxial.first_order(rt.compile(pcx)).efl)   # PCX-25-100, about 100 mm
```

`singlet(radii, thickness, material, …)`, `doublet(radii, thicknesses, materials, …)` (cemented),
`triplet(radii, thicknesses, gaps, materials, …)`: radii in mm (None = plano), the stop as
`stop_distance` (> 0, own node in front) or `stop_surface` (+ `stop_radius`), `image_distance`
from the last vertex, `reference` is 0-based. Errors: ValueError, DesignError, LensCatalogError.
`rt.SCHEMA_VERSION` is the system file version (results: `rt.results.SCHEMA_VERSION`).

### Materials

```python
lib = rt.MaterialLibrary()
lib.add_catalog_text(
    "NM N-BK7 2 517642.251 1.5168 64.17 0 1\n"
    "CD 1.03961212 6.00069867E-03 0.231792344 2.00179144E-02 1.01046945 103.560653 0 0\n"
    "LD 0.3 2.5\n", "SCHOTT")              # or lib.add_catalog("schott.agf")
n = lib.index("SCHOTT:N-BK7", 0.5875618)    # complex absolute index (array in -> array out)
print(round(n.real, 5))
cs_glass = rt.compile(rt.apply_patch(s, [{"op": "replace",
    "path": s.locate_node("L1") + "/material", "value": "SCHOTT:N-BK7"}]), lib)
```

### Optimization

Mark Params `variable` and add an `optimization` section (operands `efl`, `bfl`,
`image_fnumber`, `magnification`, `ray_x`, `ray_y`, `spot_rms`, `opd_rms`, `param_value`;
generators `rms_spot`, `rms_wavefront`):

```python
d = json.loads(s.to_json())
lens = d["root"]["children"][1]
lens["surfaces"][0]["shape"]["base"]["radius"] = {"value": 51.68, "variable": True}
d["root"]["children"][2]["pose"]["position"][2] = {"value": 106.442, "variable": True}
d["optimization"] = {
    # an exact constraint (ADR 0056); a weighted operand would be {"target": 100.0, "weight": 100.0}
    "operands": [{"type": "efl", "path": "main", "target": 100.0, "constraint": "equal"}],
    "generators": [{"type": "rms_spot", "path": "main"}]}
res = rt.optim.optimize(rt.System.from_json(json.dumps(d)),
                        options=rt.optim.OptimizeOptions(max_iterations=30))
print(res.status.name, [round(v.end, 3) for v in res.variables])
# res.system is the optimized System, res.patch the JSON Patch (text) from the input
```

`optimize(..., cancel=rt.CancelToken(), progress=f, on_iteration=g)`; a cancel ends with status
`CANCELLED` and the last accepted state, no exception. `rt.optim.MeritFunction` evaluates the
merit at arbitrary values.

### Tolerancing

```python
t = json.loads(s.to_json())
t["tolerances"] = {
    "items": [{"id": "R1", "surface": "L1.S1", "kind": "radius", "limit": 0.2},
              {"id": "tilt", "node": "L1", "kind": "tilt_x_deg", "limit": 0.05}],
    "compensators": [{"node": "image", "param": "/pose/position/2",
                      "travel_min": -1.0, "travel_max": 1.0}],
    "compensator_merit": {"generators": [{"type": "rms_spot", "path": "main", "fields": [0]}]},
    "criteria": [{"id": "efl", "operand": {"type": "efl", "path": "main"}, "max_change": 0.3}],
    "monte_carlo": {"seed": 1, "trials": 50}}
ts = rt.System.from_json(json.dumps(t))
sens = rt.tolerance.sensitivity(ts)        # .criteria[i].rss, .criteria[i].items[k] (ItemContribution)
mc = rt.tolerance.monte_carlo(ts)          # .yield_.fraction, .criteria[i].percentiles
print(round(sens.criteria[0].rss, 4), mc.yield_.good, "/", mc.yield_.total)
```

Item `kind`: `radius`, `curvature_relative`, `conic`, `thickness`, `param`, `parameter`,
`decenter_x/y`, `shift_z`, `tilt_x/y/z_deg`, `index`, `abbe`, `zernike` (with `"term": j`, the
Noll index 2 ... 231, on a surface with an aperture; coefficient in mm, normalized to the
semi-diameter; no class generates it). A compensator that reaches its
travel gives the warning `optim.parameter_at_bound` (as above for some trials). Targets are anchors
(`surface`, `node`, `parameter`) plus an optional `param` pointer, never indices. `"class":
"coarse" | "normal" | "precise"` generates items from a table (`rt.tolerance.expand` lists them).

### Non-sequential tracing

```python
n = json.loads(s.to_json())
n["root"]["children"][2]["surfaces"][0]["aperture"] = {
    "type": "rectangular", "half_width_x": 2.0, "half_width_y": 2.0}  # irradiance: plane, rectangle
n["nonsequential"] = {
    "splitting": "monte_carlo", "seed": 1,
    "sources": [{"name": "beam", "kind": "collimated", "pose": {"position": [0.0, 0.0, -1.0]},
                 "shape": {"type": "circular", "radius": 5.0}, "power": 1.0, "rays": 20000}],
    "detectors": [{"name": "screen", "kind": "irradiance", "surface": "IMG", "pixels": [40, 40]},
                  {"name": "back", "kind": "intensity", "pose": {"rotation_deg": [180.0, 0.0, 0.0]},
                   "theta_max_deg": 30.0, "bins": [15, 12]}]}
ns = rt.System.from_json(json.dumps(n))
res = rt.nonseq.trace(ns)                  # NonseqResult; materials=, threads=, cancel=, progress=
screen = res.detectors[0]                  # .value (wavelengths, rows, cols) W/mm^2, .row_edges/.col_edges mm
b = res.balance                            # W: source, escaped, … (sources, wavelengths); detected,
print(screen.value.shape, round(float(b.detected.sum() / b.source.sum()), 3))  # absorbed (…, faces)
end = res.paths[0].endpoints[0]            # ray path report per source: end, face, power, paths
print(end.end, res.faces.surface_id[end.face] if end.face is not None else None)
```

The section `nonsequential` (schema 0.14) has `sources` (`kind` `point` with `max_angle_deg`
(≤ 180), `collimated` or `lambert` with `shape` `circular`/`rectangular` like an aperture;
`power` W, `rays` per wavelength, `sampling` `random`|`grid`, `wavelengths` indices, `pose` with
plain numbers and optional `relative_to` (JSON pointer of a node)), `detectors` (`irradiance` on
a detector surface that is a plane with a rectangular aperture, `pixels` [nx, ny], `transparent`;
`intensity` far field of the escaped rays, `theta_max_deg`, `bins` [n_theta, n_phi], `pose`),
`bodies` (`{"element": name, "rim": "fresnel" | "absorber"}` for the generated mantle) and
`stops` (`screen_scale`). Lenses and plates are bodies; rays split at every surface by Monte
Carlo (default, `seed`) or `"splitting": "full"`, until `max_depth` or `min_relative_power`.
The balance closes: source = detected + absorbed + volume + escaped + cut + not_modelled +
roulette + target.
`res.faces` names every face (`kind`, `surface_id`, `element`, generated `MANTLE`s included).
Plots: `rt.plot.irradiance(screen)`, `rt.plot.intensity(res.detectors[1])` (polar). The command
line writes the same result: `rtt nonseq file.rtt.json -o out.json`.

Surface scattering (schema 0.16, ADR 0060): a surface gets `"scatter": {"reflect": M, "transmit":
M, "target": {"element": name} | {"sphere": {"centre": [x, y, z], "radius": r}}, "q": 0.5}` with
the model M `{"type": "lambert", "rho": ρ}`, `{"type": "gauss", "tis": T, "sigma": s}`,
`{"type": "abg", "a": A, "b": B, "g": g}` or `{"type": "table", "name": "CATALOG:NAME"}`;
`nonsequential` takes `scatter_rays` (samples per scattered branch with full splitting) and
`roulette` (`{"threshold": w}`). Tables come from a BSDF catalogue (`raytatouille-bsdf`):
`bsdfs = rt.BsdfLibrary(); bsdfs.add_catalog(path)`, then `rt.nonseq.trace(s, bsdfs=bsdfs)` (or
`rtt nonseq … --bsdf path`). The balance has `scattered` per face (not part of the sum), the
signed tracks `roulette` and `target`; a path step has `scattered`, and `PathEnd.ROULETTE` ends
a branch killed by the roulette. Sequential paths ignore `scatter`.

Triangle mesh bodies (schema 0.17, ADR 0061): `nonsequential.meshes` holds closed meshes with
`name`, `nodes` (flat x, y, z in mm), `triangles` (flat 0-based indices, counter-clockwise seen
from outside), `material`, `interaction` and `scatter` as at a surface (`fresnel` default,
`absorber`, `ideal_mirror`, `coating`; no crystal), `pose` and `relative_to` as for a source.
Inside is the material, outside the environment; each triangle has its own plane normal. From
Nurbforge (or any (N, 3) and (M, 3) arrays) or an STL file:

```python
# from nurbforge.mesh import bem_mesh; m = bem_mesh(part, size=2.0, order=1)  # (N, 3), (M, 3)
nodes = [[x, y, z] for z in (40.0, 44.0) for y in (-2.0, 2.0) for x in (-2.0, 2.0)]  # a cube
tris = [[0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6], [0, 1, 5], [0, 5, 4],
        [2, 6, 7], [2, 7, 3], [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5]]  # ccw from outside
d = json.loads(ns.to_json())
d["nonsequential"]["meshes"] = [rt.nonseq.mesh_from_arrays(nodes, tris, name="cube",
                                                           material="CONST:1.5")]
ms = rt.System.from_json(json.dumps(d))        # validate: nonsequential.mesh_* (closed, oriented,
assert rt.validate(ms) == []                   # nesting by winding number, <= 2^21 triangles)
mres = rt.nonseq.trace(ms)
k = [str(x.name) for x in mres.faces.kind].index("MESH")
print(mres.faces.mesh[k], mres.faces.surface_id[k])  # cube None
# entry = rt.nonseq.mesh_from_stl("part.stl", name="part", material="SCHOTT:N-BK7")  # welds
```

`ms.nonsequential.meshes[0].nodes` is (N, 3), `.triangles` (M, 3). A cavity has inward normals.
In the result a mesh is one face of kind `MESH`: `res.faces.mesh[i]` is its name,
`surface_id[i]` and `element[i]` are None, `surface[i]` is 2^32 - 1. Sequential paths and
analyses ignore meshes.

Volume scattering (schema 0.18, ADR 0062): an entry of `nonsequential.bodies`
or `nonsequential.meshes` may carry `"volume_scatter": {"mu_s": 0.5, "phase": {"type":
"henyey_greenstein", "g": 0.8}}` (`mu_s` in 1/mm, g in (-1, 1)); Python reads it as
`model.VolumeScatter` and `model.HenyeyGreenstein`. `rt.validate` reports
`nonsequential.volume_scatter_*` (not for crystal bodies). `rt.nonseq.trace` scatters in the
volume of such a body (free path from `mu_s`, Henyey-Greenstein direction, absorption of the index
separate, scattered rays unpolarized); the balance still closes. Result format 0.1.32:
`res.volume_bodies` names the scattering bodies (entries of `bodies`, then of `meshes`),
`res.balance.volume_scattered` is a flux per body, shape (sources, wavelengths, bodies), not part
of the sum and not the absorption `balance.volume`; a path step in a volume is
`rt.nonseq.VolumeStepKind.VOLUME_SCATTER` in `path.kinds` (face 2**32 - 1, order 0; all events
between two faces are one step), the other steps stay `rt.model.EventKind`. Files before 0.1.32
read with `volume_bodies == []` and `volume_scattered` of shape (sources, wavelengths, 0).

### Field tracing: vector Debye PSF

```python
psf = rt.field.debye_psf(cs, exit_z=20.0, rings=12, n=32, pad=2)  # field 0, reference wavelength
inten = (abs(psf.field.values) ** 2).sum(axis=-1)  # (n pad, n pad) on psf.field.x (mm), rows y
print(round(psf.strehl, 3), psf.field.values.shape, inten.argmax() == inten.size // 2 + 32)
rf = rt.field.trace_field(cs, z_plane=20.0, rays="hexapolar:6", jones=[0, 1, 0])
print(len(rf.field), rf.field.amplitude.shape)   # one sample per ray: points, phase, amplitude
plan = rt.field.plan_propagation(rf.field, 2.0, stop=rt.field.rectangular_aperture(1.0, 1.0))
print(plan.method, plan.reason, round(plan.predicted_error(), 4), sorted(plan.parameters))
```

`rt.field.debye_psf` integrates the field on an exit plane in image space (`exit_z`, global mm)
to the image plane by the Debye integral: a vector PSF with E_z and the Strehl ratio against the
same rays without aberration; unlike `rt.analysis.psf` it needs no affine pupil mapping and
holds at high NA. Axial field 0 only, image space towards +z. `rt.field.trace_field` gives the
field on a plane from the rays of a field at infinity (GridlessField: `points`, `phase`,
`gradient`, `hessian`, `amplitude` (N, 3) complex, `status`). Warnings: `field.maslov_mirrors`
(a reflection on the path: the absolute phase may be off by a constant factor),
`field.debye_small_fresnel`. `rt.field.load_reference` reads the reference cases of Fieldtracing
(type `FieldReference`). `rt.field.plan_propagation(field, distance, stop=..., tolerance=0.02)`
applies the selection rules (paper section 7) to a field on a plane, an optional stop
(`rt.field.circular_aperture(r)`, `rt.field.rectangular_aperture(hx, hy)`) and a distance: the
result `FieldPlan` has `method` (geometric, sft, fft, debye, rayleigh_sommerfeld, mixed),
`reason`, `situation` (figures), `budget` with `predicted_error()` and the grid `parameters`;
a circular stop on a grid warns `field.axis_zone`.

### Field tracing: operators and a system with an intermediate stop

```python
import functools

chain = rt.field.chain                      # operators with a protocol (#473)
step = chain.pft(rf.field)                  # Step: .field (cloud in the frequency domain), .entry
print(step.entry.op, step.field.domain)
res = chain.run_chain(rf.field, [
    functools.partial(chain.geometric_propagation, distance_mm=5.0),
    chain.pft, chain.inverse_pft])          # each operator: field -> Step
print([e.op for e in res.log], len(res.field), sorted(res.log[0].metrics)[:2])
```

`rt.field.chain` holds the operators of the paper (table tab:chaining), each a function of a
field (GridlessField or GriddedField) returning a `Step` with the new `field` and a `LogEntry`
(`op`, `metrics` with the unit in the name, `warnings`, also issued): `geometric_propagation`,
`lpia_surface(field, n2, sag, sag_gradient, z_out)` (Python functions of (x, y)), `aperture`,
`pft`/`inverse_pft`, `angular_spectrum(field, dz)`, `resample(field, n, step, curvature)`,
`sft`/`inverse_sft`, `fft`/`inverse_fft`, `debye`, `rayleigh_sommerfeld`, and `run_chain`.
`rt.field.custom_aperture(inside, edge_distance)` makes a stop from Python functions;
`rt.field.gridless_field(points, phase, gradient, hessian, amplitude, wavelength_um, n)` a field
from arrays. Hybrid tracing through a system with an intermediate stop:
`rt.field.trace_system_field(cs, "front", z_stop, stop, "back", z_target)` traces the path
`front` (it must visit the stop element) to the stop plane; if the path `back` (from the stop
plane on, a second path of the model) has surfaces, the rays continue when the edge wave at the
stop is negligible (`result.edge_ratio <= tolerance`), else `ValueError`
"field.wave_before_surface"; without surfaces behind it `plan_propagation` chooses the
operators (`result.plan`). The result `SystemField` has `field`, `rays`, `edge_ratio`, `plan`,
`front`, `back`, `log`, `warnings`. `rt.field.trace_field_from(field, z_in, cs, path, z_out)`
traces a field on a plane as rays along a path. Example system: `tests/reference/m11/
two_lenses_stop.rtt.json` (paths `front`, `back`, `free`; compile reports `stop.not_on_path` for
the paths that start behind the stop).

### Configurations, layout, results, plots

```python
lay = rt.layout.surfaces(cs)               # SurfaceLayout: id, rotation, translation, shape, …
prof = rt.layout.profile(cs, "L1.S1")      # list of (M, 3) polylines in the y-z plane, global
text = spot.to_json()                      # result format "raytatouille-result"
back = rt.results.load_json(text)          # Result(type, schema_version, data); data as to_dict()
print(back.type, len(lay), prof[0].shape)
```

Configurations: a `configurations` list plus `parameters` rows with `values` per configuration;
`rt.compile(s, configuration="tele")` (index or name). `rt.plot` (needs matplotlib) has one
function per result type, `rt.plot.spot(diagram, ax=None) -> Axes` and likewise `ray_fan`,
`opd_fan`, `opd_map`, `psf`, `mtf`, `through_focus`, `encircled_energy`, `distortion`,
`field_curvature`, `longitudinal_colour`, and `irradiance`, `intensity` for the fields of
`rt.nonseq.trace`. Layout drawings come from `rt.layout.outlines`.

## Errors and warnings

- Exceptions of the library (all `rt.RaytatouilleError`): `ParseError` (file text, with
  pointer), `CompileError` and `OptimError` (`.diagnostics`, `.codes`), `ParaxialError`,
  `AnalysisError`, `NoStopError`, `ApertureError`, `EditError`, `AgfError`,
  `CoatingCatalogError`, `BsdfCatalogError`, `LensCatalogError`, `UnknownMaterial`. Wrong
  arguments raise the built-in `ValueError`,
  `TypeError` or `IndexError`.
- Cancel: analyses, `make_rays` and `trace` raise `rt.Cancelled`; `optimize`, `sensitivity` and
  `monte_carlo` do not raise but end with status `CANCELLED` and what they have.
- Warnings are `rt.RaytatouilleWarning` (Python `warnings`), e.g. lost rays or extrapolated
  material data; results also keep them in `.warnings`.
- Diagnostic codes are stable strings (`material.unknown`, `shape.radius_invalid`, …); the
  registry is `rt.diagnostics.CODES` (code → severity, producer, summary).

## Limits of 0.10

No freeform surfaces (Zernike sag, XY, grid) yet; automatic aiming only for rotationally
symmetric and anamorphic paths; non-sequential tracing with surface scattering (Lambert, Gauss,
ABg; BSDF tables only from C++ so far) and without imported meshes; sequential paths stay
explicit event lists, also several per system; scalar diffraction; ZMX import and export only in
the command-line tool `rtt` (not in the wheel); only `System` pickles.

## API index (generated)

One line per public function. `…` stands for the keywords many functions share:
`materials`, `coatings`, `threads`, `cancel`, `progress` and the warning limits
`lost_warning_fraction`, `undersampled_waves`, `mapping_warning`, `mapping_limit`
(see `help(function)`). `SystemLike` = `System | CompiledSystem`.

<!-- BEGIN GENERATED: python tools/llm_reference.py --write -->
### raytatouille
```text
apply_patch(system: System, patch: Patch, *, check: Check = 'no_new_errors') -> System
apply_patch_with_inverse(system: System, patch: Patch, *, check: Check = 'no_new_errors') -> PatchResult
compile(system: System, materials: MaterialLibrary | None = None, coatings: CoatingLibrary | None = None, *, configuration: int | str = 0, bsdfs: BsdfLibrary | None = None) -> CompiledSystem
compile_with_ghosts(system: System, base: int | str = 0, materials: MaterialLibrary | None = None, coatings: CoatingLibrary | None = None, *, max_paths: int = 10000, configuration: int | str = 0) -> GhostSystem
ghost_paths(system: CompiledSystem, base: int | str = 0, *, max_paths: int = 10000) -> list[Path]
llm_reference() -> str
load(file: str | os.PathLike) -> System
save(system: System, file: str | os.PathLike) -> None
schema(name: str = 'system') -> dict[str, Any]
validate(system: System) -> list[Diagnostic]
```
Classes: `BsdfLibrary`, `CancelToken`, `CoatingLibrary`, `CompiledMedium`, `CompiledSystem`, `Diagnostic`, `Editor`, `Environment`, `Field`, `GhostPaths`, `GhostSystem`, `LoadWarning`, `MaterialLibrary`, `PatchResult`, `System`, `Wavelength`.

### rt.paraxial
```text
first_order(system: SystemLike, path: int | str = 0, wavelength: int | None = None, *, …) -> FirstOrder
first_order_section(system: SystemLike, section: Section, path: int | str = 0, wavelength: int | None = None, *, …) -> FirstOrder
is_anamorphic(system: CompiledSystem, path: int | str = 0) -> bool
prescription(system: SystemLike, path: int | str = 0, wavelength: int | None = None, *, …) -> Prescription
seidel(system: SystemLike, path: int | str = 0, wavelength: int | None = None, *, pair: ChromaticPair | tuple[int, int] | None = None, …) -> Seidel
trace_ray_section(system: CompiledSystem, section: Section, z0: float, h0: float, u0: float, path: int | str = 0, wavelength: int | None = None) -> list[RayAtEvent]
```
Classes: `ChromaticPair`, `FirstOrder`, `Prescription`, `PrescriptionSurfaces`, `Pupil`, `RayAtEvent`, `RayStart`, `Seidel`, `SeidelSurfaces`, `SeidelTerms`, `UnfoldedFrame`.

### rt.trace
```text
gauss_pupil_weights(gauss: GaussPupil) -> list[float]
make_rays(system: CompiledSystem, sampling: PupilSampling, *, path: int | str = 0, fields: Sequence[int] | None = None, wavelength: int | None = None, aiming: Aiming = Aiming.REAL, …) -> RayBatch
trace(system: CompiledSystem, rays: RayBatch, *, path: int | str = 0, record_path: bool = False, record_rays: npt.ArrayLike | None = None, polarization: bool = False, …) -> TraceStats | tuple[TraceStats, RayPaths]
```
Classes: `CancelToken`, `FanXPupil`, `FanYPupil`, `GaussPupil`, `GridPupil`, `HexapolarPupil`, `PointListPupil`, `RandomPupil`, `RayBatch`, `RayPaths`, `SinglePupilPoint`, `TraceStats`.

### rt.analysis
```text
dimension_report(system: SystemLike, *, …) -> DimensionReport
distortion(system: SystemLike, path: int | str = 0, wavelength: int | None = None, *, samples: int = 11, aiming: Aiming = Aiming.REAL, …) -> DistortionSweep
distortion_at(system: SystemLike, field: Field | tuple[float, float], path: int | str = 0, wavelength: int | None = None, *, aiming: Aiming = Aiming.REAL, …) -> DistortionPoint
encircled_energy(system: SystemLike | PupilFunction, radii: Sequence[float] | int | np.integer[Any], path: int | str | None = None, field: int | None = None, *, relative: bool = False, centre: EeCentre = EeCentre.REFERENCE, wavelengths: Sequence[int] | None = None, grid: int | None = None, apodization: float | None = None, focus_shift: float | None = None, aiming: Aiming | None = None, …) -> EncircledEnergy
field_curvature(system: SystemLike, path: int | str = 0, wavelength: int | None = None, *, samples: int = 11, delta: float = 0.001, aiming: Aiming = Aiming.REAL, …) -> FieldCurvatureSweep
field_curvature_at(system: SystemLike, field: Field | tuple[float, float], path: int | str = 0, wavelength: int | None = None, *, delta: float = 0.001, aiming: Aiming = Aiming.REAL, …) -> FieldCurvaturePoint
ghost_ranking(ghosts: GhostSystem, field: int = 0, wavelength: int | None = None, *, rays: str | PupilSampling = 'hexapolar:6', aiming: Aiming = Aiming.REAL, resolution_radius: float = 0.005, …) -> GhostRanking
interferogram(system: SystemLike, path_a: int | str, path_b: int | str, *, start: RayBatch | None = None, field: int | None = None, wavelength: int | None = None, rays: str | PupilSampling | None = None, aiming: Aiming | None = None, …) -> Interferogram
irradiance_map(system: SystemLike, rays: RayPaths | RayBatch, *, surface: str | None = None, path: int | str = 0, nx: int = 64, ny: int = 64, extent: tuple[float, float, float, float] | None = None, event: int | None = None, wavelength: int | None = None, …) -> IrradianceMap
jones_pupil(system: SystemLike, path: int | str = 0, *, start: RayBatch | None = None, chief: int | None = None, field: int | None = None, wavelength: int | None = None, rays: str | PupilSampling | None = None, aiming: Aiming | None = None, basis: JonesBasis = JonesBasis.DOUBLE_POLE, remove_global_phase: bool = False, field_amplitude: bool = False, …) -> JonesPupil
lateral_colour(system: SystemLike, path: int | str = 0, field: int = 0, *, aiming: Aiming = Aiming.REAL, …) -> LateralColour
longitudinal_colour(system: SystemLike, path: int | str = 0, *, pair: ChromaticPair | tuple[int, int] | None = None, zone: float = 1.0, aiming: Aiming = Aiming.REAL, …) -> LongitudinalColour
mtf(system: SystemLike | PupilFunction, path: int | str | None = None, field: int | None = None, *, wavelengths: Sequence[int] | None = None, grid: int | None = None, map: bool = False, complex_otf: bool = False, apodization: float | None = None, focus_shift: float | None = None, aiming: Aiming | None = None, …) -> Mtf
noll_from_nm(n: int, m: int, sine: bool = False) -> int
noll_to_nm(j: int) -> NollIndex
opd_fan(system: SystemLike, path: int | str = 0, field: int = 0, wavelength: int | None = None, *, points: int = 21, aiming: Aiming = Aiming.REAL, focus_shift: float = 0.0, …) -> OpdFan
opd_map(system: SystemLike, path: int | str = 0, field: int = 0, wavelength: int | None = None, *, grid: int = 33, aiming: Aiming = Aiming.REAL, focus_shift: float = 0.0, …) -> OpdMap
opd_points(system: SystemLike, path: int | str = 0, field: int = 0, wavelength: int | None = None, *, rays: str | PupilSampling = 'hexapolar:6', aiming: Aiming = Aiming.REAL, focus_shift: float = 0.0, …) -> OpdPupilPoints
opl_difference(system: SystemLike, path_a: int | str, path_b: int | str, *, start: RayBatch | None = None, field: int | None = None, wavelength: int | None = None, rays: str | PupilSampling | None = None, aiming: Aiming | None = None, …) -> PathOplDifference
path_transmission(system: SystemLike, path: int | str = 0, *, start: RayBatch | None = None, field: int | None = None, wavelength: int | None = None, rays: str | PupilSampling | None = None, aiming: Aiming | None = None, …) -> PathTransmission
psf(system: SystemLike, path: int | str = 0, field: int = 0, *, wavelengths: Sequence[int] | None = None, grid: int = 64, padding: int = 4, apodization: float = 0.0, focus_shift: float = 0.0, aiming: Aiming = Aiming.REAL, aliasing_factor: float = 3.0, …) -> Psf
psf_at(pupil: PupilFunction, points: npt.ArrayLike) -> npt.NDArray[np.float64]
psf_positions(result: Psf) -> npt.NDArray[np.float64]
pupil_cells(grid: int, obscuration: float = 0.0) -> PupilCells
pupil_function(system: SystemLike, path: int | str = 0, field: int = 0, wavelength: int | None = None, *, grid: int = 64, apodization: float = 0.0, focus_shift: float = 0.0, aiming: Aiming = Aiming.REAL, with_prt: bool = False, …) -> PupilFunction
ray_fan(system: SystemLike, path: int | str = 0, field: int = 0, wavelength: int | None = None, *, points: int = 21, aiming: Aiming = Aiming.REAL, …) -> RayFan
raytrace_report(system: SystemLike, path: int | str = 0, *, start: RayBatch, …) -> RaytraceReport
refocus(system: SystemLike, pupil: PupilFunction, focus_shift: float, *, …) -> PupilFunction
sampling(rays: str | PupilSampling) -> PupilSampling
seidel(system: SystemLike, path: int | str = 0, wavelength: int | None = None, *, pair: ChromaticPair | tuple[int, int] | None = None, …) -> Seidel
spot(system: SystemLike, path: int | str = 0, field: int = 0, wavelength: int | None = None, *, rays: str | PupilSampling = 'hexapolar:6', aiming: Aiming = Aiming.REAL, …) -> SpotDiagram
stokes_pupil(jones: JonesPupil, e1: complex, e2: complex) -> StokesPupil
system_report(system: SystemLike, path: int | str = 0, wavelength: int | None = None, *, …) -> SystemReport
through_focus(system: SystemLike, path: int | str = 0, field: int = 0, wavelength: int | None = None, *, shifts: Sequence[float], grid: int = 64, apodization: float = 0.0, aiming: Aiming = Aiming.REAL, …) -> ThroughFocus
zernike(j: int, rho: float, theta: float) -> float
zernike_fit(pupil: PupilFunction, *, terms: int = 37, incomplete_warning_fraction: float = 0.01) -> ZernikeFit
zernike_radial(n: int, m: int, rho: float) -> float
```
Classes: `DimensionReport`, `DimensionSegments`, `DistortionPoint`, `DistortionSweep`, `EncircledEnergy`, `FanPoints`, `FieldCurvaturePoint`, `FieldCurvatureSweep`, `Foci`, `GhostEntries`, `GhostRanking`, `Interferogram`, `InterferogramPoints`, `IrradianceLosses`, `IrradianceMap`, `JonesPupil`, `LateralColour`, `LongitudinalColour`, `Mtf`, `MtfCurve`, `NollIndex`, `OpdFan`, `OpdMap`, `OpdPoints`, `OpdPupilPoints`, `OplDifferencePoints`, `PathOplDifference`, `PathRays`, `PathTransmission`, `Point2`, `Points2`, `Psf`, `PsfPeak`, `PsfWavelengths`, `PupilCells`, `PupilFunction`, `PupilMapping`, `RayFan`, `RayLosses`, `RaytraceReport`, `RaytraceRows`, `ReferenceSphere`, `SpotDiagram`, `SpotStatistics`, `StokesPupil`, `SystemReport`, `ThroughFocus`, `ZernikeFit`.

### rt.polar
```text
diattenuation(rays: RayBatch | npt.ArrayLike, k_in: npt.ArrayLike | None = None, k_out: npt.ArrayLike | None = None) -> Diattenuations | Diattenuation
geometric_transform(k_in: npt.ArrayLike, k_out: npt.ArrayLike, normal: npt.ArrayLike, reflection: bool) -> FloatArray
initial_directions(rays: RayBatch) -> FloatArray
physical_retardance(p: npt.ArrayLike, q: npt.ArrayLike, k_in: npt.ArrayLike) -> Retardance
prt_matrix(k_in: npt.ArrayLike, k_out: npt.ArrayLike, normal: npt.ArrayLike, a_s: complex, a_p: complex) -> ComplexArray
retardance(rays: RayBatch | npt.ArrayLike, k: npt.ArrayLike | None = None) -> Retardances | Retardance
stokes(rays: RayBatch | npt.ArrayLike, polarization: npt.ArrayLike, axis: npt.ArrayLike) -> FloatArray
transmission(rays: RayBatch, polarization: npt.ArrayLike | None = None) -> FloatArray
transverse_polarization(rays: RayBatch, polarization: npt.ArrayLike) -> ComplexArray
```
Classes: `Diattenuation`, `Diattenuations`, `Retardance`, `Retardances`.

### rt.optim
```text
optimize(system: System, *, options: OptimizeOptions | None = None, aiming: Aiming | None = None, on_iteration: IterationCallback | None = None, …) -> OptimResult
variables(system: System) -> list[Variable]
```
Classes: `GeneratorStats`, `GeneratorValue`, `IterationState`, `MeritEvaluation`, `MeritFunction`, `OperandValue`, `OptimIterations`, `OptimResult`, `OptimizeOptions`, `Variable`, `VariableValue`.

### rt.tolerance
```text
abbe_share(tolerance_class: ToleranceClass) -> float
class_limit(tolerance_class: ToleranceClass, kind: ToleranceKind, level: ToleranceLevel) -> float
expand(system: System, *, …) -> ToleranceItems
monte_carlo(system: System, *, trials: int | None = None, seed: int | None = None, percentiles: Sequence[float] = (0.5, 0.9, 0.95, 0.99), z: float = 1.959963984540054, keep_trials: bool = True, compensators: OptimizeOptions | None = None, aiming: Aiming | None = None, …) -> MonteCarloResult
sensitivity(system: System, *, confirm: bool = True, compensators: OptimizeOptions | None = None, aiming: Aiming | None = None, …) -> ToleranceSensitivity
sigma_ratio(distribution: ToleranceDistribution) -> float
```
Classes: `ClassTolerance`, `ClassTolerances`, `CompensatorValue`, `Confirmation`, `CriterionSensitivity`, `CriterionStatistics`, `CriterionValue`, `InverseSensitivity`, `ItemContribution`, `ItemOrigin`, `ItemTrials`, `MonteCarloResult`, `OverrideStatus`, `Percentile`, `ToleranceItems`, `ToleranceSensitivity`, `TrialResult`, `TrialTable`, `Yield`.

### rt.nonseq
```text
mesh_from_arrays(nodes: npt.ArrayLike, triangles: npt.ArrayLike, *, name: str, material: str | None = None, interaction: dict[str, Any] | None = None, pose: dict[str, Any] | None = None, relative_to: str | None = None, scatter: dict[str, Any] | None = None) -> dict[str, Any]
mesh_from_stl(path: str | os.PathLike[str], *, name: str, material: str | None = None, interaction: dict[str, Any] | None = None, pose: dict[str, Any] | None = None, relative_to: str | None = None, scatter: dict[str, Any] | None = None) -> dict[str, Any]
trace(system: System, *, bsdfs: BsdfLibrary | None = None, configuration: int | str = 0, …) -> NonseqResult
```
Classes: `NonseqBalance`, `NonseqDetectorField`, `NonseqFaces`, `NonseqPathEndpoint`, `NonseqPathReport`, `NonseqRayPath`, `NonseqResult`.

### rt.field
```text
circular_aperture(radius: float, inner_radius: float = 0.0) -> Aperture
custom_aperture(inside: Callable[[float, float], object], edge_distance: Callable[[float, float], float]) -> CustomAperture
debye_psf(system: SystemLike, exit_z: float, path: int | str = 0, *, rings: int = 40, n: int = 128, pad: int = 4, jones: Sequence[complex] | None = None, max_edge_mm: float | None = None, min_quality: float = 0.2, caustic_threshold: float = 0.01, …) -> DebyePsf
field_operator(prt: npt.ArrayLike, *, weight: float = 1.0, direction_in: Sequence[float] = (0.0, 0.0, 1.0), direction_out: Sequence[float] = (0.0, 0.0, 1.0), n_in: float = 1.0, n_out: float = 1.0, area_ratio: float = 1.0, maslov: int = 0, normal_in: Sequence[float] = (0.0, 0.0, 1.0), normal_out: Sequence[float] = (0.0, 0.0, 1.0)) -> npt.NDArray[np.complex128]
gridless_field(points: npt.ArrayLike, phase: npt.ArrayLike, gradient: npt.ArrayLike, hessian: npt.ArrayLike, amplitude: npt.ArrayLike, wavelength_um: float, refractive_index: float = 1.0, *, domain: Domain = Domain.SPACE, status: npt.ArrayLike | None = None) -> GridlessField
load_reference(file: str | os.PathLike[str]) -> FieldReference
plan_propagation(field: GridlessField, distance: float, *, stop: StopLike | None = None, tolerance: float = 0.02, length_u: float | None = None, focus_samples: int | None = None, focus_window: float | None = None, method: str | None = None) -> FieldPlan
rectangular_aperture(half_x: float, half_y: float) -> Aperture
trace_field(system: SystemLike, z_plane: float, path: int | str = 0, field: int = 0, *, rays: str | PupilSampling = 'hexapolar:20', jones: Sequence[complex] | None = None, max_edge_mm: float | None = None, min_quality: float = 0.2, caustic_threshold: float = 0.01, …) -> RayField
trace_field_from(field: GridlessField, z_in: float, system: SystemLike, path: int | str, z_out: float, *, max_edge_mm: float | None = None, min_quality: float = 0.2, caustic_threshold: float = 0.01, …) -> RayField
trace_system_field(system: SystemLike, front: int | str, z_stop: float, stop: StopLike, back: int | str, z_target: float, field: int = 0, *, rays: str | PupilSampling = 'grid:41', jones: Sequence[complex] | None = None, tolerance: float = 0.02, length_u: float | None = None, focus_samples: int | None = None, focus_window: float | None = None, method: str | None = None, max_edge_mm: float | None = None, min_quality: float = 0.2, caustic_threshold: float = 0.01, …) -> SystemField
```
Classes: `Aperture`, `CloudJacobian`, `CustomAperture`, `DebyePsf`, `FieldPlan`, `FieldReference`, `GriddedField`, `GridlessField`, `LogEntry`, `RayField`, `Situation`, `Step`, `SystemField`.

### rt.field.chain
```text
angular_spectrum(field: Field, dz: float) -> Step
aperture(field: Field, stop: StopLike, *, tolerance: float = 0.01, oversample: int = 8) -> Step
custom_aperture(inside: Callable[[float, float], object], edge_distance: Callable[[float, float], float]) -> CustomAperture
debye(field: Field, distance_mm: float, sin_max: float, *, n: int = 64, pad: int = 4) -> Step
fft(field: Field) -> Step
geometric_propagation(field: Field, distance_mm: float, *, jacobian: str = 'hessian', length_u: float | None = None, min_fresnel: float = 10.0, max_edge_mm: float | None = None, min_quality: float = 0.2, caustic_threshold: float = 0.01) -> Step
inverse_fft(field: Field) -> Step
inverse_pft(field: Field, *, length_u: float | None = None, min_fresnel: float = 10.0) -> Step
inverse_sft(field: Field) -> Step
lpia_surface(field: Field, n2: float, sag: Callable[[float, float], float], sag_gradient: Callable[[float, float], tuple[float, float]], z_out: float, *, max_edge_mm: float | None = None, min_quality: float = 0.2, caustic_threshold: float = 0.01) -> Step
pft(field: Field, *, length_u: float | None = None, min_fresnel: float = 10.0) -> Step
rayleigh_sommerfeld(field: Field, distance_mm: float, n_out: int, step_out: float) -> Step
resample(field: Field, n: int, step: float, curvature: Sequence[Sequence[float]] | None = None) -> Step
run_chain(field: Field, operators: Sequence[Callable[[Field], Step]]) -> ChainResult
sft(field: Field, *, q_min: float = 4.0) -> Step
```
Classes: `ChainResult`, `CustomAperture`, `LogEntry`, `Step`.

### rt.layout
```text
elements(system: CompiledSystem) -> list[CompiledElement]
node_frames(system: CompiledSystem) -> list[NodeFrame]
normal(system: CompiledSystem, surface: int | str, x: npt.ArrayLike, y: npt.ArrayLike, frame: str = 'local') -> FloatArray
outlines(system: CompiledSystem, element: int, plane: SectionPlane = 'yz', samples: int = 101) -> list[FloatArray]
profile(system: CompiledSystem, surface: int | str, plane: SectionPlane = 'yz', samples: int = 101) -> list[FloatArray]
reference_frame(system: CompiledSystem, node: str) -> FloatArray
sag(system: CompiledSystem, surface: int | str, x: npt.ArrayLike, y: npt.ArrayLike) -> FloatArray
surfaces(system: CompiledSystem) -> list[SurfaceLayout]
```
Classes: `CompiledElement`, `NodeFrame`, `SurfaceLayout`.

### rt.design
```text
doublet(radii: Sequence[float | None], thicknesses: Sequence[float], materials: Sequence[str], *, epd: float, image_distance: float, stop_distance: float | None = None, stop_surface: str | None = None, stop_radius: float | None = None, semi_diameter: float | None = None, fields_y: Sequence[float] = (0.0,), wavelengths: Sequence[float] = (0.4861, 0.5876, 0.6563), reference: int = 1, name: str = 'Doublet') -> System
from_catalog(entry: LensEntry, *, epd: float, image_distance: float, stop_distance: float | None = None, stop_surface: str | None = None, stop_radius: float | None = None, semi_diameter: float | None = None, fields_y: Sequence[float] = (0.0,), wavelengths: Sequence[float] = (0.4861, 0.5876, 0.6563), reference: int = 1, name: str | None = None) -> System
load_lens_catalog(file: str | os.PathLike) -> LensCatalog
parse_lens_catalog(text: str, file: str = '') -> LensCatalog
singlet(radii: Sequence[float | None], thickness: float, material: str, *, epd: float, image_distance: float, stop_distance: float | None = None, stop_surface: str | None = None, stop_radius: float | None = None, semi_diameter: float | None = None, fields_y: Sequence[float] = (0.0,), wavelengths: Sequence[float] = (0.4861, 0.5876, 0.6563), reference: int = 1, name: str = 'Singlet') -> System
triplet(radii: Sequence[float | None], thicknesses: Sequence[float], gaps: Sequence[float], materials: Sequence[str], *, epd: float, image_distance: float, stop_distance: float | None = None, stop_surface: str | None = None, stop_radius: float | None = None, semi_diameter: float | None = None, fields_y: Sequence[float] = (0.0,), wavelengths: Sequence[float] = (0.4861, 0.5876, 0.6563), reference: int = 1, name: str = 'Triplet') -> System
```
Classes: `LensCatalog`, `LensEntry`.

### rt.reports
```text
to_csv(report: Report) -> str
```

### rt.results
```text
encode_json(type_name: str, data: dict[str, Any], indent: int | None = None) -> str
load_json(text: str) -> Result
to_dict(result: Any) -> dict[str, Any]
to_json(result: Any, indent: int | None = None) -> str
```
Classes: `Result`.

### rt.plot (matplotlib)
```text
distortion(sweep: DistortionSweep, ax: Axes | None = None) -> Axes
encircled_energy(result: EncircledEnergy, ax: Axes | None = None) -> Axes
field_curvature(sweep: FieldCurvatureSweep, ax: Axes | None = None) -> Axes
intensity(field: NonseqDetectorField, ax: Axes | None = None, *, wavelength: int | None = None) -> Axes
irradiance(field: NonseqDetectorField, ax: Axes | None = None, *, wavelength: int | None = None) -> Axes
longitudinal_colour(colour: LongitudinalColour, ax: Axes | None = None) -> Axes
mtf(result: Mtf, ax: Axes | None = None) -> Axes
opd_fan(fan: OpdFan, ax: Axes | None = None) -> Axes
opd_map(opd: OpdMap, ax: Axes | None = None) -> Axes
psf(result: Psf, ax: Axes | None = None, *, log: bool = True, floor: float = 1e-06) -> Axes
ray_fan(fan: RayFan, ax: Axes | None = None) -> Axes
spot(diagram: SpotDiagram, ax: Axes | None = None) -> Axes
through_focus(result: ThroughFocus, ax: Axes | None = None) -> Axes
```

### rt.System methods
```text
json_at(pointer: str) -> Any
locate_surface(id: str) -> str | None
locate_node(name: str) -> str | None
locate_path(name: str) -> str | None
locate_parameter(name: str) -> str | None
resolved(configuration: int | str = 0) -> System
from_json(text: str) -> System
save(file: str | os.PathLike) -> None
```

### rt.Editor methods
```text
apply(patch: Patch) -> None
set(pointer: str, value: Any) -> None
insert(pointer: str, value: Any) -> None
remove(pointer: str) -> None
move(from_: str, to: str) -> None
undo() -> None
redo() -> None
export_history() -> dict[str, Any]
from_history(data: Mapping[str, Any]) -> Editor
```

### rt.MaterialLibrary methods
```text
glasses(catalog: str) -> list[GlassInfo]
glass(reference: str) -> GlassInfo
glass_map(catalogs: Sequence[str] | None = None) -> GlassMap
```

Model classes (`rt.model`, read-only views of `System`): `AbgScatter`, `Absorber`, `ApertureReading`, `Assembly`, `Axicon`, `Biconic`, `ChirpedGrating`, `CircularAperture`, `CircularObscuration`, `Compensator`, `Configuration`, `CoatingRef`, `Conic`, `ConstraintKind`, `Criterion`, `CrystalMaterial`, `Cylinder`, `DetectorKind`, `DiffractionEfficiency`, `Element`, `ElementKind`, `EllipticalAperture`, `EllipticalObscuration`, `EvenAsphere`, `Event`, `EventKind`, `FieldSet`, `FieldType`, `FirstOrderOperand`, `FirstOrderQuantity`, `Fresnel`, `GaussScatter`, `GridSag`, `HenyeyGreenstein`, `IdealAntiReflection`, `IdealBeamSplitter`, `IdealCylinderLens`, `IdealLens`, `IdealMirror`, `IdealPolarizer`, `IdealRetarder`, `IntensityDetectorSpec`, `IrradianceDetectorSpec`, `LambertScatter`, `LinearGrating`, `MonteCarloDefaults`, `NonseqBody`, `NonseqMesh`, `NonseqSource`, `NonseqSplitting`, `NonseqStop`, `Nonsequential`, `ObjectSpace`, `OddAsphere`, `OpdRmsOperand`, `Optimization`, `Param`, `ParamValueOperand`, `ParameterRow`, `Path`, `Plane`, `PolygonAperture`, `Pose`, `PoseOrder`, `PoseReference`, `QBfs`, `QCon`, `RadialPhase`, `RayCoordinate`, `RayOperand`, `RectangularAperture`, `RectangularObscuration`, `RegularPolygonAperture`, `RimInteraction`, `ScatterTargetElement`, `ScatterTargetSphere`, `ShapeStack`, `SourceCircle`, `SourceKind`, `SourceRectangle`, `SourceSampling`, `SpotGenerator`, `SpotReference`, `SpotRmsOperand`, `Surface`, `SurfaceReference`, `SurfaceScatter`, `SystemAperture`, `SystemApertureType`, `TableScatter`, `ToleranceClass`, `ToleranceClassOverride`, `ToleranceDistribution`, `ToleranceItem`, `ToleranceKind`, `TolerancePivotOverride`, `ToleranceSet`, `ToleranceValueOverride`, `Toroid`, `VolumeScatter`, `WavefrontGenerator`, `XyPolynomial`, `ZernikeFringeSag`, `ZernikeSag`.
<!-- END GENERATED -->
