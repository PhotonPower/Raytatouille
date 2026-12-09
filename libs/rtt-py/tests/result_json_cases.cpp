// Cases of the C++ result writer (ADR 0052, point 1): the same calls as CASES in
// test_result_json.py, each result written with rtt::io::to_result_json.

#include "result_json_cases.hpp"

#include <oneapi/tbb/task_arena.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "rtt/analysis/opd.hpp"
#include "rtt/analysis/psf.hpp"
#include "rtt/analysis/pupil.hpp"
#include "rtt/analysis/spot.hpp"
#include "rtt/analysis/zernike.hpp"
#include "rtt/coating/bsdf.hpp"
#include "rtt/coating/catalog.hpp"
#include "rtt/compile/compiled_system.hpp"
#include "rtt/io/json_io.hpp"
#include "rtt/io/result_json.hpp"
#include "rtt/material/material.hpp"
#include "rtt/model/model.hpp"
#include "rtt/nonseq/setup.hpp"
#include "rtt/optim/optimize.hpp"
#include "rtt/paraxial/paraxial.hpp"
#include "rtt/paraxial/seidel.hpp"
#include "rtt/trace/ray_paths.hpp"
#include "rtt/trace/sequential.hpp"
#include "rtt/trace/sources.hpp"

namespace fs = std::filesystem;

namespace rtt::py::reference {

namespace {

/// The section "nonsequential" of a reference system m9/.
model::Nonsequential& section(model::System& s) {
  if (!s.nonsequential) throw std::runtime_error("a case without the section nonsequential");
  return *s.nonsequential;
}

void write(const fs::path& out, const std::string& name, const std::string& text) {
  std::ofstream file(out / ("json_" + name + ".result.json"), std::ios::binary);
  if (!file) throw std::runtime_error("cannot write the case " + name);
  file << text;
}

}  // namespace

void run_result_json_cases(const fs::path& reference_dir,
                           const fs::path& catalog_dir,
                           const fs::path& out,
                           int threads) {
  using compile::CompiledSystem;
  using compile::PathId;
  const material::MaterialLibrary plain;
  material::MaterialLibrary schott;
  schott.add_catalog(catalog_dir / "schott.agf");
  const CompiledSystem singlet =
      compile::compile(io::load_system(reference_dir / "m1/singlet_const.rtt.json"), plain);
  const CompiledSystem achromat =
      compile::compile(io::load_system(reference_dir / "m2/achromat.rtt.json"), schott);
  const CompiledSystem paraboloid =
      compile::compile(io::load_system(reference_dir / "m2/paraboloid_stop.rtt.json"), plain);
  const model::System optim_singlet = io::load_system(reference_dir / "m5/singlet_optim.rtt.json");
  const model::System optim_configurations =
      io::load_system(reference_dir / "m5/singlet_optim_configurations.rtt.json");
  // The paraboloid with its mirror aperture reduced to 21 mm (beam radius 30 mm): vignetting, as
  // in analysis_cases.cpp.
  model::System clipped = io::load_system(reference_dir / "m2/paraboloid_stop.rtt.json");
  std::get<model::Element>(clipped.root.children[1].value).surfaces[0].aperture =
      model::CircularAperture{21.0, 0.0};
  const CompiledSystem paraboloid21 = compile::compile(clipped, plain);
  // Without a stop: no pupils in the first order.
  const CompiledSystem no_stop =
      compile::compile(io::load_system(reference_dir / "m1/paraboloid_mirror.rtt.json"), plain);
  const PathId path{0};

  oneapi::tbb::task_arena arena(threads);
  arena.execute([&] {
    // rays: all fields, hexapolar 2 rings, reference wavelength; traced with all paths recorded.
    std::vector<std::uint16_t> fields(singlet.fields().points.size());
    std::iota(fields.begin(), fields.end(), std::uint16_t{0});
    trace::RayBatch rays = trace::make_rays(singlet, path, fields, singlet.reference_wavelength(),
                                            trace::HexapolarPupil{2});
    trace::RayPaths paths;
    const trace::TraceStats stats = trace::SequentialTracer().trace(singlet, path, rays, paths);
    write(out, "rays", io::to_result_json(rays));
    write(out, "paths", io::to_result_json(paths));
    write(out, "stats", io::to_result_json(stats));

    write(
        out, "first_order",
        io::to_result_json(paraxial::first_order(achromat, path, achromat.reference_wavelength())));
    write(out, "seidel",
          io::to_result_json(paraxial::seidel(achromat, path, achromat.reference_wavelength(),
                                              paraxial::ChromaticPair{0, 2})));

    analysis::SpotOptions so;
    so.sampling = trace::RandomPupil{300, 7};
    write(out, "spot", io::to_result_json(analysis::spot(achromat, path, 2, std::nullopt, so)));

    analysis::OpdOptions oo;
    oo.grid = 17;
    write(out, "opd",
          io::to_result_json(
              analysis::opd_map(singlet, path, 2, singlet.reference_wavelength(), oo)));

    analysis::PupilFunctionOptions po;
    po.grid = 24;
    write(out, "zernike",
          io::to_result_json(analysis::zernike_fit(
              analysis::pupil_function(singlet, path, 2, singlet.reference_wavelength(), po))));

    analysis::PsfOptions pso;
    pso.pupil.grid = 32;
    write(out, "psf", io::to_result_json(analysis::psf(paraboloid, path, 0, pso)));

    analysis::MtfOptions mo;
    mo.pupil.grid = 32;
    mo.outputs.map = true;
    mo.outputs.complex_otf = true;
    write(out, "mtf", io::to_result_json(analysis::mtf(paraboloid, path, 0, mo)));

    write(out, "optimize", io::to_result_json(optim::optimize(optim_singlet, plain)));

    // Branches the cases above do not reach (review of PR A):
    // Q in the batch and P and Q per slot.
    trace::RayBatch q_rays = trace::make_rays(singlet, path, fields, singlet.reference_wavelength(),
                                              trace::HexapolarPupil{2});
    q_rays.enable_q();
    trace::RayPaths q_paths;
    q_paths.polarization = true;
    static_cast<void>(trace::SequentialTracer().trace(singlet, path, q_rays, q_paths));
    write(out, "rays_q", io::to_result_json(q_rays));
    write(out, "paths_q", io::to_result_json(q_paths));
    // Lost rays: status values, lost_at, NaN slots, losses with a worst surface.
    const std::uint16_t field0[] = {0};
    trace::RayBatch lost = trace::make_rays(
        paraboloid21, path, field0, paraboloid21.reference_wavelength(), trace::GridPupil{21});
    trace::RayPaths lost_paths;
    const trace::TraceStats lost_stats =
        trace::SequentialTracer().trace(paraboloid21, path, lost, lost_paths);
    write(out, "rays_lost", io::to_result_json(lost));
    write(out, "paths_lost", io::to_result_json(lost_paths));
    write(out, "stats_lost", io::to_result_json(lost_stats));
    analysis::SpotOptions grid21;
    grid21.sampling = trace::GridPupil{21};
    write(out, "spot_lost",
          io::to_result_json(analysis::spot(paraboloid21, path, 0, std::nullopt, grid21)));
    // Seidel without a pair, a monochromatic spot, the MTF with the default outputs.
    write(out, "seidel_plain",
          io::to_result_json(paraxial::seidel(achromat, path, achromat.reference_wavelength())));
    write(out, "spot_mono",
          io::to_result_json(
              analysis::spot(singlet, path, 2, std::uint16_t{0}, analysis::SpotOptions{})));
    analysis::MtfOptions plain_mtf;
    plain_mtf.pupil.grid = 32;
    write(out, "mtf_plain", io::to_result_json(analysis::mtf(paraboloid, path, 0, plain_mtf)));
    // First order without a stop (no pupils).
    write(out, "first_order_no_stop",
          io::to_result_json(paraxial::first_order(no_stop, path, no_stop.reference_wavelength())));
    // A variable row per configuration (VariableValue.row and configuration set).
    write(out, "optimize_configurations",
          io::to_result_json(optim::optimize(optim_configurations, plain)));

    // NonseqResult (ADR 0057, Nachtrag PR 6): the reference systems m9/ with fewer rays where
    // they have many. The rod: full splitting, a mantle face, every path detected.
    const auto nonseq_case = [&](const std::string& name, model::System s) {
      const CompiledSystem cs = compile::compile(s, plain);
      write(out, name, io::to_result_json(nonseq::trace(cs, section(s))));
    };
    const model::System guide = io::load_system(reference_dir / "m9/light_guide.rtt.json");
    nonseq_case("nonseq_guide", guide);
    // The point source with the far-field detector: escaped paths (face null), intensity cells.
    model::System far = io::load_system(reference_dir / "m9/point_intensity.rtt.json");
    section(far).sources[0].rays = 400;
    nonseq_case("nonseq_intensity", far);
    // The plate with Monte Carlo: random branches, reflected paths absorbed at the detector.
    model::System plate = io::load_system(reference_dir / "m9/plate_monte_carlo.rtt.json");
    section(plate).sources[0].rays = 2000;
    nonseq_case("nonseq_monte_carlo", plate);
    // The rod with two wavelengths and two sources: the axes of the balance (2, 2, faces) and
    // of the fields (2, rows, cols).
    model::System two = guide;
    two.wavelengths.push_back({0.6563, 1.0, false});
    model::NonseqSource second = section(two).sources[0];
    second.name = "second";
    second.rays = 100;
    section(two).sources.push_back(second);
    nonseq_case("nonseq_two", two);
    // Scattering (ADR 0060; #459 PR 6): the plate with Gauss and ABg, target aid and roulette,
    // every path in the report: the tracks scattered, roulette and target, scattered steps and
    // the end ROULETTE.
    model::System scatter = io::load_system(reference_dir / "m9/plate_scatter.rtt.json");
    section(scatter).sources[0].rays = 300;
    section(scatter).report_min_share = 0.0;
    nonseq_case("nonseq_scatter", scatter);
    // The same plate with 3000 rays and a BSDF table (tests/catalogs/bsdf/demo.json) in
    // reflection at P.S1.
    coating::BsdfLibrary bsdfs;
    bsdfs.add_catalog(catalog_dir / "bsdf" / "demo.json");
    model::System table = scatter;
    section(table).sources[0].rays = 3000;
    model::Surface& front = std::get<model::Element>(table.root.children[0].value).surfaces[0];
    model::SurfaceScatter with_table = front.scatter.value();
    with_table.reflect = model::TableScatter{"DEMO:LAMBERT_20"};
    front.scatter = with_table;
    const coating::CoatingLibrary no_coatings;
    const CompiledSystem table_cs = compile::compile(table, plain, no_coatings, bsdfs);
    write(out, "nonseq_table", io::to_result_json(nonseq::trace(table_cs, section(table))));
    // A triangle mesh (ADR 0061; #460 PR 4): the cube from Nurbforge, a MESH face with its name,
    // surface 2^32 - 1 and null surface_id and element.
    nonseq_case("nonseq_mesh", io::load_system(reference_dir / "m9/mesh_cube.rtt.json"));
    // Volume scattering (ADR 0062; #494 PR 3): the diffuser plate and the octahedron mesh with
    // 300 rays and every path in the report: volume_bodies, the track volume_scattered per body
    // and the path step VOLUME_SCATTER.
    model::System volume = io::load_system(reference_dir / "m9/volume_diffuser.rtt.json");
    section(volume).sources[0].rays = 300;
    section(volume).report_min_share = 0.0;
    nonseq_case("nonseq_volume", volume);
  });
}

}  // namespace rtt::py::reference
