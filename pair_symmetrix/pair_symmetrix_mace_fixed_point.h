/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Distributed under the GNU General Public License.
------------------------------------------------------------------------- */
#ifdef PAIR_CLASS
// clang-format off
#ifdef SYMMETRIX_CUDA
PairStyle(symmetrix/mace/fixedpoint/cuda,PairSymmetrixMACEFixedPoint);
#endif
// clang-format on
#else
#ifndef LMP_PAIR_SYMMETRIX_MACE_FIXED_POINT_H
#define LMP_PAIR_SYMMETRIX_MACE_FIXED_POINT_H
#ifdef SYMMETRIX_CUDA
#include "lmptype.h"
#include "pair.h"
#include <array>
#include <memory>
#include <string>
#include <vector>
class MACEFixedPointCuda;
namespace LAMMPS_NS {
// MACE FixedPoint (self-consistent field) models (mace-tools FixedPointCore by Chuck Witt, Niamh O'Neill and
// William J Baldwin) on the GPU: per step, the fixed point rho = rho0 + U(v(rho, mu)) over the whole system by
// Newton-GMRES (Saad & Schultz 1986) and the forces by one adjoint solve, so one MPI process. The graph is built on
// the host; symmetrix/mace/fixedpoint/cuda/kk (pair_symmetrix_mace_fixed_point_kokkos.h) builds it on the device.
class PairSymmetrixMACEFixedPoint : public Pair {
 public:
  PairSymmetrixMACEFixedPoint(class LAMMPS *);
  ~PairSymmetrixMACEFixedPoint() override;
  void compute(int, int) override;
  void settings(int, char **) override;
  void coeff(int, char **) override;
  void init_style() override;
  double init_one(int, int) override;
  double memory_usage() override;

 protected:
  void allocate();
  void configure();
  virtual void request_neighbor_list();
  // compute() = build_host_graph(), solve(nullptr), write_host_outputs(). The KOKKOS style builds the graph on the
  // device and passes it to solve(); solve() sets the energy and pvector and keeps the warm start.
  struct DeviceGraph {
    const int *types, *senders, *receivers;
    const double *vectors;
    int edges;
  };
  void build_host_graph();
  void solve(const DeviceGraph *device_graph);
  void write_host_outputs();
  std::unique_ptr<MACEFixedPointCuda> gpu;
  bool mixed = false;
  double cutoff = 0;
  // run-time options (names as the ASE arguments and the C++ setters)
  std::string ensemble;                     // "" = the model's training ensemble
  double total_charge = 0, fermi_level = 0, fermi_level_start = 0;
  bool has_fermi_level = false, has_fermi_level_start = false;
  double tol = 1e-8, adjoint_tol = 0;       // adjoint_tol 0: tol
  int gmres_restart = 100, max_iterations = 1000, max_newton = 10;
  int damped_start_steps = -1;
  double damped_start_mixing = 0.1;
  std::string solver = "gmres";             // gmres or unrolled
  double mixing = 0, scf_tolerance = 0;     // unrolled; 0: the model's scf_defaults
  int num_scf_steps = -1;                   // unrolled; -1: the model's scf_defaults
  double mesh_spacing = 0;                  // 0: the evaluator's default
  int mesh_order = 0;                       // 0: the evaluator's default
  std::string head_precision;               // "" = the evaluator's default
  std::string krylov_precision = "float32"; // mesh precision inside the GMRES products
  std::string update_jacobian_precision = "float32"; // update-block Jacobian (non-linear update models)
  std::string force_gemm_precision = "float32"; // per-node linear maps of the force pass
  bool warm_start = true;
  int warm_extrapolation = 2;               // < 0 previous step; k >= 0 Kolafa ASPC order k
  bool on_failure_error = true;
  std::array<double, 3> field{};
  std::vector<std::string> fixed_elements;  // fixed_charge_elements keyword
  std::string fixed_property;               // fixed_charge_property keyword (i_name of fix property/atom)
  // density_output: rho and rho - rho0 per atom into fix property/atom d_p00.. / d_dp00.. (as symmetrix/mace/vq).
  bool density_output = false;
  bool require_fixed_charge_mask = true;  // require_fixed_charge_mask keyword
  std::array<int, 4> p_index{-1, -1, -1, -1}, dp_index{-1, -1, -1, -1};
  std::vector<int> species, fixed_type;     // per LAMMPS type: model species index, frozen monopole (0/1)
  std::vector<std::string> type_elements;   // per LAMMPS type: element from pair_coeff (fixed_type set in init_style)
  // The evaluator's own defaults (read once after construction): a re-issued pair_style without these keywords
  // returns to them.
  double default_mesh_spacing = 0.8;
  int default_mesh_order = 7;
  std::string default_head_precision = "network";
  std::vector<int> types, senders, receivers, mask;
  std::vector<double> positions, vectors, warm_y, warm_lambda;
  // Warm start by atom tag across atom sorting: rho and lambda (4 per atom), species, and the mu entries.
  std::vector<tagint> last_tags;
  std::vector<int> last_types;
  std::vector<double> tag_rho, tag_lambda;
  std::vector<int> tag_species;
  double last_mu = 0, last_lambda_mu = 0;
  size_t last_unknowns = 0;
  bool warned_virial = false;
};
}    // namespace LAMMPS_NS
#endif
#endif
#endif
