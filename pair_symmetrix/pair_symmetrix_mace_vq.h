/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Distributed under the GNU General Public License.
------------------------------------------------------------------------- */
#ifdef PAIR_CLASS
// clang-format off
PairStyle(symmetrix/mace/vq,PairSymmetrixMACEVQ<false>);
#ifdef SYMMETRIX_CUDA
PairStyle(symmetrix/mace/vq/cuda,PairSymmetrixMACEVQ<true>);
#endif
// clang-format on
#else
#ifndef LMP_PAIR_SYMMETRIX_MACE_VQ_H
#define LMP_PAIR_SYMMETRIX_MACE_VQ_H
#include "lmptype.h"
#include "pair.h"
#include <array>
#include <memory>
#include <string>
#include <vector>
class MACEVQ;
class MACEVQCuda;
namespace LAMMPS_NS {
// MACE VariationalQuadratic (formal charge baseline) models: one constant-total-charge solve per step over the
// whole system, so one MPI process. The graph is built on the host (as the LSC host pair); the CUDA style runs the
// network, heads and electrostatics on the GPU and the projected CG on the host, and also works in a KOKKOS build.
// symmetrix/mace/vq/cuda/kk (pair_symmetrix_mace_vq_kokkos.h) builds the graph on the device instead.
template <bool CUDA> class PairSymmetrixMACEVQ : public Pair {
 public:
  PairSymmetrixMACEVQ(class LAMMPS *);
  ~PairSymmetrixMACEVQ() override;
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
  // compute() = build_host_graph(), solve(nullptr), write_host_outputs(). The KOKKOS style builds the graph on
  // the device and passes it to solve(); solve() sets energy, virial and pvector and keeps the warm start.
  struct DeviceGraph {
    const int *types, *senders, *receivers;
    const double *vectors;
    int edges;
  };
  void build_host_graph();
  void solve(const DeviceGraph *device_graph);
  void write_host_outputs();
  std::unique_ptr<MACEVQ> cpu;
  std::unique_ptr<MACEVQCuda> gpu;
  bool mixed = false;
  double cutoff = 0;
  double mesh_spacing = 0;
  int mesh_order = 8;
  std::array<double, 3> field{};
  double total_charge = 0;
  double cg_tol = 1e-6;
  int cg_max_iter = 2000;
  bool warm_start = true;
  int extrapolation_order = 2;              // cg_extrapolation_order keyword (ASPC order; -1 previous dp)
  std::string preconditioner;               // cg_preconditioner keyword ("" = default for the style)
  int coarse_waves = 200, coarse_rebuild_every = 1000;
  std::vector<tagint> last_tags;            // atom order of the last solve
  std::vector<std::string> fixed_elements;  // fixed_charge_elements keyword
  std::string fixed_property;               // fixed_charge_property keyword (i_name of fix property/atom)
  // density_output keyword: write p = p0 + dp and dp per atom into the fix property/atom doubles d_p00 d_p1m1
  // d_p10 d_p11 and d_dp00 d_dp1m1 d_dp10 d_dp11 (whichever set is defined; custom indices, -1 when absent).
  bool density_output = false;
  std::array<int, 4> p_index{-1, -1, -1, -1}, dp_index{-1, -1, -1, -1};
  std::vector<int> species, fixed_type;     // per LAMMPS type: model species index, frozen monopole (0/1)
  std::vector<int> types, senders, receivers, mask;
  std::vector<double> positions, vectors, warm;
  // Warm start carried by atom tag across reneighboring and atom sorting: dp (4 per atom) and species.
  std::vector<double> tag_dp;
  std::vector<int> tag_species;
  bool warned_no_mask = false;
};
}    // namespace LAMMPS_NS
#endif
#endif
