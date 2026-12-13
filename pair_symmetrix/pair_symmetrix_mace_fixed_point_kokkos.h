/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Distributed under the GNU General Public License.
------------------------------------------------------------------------- */
#ifdef PAIR_CLASS
// clang-format off
#ifdef SYMMETRIX_CUDA
PairStyle(symmetrix/mace/fixedpoint/cuda/kk,PairSymmetrixMACEFixedPointKokkos);
PairStyle(symmetrix/mace/fixedpoint/cuda/kk/device,PairSymmetrixMACEFixedPointKokkos);
#endif
// clang-format on
#else
#ifndef LMP_PAIR_SYMMETRIX_MACE_FIXED_POINT_KOKKOS_H
#define LMP_PAIR_SYMMETRIX_MACE_FIXED_POINT_KOKKOS_H
#ifdef SYMMETRIX_CUDA
#include "pair_symmetrix_mace_fixed_point.h"
#include "kokkos_base.h"
#include "pair_kokkos.h"

namespace LAMMPS_NS {
// symmetrix/mace/fixedpoint/cuda with the graph built on the device from the KOKKOS neighbor list (as
// symmetrix/mace/vq/cuda/kk); the forces are added on the device. Keywords, the fixed-charge mask, the warm start
// and the outputs are those of symmetrix/mace/fixedpoint/cuda; species and unwrapped positions are copied to the
// host for the evaluator.
class PairSymmetrixMACEFixedPointKokkos : public PairSymmetrixMACEFixedPoint, public KokkosBase {
 public:
  PairSymmetrixMACEFixedPointKokkos(class LAMMPS *);
  void coeff(int, char **) override;
  void compute(int, int) override;

 protected:
  void request_neighbor_list() override;
  Kokkos::View<int *> device_species, device_types, counts, starts, device_senders, device_receivers;
  Kokkos::View<double *> device_vectors, device_positions, device_density;
};
}    // namespace LAMMPS_NS
#endif
#endif
#endif
