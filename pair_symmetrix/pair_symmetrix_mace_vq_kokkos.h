/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Distributed under the GNU General Public License.
------------------------------------------------------------------------- */
#ifdef PAIR_CLASS
// clang-format off
#ifdef SYMMETRIX_CUDA
PairStyle(symmetrix/mace/vq/cuda/kk,PairSymmetrixMACEVQCudaKokkos);
PairStyle(symmetrix/mace/vq/cuda/kk/device,PairSymmetrixMACEVQCudaKokkos);
#endif
// clang-format on
#else
#ifndef LMP_PAIR_SYMMETRIX_MACE_VQ_KOKKOS_H
#define LMP_PAIR_SYMMETRIX_MACE_VQ_KOKKOS_H
#ifdef SYMMETRIX_CUDA
#include "pair_symmetrix_mace_vq.h"
#include "kokkos_base.h"
#include "pair_kokkos.h"

namespace LAMMPS_NS {
// symmetrix/mace/vq/cuda with the graph built on the device from the KOKKOS neighbor list (as
// symmetrix/mace/lsc/cuda/kk). Keywords, the fixed-charge mask, the warm start and the outputs are those of
// symmetrix/mace/vq/cuda; species, positions, tags and types are copied to the host for the charge solve.
class PairSymmetrixMACEVQCudaKokkos : public PairSymmetrixMACEVQ<true>, public KokkosBase {
 public:
  PairSymmetrixMACEVQCudaKokkos(class LAMMPS *);
  void coeff(int, char **) override;
  void compute(int, int) override;

 protected:
  void request_neighbor_list() override;
  Kokkos::View<int *> device_species, device_types, counts, starts, device_senders, device_receivers;
  Kokkos::View<double *> device_vectors, device_positions, device_charges;
};
}    // namespace LAMMPS_NS
#endif
#endif
#endif
