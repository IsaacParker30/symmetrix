/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Distributed under the GNU General Public License.
------------------------------------------------------------------------- */
#include "pair_symmetrix_mace_fixed_point_kokkos.h"

#ifdef SYMMETRIX_CUDA
#include "atom_kokkos.h"
#include "atom_masks.h"
#include "domain.h"
#include "domain_kokkos.h"
#include "error.h"
#include "mace_fixed_point_cuda.hpp"
#include "neigh_list_kokkos.h"
#include "neigh_request.h"
#include "neighbor.h"

using namespace LAMMPS_NS;

PairSymmetrixMACEFixedPointKokkos::PairSymmetrixMACEFixedPointKokkos(LAMMPS *lmp) : PairSymmetrixMACEFixedPoint(lmp)
{
  kokkosable = 1;
  atomKK = static_cast<AtomKokkos *>(atom);
  execution_space = ExecutionSpaceFromDevice<LMPDeviceType>::space;
  // Q_MASK: host exchange/sorting may modify q; sync before the device write (as the LSC KOKKOS pair).
  // IMAGE_MASK: the model positions are unwrapped with the image flags, as in the host pair (domain->unmap).
  datamask_read = X_MASK | F_MASK | Q_MASK | TYPE_MASK | TAG_MASK | IMAGE_MASK;
  datamask_modify = F_MASK | Q_MASK | ENERGY_MASK | VIRIAL_MASK;
}

void PairSymmetrixMACEFixedPointKokkos::coeff(int narg, char **arg)
{
  PairSymmetrixMACEFixedPoint::coeff(narg, arg);
  Kokkos::realloc(device_species, species.size());
  auto host = Kokkos::create_mirror_view(device_species);
  for (size_t i = 0; i < species.size(); ++i) host(i) = species[i];
  Kokkos::deep_copy(device_species, host);
}

void PairSymmetrixMACEFixedPointKokkos::request_neighbor_list()
{
  auto request = neighbor->add_request(this, NeighConst::REQ_FULL);
  request->set_kokkos_device(1);
}

void PairSymmetrixMACEFixedPointKokkos::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  if (vflag_atom) error->all(FLERR, "symmetrix/mace/fixedpoint does not provide per-atom stress");
  if (eflag_atom) error->all(FLERR, "symmetrix/mace/fixedpoint does not provide per-atom energies");
  auto k_list = static_cast<NeighListKokkos<LMPDeviceType> *>(list);
  const int n = atom->nlocal;
  if (k_list->inum != n) error->all(FLERR, "symmetrix/mace/fixedpoint requires a full neighbor list for every atom");
  atomKK->sync(execution_space, datamask_read);
  auto x = atomKK->k_x.view<LMPDeviceType>();
  auto f = atomKK->k_f.view<LMPDeviceType>();
  auto q = atomKK->k_q.view<LMPDeviceType>();
  auto tags = atomKK->k_tag.view<LMPDeviceType>();
  auto type = atomKK->k_type.view<LMPDeviceType>();
  auto image = atomKK->k_image.view<LMPDeviceType>();
  const Few<double, 3> prd(domain->prd);
  const Few<double, 6> h(domain->h);
  const int triclinic = domain->triclinic;
  auto numneigh = k_list->d_numneigh;
  auto neighbors = k_list->d_neighbors;
  const int map_style = atom->map_style;
  auto map_array = atomKK->k_map_array;
  auto map_hash = atomKK->k_map_hash;
  map_array.sync<LMPDeviceType>();
  map_hash.sync<LMPDeviceType>();
  const double cutoff_squared = cutoff * cutoff;
  // Node index = local atom index (the full list has a row for every local atom), as in the host pair, so the
  // host-side mask, warm start and outputs are indexed as there.
  if (device_types.extent(0) < size_t(n)) Kokkos::realloc(device_types, n);
  if (counts.extent(0) < size_t(n)) Kokkos::realloc(counts, n);
  if (starts.extent(0) < size_t(n) + 1) Kokkos::realloc(starts, n + 1);
  if (device_positions.extent(0) < 3 * size_t(n)) Kokkos::realloc(device_positions, 3 * size_t(n));
  auto types_d = device_types;
  auto degree = counts;
  auto first = starts;
  auto positions_d = device_positions;
  auto species_map = device_species;
  Kokkos::parallel_for("FixedPoint::nodes", n, KOKKOS_LAMBDA(const int i) {
    types_d(i) = species_map(type(i));
    // Absolute (unwrapped) positions for the external features, dipole and field terms.
    Few<double, 3> wrapped;
    for (int d = 0; d < 3; ++d) wrapped[d] = x(i, d);
    const auto unwrapped = DomainKokkos::unmap(prd, h, triclinic, wrapped, image(i));
    for (int d = 0; d < 3; ++d) positions_d(3 * i + d) = unwrapped[d];
    int count = 0;
    for (int jj = 0; jj < numneigh(i); ++jj) {
      const int j = neighbors(i, jj) & NEIGHMASK;
      const double dx = x(i, 0) - x(j, 0);
      const double dy = x(i, 1) - x(j, 1);
      const double dz = x(i, 2) - x(j, 2);
      const double rsq = dx * dx + dy * dy + dz * dz;
      if ((rsq < cutoff_squared) && !((tags(i) == tags(j)) && (rsq == 0.0))) ++count;
    }
    degree(i) = count;
  });
  int edges = 0;
  Kokkos::parallel_scan("FixedPoint::edge_offsets", n, KOKKOS_LAMBDA(const int i, int &offset, const bool final) {
    if (final) first(i) = offset;
    offset += degree(i);
    if (final && (i == n - 1)) first(n) = offset;
  }, edges);
  if (edges < 0) error->one(FLERR, "symmetrix/mace/fixedpoint/cuda/kk neighbor count is too large");
  if (device_senders.extent(0) < size_t(edges)) Kokkos::realloc(device_senders, edges);
  if (device_receivers.extent(0) < size_t(edges)) Kokkos::realloc(device_receivers, edges);
  if (device_vectors.extent(0) < 3 * size_t(edges)) Kokkos::realloc(device_vectors, 3 * size_t(edges));
  auto senders_d = device_senders;
  auto receivers_d = device_receivers;
  auto vectors_d = device_vectors;
  Kokkos::parallel_for("FixedPoint::edges", n, KOKKOS_LAMBDA(const int i) {
    int edge = first(i);
    for (int jj = 0; jj < numneigh(i); ++jj) {
      const int j = neighbors(i, jj) & NEIGHMASK;
      const double dx = x(i, 0) - x(j, 0);
      const double dy = x(i, 1) - x(j, 1);
      const double dz = x(i, 2) - x(j, 2);
      const double rsq = dx * dx + dy * dy + dz * dz;
      if (!(rsq < cutoff_squared) || ((tags(i) == tags(j)) && (rsq == 0.0))) continue;
      // Sender: the owned atom of the image (one process). An unresolved image gives -1, which the evaluator's
      // graph validation reports.
      const int owner = j < n ? j : AtomKokkos::map_kokkos<LMPDeviceType>(tags(j), map_style, map_array, map_hash);
      senders_d(edge) = ((owner >= 0) && (owner < n)) ? owner : -1;
      receivers_d(edge) = i;
      vectors_d(3 * edge) = dx;
      vectors_d(3 * edge + 1) = dy;
      vectors_d(3 * edge + 2) = dz;
      ++edge;
    }
  });
  // Host copies for the evaluator (species, positions) and for the mask and warm start (tags, types).
  types.resize(n);
  positions.resize(3 * size_t(n));
  Kokkos::deep_copy(Kokkos::View<int *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(types.data(), n),
                    Kokkos::subview(device_types, std::make_pair(0, n)));
  Kokkos::deep_copy(
      Kokkos::View<double *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(positions.data(), 3 * size_t(n)),
      Kokkos::subview(device_positions, std::make_pair(size_t(0), 3 * size_t(n))));
  atomKK->sync(Host, TAG_MASK | TYPE_MASK);
  Kokkos::fence();
  const DeviceGraph graph{device_types.data(), device_senders.data(), device_receivers.data(),
                          device_vectors.data(), edges};
  // solve() writes density_output on the host: bring any device copy (fix property/atom/kk) there first.
  if (density_output) atomKK->sync(Host, DVECTOR_MASK);
  solve(&graph);
  if (density_output) atomKK->modified(Host, DVECTOR_MASK);
  try {
    const double *forces = gpu->forces_device();
    const bool update_q = atom->q_flag;
    if (update_q) {
      // Charges: the monopoles of rho (4 values per atom); copied with stride 4 on the device.
      if (device_density.extent(0) < 4 * size_t(n)) Kokkos::realloc(device_density, 4 * size_t(n));
      Kokkos::deep_copy(Kokkos::subview(device_density, std::make_pair(size_t(0), 4 * size_t(n))),
                        Kokkos::View<const double *, Kokkos::HostSpace, Kokkos::MemoryUnmanaged>(
                            gpu->result.density.data(), 4 * size_t(n)));
    }
    auto charges = device_density;
    Kokkos::parallel_for("FixedPoint::forces_and_charges", n, KOKKOS_LAMBDA(const int i) {
      for (int d = 0; d < 3; ++d) f(i, d) += forces[3 * i + d];
      if (update_q) q(i) = charges(4 * i);
    });
    atomKK->modified(execution_space, F_MASK | (update_q ? Q_MASK : 0));
  } catch (const std::exception &e) {
    error->one(FLERR, "symmetrix/mace/fixedpoint/cuda/kk evaluation failed: {}", e.what());
  }
}
#endif
