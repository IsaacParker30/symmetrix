/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Distributed under the GNU General Public License.
------------------------------------------------------------------------- */
#include "pair_symmetrix_mace_vq.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "memory.h"
#include "mace_vq.hpp"
#include "mace_vq_cuda.hpp"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

using namespace LAMMPS_NS;
namespace {
const char *const atomic_symbols[] = {
    "H",  "He", "Li", "Be", "B",  "C",  "N",  "O",  "F",  "Ne", "Na", "Mg", "Al", "Si", "P",
    "S",  "Cl", "Ar", "K",  "Ca", "Sc", "Ti", "V",  "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y",  "Zr", "Nb", "Mo", "Tc", "Ru", "Rh",
    "Pd", "Ag", "Cd", "In", "Sn", "Sb", "Te", "I",  "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu", "Hf", "Ta", "W",  "Re",
    "Os", "Ir", "Pt", "Au", "Hg", "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U",  "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr", "Rf", "Db",
    "Sg", "Bh", "Hs", "Mt", "Ds", "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og"};

int atomic_number(const char *symbol)
{
  for (int k = 0; k < 118; ++k)
    if (strcmp(symbol, atomic_symbols[k]) == 0) return k + 1;
  return 0;
}

const char *const keywords[] = {"direct", "mesh", "order", "float32-mixed", "field", "total_charge", "cg_tol",
                                "cg_max_iter", "warm_start", "fixed_charge_elements", "fixed_charge_property",
                                "cg_extrapolation_order", "cg_preconditioner", "cg_coarse_waves",
                                "cg_coarse_rebuild_every", "density_output"};

bool is_keyword(const char *word)
{
  for (const char *k : keywords)
    if (strcmp(word, k) == 0) return true;
  return false;
}

// p{l}{m} suffixes of the four l <= 1 density coefficients, in the model's order q, d_y, d_z, d_x: real
// spherical harmonics m = -1, 0, 1 are y, z, x. LAMMPS names allow no '-', so m = -1 is written m1.
const char *const density_suffixes[4] = {"00", "1m1", "10", "11"};

// Indices of the custom per-atom doubles <prefix>00, <prefix>1m1, <prefix>10, <prefix>11 (fix property/atom
// d_<prefix>00 ...): all four, or all -1 when none is defined. A partial set or a non-double property is an error.
std::array<int, 4> find_density_properties(Atom *atom, Error *error, const std::string &prefix)
{
  std::array<int, 4> index{};
  int found = 0;
  for (int k = 0; k < 4; ++k) {
    const std::string name = prefix + density_suffixes[k];
    int flag = -1, cols = -1;
    index[k] = atom->find_custom(name.c_str(), flag, cols);
    if (index[k] < 0) continue;
    if (flag != 1 || cols != 0)
      error->all(FLERR, "symmetrix density_output: {} must be a per-atom double vector (d_{})", name, name);
    ++found;
  }
  if (found != 0 && found != 4)
    error->all(FLERR, "symmetrix density_output: define all four of d_{0}00 d_{0}1m1 d_{0}10 d_{0}11", prefix);
  return index;
}

// rho: 4 values per owned atom (q, d_y, d_z, d_x), in LAMMPS local atom order.
void write_density_properties(Atom *atom, const std::array<int, 4> &index, const double *rho, int n)
{
  if (index[0] < 0) return;
  for (int k = 0; k < 4; ++k) {
    double *values = atom->dvector[index[k]];
    for (int i = 0; i < n; ++i) values[i] = rho[4 * size_t(i) + k];
  }
}
}    // namespace

// pvector: dipole (e A, 3), Fermi level (eV; NaN when no monopole is free), CG iterations of the last solve.
template <bool CUDA> PairSymmetrixMACEVQ<CUDA>::PairSymmetrixMACEVQ(LAMMPS *lmp) : Pair(lmp)
{
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  no_virial_fdotr_compute = 1;
  nextra = 5;
  pvector = new double[nextra]();
}

template <bool CUDA> PairSymmetrixMACEVQ<CUDA>::~PairSymmetrixMACEVQ()
{
  if (copymode) return;
  delete[] pvector;
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

template <bool CUDA> void PairSymmetrixMACEVQ<CUDA>::allocate()
{
  allocated = 1;
  memory->create(setflag, atom->ntypes + 1, atom->ntypes + 1, "pair:setflag");
  memory->create(cutsq, atom->ntypes + 1, atom->ntypes + 1, "pair:cutsq");
  for (int i = 1; i <= atom->ntypes; ++i)
    for (int j = i; j <= atom->ntypes; ++j) setflag[i][j] = 0;
}

template <bool CUDA> void PairSymmetrixMACEVQ<CUDA>::settings(int narg, char **arg)
{
  mixed = false;
  field = {};
  mesh_spacing = 0;
  mesh_order = 8;
  total_charge = 0;
  cg_tol = 1e-6;
  cg_max_iter = 2000;
  warm_start = true;
  extrapolation_order = 2;
  preconditioner.clear();
  coarse_waves = 200;
  coarse_rebuild_every = 1000;
  fixed_elements.clear();
  fixed_property.clear();
  density_output = false;
  bool direct = false, mesh = false, order = false;
  for (int i = 0; i < narg; ++i) {
    auto need = [&](int count, const char *what) {
      if (i + count >= narg) error->all(FLERR, "symmetrix/mace/vq {} requires {}", arg[i], what);
    };
    if (strcmp(arg[i], "direct") == 0) {
      direct = true;
    } else if (strcmp(arg[i], "mesh") == 0) {
      need(1, "a spacing in Angstrom");
      mesh_spacing = utils::numeric(FLERR, arg[++i], false, lmp);
      if (!std::isfinite(mesh_spacing) || mesh_spacing <= 0)
        error->all(FLERR, "symmetrix/mace/vq mesh spacing must be finite and positive");
      mesh = true;
    } else if (strcmp(arg[i], "order") == 0) {
      need(1, "an integer from 4 through 10");
      mesh_order = utils::inumeric(FLERR, arg[++i], false, lmp);
      if (mesh_order < 4 || mesh_order > 10)
        error->all(FLERR, "symmetrix/mace/vq mesh order must be from 4 through 10");
      order = true;
    } else if (strcmp(arg[i], "float32-mixed") == 0) {
      if (!CUDA) error->all(FLERR, "float32-mixed requires pair_style symmetrix/mace/vq/cuda");
      mixed = true;
    } else if (strcmp(arg[i], "field") == 0) {
      need(3, "three components in V/Angstrom");
      for (int d = 0; d < 3; ++d) field[d] = utils::numeric(FLERR, arg[++i], false, lmp);
    } else if (strcmp(arg[i], "total_charge") == 0) {
      need(1, "a value in e");
      total_charge = utils::numeric(FLERR, arg[++i], false, lmp);
      if (!std::isfinite(total_charge)) error->all(FLERR, "symmetrix/mace/vq total_charge must be finite");
    } else if (strcmp(arg[i], "cg_tol") == 0) {
      need(1, "a positive tolerance");
      cg_tol = utils::numeric(FLERR, arg[++i], false, lmp);
      if (!std::isfinite(cg_tol) || cg_tol <= 0)
        error->all(FLERR, "symmetrix/mace/vq cg_tol must be finite and positive");
    } else if (strcmp(arg[i], "cg_max_iter") == 0) {
      need(1, "a positive integer");
      cg_max_iter = utils::inumeric(FLERR, arg[++i], false, lmp);
      if (cg_max_iter < 1) error->all(FLERR, "symmetrix/mace/vq cg_max_iter must be positive");
    } else if (strcmp(arg[i], "warm_start") == 0) {
      need(1, "yes or no");
      warm_start = utils::logical(FLERR, arg[++i], false, lmp);
    } else if (strcmp(arg[i], "cg_extrapolation_order") == 0) {
      need(1, "an integer (-1: previous solution; k >= 0: ASPC order k)");
      extrapolation_order = utils::inumeric(FLERR, arg[++i], false, lmp);
      if (extrapolation_order < -1 || extrapolation_order > 8)
        error->all(FLERR, "symmetrix/mace/vq cg_extrapolation_order must be from -1 through 8");
    } else if (strcmp(arg[i], "cg_preconditioner") == 0) {
      need(1, "none, block_jacobi or two_level");
      preconditioner = arg[++i];
      if (preconditioner != "none" && preconditioner != "block_jacobi" && preconditioner != "two_level")
        error->all(FLERR, "symmetrix/mace/vq cg_preconditioner must be none, block_jacobi or two_level");
      if (!CUDA && preconditioner != "none")
        error->all(FLERR, "symmetrix/mace/vq (CPU) has no preconditioner; use the /cuda style");
    } else if (strcmp(arg[i], "cg_coarse_waves") == 0) {
      need(1, "a positive integer");
      coarse_waves = utils::inumeric(FLERR, arg[++i], false, lmp);
      if (coarse_waves < 1) error->all(FLERR, "symmetrix/mace/vq cg_coarse_waves must be positive");
    } else if (strcmp(arg[i], "cg_coarse_rebuild_every") == 0) {
      need(1, "a positive integer");
      coarse_rebuild_every = utils::inumeric(FLERR, arg[++i], false, lmp);
      if (coarse_rebuild_every < 1) error->all(FLERR, "symmetrix/mace/vq cg_coarse_rebuild_every must be positive");
    } else if (strcmp(arg[i], "fixed_charge_elements") == 0) {
      need(1, "at least one element");
      while (i + 1 < narg && !is_keyword(arg[i + 1])) {
        if (atomic_number(arg[i + 1]) == 0)
          error->all(FLERR, "symmetrix/mace/vq fixed_charge_elements: unknown element {}", arg[i + 1]);
        fixed_elements.emplace_back(arg[++i]);
      }
      if (fixed_elements.empty()) error->all(FLERR, "symmetrix/mace/vq fixed_charge_elements needs elements");
    } else if (strcmp(arg[i], "fixed_charge_property") == 0) {
      need(1, "the name i_<name> of an integer fix property/atom");
      fixed_property = arg[++i];
      if (fixed_property.rfind("i_", 0) != 0)
        error->all(FLERR, "symmetrix/mace/vq fixed_charge_property must name an integer property i_<name>");
    } else if (strcmp(arg[i], "density_output") == 0) {
      need(1, "yes or no");
      density_output = utils::logical(FLERR, arg[++i], false, lmp);
    } else
      error->all(FLERR, "Unknown symmetrix/mace/vq keyword {}", arg[i]);
  }
  if (direct && mesh) error->all(FLERR, "Choose either symmetrix/mace/vq direct or mesh electrostatics");
  if (order && !mesh) error->all(FLERR, "symmetrix/mace/vq order requires mesh electrostatics");
  if (!fixed_elements.empty() && !fixed_property.empty())
    error->all(FLERR, "Choose either fixed_charge_elements or fixed_charge_property");
  configure();
}

template <bool CUDA> void PairSymmetrixMACEVQ<CUDA>::configure()
{
  auto apply = [&](auto &model) {
    if (mesh_spacing > 0)
      model.set_mesh_electrostatics(mesh_spacing, mesh_order);
    else
      model.set_electrostatics_hook({});
    model.cg_tol = cg_tol;
    model.cg_max_iter = cg_max_iter;
    model.cg_warm_start = warm_start;
    model.cg_extrapolation_order = extrapolation_order;
  };
  try {
    if constexpr (CUDA) {
      if (gpu) {
        apply(*gpu);
        gpu->cg_preconditioner = preconditioner.empty() ? "two_level" : preconditioner;
        gpu->cg_coarse_waves = coarse_waves;
        gpu->cg_coarse_rebuild_every = coarse_rebuild_every;
      }
    } else {
      if (cpu) apply(*cpu);
    }
  } catch (const std::exception &e) {
    error->all(FLERR, "Cannot configure symmetrix/mace/vq: {}", e.what());
  }
  tag_dp.clear();
  tag_species.clear();
  last_tags.clear();
}

template <bool CUDA> void PairSymmetrixMACEVQ<CUDA>::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  if (narg != 3 + atom->ntypes || strcmp(arg[0], "*") || strcmp(arg[1], "*"))
    error->all(FLERR, "symmetrix/mace/vq pair_coeff requires * * model.json and one element per atom type");
  try {
    if constexpr (CUDA) {
      gpu = std::make_unique<MACEVQCuda>(arg[2], mixed ? "float32-mixed" : "float32");
      gpu->use_batched_reverse = true;
      gpu->use_compact_first_layer = true;
      cutoff = gpu->r_cut;
    } else {
      cpu = std::make_unique<MACEVQ>(arg[2]);
      cutoff = cpu->r_cut;
    }
  } catch (const std::exception &e) {
    error->all(FLERR, "Cannot load VQ model: {}", e.what());
  }
  configure();
  const auto &numbers = CUDA ? gpu->atomic_numbers : cpu->atomic_numbers;
  species.assign(atom->ntypes + 1, -1);
  fixed_type.assign(atom->ntypes + 1, 0);
  for (int t = 1; t <= atom->ntypes; ++t) {
    const int z = atomic_number(arg[t + 2]);
    auto found = std::find(numbers.begin(), numbers.end(), z);
    if (z == 0 || found == numbers.end())
      error->all(FLERR, "VQ model does not contain element {}", arg[t + 2]);
    species[t] = int(found - numbers.begin());
    for (const auto &element : fixed_elements)
      if (element == arg[t + 2]) fixed_type[t] = 1;
  }
  for (int i = 1; i <= atom->ntypes; ++i)
    for (int j = i; j <= atom->ntypes; ++j) setflag[i][j] = 1;
}

template <bool CUDA> void PairSymmetrixMACEVQ<CUDA>::init_style()
{
  if (strcmp(update->unit_style, "metal"))
    error->all(FLERR, "pair_style symmetrix/mace/vq requires units metal");
  if (domain->dimension != 3)
    error->all(FLERR, "pair_style symmetrix/mace/vq requires a three dimensional box");
  if (force->newton_pair == 0) error->all(FLERR, "pair_style symmetrix/mace/vq requires newton pair on");
  if (!atom->tag_enable) error->all(FLERR, "pair_style symmetrix/mace/vq requires atom IDs");
  if (atom->map_style == Atom::MAP_NONE)
    error->all(FLERR, "pair_style symmetrix/mace/vq requires atom_modify map yes, array or hash");
  if (comm->nprocs != 1)
    error->all(FLERR, "pair_style symmetrix/mace/vq requires one MPI process (the charge solve is global)");
  const int periodic = domain->xperiodic + domain->yperiodic + domain->zperiodic;
  const bool slab = domain->xperiodic && domain->yperiodic && !domain->zperiodic;
  if (periodic != 0 && periodic != 3 && !slab)
    error->all(FLERR, "symmetrix/mace/vq supports clusters, slabs (boundary p p f) or fully periodic boxes");
  if (slab && (domain->boundary[2][0] != 1 || domain->boundary[2][1] != 1))
    error->all(FLERR, "symmetrix/mace/vq slabs require boundary p p f: the z box length is the cell height");
  if (mesh_spacing > 0 && periodic != 3 && !slab)
    error->all(FLERR, "symmetrix/mace/vq mesh requires a fully periodic box or a slab (boundary p p f)");
  if constexpr (CUDA) {
    if (!gpu) error->all(FLERR, "symmetrix/mace/vq pair_coeff must be set before running");
    if (gpu->precision != (mixed ? "float32-mixed" : "float32"))
      error->all(FLERR, "symmetrix/mace/vq precision changed; pair_coeff must follow pair_style");
  } else {
    if (!cpu) error->all(FLERR, "symmetrix/mace/vq pair_coeff must be set before running");
  }
  if (!fixed_property.empty()) {
    int flag = -1, cols = -1;
    const int index = atom->find_custom(fixed_property.substr(2).c_str(), flag, cols);
    if (index < 0 || flag != 0 || cols != 0)
      error->all(FLERR, "symmetrix/mace/vq fixed_charge_property {} is not an integer per-atom property",
                 fixed_property);
  }
  p_index.fill(-1);
  dp_index.fill(-1);
  if (density_output) {
    p_index = find_density_properties(atom, error, "p");
    dp_index = find_density_properties(atom, error, "dp");
    if (p_index[0] < 0 && dp_index[0] < 0)
      error->all(FLERR, "symmetrix/mace/vq density_output yes needs fix ID all property/atom d_p00 d_p1m1 d_p10 "
                        "d_p11 (p) and/or d_dp00 d_dp1m1 d_dp10 d_dp11 (dp)");
  }
  const bool fix_monopoles = CUDA ? gpu->fix_monopoles : cpu->fix_monopoles;
  if (fix_monopoles && fixed_elements.empty() && fixed_property.empty() && comm->me == 0)
    error->warning(FLERR, "symmetrix/mace/vq: the model freezes masked monopoles (fix_monopoles) but neither "
                          "fixed_charge_elements nor fixed_charge_property is set: nothing is frozen");
  request_neighbor_list();
}

template <bool CUDA> void PairSymmetrixMACEVQ<CUDA>::request_neighbor_list()
{
  neighbor->add_request(this, NeighConst::REQ_FULL);
}

template <bool CUDA> double PairSymmetrixMACEVQ<CUDA>::init_one(int i, int j)
{
  if (!setflag[i][j]) error->all(FLERR, "All symmetrix/mace/vq pair coefficients must be set");
  return cutoff;
}

template <bool CUDA> void PairSymmetrixMACEVQ<CUDA>::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  if (vflag_atom)
    error->all(FLERR, "symmetrix/mace/vq does not provide per-atom stress; use the global pressure tensor");
  if (list->inum != atom->nlocal)
    error->all(FLERR, "symmetrix/mace/vq requires a full neighbor list for every atom");
  build_host_graph();
  solve(nullptr);
  write_host_outputs();
}

template <bool CUDA> void PairSymmetrixMACEVQ<CUDA>::build_host_graph()
{
  const int n = atom->nlocal;
  // Graph over the owned atoms: senders are the owned atoms of the ghost images (atom->map prefers owned
  // atoms), edge vectors x_receiver - x_sender from the wrapped/ghost coordinates (minimum images).
  types.resize(n);
  positions.resize(size_t(n) * 3);
  for (int i = 0; i < n; ++i) {
    types[i] = species[atom->type[i]];
    // The formal-charge polarisation uses absolute positions: unwrapped with the image flags so the dipole,
    // field energy and virial do not jump when LAMMPS re-wraps atoms into the box.
    double unwrapped[3];
    domain->unmap(atom->x[i], atom->image[i], unwrapped);
    for (int d = 0; d < 3; ++d) positions[size_t(i) * 3 + d] = unwrapped[d];
  }
  senders.clear();
  receivers.clear();
  vectors.clear();
  const double cutoff_squared = cutoff * cutoff;
  for (int ii = 0; ii < list->inum; ++ii) {
    const int i = list->ilist[ii];
    for (int jj = 0; jj < list->numneigh[i]; ++jj) {
      const int j = list->firstneigh[i][jj] & NEIGHMASK;
      double delta[3], rsq = 0;
      for (int d = 0; d < 3; ++d) {
        delta[d] = atom->x[i][d] - atom->x[j][d];
        rsq += delta[d] * delta[d];
      }
      if (rsq >= cutoff_squared || (atom->tag[j] == atom->tag[i] && rsq == 0)) continue;
      const int owner = j < n ? j : atom->map(atom->tag[j]);
      if (owner < 0 || owner >= n) error->one(FLERR, "symmetrix/mace/vq: ghost atom without an owned image");
      senders.push_back(owner);
      receivers.push_back(i);
      for (double x : delta) vectors.push_back(x);
    }
  }
}

template <bool CUDA> void PairSymmetrixMACEVQ<CUDA>::solve(const DeviceGraph *device_graph)
{
  const int n = atom->nlocal;
  // Fixed-charge mask (used only by fix_monopoles models).
  mask.clear();
  if (!fixed_elements.empty()) {
    mask.resize(n);
    for (int i = 0; i < n; ++i) mask[i] = fixed_type[atom->type[i]];
  } else if (!fixed_property.empty()) {
    int flag = -1, cols = -1;
    const int index = atom->find_custom(fixed_property.substr(2).c_str(), flag, cols);
    if (index < 0) error->all(FLERR, "symmetrix/mace/vq fixed_charge_property {} disappeared", fixed_property);
    const int *values = atom->ivector[index];
    mask.resize(n);
    for (int i = 0; i < n; ++i) {
      if (values[i] != 0 && values[i] != 1)
        error->one(FLERR, "symmetrix/mace/vq fixed_charge_property values must be 0 or 1");
      mask[i] = values[i];
    }
  }
  const std::array<double, 9> box = {domain->xprd, 0, 0, domain->xy, domain->yprd, 0,
                                     domain->xz,   domain->yz, domain->zprd};
  const std::array<bool, 3> pbc = {bool(domain->xperiodic), bool(domain->yperiodic), bool(domain->zperiodic)};
  const bool periodic = pbc[0] && pbc[1];
  // Warm start. Same atom order as the last solve: the evaluator continues its own history (ASPC). Otherwise
  // (sorting, migration): the last dp by atom tag, valid if every owned atom has one for the same species.
  bool same_order = warm_start && last_tags.size() == size_t(n);
  for (int i = 0; i < n && same_order; ++i) same_order = last_tags[i] == atom->tag[i];
  bool have_warm = warm_start && !same_order && !tag_dp.empty();
  if (have_warm) {
    warm.resize(size_t(n) * 4);
    for (int i = 0; i < n && have_warm; ++i) {
      const auto tag = size_t(atom->tag[i]);
      if (tag >= tag_species.size() || tag_species[tag] != types[i]) {
        have_warm = false;
        break;
      }
      std::copy_n(tag_dp.data() + 4 * tag, 4, warm.data() + 4 * size_t(i));
    }
  }
  try {
    auto evaluate = [&](auto &model) {
      model.set_vq_inputs(mask, total_charge);
      if (have_warm)
        model.set_vq_warm_start(warm, types);
      else if (!same_order)
        model.reset_vq_warm_start();
      const std::string handling = periodic ? "mixed_periodic" : "realspace";
      if constexpr (std::is_same_v<std::decay_t<decltype(model)>, MACEVQCuda>) {
        if (device_graph)
          model.compute_energy_forces_device_graph(types, device_graph->types, device_graph->edges,
                                                   device_graph->senders, device_graph->receivers,
                                                   device_graph->vectors, positions, box, pbc, handling, field,
                                                   periodic);
        else
          model.compute_energy_forces(types, senders, receivers, vectors, positions, box, pbc, handling, field,
                                      periodic);
      } else {
        model.compute_energy_forces(types, senders, receivers, vectors, positions, box, pbc, handling, field,
                                    periodic);
      }
      if (eflag_global) eng_vdwl += model.energy;
      if (vflag_global)
        for (int k = 0; k < 6; ++k) virial[k] += model.virial[k];
      for (int d = 0; d < 3; ++d) pvector[d] = model.dipole[d];
      pvector[3] = model.fermi_level;
      pvector[4] = model.cg_iterations;
      // Host write; the KOKKOS style syncs and marks the custom vectors around solve().
      if (density_output) {
        write_density_properties(atom, p_index, model.density_coefficients.data(), n);
        write_density_properties(atom, dp_index, model.delta_density.data(), n);
      }
      // Store dp by tag (and the atom order) for the next step.
      if (warm_start) {
        last_tags.assign(atom->tag, atom->tag + n);
        const size_t size = size_t(atom->map_tag_max) + 1;
        if (tag_species.size() < size) {
          tag_species.resize(size, -1);
          tag_dp.resize(4 * size, 0.0);
        }
        std::fill(tag_species.begin(), tag_species.end(), -1);
        for (int i = 0; i < n; ++i) {
          const auto tag = size_t(atom->tag[i]);
          tag_species[tag] = types[i];
          std::copy_n(model.delta_density.data() + 4 * size_t(i), 4, tag_dp.data() + 4 * tag);
        }
      }
    };
    if constexpr (CUDA)
      evaluate(*gpu);
    else
      evaluate(*cpu);
  } catch (const std::exception &e) {
    error->one(FLERR, "symmetrix/mace/vq evaluation failed: {}", e.what());
  }
}

template <bool CUDA> void PairSymmetrixMACEVQ<CUDA>::write_host_outputs()
{
  const int n = atom->nlocal;
  auto write = [&](auto &model) {
    for (int i = 0; i < n; ++i)
      for (int d = 0; d < 3; ++d) atom->f[i][d] += model.forces[size_t(i) * 3 + d];
    if (atom->q_flag)
      for (int i = 0; i < n; ++i) atom->q[i] = model.partial_charges[i];
    if (eflag_atom) {
      const auto energies = model.node_energies();
      for (int i = 0; i < n; ++i) eatom[i] += energies[i];
    }
  };
  try {
    if constexpr (CUDA)
      write(*gpu);
    else
      write(*cpu);
  } catch (const std::exception &e) {
    error->one(FLERR, "symmetrix/mace/vq evaluation failed: {}", e.what());
  }
}

template <bool CUDA> double PairSymmetrixMACEVQ<CUDA>::memory_usage()
{
  return double((types.capacity() + senders.capacity() + receivers.capacity() + mask.capacity() +
                 tag_species.capacity()) * sizeof(int)) +
      double((positions.capacity() + vectors.capacity() + warm.capacity() + tag_dp.capacity()) * sizeof(double));
}

template class LAMMPS_NS::PairSymmetrixMACEVQ<false>;
#ifdef SYMMETRIX_CUDA
template class LAMMPS_NS::PairSymmetrixMACEVQ<true>;
#endif
