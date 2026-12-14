/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Distributed under the GNU General Public License.
------------------------------------------------------------------------- */
#include "pair_symmetrix_mace_fixed_point.h"

#ifdef SYMMETRIX_CUDA
#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "force.h"
#include "mace_fixed_point_cuda.hpp"
#include "memory.h"
#include "neigh_list.h"
#include "neighbor.h"
#include "update.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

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

const char *const keywords[] = {"float32-mixed", "solver", "ensemble", "total_charge", "fermi_level",
                                "fermi_level_start", "tol", "adjoint_tol", "gmres_restart", "max_iterations",
                                "max_newton", "damped_start_steps", "damped_start_mixing", "mixing",
                                "num_scf_steps", "scf_tolerance", "initial_density", "warm_start", "warm_extrapolation", "head_precision", "krylov_precision", "update_jacobian_precision", "force_gemm_precision",
                                "mesh_spacing", "mesh_order", "field", "fixed_charge_elements",
                                "fixed_charge_property", "density_output", "on_failure", "require_fixed_charge_mask"};

bool is_keyword(const char *word)
{
  for (const char *k : keywords)
    if (strcmp(word, k) == 0) return true;
  return false;
}

// p{l}{m} suffixes of the four density coefficients in the model's order q, p_y, p_z, p_x (real spherical
// harmonics m = -1, 0, 1 are y, z, x; LAMMPS names allow no '-', so m = -1 is written m1).
const char *const density_suffixes[4] = {"00", "1m1", "10", "11"};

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
}    // namespace

// pvector: dipole (e A, 3), Fermi level (V), forward GMRES iterations, adjoint GMRES iterations, Newton steps
// (solver unrolled: loop steps).
PairSymmetrixMACEFixedPoint::PairSymmetrixMACEFixedPoint(LAMMPS *lmp) : Pair(lmp)
{
  single_enable = 0;
  restartinfo = 0;
  one_coeff = 1;
  manybody_flag = 1;
  no_virial_fdotr_compute = 1;
  nextra = 7;
  pvector = new double[nextra]();
}

PairSymmetrixMACEFixedPoint::~PairSymmetrixMACEFixedPoint()
{
  if (copymode) return;
  delete[] pvector;
  if (allocated) {
    memory->destroy(setflag);
    memory->destroy(cutsq);
  }
}

void PairSymmetrixMACEFixedPoint::allocate()
{
  allocated = 1;
  memory->create(setflag, atom->ntypes + 1, atom->ntypes + 1, "pair:setflag");
  memory->create(cutsq, atom->ntypes + 1, atom->ntypes + 1, "pair:cutsq");
  for (int i = 1; i <= atom->ntypes; ++i)
    for (int j = i; j <= atom->ntypes; ++j) setflag[i][j] = 0;
}

void PairSymmetrixMACEFixedPoint::settings(int narg, char **arg)
{
  mixed = false;
  ensemble.clear();
  total_charge = fermi_level = fermi_level_start = 0;
  has_fermi_level = has_fermi_level_start = false;
  tol = 1e-8;
  adjoint_tol = 0;
  gmres_restart = 100;
  max_iterations = 1000;
  max_newton = 10;
  damped_start_steps = -1;
  damped_start_mixing = 0.1;
  solver = "gmres";
  mixing = scf_tolerance = 0;
  num_scf_steps = -1;
  mesh_spacing = 0;
  mesh_order = 0;
  head_precision.clear();
  krylov_precision = "float32";
  update_jacobian_precision = "float32";
  force_gemm_precision = "float32";
  warm_start = true;
  warm_extrapolation = 2;
  on_failure_error = true;
  field = {};
  fixed_elements.clear();
  fixed_property.clear();
  density_output = false;
  require_fixed_charge_mask = true;
  bool loop_options = false;
  for (int i = 0; i < narg; ++i) {
    auto need = [&](int count, const char *what) {
      if (i + count >= narg) error->all(FLERR, "symmetrix/mace/fixedpoint {} requires {}", arg[i], what);
    };
    auto positive = [&](const char *what) {
      need(1, "a positive number");
      const double value = utils::numeric(FLERR, arg[++i], false, lmp);
      if (!std::isfinite(value) || value <= 0)
        error->all(FLERR, "symmetrix/mace/fixedpoint {} must be finite and positive", what);
      return value;
    };
    auto count = [&](const char *what, int minimum) {
      need(1, "an integer");
      const int value = utils::inumeric(FLERR, arg[++i], false, lmp);
      if (value < minimum) error->all(FLERR, "symmetrix/mace/fixedpoint {} must be at least {}", what, minimum);
      return value;
    };
    auto finite = [&](const char *what) {
      need(1, "a value");
      const double value = utils::numeric(FLERR, arg[++i], false, lmp);
      if (!std::isfinite(value)) error->all(FLERR, "symmetrix/mace/fixedpoint {} must be finite", what);
      return value;
    };
    if (strcmp(arg[i], "float32-mixed") == 0) {
      mixed = true;
    } else if (strcmp(arg[i], "solver") == 0) {
      need(1, "gmres or unrolled");
      solver = arg[++i];
      if (solver != "gmres" && solver != "unrolled")
        error->all(FLERR, "symmetrix/mace/fixedpoint solver must be gmres or unrolled");
    } else if (strcmp(arg[i], "ensemble") == 0) {
      need(1, "charge or fermi");
      ensemble = arg[++i];
      if (ensemble != "charge" && ensemble != "fermi")
        error->all(FLERR, "symmetrix/mace/fixedpoint ensemble must be charge or fermi");
    } else if (strcmp(arg[i], "total_charge") == 0) {
      total_charge = finite("total_charge");
    } else if (strcmp(arg[i], "fermi_level") == 0) {
      fermi_level = finite("fermi_level");
      has_fermi_level = true;
    } else if (strcmp(arg[i], "fermi_level_start") == 0) {
      fermi_level_start = finite("fermi_level_start");
      has_fermi_level_start = true;
    } else if (strcmp(arg[i], "tol") == 0) {
      tol = positive("tol");
    } else if (strcmp(arg[i], "adjoint_tol") == 0) {
      adjoint_tol = positive("adjoint_tol");
    } else if (strcmp(arg[i], "gmres_restart") == 0) {
      gmres_restart = count("gmres_restart", 1);
    } else if (strcmp(arg[i], "max_iterations") == 0) {
      max_iterations = count("max_iterations", 1);
    } else if (strcmp(arg[i], "max_newton") == 0) {
      max_newton = count("max_newton", 1);
    } else if (strcmp(arg[i], "damped_start_steps") == 0) {
      damped_start_steps = count("damped_start_steps", -1);
    } else if (strcmp(arg[i], "damped_start_mixing") == 0) {
      damped_start_mixing = positive("damped_start_mixing");
      if (damped_start_mixing > 1)
        error->all(FLERR, "symmetrix/mace/fixedpoint damped_start_mixing must satisfy 0 < mixing <= 1");
    } else if (strcmp(arg[i], "mixing") == 0) {
      mixing = positive("mixing");
      if (mixing > 1) error->all(FLERR, "symmetrix/mace/fixedpoint mixing must satisfy 0 < mixing <= 1");
      loop_options = true;
    } else if (strcmp(arg[i], "num_scf_steps") == 0) {
      num_scf_steps = count("num_scf_steps", 2);
      loop_options = true;
    } else if (strcmp(arg[i], "scf_tolerance") == 0) {
      scf_tolerance = positive("scf_tolerance");
      loop_options = true;
    } else if (strcmp(arg[i], "initial_density") == 0) {
      need(1, "local_guess");
      const std::string value = arg[++i];
      if (value != "local_guess")
        error->all(FLERR, "symmetrix/mace/fixedpoint initial_density must be local_guess (a given start density "
                          "is available from ASE only)");
      loop_options = true;
    } else if (strcmp(arg[i], "warm_start") == 0) {
      need(1, "yes or no");
      warm_start = utils::logical(FLERR, arg[++i], false, lmp);
    } else if (strcmp(arg[i], "warm_extrapolation") == 0) {
      need(1, "an order (-1: previous step; k >= 0: Kolafa ASPC of order k)");
      warm_extrapolation = utils::inumeric(FLERR, arg[++i], false, lmp);
      if (warm_extrapolation < -1 || warm_extrapolation > 6)
        error->all(FLERR, "symmetrix/mace/fixedpoint warm_extrapolation must be from -1 through 6");
    } else if (strcmp(arg[i], "head_precision") == 0) {
      need(1, "float64 or network");
      head_precision = arg[++i];
      if (head_precision != "float64" && head_precision != "network")
        error->all(FLERR, "symmetrix/mace/fixedpoint head_precision must be float64 or network");
    } else if (strcmp(arg[i], "krylov_precision") == 0) {
      need(1, "float64 or float32");
      krylov_precision = arg[++i];
      if (krylov_precision != "float64" && krylov_precision != "float32")
        error->all(FLERR, "symmetrix/mace/fixedpoint krylov_precision must be float64 or float32");
    } else if (strcmp(arg[i], "update_jacobian_precision") == 0) {
      need(1, "float64 or float32");
      update_jacobian_precision = arg[++i];
      if (update_jacobian_precision != "float64" && update_jacobian_precision != "float32")
        error->all(FLERR, "symmetrix/mace/fixedpoint update_jacobian_precision must be float64 or float32");
    } else if (strcmp(arg[i], "force_gemm_precision") == 0) {
      need(1, "float64 or float32");
      force_gemm_precision = arg[++i];
      if (force_gemm_precision != "float64" && force_gemm_precision != "float32")
        error->all(FLERR, "symmetrix/mace/fixedpoint force_gemm_precision must be float64 or float32");
    } else if (strcmp(arg[i], "mesh_spacing") == 0) {
      mesh_spacing = positive("mesh_spacing");
    } else if (strcmp(arg[i], "mesh_order") == 0) {
      mesh_order = count("mesh_order", 4);
      if (mesh_order > 10) error->all(FLERR, "symmetrix/mace/fixedpoint mesh_order must be from 4 through 10");
    } else if (strcmp(arg[i], "field") == 0) {
      need(3, "three components in V/Angstrom");
      for (int d = 0; d < 3; ++d) {
        field[d] = utils::numeric(FLERR, arg[++i], false, lmp);
        if (!std::isfinite(field[d])) error->all(FLERR, "symmetrix/mace/fixedpoint field must be finite");
      }
    } else if (strcmp(arg[i], "fixed_charge_elements") == 0) {
      need(1, "at least one element");
      while (i + 1 < narg && !is_keyword(arg[i + 1])) {
        if (atomic_number(arg[i + 1]) == 0)
          error->all(FLERR, "symmetrix/mace/fixedpoint fixed_charge_elements: unknown element {}", arg[i + 1]);
        fixed_elements.emplace_back(arg[++i]);
      }
      if (fixed_elements.empty()) error->all(FLERR, "symmetrix/mace/fixedpoint fixed_charge_elements needs elements");
    } else if (strcmp(arg[i], "fixed_charge_property") == 0) {
      need(1, "the name i_<name> of an integer fix property/atom");
      fixed_property = arg[++i];
      if (fixed_property.rfind("i_", 0) != 0)
        error->all(FLERR, "symmetrix/mace/fixedpoint fixed_charge_property must name an integer property i_<name>");
    } else if (strcmp(arg[i], "density_output") == 0) {
      need(1, "yes or no");
      density_output = utils::logical(FLERR, arg[++i], false, lmp);
    } else if (strcmp(arg[i], "require_fixed_charge_mask") == 0) {
      need(1, "yes or no");
      require_fixed_charge_mask = utils::logical(FLERR, arg[++i], false, lmp);
    } else if (strcmp(arg[i], "on_failure") == 0) {
      need(1, "error or warn");
      const std::string value = arg[++i];
      if (value != "error" && value != "warn")
        error->all(FLERR, "symmetrix/mace/fixedpoint on_failure must be error or warn");
      on_failure_error = value == "error";
    } else
      error->all(FLERR, "Unknown symmetrix/mace/fixedpoint keyword {}", arg[i]);
  }
  if (!fixed_elements.empty() && !fixed_property.empty())
    error->all(FLERR, "Choose either fixed_charge_elements or fixed_charge_property");
  if (ensemble == "fermi" && !has_fermi_level)
    error->all(FLERR, "symmetrix/mace/fixedpoint ensemble fermi needs fermi_level");
  if (loop_options && solver == "gmres" && comm->me == 0)
    error->warning(FLERR, "symmetrix/mace/fixedpoint: the gmres solver ignores mixing, num_scf_steps, "
                          "scf_tolerance and initial_density (unrolled-mode settings)");
  configure();
}

void PairSymmetrixMACEFixedPoint::configure()
{
  if (gpu) {
    const std::string resolved = ensemble.empty() ? (gpu->model.constant_charge ? "charge" : "fermi") : ensemble;
    if (resolved == "fermi" && !has_fermi_level)
      error->all(FLERR, "symmetrix/mace/fixedpoint: the model's ensemble is constant Fermi level; give "
                        "fermi_level (or ensemble charge)");
    if (comm->me == 0) {
      if (resolved == "charge" && has_fermi_level)
        error->warning(FLERR, "symmetrix/mace/fixedpoint: fermi_level is ignored at constant charge");
      if (resolved == "fermi" && total_charge != 0)
        error->warning(FLERR, "symmetrix/mace/fixedpoint: total_charge is ignored at constant Fermi level");
    }
    try {
      auto &m = *gpu;
      m.ensemble = resolved;
      m.total_charge = total_charge;
      m.fermi_level = fermi_level;
      m.fermi_level_start = has_fermi_level_start ? fermi_level_start : std::numeric_limits<double>::quiet_NaN();
      m.tol = tol;
      m.adjoint_tol = adjoint_tol > 0 ? adjoint_tol : std::numeric_limits<double>::quiet_NaN();
      m.gmres_restart = gmres_restart;
      m.max_iterations = max_iterations;
      m.max_newton = max_newton;
      m.damped_start_steps = damped_start_steps;
      m.damped_start_mixing = damped_start_mixing;
      m.solver = solver;
      m.mixing = mixing > 0 ? mixing : std::numeric_limits<double>::quiet_NaN();
      m.num_scf_steps = num_scf_steps;
      m.scf_tolerance = scf_tolerance > 0 ? scf_tolerance : std::numeric_limits<double>::quiet_NaN();
      m.initial_density = "local_guess";
      m.mesh_spacing = mesh_spacing > 0 ? mesh_spacing : default_mesh_spacing;
      m.mesh_order = mesh_order > 0 ? mesh_order : default_mesh_order;
      m.head_precision = head_precision.empty() ? default_head_precision : head_precision;
      m.krylov_precision = krylov_precision;
      m.update_jacobian_precision = update_jacobian_precision;
      m.force_gemm_precision = force_gemm_precision;
      m.warm_start = warm_start;
      m.warm_start_adjoint = warm_start;
      m.warm_extrapolation_order = warm_extrapolation;
      m.diagnostics = false;
    } catch (const std::exception &e) {
      error->all(FLERR, "Cannot configure symmetrix/mace/fixedpoint: {}", e.what());
    }
  }
  tag_rho.clear();
  tag_lambda.clear();
  tag_species.clear();
  last_tags.clear();
  last_types.clear();
  last_unknowns = 0;
}

void PairSymmetrixMACEFixedPoint::coeff(int narg, char **arg)
{
  if (!allocated) allocate();
  if (narg != 3 + atom->ntypes || strcmp(arg[0], "*") || strcmp(arg[1], "*"))
    error->all(FLERR, "symmetrix/mace/fixedpoint pair_coeff requires * * model.json and one element per atom type");
  try {
    gpu = std::make_unique<MACEFixedPointCuda>(arg[2], mixed ? "float32-mixed" : "float32");
    default_mesh_spacing = gpu->mesh_spacing;
    default_mesh_order = gpu->mesh_order;
    default_head_precision = gpu->head_precision;
    gpu->use_batched_reverse = true;
    gpu->use_compact_first_layer = gpu->can_compact_first_layer;
    cutoff = gpu->r_cut;
  } catch (const std::exception &e) {
    error->all(FLERR, "Cannot load FixedPoint model: {}", e.what());
  }
  configure();
  const auto &numbers = gpu->atomic_numbers;
  species.assign(atom->ntypes + 1, -1);
  type_elements.assign(atom->ntypes + 1, "");
  for (int t = 1; t <= atom->ntypes; ++t) {
    const int z = atomic_number(arg[t + 2]);
    auto found = std::find(numbers.begin(), numbers.end(), z);
    if (z == 0 || found == numbers.end()) error->all(FLERR, "FixedPoint model does not contain element {}", arg[t + 2]);
    species[t] = int(found - numbers.begin());
    type_elements[t] = arg[t + 2];
  }
  for (int i = 1; i <= atom->ntypes; ++i)
    for (int j = i; j <= atom->ntypes; ++j) setflag[i][j] = 1;
}

void PairSymmetrixMACEFixedPoint::init_style()
{
  if (strcmp(update->unit_style, "metal"))
    error->all(FLERR, "pair_style symmetrix/mace/fixedpoint requires units metal");
  if (domain->dimension != 3)
    error->all(FLERR, "pair_style symmetrix/mace/fixedpoint requires a three dimensional box");
  if (force->newton_pair == 0) error->all(FLERR, "pair_style symmetrix/mace/fixedpoint requires newton pair on");
  if (!atom->tag_enable) error->all(FLERR, "pair_style symmetrix/mace/fixedpoint requires atom IDs");
  if (atom->map_style == Atom::MAP_NONE)
    error->all(FLERR, "pair_style symmetrix/mace/fixedpoint requires atom_modify map yes, array or hash");
  if (comm->nprocs != 1)
    error->all(FLERR, "pair_style symmetrix/mace/fixedpoint requires one MPI process (the fixed point is global)");
  const int periodic = domain->xperiodic + domain->yperiodic + domain->zperiodic;
  const bool slab = domain->xperiodic && domain->yperiodic && !domain->zperiodic;
  if (periodic != 3 && !slab)
    error->all(FLERR, "symmetrix/mace/fixedpoint supports fully periodic boxes or slabs (boundary p p f)");
  if (slab && (domain->boundary[2][0] != 1 || domain->boundary[2][1] != 1))
    error->all(FLERR, "symmetrix/mace/fixedpoint slabs require boundary p p f: the z box length is the cell height");
  if (!gpu) error->all(FLERR, "symmetrix/mace/fixedpoint pair_coeff must be set before running");
  if (gpu->precision != (mixed ? "float32-mixed" : "float32"))
    error->all(FLERR, "symmetrix/mace/fixedpoint precision changed; pair_coeff must follow pair_style");
  // Frozen types from the current fixed_charge_elements (pair_style may be re-issued without pair_coeff).
  fixed_type.assign(atom->ntypes + 1, 0);
  for (const auto &element : fixed_elements) {
    bool used = false;
    for (int t = 1; t <= atom->ntypes; ++t)
      if (type_elements[t] == element) {
        fixed_type[t] = 1;
        used = true;
      }
    if (!used && comm->me == 0)
      error->warning(FLERR, "symmetrix/mace/fixedpoint fixed_charge_elements: {} is not among the pair_coeff "
                            "elements", element);
  }
  if (!fixed_property.empty()) {
    int flag = -1, cols = -1;
    const int index = atom->find_custom(fixed_property.substr(2).c_str(), flag, cols);
    if (index < 0 || flag != 0 || cols != 0)
      error->all(FLERR, "symmetrix/mace/fixedpoint fixed_charge_property {} is not an integer per-atom property",
                 fixed_property);
  }
  p_index.fill(-1);
  dp_index.fill(-1);
  if (density_output) {
    p_index = find_density_properties(atom, error, "p");
    dp_index = find_density_properties(atom, error, "dp");
    if (p_index[0] < 0 && dp_index[0] < 0)
      error->all(FLERR, "symmetrix/mace/fixedpoint density_output yes needs fix ID all property/atom d_p00 d_p1m1 "
                        "d_p10 d_p11 (rho) and/or d_dp00 d_dp1m1 d_dp10 d_dp11 (rho - rho0)");
  }
  if (gpu->model.fix_monopoles && fixed_elements.empty() && fixed_property.empty() && require_fixed_charge_mask)
    error->all(FLERR, "symmetrix/mace/fixedpoint: the model freezes masked monopoles (fix_monopoles); give "
                      "fixed_charge_elements or fixed_charge_property (or require_fixed_charge_mask no to run with "
                      "nothing frozen)");
  if (gpu->model.fix_monopoles && fixed_elements.empty() && fixed_property.empty() && comm->me == 0)
    error->warning(FLERR, "symmetrix/mace/fixedpoint: the model freezes masked monopoles (fix_monopoles) but "
                          "neither fixed_charge_elements nor fixed_charge_property is set: nothing is frozen");
  request_neighbor_list();
}

void PairSymmetrixMACEFixedPoint::request_neighbor_list()
{
  neighbor->add_request(this, NeighConst::REQ_FULL);
}

double PairSymmetrixMACEFixedPoint::init_one(int i, int j)
{
  if (!setflag[i][j]) error->all(FLERR, "All symmetrix/mace/fixedpoint pair coefficients must be set");
  return cutoff;
}

void PairSymmetrixMACEFixedPoint::compute(int eflag, int vflag)
{
  ev_init(eflag, vflag);
  if (vflag_atom) error->all(FLERR, "symmetrix/mace/fixedpoint does not provide per-atom stress");
  if (eflag_atom) error->all(FLERR, "symmetrix/mace/fixedpoint does not provide per-atom energies");
  if (list->inum != atom->nlocal)
    error->all(FLERR, "symmetrix/mace/fixedpoint requires a full neighbor list for every atom");
  build_host_graph();
  solve(nullptr);
  write_host_outputs();
}

void PairSymmetrixMACEFixedPoint::build_host_graph()
{
  const int n = atom->nlocal;
  // Graph over the owned atoms: senders are the owned atoms of the ghost images (atom->map prefers owned atoms),
  // edge vectors x_receiver - x_sender from the wrapped/ghost coordinates (minimum images). Positions are
  // unwrapped with the image flags (dipole, field energy and external features must not jump on re-wrapping).
  types.resize(n);
  positions.resize(size_t(n) * 3);
  for (int i = 0; i < n; ++i) {
    types[i] = species[atom->type[i]];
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
      if (owner < 0 || owner >= n) error->one(FLERR, "symmetrix/mace/fixedpoint: ghost atom without an owned image");
      senders.push_back(owner);
      receivers.push_back(i);
      for (double x : delta) vectors.push_back(x);
    }
  }
}

void PairSymmetrixMACEFixedPoint::solve(const DeviceGraph *device_graph)
{
  const int n = atom->nlocal;
  auto &m = *gpu;
  // Fixed-charge mask (used only by fix_monopoles models).
  mask.clear();
  if (!fixed_elements.empty()) {
    mask.resize(n);
    for (int i = 0; i < n; ++i) mask[i] = fixed_type[atom->type[i]];
  } else if (!fixed_property.empty()) {
    int flag = -1, cols = -1;
    const int index = atom->find_custom(fixed_property.substr(2).c_str(), flag, cols);
    if (index < 0) error->all(FLERR, "symmetrix/mace/fixedpoint fixed_charge_property {} disappeared", fixed_property);
    const int *values = atom->ivector[index];
    mask.resize(n);
    for (int i = 0; i < n; ++i) {
      if (values[i] != 0 && values[i] != 1)
        error->one(FLERR, "symmetrix/mace/fixedpoint fixed_charge_property values must be 0 or 1");
      mask[i] = values[i];
    }
  }
  const std::array<double, 9> box = {domain->xprd, 0, 0, domain->xy, domain->yprd, 0,
                                     domain->xz,   domain->yz, domain->zprd};
  const std::array<bool, 3> pbc = {bool(domain->xperiodic), bool(domain->yperiodic), bool(domain->zperiodic)};
  const bool charge = m.ensemble == "charge";
  const size_t unknowns = size_t(n) * 4 + (charge ? 1 : 0);
  // Warm start. Same atom order as the last solve: the evaluator keeps its own (rho, mu, lambda). Otherwise
  // (sorting): rho, mu and lambda by atom tag, valid if every owned atom has them for the same species.
  bool same_order = warm_start && last_tags.size() == size_t(n) && last_unknowns == unknowns;
  for (int i = 0; i < n && same_order; ++i) same_order = last_tags[i] == atom->tag[i] && last_types[i] == types[i];
  try {
    if (warm_start && !same_order) {
      bool have = !tag_rho.empty() && last_unknowns == unknowns;
      if (have) {
        warm_y.resize(unknowns);
        warm_lambda.resize(unknowns);
        for (int i = 0; i < n && have; ++i) {
          const auto tag = size_t(atom->tag[i]);
          if (tag >= tag_species.size() || tag_species[tag] != types[i]) {
            have = false;
            break;
          }
          std::copy_n(tag_rho.data() + 4 * tag, 4, warm_y.data() + 4 * size_t(i));
          std::copy_n(tag_lambda.data() + 4 * tag, 4, warm_lambda.data() + 4 * size_t(i));
        }
        if (charge) {
          warm_y[4 * size_t(n)] = last_mu;
          warm_lambda[4 * size_t(n)] = last_lambda_mu;
        }
      }
      // The evaluator's own warm start is in the old atom order: replace it (or drop it).
      if (have)
        m.set_warm_start(warm_y, warm_lambda);
      else
        m.set_warm_start({}, {});
    }
    m.set_fixed_charge_mask(mask);
    if (device_graph)
      m.compute_energy_forces_device_graph(types, device_graph->types, device_graph->edges, device_graph->senders,
                                           device_graph->receivers, device_graph->vectors, positions, box, pbc,
                                           field);
    else
      m.compute_energy_forces(types, senders, receivers, vectors, positions, box, pbc, field);
  } catch (const std::exception &e) {
    error->one(FLERR, "symmetrix/mace/fixedpoint evaluation failed: {}", e.what());
  }
  const auto &r = m.result;
  const auto &f = m.force_result;
  if (eflag_global) eng_vdwl += r.energy;
  if (vflag_global && !warned_virial && comm->me == 0) {
    error->warning(FLERR, "symmetrix/mace/fixedpoint provides no virial: the pressure excludes this pair style");
    warned_virial = true;
  }
  for (int d = 0; d < 3; ++d) pvector[d] = r.dipole[d];
  pvector[3] = r.fermi_level;
  int forward = 0;
  for (int k : r.gmres_iterations) forward += k;
  pvector[4] = forward;
  pvector[5] = f.adjoint_iterations;
  const bool unrolled = r.solver == "unrolled";
  pvector[6] = unrolled ? r.scf_steps : r.newton_steps;
  if (!r.converged || !f.adjoint_converged) {
    const std::string message =
        unrolled ? fmt::format("symmetrix/mace/fixedpoint: step {} unrolled loop not converged (status {} after {} "
                               "steps, mean density change {:.3e})",
                               update->ntimestep, r.status, r.scf_steps, r.final_avg_abs_change)
                 : fmt::format("symmetrix/mace/fixedpoint: step {} not converged (status {}, adjoint "
                               "converged {}, residual {:.3e} of {:.3e})",
                               update->ntimestep, r.status, f.adjoint_converged, r.residual_norm,
                               r.cold_residual_norm);
    if (on_failure_error) error->one(FLERR, message);
    error->warning(FLERR, message);
  }
  // Host writes; the KOKKOS style syncs and marks the custom vectors around solve().
  if (density_output) {
    for (int k = 0; k < 4; ++k) {
      if (p_index[0] >= 0) {
        double *values = atom->dvector[p_index[k]];
        for (int i = 0; i < n; ++i) values[i] = r.density[4 * size_t(i) + k];
      }
      if (dp_index[0] >= 0) {
        double *values = atom->dvector[dp_index[k]];
        for (int i = 0; i < n; ++i) values[i] = r.density[4 * size_t(i) + k] - r.local_density[4 * size_t(i) + k];
      }
    }
  }
  // Keep rho, mu and lambda by tag (and the atom order) for the next step: only after a converged solve and
  // adjoint (the evaluator likewise keeps only converged states); otherwise the next step starts cold.
  const bool keep = warm_start && r.converged && f.adjoint_converged && f.lambda.size() == unknowns;
  if (!keep) {
    last_tags.clear();
    last_types.clear();
    tag_rho.clear();
    tag_lambda.clear();
    tag_species.clear();
  } else {
    last_types = types;
    last_tags.assign(atom->tag, atom->tag + n);
    last_unknowns = unknowns;
    const size_t size = size_t(atom->map_tag_max) + 1;
    if (tag_species.size() < size) {
      tag_species.resize(size, -1);
      tag_rho.resize(4 * size, 0.0);
      tag_lambda.resize(4 * size, 0.0);
    }
    std::fill(tag_species.begin(), tag_species.end(), -1);
    for (int i = 0; i < n; ++i) {
      const auto tag = size_t(atom->tag[i]);
      tag_species[tag] = types[i];
      std::copy_n(r.density.data() + 4 * size_t(i), 4, tag_rho.data() + 4 * tag);
      std::copy_n(f.lambda.data() + 4 * size_t(i), 4, tag_lambda.data() + 4 * tag);
    }
    last_mu = r.fermi_level;
    last_lambda_mu = charge ? f.lambda[4 * size_t(n)] : 0.0;
  }
}

void PairSymmetrixMACEFixedPoint::write_host_outputs()
{
  const int n = atom->nlocal;
  const auto &forces = gpu->force_result.forces;
  for (int i = 0; i < n; ++i)
    for (int d = 0; d < 3; ++d) atom->f[i][d] += forces[size_t(i) * 3 + d];
  if (atom->q_flag)
    for (int i = 0; i < n; ++i) atom->q[i] = gpu->result.density[4 * size_t(i)];
}

double PairSymmetrixMACEFixedPoint::memory_usage()
{
  return double((types.capacity() + senders.capacity() + receivers.capacity() + mask.capacity() +
                 tag_species.capacity()) * sizeof(int)) +
      double((positions.capacity() + vectors.capacity() + warm_y.capacity() + warm_lambda.capacity() +
              tag_rho.capacity() + tag_lambda.capacity()) * sizeof(double));
}
#endif
