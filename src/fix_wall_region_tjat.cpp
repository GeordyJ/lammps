/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */
/* ----------------------------------------------------------------------
   Contributing author: Geordy Jomon (gj82@njit.edu)
   Tjatjopoulos potential for the interior of a cylinder, as given by
   Equation 5 in Siderius and Gelb, J. Chem. Phys. 135, 084703 (2011).
   https://doi.org/10.1063/1.3626804
------------------------------------------------------------------------- */

#include "fix_wall_region_tjat.h"

#include "atom.h"
#include "domain.h"
#include "error.h"
#include "math_const.h"
#include "math_extra.h"
#include "math_special.h"
#include "region_cylinder.h"
#include "respa.h"
#include "update.h"
#include "utils.h"

#include <algorithm>
#include <cmath>

using namespace LAMMPS_NS;
using namespace FixConst;
using MathConst::MY_2PI;
using MathConst::MY_PIS;
using MathExtra::hypergeometric_2F1;
using MathSpecial::powint;

/* ---------------------------------------------------------------------- */

FixWallRegionTjat::FixWallRegionTjat(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), idregion(nullptr), region(nullptr)
{
  if (narg < 8) utils::missing_cmd_args(FLERR, "fix wall/region/tjatjopoulos", error);
  if (narg > 8) error->all(FLERR, "Fix {} expected 5 arguments after the style name", style);

  scalar_flag = 1;
  vector_flag = 1;
  size_vector = 3;
  global_freq = 1;
  extscalar = 1;
  extvector = 1;
  energy_global_flag = 1;
  virial_global_flag = virial_peratom_flag = 1;
  respa_level_support = 1;
  ilevel_respa = 0;

  // parse args

  if (!domain->get_region_by_id(arg[3]))
    error->all(FLERR, "Region {} for fix {} does not exist", arg[3], style);
  delete[] idregion;
  idregion = utils::strdup(arg[3]);

  epsilon = utils::numeric(FLERR, arg[4], false, lmp);
  sigma = utils::numeric(FLERR, arg[5], false, lmp);
  rho_A = utils::numeric(FLERR, arg[6], false, lmp);
  cutoff = utils::numeric(FLERR, arg[7], false, lmp);
  if (cutoff <= 0.0) error->all(FLERR, "Fix {} cutoff must be positive", style);

  eflag = 0;
  ewall[0] = ewall[1] = ewall[2] = ewall[3] = 0.0;
}

/* ---------------------------------------------------------------------- */

FixWallRegionTjat::~FixWallRegionTjat()
{ delete[] idregion; }

/* ---------------------------------------------------------------------- */

int FixWallRegionTjat::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixWallRegionTjat::init()
{
  region = domain->get_region_by_id(idregion);
  if (!region) error->all(FLERR, "Region {} for fix {} does not exist", idregion, style);
  const auto *cylinder = dynamic_cast<const RegCylinder *>(region);
  if (!cylinder || !region->interior)
    error->all(FLERR, "Fix {} requires an interior cylinder region", style);
  if (region->varshape)
    error->all(FLERR, "Fix {} requires a cylinder region with constant dimensions", style);
  if (region->openflag)
    error->all(FLERR, "Fix {} requires a cylinder region without open faces", style);

  radius = cylinder->get_radius();
  const double sigma_radius = sigma / radius;
  tjat_coeff = MY_2PI * rho_A * sigma * sigma * epsilon;
  psi6_coeff = 4.0 * MY_PIS * std::tgamma(5.5) / std::tgamma(6.0) * powint(sigma_radius, 10);
  psi3_coeff = 4.0 * MY_PIS * std::tgamma(2.5) / std::tgamma(3.0) * powint(sigma_radius, 4);

  if (utils::strmatch(update->integrate_style, "^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>(update->integrate))->nlevels - 1;
    if (respa_level >= 0) ilevel_respa = std::min(respa_level, ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixWallRegionTjat::setup(int vflag)
{
  if (utils::strmatch(update->integrate_style, "^respa")) {
    auto respa = dynamic_cast<Respa *>(update->integrate);
    respa->copy_flevel_f(ilevel_respa);
    post_force_respa(vflag, ilevel_respa, 0);
    respa->copy_f_flevel(ilevel_respa);
  } else {
    post_force(vflag);
  }
}

/* ---------------------------------------------------------------------- */

void FixWallRegionTjat::min_setup(int vflag)
{ post_force(vflag); }

/* ---------------------------------------------------------------------- */

void FixWallRegionTjat::post_force(int vflag)
{
  double **x = atom->x;
  double **f = atom->f;
  int *mask = atom->mask;
  const int nlocal = atom->nlocal;

  region->prematch();
  v_init(vflag);

  // Reset accumulators after prematch so a moving region can use the previous values.
  eflag = 0;
  ewall[0] = ewall[1] = ewall[2] = ewall[3] = 0.0;

  for (int i = 0; i < nlocal; ++i) {
    if (!(mask[i] & groupbit)) continue;
    if (!region->match(x[i][0], x[i][1], x[i][2]))
      error->one(FLERR, "Particle outside cylinder region {} used in fix {}", idregion, style);

    const int n = region->surface(x[i][0], x[i][1], x[i][2], cutoff);
    bool has_radial_contact = false;
    for (int m = 0; m < n; ++m) {
      const auto &contact = region->contact[m];

      // Only the curved inner surface contributes to the potential.
      if (contact.radius >= 0.0) continue;
      has_radial_contact = true;
      if (contact.r <= 0.0)
        error->one(FLERR, "Particle on cylinder wall of region {} used in fix {}", idregion, style);

      double energy, normal_force;
      tjatjopoulos(contact.r, energy, normal_force);
      const double force_over_distance = normal_force / contact.r;
      const double fx = force_over_distance * contact.delx;
      const double fy = force_over_distance * contact.dely;
      const double fz = force_over_distance * contact.delz;
      f[i][0] += fx;
      f[i][1] += fy;
      f[i][2] += fz;
      ewall[0] += energy;
      ewall[1] -= fx;
      ewall[2] -= fy;
      ewall[3] -= fz;
      if (evflag) {
        double v[6] = {fx * contact.delx, fy * contact.dely, fz * contact.delz,
                       fx * contact.dely, fx * contact.delz, fy * contact.delz};
        v_tally(i, v);
      }
    }

    // The region has no radial contact on the axis, where the force is zero.
    if (!has_radial_contact && cutoff > radius) {
      double energy, normal_force;
      tjatjopoulos(radius, energy, normal_force);
      ewall[0] += energy;
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixWallRegionTjat::post_force_respa(int vflag, int ilevel, int /* iloop */)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixWallRegionTjat::min_post_force(int vflag)
{ post_force(vflag); }

/* ----------------------------------------------------------------------
   energy of wall interaction
------------------------------------------------------------------------- */

double FixWallRegionTjat::compute_scalar()
{
  // only sum across procs one time

  if (eflag == 0) {
    MPI_Allreduce(ewall, ewall_all, 4, MPI_DOUBLE, MPI_SUM, world);
    eflag = 1;
  }
  return ewall_all[0];
}

/* ----------------------------------------------------------------------
   components of force on wall
------------------------------------------------------------------------- */

double FixWallRegionTjat::compute_vector(int n)
{
  // only sum across procs one time

  if (eflag == 0) {
    MPI_Allreduce(ewall, ewall_all, 4, MPI_DOUBLE, MPI_SUM, world);
    eflag = 1;
  }
  return ewall_all[n + 1];
}

/* ----------------------------------------------------------------------
   Evaluate Equation 5 and its derivative with respect to the distance
   from the axis. The derivative is the force component toward the axis.
------------------------------------------------------------------------- */

void FixWallRegionTjat::tjatjopoulos(double distance, double &energy, double &normal_force) const
{
  const double scaled_distance = distance / radius;
  const double radial_fraction = 1.0 - scaled_distance;
  const double z = radial_fraction * radial_fraction;
  // Evaluate 1-z without cancellation near the wall.
  const double inverse_gap = 1.0 / (scaled_distance * (2.0 - scaled_distance));
  const double repulsive_scale = psi6_coeff * powint(inverse_gap, 10);
  const double attractive_scale = psi3_coeff * powint(inverse_gap, 4);
  const double repulsive = hypergeometric_2F1(-4.5, -4.5, 1.0, z);
  const double attractive = hypergeometric_2F1(-1.5, -1.5, 1.0, z);

  energy = tjat_coeff * (repulsive_scale * repulsive - attractive_scale * attractive);
  const double repulsive_derivative = repulsive_scale *
      (20.25 * hypergeometric_2F1(-3.5, -3.5, 2.0, z) + 10.0 * inverse_gap * repulsive);
  const double attractive_derivative = attractive_scale *
      (2.25 * hypergeometric_2F1(-0.5, -0.5, 2.0, z) + 4.0 * inverse_gap * attractive);
  normal_force = tjat_coeff * (2.0 * radial_fraction / radius) *
      (repulsive_derivative - attractive_derivative);
}
