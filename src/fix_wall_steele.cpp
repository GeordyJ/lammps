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
   Contributing author: Jonathan Lee (Sandia)
   Modified to add the Steele 10-4-3 potential by Geordy Jomon (gj82@njit.edu)
   Equation 3 in Siderius and Gelb, J. Chem. Phys. 135, 084703 (2011).
   https://doi.org/10.1063/1.3626804
------------------------------------------------------------------------- */

#include "fix_wall_steele.h"

#include "atom.h"
#include "math_const.h"
#include "math_special.h"

using namespace LAMMPS_NS;
using MathConst::MY_2PI;
using MathSpecial::powint;

/* ---------------------------------------------------------------------- */

FixWallSteele::FixWallSteele(LAMMPS *lmp, int narg, char **arg) : FixWall(lmp, narg, arg)
{ dynamic_group_allow = 1; }

/* ---------------------------------------------------------------------- */

void FixWallSteele::precompute(int m)
{
  constexpr double alpha = 0.61;
  coeff1[m] = MY_2PI * rho_s[m] * delta_layer[m] * sigma[m] * sigma[m] * epsilon[m];
  coeff2[m] = coeff1[m] * 2.0 / 5.0 * powint(sigma[m], 10);
  coeff3[m] = coeff1[m] * powint(sigma[m], 4);
  coeff4[m] = coeff3[m] / (3.0 * delta_layer[m]);
  coeff5[m] = alpha * delta_layer[m];

  double rinv = 1.0 / cutoff[m];
  double r2inv = rinv * rinv;
  double r4inv = r2inv * r2inv;
  double r10inv = r4inv * r4inv * r2inv;

  double radinv = 1.0 / (cutoff[m] + coeff5[m]);
  double rad3inv = radinv * radinv * radinv;

  offset[m] = coeff2[m] * r10inv - coeff3[m] * r4inv - coeff4[m] * rad3inv;

  coeff6[m] = -10.0 * coeff2[m];
  coeff7[m] = 4.0 * coeff3[m];
  coeff8[m] = 3.0 * coeff4[m];
}

/* ---------------------------------------------------------------------- */

void FixWallSteele::wall_particle(int m, int which, double coord)
{
  double **x = atom->x;
  double **f = atom->f;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  int dim = which / 2;
  const int side = (which % 2 == 0) ? -1 : 1;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;

    const double delta = side * (coord - x[i][dim]);
    if (delta <= 0.0 || delta > cutoff[m]) continue;

    double fwall = 0.0;
    for (int layer = 0; layer < n_layers[m]; layer++) {
      const double distance = delta + layer * delta_layer[m];
      const double rinv = 1.0 / distance;
      const double r2inv = rinv * rinv;
      const double r4inv = r2inv * r2inv;
      const double r10inv = r4inv * r4inv * r2inv;

      const double radinv = 1.0 / (distance + coeff5[m]);
      const double rad3inv = radinv * radinv * radinv;
      fwall += side *
          (coeff6[m] * r10inv * rinv + coeff7[m] * r4inv * rinv + coeff8[m] * rad3inv * radinv);
      ewall[0] += coeff2[m] * r10inv - coeff3[m] * r4inv - coeff4[m] * rad3inv - offset[m];
    }

    // Accumulate the reaction force on the wall and the atom virial.
    f[i][dim] += fwall;
    ewall[m + 1] -= fwall;
    if (evflag) v_tally(dim, i, -side * fwall * delta);
  }
}
