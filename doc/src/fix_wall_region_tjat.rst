.. index:: fix wall/region/tjatjopoulos

fix wall/region/tjatjopoulos command
===================================

Syntax
""""""

.. code-block:: LAMMPS

   fix ID group-ID wall/region/tjatjopoulos region-ID epsilon sigma rho_A cutoff

* ID, group-ID are documented in the :doc:`fix <fix>` command
* region-ID = ID of an interior cylinder region with constant dimensions
* epsilon = solid-fluid Lennard-Jones energy parameter (energy units)
* sigma = solid-fluid Lennard-Jones size parameter (distance units)
* rho_A = surface number density of the cylinder wall (inverse area)
* cutoff = maximum distance from the curved surface (distance units)

Examples
""""""""

.. code-block:: LAMMPS

   region pore cylinder z 0.0 0.0 5.0 INF INF units box
   fix porewall all wall/region/tjatjopoulos pore 1.0 1.0 0.8 2.5
   fix_modify porewall energy yes virial yes

Description
"""""""""""

.. versionadded:: TBD

Apply the Tjatjopoulos potential from Equation 5 in
:ref:`(Siderius and Gelb) <wall_SideriusGelb>` to atoms inside a
:doc:`cylinder region <region>`.  The fix applies a radial force to
atoms within the cutoff distance of the curved wall.  The energy is
truncated at the cutoff with its original reference value.  Axial
end faces contribute no potential.  Use ``INF INF`` for the axial
bounds to model a pore along a periodic axis.

Atoms in the fix group must be inside the region and off the curved
wall.  The region must have ``side in``, which is the default, and
constant dimensions.  Define the region without the ``open`` option.

Restart, fix_modify, output, run start/stop, minimize info
"""""""""""""""""""""""""""""""""""""""""""""""""""""""""

This fix writes no information to :doc:`binary restart files <restart>`.

The :doc:`fix_modify <fix_modify>` *energy* and *virial* options can add
the fix contributions to potential energy, pressure, and per-atom
stress.  Both options default to *no*.  The *respa* option selects the
:doc:`r-RESPA <run_style>` level and defaults to the outermost level.

The fix computes an extensive global scalar for the wall interaction
energy and an extensive global vector for the x, y, and z components
of the reaction force on the wall.

This fix applies forces during :doc:`minimization <minimize>`.  Set
``fix_modify energy yes`` to include the wall interaction in the
energy being minimized.  This fix has no parameters for the *start*
and *stop* keywords of :doc:`run <run>`.

Related commands
""""""""""""""""

:doc:`fix wall/region <fix_wall_region>`, :doc:`fix wall/Steele <fix_wall>`
