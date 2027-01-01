# GMXBUILDER 1.0.50 lipid support

<p><strong>English</strong> · <a href="release-support.zh-CN.md">简体中文</a></p>

GMXBUILDER **1.0.50** ships the **V4 lipid library**, containing 31 accepted
lipid/backend combinations and 123,720 conformers. The corresponding
[machine-readable matrix](../src/gmxbuilder/data/prebuilt_assets/support-matrix.json)
records each combination, conformer count, and validation scope. Application and
asset versions are separate; installation and runtime admission verify their
compatibility.

V4 names the lipid-library generation. The distribution manifest uses
`asset_version: 8` for bundle revision 8.

## Distributed combinations

| Backend | Combinations | Lipids |
| --- | ---: | --- |
| Lipid21 / Amber14SB | 9 | DOPC, DOPE, DOPS, DPPC, DPPE, POPC, POPE, POPS, PSM |
| CHARMM36m | 11 | CHOL, DOPC, DOPE, DOPS, DPPC, DPPE, POPC, POPE, POPG, POPS, PSM |
| CHARMM36 | 11 | CHOL, DOPC, DOPE, DOPS, DPPC, DPPE, POPC, POPE, POPG, POPS, PSM |

The table counts lipid/backend pairs. Some CHARMM36 entries reuse CHARMM36m
coordinates after verification of parameter equivalence. Count each shared
trajectory once. For mixtures, check every component against the selected
backend. This snapshot covers 31 of 336 registered combinations. The remaining
305 are outside the distributed set.

The release retains the previous coordinates and parameter caches. Current identity and parameter checks exclude six older entries from this bundle. These are GAFF2 POP2, CHARMM36 POP3 and POPI, and CHARMM36m POP2, POP3 and POPI. Servers may offer separately reviewed libraries.

## Scientific scope

All 31 entries are accepted as **initialization conformers**. Recorded identity,
parameter fingerprints, coordinate/topology atom order, geometry, provenance,
independent-replica and local-conformation checks remain attached to each entry.
Equilibrate each newly constructed system at its target composition and conditions.

The archive also includes 67 GAFF2/AM1-BCC caches for parameter preparation.
The builder requires an accepted conformer and compatible identity, parameters
and protocol for each selected lipid.

## Installation and compatibility

Use the installer to hydrate the archive and acquire separately distributed
force fields, then inspect the installed catalog:

```bash
gmxbuilder prebuilt-assets status
gmxbuilder lipid-library status
```

The asset manifest pins the archive's size and SHA256. The archive contains
conformers, their evidence metadata and prepared GAFF2 caches; separately
distributed force-field databases are not copied into it. Fresh installation
requires those force-field prerequisites as well as the archive. Upgrades
preserve newer valid caches; actual installed availability is authoritative.

The reader recognizes the two specifically reviewed CHARMM installer layouts:
legacy supplemental filenames and their current `gmxbuilder-` names. Only the
pinned file hashes qualify; altered coefficients, missing files and duplicate
old/new supplements do not inherit the old identity. The entrypoint directives
and 36 retained compiled topology/input-parameter sets were checked for equality.
Original evidence fingerprints remain unchanged.

The existing scoped PSM preprocessing policy is limited to its reviewed
128-PSM/TIP3P/equal-NaCl case and GROMACS 2026.3 single precision.
Run preprocessing checks on every new system.

## Release boundary

The five application workflows are available within their documented molecular
and parameter limits. This matrix covers the distributed atomistic lipids.
Query Martini 3 capabilities separately. Administrators start the lipid
simulation queue independently of installation.
