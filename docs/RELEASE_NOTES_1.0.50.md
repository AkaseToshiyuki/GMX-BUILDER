# GMXBUILDER 1.0.50

[简体中文](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.50/docs/RELEASE_NOTES_1.0.50.zh-CN.md)

## Upgrading from public version 1.0.0

- Use Python 3.13 or newer. The complete automated installer targets Linux x86-64. Follow the [installation guide](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.50/docs/RELEASE.md) for this tag.
- Preview membrane placement, review ligand stereochemistry and structural ions, and select optional ion restraints for equilibration. Replicas can equilibrate independently or branch after shared equilibration. The exported launcher monitors progress and supports checkpoint restarts.
- For existing AMBER99SB-ILDN or OPLS-AA/L systems, check protein side-chain topology against the original inputs. Check lysine charge states for OPLS as well.
- The V4 bundle retains 31 combinations that pass current checks and 67 parameter caches. Servers may have additional reviewed libraries. See the [support matrix](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.50/docs/release-support.md) and [user manual](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.50/docs/USER_MANUAL.md).

## Separately installed CHARMM galactolipids

The reviewed CHARMM36 and CHARMM36m libraries share their galactolipid coordinates. New builds can draw from 2,371 DGDG conformers. The other 69 are excluded from initialization. Removing 64 inverted chairs from MGDG left a lower-leaflet tail distance outside its acceptance margin in the first replica. MGDG from these two libraries is on hold for new builds. The original files are intact.

Run `gmxbuilder build -c manifest.json` to replay a package with recorded galactolipid sources. Legacy draws can reproduce non-chair or inverted-chair starting coordinates. Review `galactose_ring_diagnostics` and your equilibrated coordinates before reuse. If the source records differ, recover the matching original assets.

Library preparation seeds the specified anomers in the 4C1 chair and records ring puckering during trajectory analysis and candidate collection. GAFF2 changes affect packing copies only. Parameter caches and existing holds are unchanged.
