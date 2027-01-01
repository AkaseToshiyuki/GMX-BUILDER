# GMXBUILDER 1.0.0

<p><strong>English</strong> · <a href="https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.0/docs/RELEASE_NOTES_1.0.0.zh-CN.md">简体中文</a></p>

Released 2026-10-08. GMXBUILDER provides five guided GROMACS construction
workflows: atomistic protein–membrane systems, pure bilayers, solvated systems,
Martini 3 bilayer/protein–membrane systems and Martini 3 solvated proteins.

- Web, CLI and HTTP API interfaces support capability discovery, staged inspection,
  final structure confirmation and downloadable simulation input packages.
- Managed Web execution supports asynchronous operations, task recovery,
  bounded queues and configurable resource limits. Local, authenticated public
  and anonymous public deployments have explicit access policies.
- The V4 lipid library distributes 37 accepted lipid/backend initialization libraries,
  134,000 conformers and 67 prepared GAFF2/AM1-BCC parameter caches.
- Exact Lipid21, GAFF2, local CHARMM/CGenFF and Martini routes enforce their
  molecular identity, parameter and force-field compatibility contracts.
- English and Chinese manuals document installation prerequisites, current API
  behavior, generated files and scientific limitations.

This release supports the combinations listed in the [support matrix](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.0/docs/release-support.md).
The other 299 registered lipid/source combinations are outside this release.
For supported protein, nucleic acid, ligand and custom lipid models, see the
[scientific guide](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.0/docs/SCIENTIFIC_COMPATIBILITY.md).

Use the [download and installation guide](https://github.com/AkaseToshiyuki/GMX-BUILDER/blob/v1.0.0/docs/RELEASE.md). Upgrades preserve newer
valid library caches; check actual installed availability after upgrading.
Installation starts no molecular dynamics or offline library-production queue.
