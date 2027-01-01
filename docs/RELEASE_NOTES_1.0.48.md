# GMXBUILDER 1.0.48

[简体中文](RELEASE_NOTES_1.0.48.zh-CN.md)

- Protein topology generation preserves residue-specific side-chain terms for AMBER99SB-ILDN and OPLS-AA/L. OPLS lysine templates now follow the selected charge state. Check existing systems built with these fields against the original inputs before reusing them.
- The builder checks ligand stereochemistry and structural ion identity, and reports sugar ring conformations for DGDG and MGDG.
- Task recovery and final review track the selected checkpoint. The browser keeps ion settings and download links associated with the current task.
- Package manifests track archive members and replay settings. Launchers use the same reference inputs as preprocessing. Installation verifies the Martini core file even without Git LFS.

Previously generated packages and existing simulation data remain unchanged.
