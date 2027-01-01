# GMXBUILDER User Manual

<p><strong>English</strong> · <a href="USER_MANUAL.zh-CN.md">简体中文</a></p>

| Item | Value |
|---|---|
| Document version | 1.0.50 |
| Software | GMXBUILDER 1.0.50 |
| Author | Haochen Yang |
| Release date | 2027-01-01 |
| Status | Public release manual |

## Change log

| Version | Date | Contents |
|---|---|---|
| 1.0.50 | 2026-12-26 | Revised CHARMM galactolipid initialization. New builds using the affected MGDG library are on hold. Recorded sources are checked during replay. |
| 1.0.49 | 2026-12-26 | The application and installer require Python 3.13 or newer. CI runs on Python 3.13. |
| 1.0.48 | 2026-12-26 | Corrected protein topology and chemical states, task confirmation, package replay, installation and queue recovery. |
| 1.0.47 | 2026-12-24 | Added CPU-limited parallel checks and live progress for all-atom and Martini exports. |
| 1.0.46 | 2026-12-21 | Added chain crossings, charged side-chain depth checks, topology constraints and separate water layers. |
| 1.0.45 | 2026-12-20 | Corrected automatic insertion depth and box previews for asymmetric proteins. |
| 1.0.44 | 2026-12-17 | Added a home page link and language switch, set English as the default and revised the workflow instructions |
| 1.0.43 | 2026-12-17 | Added the installed bilingual manual and updated orientation, build and API examples |
| 1.0.0 | 2026-10-08 | Stable release; the V4 lipid library, five workflows, asynchronous API, final review, installation requirements and output layout |

## 1. Introduction

GMXBUILDER prepares GROMACS input packages for atomistic membrane-protein,
pure-bilayer, and aqueous systems, and for supported Martini 3 coarse-grained
systems. The Web, CLI, and HTTP API use the same validation rules.

Select Documentation next to the GitHub link on the home page or open `/docs`.
The manual opens in English. Choose 简体中文 in the header for Chinese.
Check the installed V4 library for available lipid and force-field combinations.

### 1.1 Available workflows

| Workflow | Purpose |
|---|---|
| Bilayer Builder | Process and orient a membrane protein, build a bilayer, add water and ions |
| Pure Bilayer System | Build a protein-free dry or solvated bilayer |
| Solvator | Build aqueous protein, canonical linear DNA/RNA, protein–nucleic-acid, and compatible ligand systems |
| Martini 3 Bilayer Builder | Build a flat membrane or protein–membrane CG system with explicit leaflet counts/compositions |
| Martini 3 Solvent Builder | Build a standard-protein aqueous CG system |

The home page and `GET /api/task-types` list the workflows enabled on this installation.

### 1.2 Check, Viewer, and Build

Every **Check** validates the current step and saves one authoritative task
checkpoint. The Viewer reloads the saved coordinates. Later steps consume that
checkpoint, so a changed upstream setting invalidates downstream results.

Final Build assigns the topology and packages the confirmed coordinates with
the selected MDP stages and launcher script.

### 1.3 Before simulation

Review the biological orientation, protonation states, ligand chemistry and
[force-field compatibility](SCIENTIFIC_COMPATIBILITY.md). After the coordinate
and topology checks pass, minimize the system and equilibrate it in stages.
The builder checks free termini and water models as follows.

#### 1.3.1 Free protein termini

Free termini use the charged NH3+ and COO- templates. The builder estimates
their populations from model pKa values. Both states have populations of at
least 90% between pH 4.45 and 7.05. In the rest of the supported pH range
from 3.50 to 8.00, the build proceeds and reports the populations. Outside
this range the build stops.

ACE/FOR/NME caps change molecular identity. Select them only when the
experimental construct or modeling objective calls for that chemistry.

#### 1.3.2 Water models

The builder marks bundled non-default water models that lack regression
coverage as expert-unvalidated. Confirm suitability before setting
`allow_unvalidated_water_model: true`. The export records the classification
and policy version.

### 1.4 Supported input bounds

When an input exceeds a limit, the builder reports the offending value.

| Input | Bound |
|---|---|
| Starting lipids per leaflet (AA); exact count (Martini) | 64 to 5000 |
| Bilayer or solvation box, per axis | 100 nm |
| Solvation box volume | 50000 nm³ |
| Side-chain pKa estimation | pH 1.0 to 13.0 |
| Ligand atoms for GAFF2 or CGenFF | 2048 |
| Uploaded structure | 32 MB, 250000 atoms (see below) |

Configure upload limits through the environment. If a setting falls outside
the supported range, the service applies the nearest bound and logs the
adjustment.

### Bundled and hosted lipids

Version 1.0.50 includes 31 lipid/backend combinations with 123,720 initialization conformers and 67 separate GAFF2 parameter caches. For a mixture, check each component with `gmxbuilder lipid-library status` or the V4 list on your server. The galactolipids below require separately reviewed libraries.

### Galactolipid starting coordinates

The reviewed CHARMM36 and CHARMM36m libraries share their galactolipid coordinates. New builds can draw from 2,371 DGDG conformers. The other 69 are excluded from initialization. Removing 64 inverted chairs from MGDG left a lower-leaflet tail distance outside its acceptance margin in the first replica. MGDG from these two libraries is on hold for new builds. The original files are intact.

Run `gmxbuilder build -c manifest.json` to replay a package with recorded galactolipid sources. Legacy draws can reproduce non-chair or inverted-chair starting coordinates. Review `galactose_ring_diagnostics` and your equilibrated coordinates before reuse. If the source records differ, recover the matching original assets.

## 2. Installation and service startup

### 2.1 Bootstrap requirements

1. Linux x86-64 and Python 3.13 or later.
2. Git, CMake, a C++17 compiler, and Python's `venv` module.
3. Internet access during first installation.
4. For GPU builds, NVIDIA CUDA with `nvcc` or AMD ROCm with `amdclang++` and rocPRIM.

The installer manages the required GROMACS runtime, Python environment,
GAFF2/AM1-BCC tools, force-field data, and verified prebuilt lipid assets.
Users therefore do not need to install GROMACS, AmberTools, ACPYPE, Open
Babel, Martini 3 data, or Python packages separately. The complete managed GAFF
lock is verified for Linux x86-64; other platforms require an independently
validated scientific runtime. Managed Web operation additionally requires a
systemd user manager, cgroup v2, Landlock ABI 3+, FUSE3, `fusermount3`, `/dev/fuse`,
`libfuse3-dev` and `pkg-config`. Once the system prerequisites are installed,
the application and scientific runtimes can be installed under the user account.
See the [resource setup guide](anonymous-resources.md).


### 2.2 Unattended local installation

```bash
git clone --branch v1.0.50 --depth 1 https://github.com/AkaseToshiyuki/GMX-BUILDER.git
cd GMX-BUILDER
./install-local.sh
```

If `python3` is older than 3.13, run `PYTHON_BIN=python3.13 ./install-local.sh` to select the interpreter.

With no arguments, the installer is unattended: it binds to loopback on port
7788, assigns half of the detected CPU cores, derives a compatible queue size,
and starts the user service. It reuses an explicitly selected or PATH-visible
GROMACS 2026.0-or-newer executable. Otherwise it downloads the official
GROMACS 2026.3 source archive, verifies its pinned SHA-256 digest, and builds a
private runtime under the user's GMXBUILDER data directory. Automatic builds select CUDA when nvcc is present, HIP when the ROCm compiler is found, and CPU otherwise.
Set GMXBUILDER_GROMACS_GPU_BACKEND=HIP to select HIP on a mixed-toolchain host.
Set ROCM_PATH for a nonstandard toolkit and GMXBUILDER_HIP_TARGET_ARCH to the target node's gfx architecture when needed.

For AMD compute nodes, select GPU execution at Build and run the exported ./run_md.sh with a HIP-enabled GROMACS.
GMX_BIN can select the executable. The launcher uses rocminfo or the Linux KFD device inventory.
GPU utilization and temperature appear in the monitor when the kernel exposes the corresponding DRM sensors.

The same installation creates a private GAFF2/AM1-BCC environment containing
pinned AmberTools, ACPYPE, and Open Babel packages from conda-forge. It also
downloads every separately distributed force-field port listed in
`scripts/external_assets.json` and the V4 lipid archive (bundle revision 7, schema 4) from manifest-pinned
HTTPS locations, verifies their digests, installs the locked Python
environment, and populates the user cache. Git LFS, a GitHub token, and root
access are not required. Run `./install-local.sh --help` for command-line
overrides or `./install-local.sh --interactive` for prompts. One Task remains
strictly serial; safe computation inside its current step may use multiple
threads.

Select a compatible existing executable explicitly when desired:

```bash
./install-local.sh --gmx-bin /opt/gromacs/bin/gmx
```

Force a CPU-only managed GROMACS build even when CUDA is installed:

```bash
GMXBUILDER_GROMACS_FORCE_CPU=1 ./install-local.sh
```

### 2.3 Manual installation

#### 2.3.1 Install runtimes, software, and assets

```bash
python3 scripts/install_gromacs.py
python3 scripts/install_gaff_runtime.py
python3 scripts/install_external_assets.py
python3 scripts/fetch_prebuilt_assets.py
uv sync --frozen --no-dev
source .venv/bin/activate

gmxbuilder --version
gmxbuilder prebuilt-assets status
gmxbuilder prebuilt-assets install
```

#### 2.3.2 Configure runtime paths for the current shell

Add the managed GROMACS executable to the current shell when using the manual
sequence, or export its absolute path as `GMX_BIN`:

```bash
export GMX_BIN="$HOME/.local/share/gmxbuilder/runtime/gromacs-2026.3/bin/gmx"
export GMXBUILDER_GAFF_ENV="$HOME/.local/share/gmxbuilder/gaff-env"
```

The download bootstrap and asset installer verify the archive checksum,
strict-library schema, and
every included conformer-library entry before it writes the cache. A release
contains only the force-field/lipid combinations that passed the production
quality gates when it was built; other compatible combinations remain visibly
unavailable. Installation does not overwrite a newer existing cache.

### 2.4 Start and inspect the service

```bash
gmxbuilder serve
```

Open <http://127.0.0.1:7788/>. Resource limits can be selected explicitly:

```bash
gmxbuilder serve \
  --host 127.0.0.1 --port 7788 \
  --cpu-cores 24 --task-threads 8 \
  --max-builds 3 --gpu-count 1
```

`--task-threads` must divide `--cpu-cores`. Set `CUDA_VISIBLE_DEVICES` before
startup to expose a selected GPU subset or order. Use `--gpu-count 0` for a
CPU-only service.

Useful checks:

```bash
curl -fsS http://127.0.0.1:7788/health
systemctl --user status gmxbuilder.service
```

The default listener is `127.0.0.1:7788`. In `local` or `trusted-lan` mode,
a non-loopback listener without global authentication requires explicit
`--allow-unsafe-deployment`. Public hosting has two separate modes: `public`
requires global authentication, while `public-anonymous` requires managed
resource isolation. Both require a configured trusted TLS proxy and explicit
HTTPS origins. See Appendix A.

IPv4 and IPv6 wildcard listeners also require explicit opt-in. The server
refuses to start on these addresses without it.

```bash
gmxbuilder serve --host 0.0.0.0 --port 7788 --allow-unsafe-deployment
gmxbuilder serve --host 192.0.2.10 --allow-unsafe-deployment
GMXBUILDER_ALLOW_UNSAFE_DEPLOYMENT=1 \
  gmxbuilder serve --host 192.0.2.10
```

The installer enforces the same requirement and persists the choice in the
generated local-service runner:

```bash
./install-local.sh --bind-host 0.0.0.0 --allow-unsafe-deployment
./install-local.sh --bind-host 192.0.2.10 \
  --deployment-mode local --allow-unsafe-deployment
```

These listeners have no end-user login in `local` or `trusted-lan` mode. Keep
them behind a private-network firewall and never expose them directly to the
Internet. `GMXBUILDER_DEPLOYMENT_MODE=public` is not relaxed by the unsafe
opt-in: public mode still requires strong global authentication, HTTPS origins,
and a trusted TLS reverse proxy as specified in Appendix A. The separate
`public-anonymous` mode cannot use the unsafe opt-in to bypass resource isolation.

## 3. Web interface

### 3.1 Task ID and browser routes

After upload or task creation, save the displayed Task ID using the copy
button. Browser routes contain only the workflow and step, for example:

```text
/BilayerBuilder/Step3
/Solvator/Step2
```

The Task ID is not placed in the URL. Refreshing the same tab restores its saved
task and server checkpoints. A step URL without a saved task opens the workflow
at its first step; unsubmitted edits are not checkpoints. On another tab or
device, enter the saved Task ID on the home page to resume or retrieve a completed
package. Treat the Task ID as a private access capability.

Tasks expire according to the server retention policy. Task-private uploads,
including custom lipid parameters, expire with the Task.

### 3.2 Bilayer Builder

#### Step 1 — Input Structure

Upload PDB, mmCIF, or a supported gzip-compressed form. Review chains, retained
small molecules, alternate locations, missing heavy atoms, modified residues,
and warnings. Deselecting or renaming a component changes the saved input and
requires another Check.

#### Step 2 — Force Field

Select one coherent protein, membrane, ligand, and water-model combination.
The UI disables incompatible combinations and the server repeats the check.
Amber membranes prefer covered Lipid21 species; mixed Lipid21/GAFF2 models
require accepted guest conformers and their recorded host contract. Whole-GAFF2
is an explicit alternative. CHARMM systems use compatible CHARMM lipids and
CHARMM-family ligand parameters.

For GAFF2 ligands, confirm the integer net charge for the intended protonation
state. CHARMM ligands default to local chemical identification and complete
templates. Restricted experimental assignment requires explicit opt-in; matching
CGenFF MOL2 and STR import is also available. See the
[CHARMM-compatible ligand guide](charmm_compat/README.md).

#### Step 3 — Structure Processing

Compute protonation assignments at the selected pH, then review termini,
modifications and crosslinks. PROPKA estimates pKa values for the current
static structure. Check protonation at catalytic sites and near metals.
Unsupported modifications remain visible and block export.

#### Step 4 — Protein Orientation

During orientation, the membrane midplane stays at Z = 0 nm. A positive Z offset moves the protein toward +Z. The local PPM-like search uses continuous hydrophobic segments to guide depth when they agree on a membrane normal. Check both interfaces and inspect any loops inside the core.

Review the automatic orientation using the grey
membrane-interface planes and all extracellular, intracellular, and
transmembrane regions. Manual adjustments are saved by Check and used by the
next step.

Manual angles for new tasks start at zero relative to the automatic pose.
The sliders preview the membrane position before Check saves it. For
experimental TM-guided positioning, specify the residue ranges and directions,
select Optimize, review the interfaces, then select Check. Repeat optimization
after editing the ranges. Inspect flexible regions for overlaps after rigid
placement. Named roles use +Z for extracellular water and −Z for cytosol.
Choose the N-to-C direction per span. Extracellular and Cytosolic require
every selected backbone site to stay outside the core on the specified side.
Review endpoints and chain directions if the rigid search finds no pose.

Expand Chain topology to inspect continuous Cα or BB paths across both core
faces. An asterisk flags crossings where fewer than half the interior sites
belong to selected spans or automatically detected hydrophobic windows.
The depth check uses charged group centres of standard ionized residues or
charged Martini side-chain beads from the mapped topology. Sites closer to
the midplane than half the core half-thickness are marked deep. Review
hydration, local contacts and expected chain topology for these sites.

#### Step 5 — Membrane Builder

Choose upper and lower leaflet compositions and a starting count (64–5000).
Check computes one common XY box from the two leaflet APL targets, their own
protein footprints within the membrane, and the required protein XY padding.
It then fills each leaflet's available area separately. Actual upper and lower
counts can differ, even with equal compositions, and can exceed the starting
count. A result needing more than 5000 lipids in either leaflet is refused.

Before Check, counts are estimates. After Check, the page reports actual
upper/lower totals and species counts from the saved structure, also when a task
is resumed. Editing the inputs invalidates those results. The target areas
determine the starting lipid counts.
Every lipid must be supported by the selected backend and have a valid conformer.
Review leaflet orientation, headgroups facing solvent, tails facing the bilayer
core, packing around the protein, and the quality report.

#### Step 6 — Solvent & Box

Z padding describes the requested water thickness outside the membrane
interfaces. Equal thickness is the default. Select Set each side separately
to specify upper (+Z) and lower (−Z) distances from the outer lipid surfaces.
Each side requires at least 1 nm and must pass the clearance checks. The
maximum per side is 20 nm for atomistic systems and 8 nm for Martini.
Martini protein beads require 1.5 nm clearance from each Z face. For API
requests, replace the single padding field with both `padding_upper_nm`
and `padding_lower_nm`. The displayed minimum accounts for solute protrusion on both sides
and the clearance required by the force field. XY is inherited from the membrane. Check the box, water layers,
atom counts, and that the membrane does not cross a periodic boundary.

#### Step 7 — Ions

Choose ion species, concentration, neutralization, exclusion radius, and
placement method. Seeded uniform random replacement is the validated and
recommended default and replaces complete waters at their oxygen coordinates.
The experimental formal-charge ranking and dimensionless Metropolis methods
score initial ion sites and replace complete waters. Click Check Ion Counts,
then continue to Final Structure Review.

#### Step 8 — Final Structure Review

Inspect the saved protein, lipids, water, ions and periodic box in the final
Viewer. Component counts come from the checkpoint. Loading reports preparation,
download, parsing and drawing stages; confirmation stays disabled until the full
scene is drawn. Display omits hydrogens only; exported coordinates are unchanged.
Use component toggles to inspect the structure and Retry viewer after a loading error.
Confirm Simulation System binds your approval to this checkpoint. Rechecking an
upstream step requires another review. This separate review also applies to
Solvator, dry Pure Bilayer systems and both Martini 3 workflows.

#### Step 9 — Simulation Parameters and Build

Enable only the equilibration and production stages you want. Each stage owns
its temperature, coupling, cutoffs, restraints, output intervals, COM removal,
and duration. Hardware settings configure `run_md.sh`. Build packages the
confirmed coordinates.

For independent repeats, select 2–100 replicas. Independent equilibration
separates replicas during equilibration. Branching after shared equilibration
uses the same equilibrated structure for the start of each branch.

### 3.3 Pure Bilayer System

This workflow starts with force-field and lipid selection. It uses an
independent implementation of membrane, solvation, ions, and export. Clear
solvation to export a dry bilayer; the dry package intentionally omits
water, ions, MDP files, and `run_md.sh`.

### 3.4 Solvator

Solvator omits membrane construction and orientation. Box padding is measured
from the full retained solute in all directions and pressure coupling defaults
to isotropic.

Canonical linear DNA/RNA is displayed as polymer chains.
Select CHARMM36m or installed Amber14SB + OL24. Structure Processing uses native
GROMACS residue data for the selected force field to
construct hydrogens, 5′/3′ termini, polymer bonds, and exact charge. Modified,
circular, or broken nucleic-acid chains are blocked.
This operation replaces uploaded nucleic-acid coordinates with the
hydrogen-complete `pdb2gmx` output. Review every nucleic-acid chain in the Step
3 viewer before continuing.

### 3.5 Martini 3 Builders

Martini 3 uses two independent entries: **Martini 3 Bilayer Builder** and
**Martini 3 Solvent Builder**. There is no environment selector inside either
workflow. The bilayer workflow accepts an exact lipid count per leaflet,
symmetric/asymmetric compositions, optional standard protein mapping, an
independent PPM-like membrane-orientation Check, regular W water and ions. The
installed official PC/PE/PG/PS/SM/sterol topology set is filtered to molecules
that the pinned geometry builder can construct and the structural gates can
identify. The solvent workflow requires a standard protein. Ligands,
PTMs, glycans, nucleic acids, custom CG molecules, curved surfaces, and
backmapping trigger a validation error.

The periodic box is derived automatically from the positioned CG envelope,
solvent padding and, for bilayers, a conservative construction area plus the
explicit leaflet count. NPT equilibration relaxes the initial periodic area.
Simulation Parameters exposes separate minimization, optional NVT, optional
NPT, production, output/COM-removal, and execution-hardware controls; stages
remain strictly serial and retain Martini 3-compatible non-bonded defaults.

## 4. Command-line interface

### 4.1 Discover commands and capabilities

```bash
gmxbuilder --help
gmxbuilder build --help
gmxbuilder serve --help
gmxbuilder martini3-bilayer --help
gmxbuilder martini3-solvent --help
gmxbuilder info --pdb protein.pdb
gmxbuilder list-ff
gmxbuilder list-water
gmxbuilder list-lipids
gmxbuilder lipid-library status
```

### 4.2 YAML atomistic build

```yaml
system_name: membrane_system
output_dir: ./output
seed: 42

modules:
  input:
    pdb: ./protein.pdb
  forcefield:
    name: amber14sb
    lipid_ff: lipid21
    ligand_ff: none
    water_model: tip3p
  structure:
    pH: 7.0
    prepare_standard_termini: true
  orient:
    method: ppm
  membrane:
    lipid_type: POPC
    box_padding: 2.0
  solvation:
    box_padding: 2.0
  ions:
    cation: NA
    anion: CL
    concentration: 0.15
    neutralize: true
    ion_method: random
  topology: {}
  simparams:
    schema_version: 2
  export:
    write_mdp: true
    execution_hardware:
      mode: thread-mpi
      cpu_threads: 8
      mpi_ranks: 2
      use_gpu: true
      gpu_count: 1
      gpu_ids: [0]
      gmx_command: gmx
```

```bash
gmxbuilder build --config build.yaml
gmxbuilder build --config build.yaml --output ./another-output
```

Every selected lipid and retained molecule must be valid for the complete
force-field combination. CLI failures use non-zero exit status. Module-level configuration is validated;
legacy top-level pipeline extension keys may be ignored for compatibility. Use
the current schema when preparing your configuration.

For YAML/CLI builds, execution hardware belongs to
`export.execution_hardware`. It changes the generated launcher
and never changes the accepted molecular coordinates or MDP physics. HTTP Build
requests use the separate `modules.execution` object shown by the installed
OpenAPI schema.

### 4.3 Martini 3 example

```bash
gmxbuilder martini3-bilayer \
  --upper POPC:3 --upper CHOL:1 \
  --lower POPE:1 --lower POPG:1 \
  --lipids-per-leaflet 150 --padding 2 --salt 0.15 \
  --threads 8 --mpi-ranks 1 --gpu-ids 0 \
  --output ./martini-system
```

Use `--pdb protein.pdb` for a protein–bilayer system. For an aqueous system use
`gmxbuilder martini3-solvent --pdb protein.pdb ...`.

## 5. HTTP API

### 5.1 Discovery and error handling

Use the following paths on the running service. The examples use
`http://127.0.0.1:7788` for a default local installation. For a deployed
server, set API to the scheme, host and port in your browser without `/docs`.

- English manual `/docs`, Chinese manual `/docs?lang=zh-CN`
- HTTP API chapter `/docs#api`
- OpenAPI schema `/openapi.json`

Useful discovery endpoints:

```text
GET /health
GET /api/hardware
GET /api/task-types
GET /api/options
```

Clients must check both the HTTP status and the JSON body. `4xx` denotes
invalid input, unavailable capability, missing prerequisite, or expired Task;
`5xx` denotes a server-side failure. Do not continue after an error response.

### 5.1.1 Managed asynchronous operations

Expensive uploads, Check operations, viewer preparation and Build may first
return **202** with an `X-GMXBUILDER-Operation` header and an `operation_id` in
JSON. HTTP 202 indicates admission to the queue. Poll the operation until
`response_ready` is true, then retrieve the original response and check its
HTTP status before continuing. The browser performs this exchange automatically.

```bash
API=http://127.0.0.1:7788
curl -fsS "$API/api/operations/<operation-id>"
curl -sS "$API/api/operations/<operation-id>/result"
```

Apply this sequence to every request below. Obtain a Task ID from the completed
upload result, and submit subsequent steps serially. HTTP 410 means expired or
removed; 507 indicates unavailable storage. Managed installations retain tasks
for 24 hours from creation by default; waiting, refresh and download do not
extend that deadline. Save completed downloads. `GET /api/resource-policy`
reports the actual configuration and whether isolation is active.

A compatibility query returning `503` with `code: missing_compatibility_data`
means required force-field or checkpoint data is absent. Complete installation
and rerun the input Check before continuing; this response does not permit Build.

### 5.2 Minimal Solvator sequence

```bash
API=http://127.0.0.1:7788

curl -sS -X POST "$API/api/upload-pdb" \
  -F "file=@protein.pdb" \
  -F "task_type=solvator"

TASK_ID=<returned-task-id>

curl -sS -X POST "$API/api/step/$TASK_ID/input" \
  -H "Content-Type: application/json" -d '{"config":{}}'

curl -sS -X POST "$API/api/step/$TASK_ID/forcefield" \
  -H "Content-Type: application/json" \
  -d '{"config":{"name":"amber14sb","lipid_ff":"none","ligand_ff":"none","water_model":"tip3p"}}'

curl -sS -X POST "$API/api/step/$TASK_ID/structure" \
  -H "Content-Type: application/json" \
  -d '{"config":{"pH":7.0,"prepare_standard_termini":true}}'

curl -sS -X POST "$API/api/step/$TASK_ID/solvation" \
  -H "Content-Type: application/json" \
  -d '{"config":{"box_padding":2.0}}'

curl -sS -X POST "$API/api/step/$TASK_ID/ions" \
  -H "Content-Type: application/json" \
  -d '{"config":{"cation":"NA","anion":"CL","concentration":0.15,"neutralize":true,"ion_method":"random"}}'
```

Bilayer clients also execute `orient` and `membrane` before solvation. Inspect
saved checkpoints with `GET /api/steps/{task_id}`.

#### 5.2.1 Final structure confirmation

After the ion step succeeds, retrieve and inspect the complete final system.
The JSON contains displayed coordinates, components, box, `source_step` and
`revision`; the Web Final Structure Review can also display the checkpoint.
Confirm the revision returned by the preview you reviewed.

```bash
curl -fsS --compressed "$API/api/step/$TASK_ID/ions/viewer.json" -o final-system.json
# Inspect the final structure represented by final-system.json before confirming.
curl -sS -X POST "$API/api/task/$TASK_ID/final-review" \
  -H "Content-Type: application/json" \
  -d '{"source_step":"ions","revision":"<reviewed-revision>"}'
```

Use `membrane` for a dry pure bilayer, `cg_system` for Martini 3, and `ions` for
wet atomistic systems. An upstream change requires a new inspection and
confirmation; Build rejects an unconfirmed current checkpoint.

### 5.3 Build, queue, and download

```bash
curl -sS -X POST "$API/api/build" \
  -H "Content-Type: application/json" \
  -d '{
    "task_id":"'"$TASK_ID"'",
    "task_type":"solvator",
    "system_name":"solution_system",
    "modules":{
      "simparams":{"schema_version":2},
      "export":{"write_mdp":true}
    }
  }'

curl -sS "$API/api/build/$TASK_ID/queue-status"
```

After Build returns `started`, poll `queue-status`. Stop on `failed` and
inspect the error. Download only after `completed`. You can cross-check
`build_status` at `GET /api/task/{task_id}`.

```bash
curl -fL "$API/api/task/$TASK_ID/download" -o result.zip
```

Queue responses include position and an estimated start time. Save the Task ID
before leaving the page. `GET /api/tasks` is an administrator endpoint and
requires `X-Admin-Token`. It returns a JSON array. For large task stores, request
`?limit=100` (maximum 500), then pass the response's `X-Next-Offset` header
as `offset` on the next request. Stop when this header is absent. Expired or
incomplete tasks can leave a short or empty page. Pagination traverses the
live directory in name order, so concurrent additions or removals may shift offsets.

## 6. Output package and execution

### 6.1 Package layout

```text
README.txt
manifest.json
CITATIONS.json
run_md.sh                 # wet systems with the relevant stages enabled
structure/
  input.gro
  input.pdb               # omitted when PDB format limits are exceeded
  index.ndx
topology/
  topol.top
  forcefield/             # atomistic force-field database
  <molecule>.itp
mdp/
  mini.mdp
  equili_<n>.mdp
  production.mdp or production_<n>.mdp
```

`topology/topol.top` is the authoritative include list. Martini parameters and
protein ITPs use `topology/toppar/`. All workflows include `manifest.json` and
`CITATIONS.json`; molecule-specific files and index groups vary with the system.
Dry Pure Bilayer packages omit solvent, ions, MDP files and the run script.

The manifest records versions, input hashes, settings and output-file checksums.
The original upload is not redistributed: retain the original input, configuration
and matching parameter sources for reconstruction. Review the manifest before
simulation. See [1.0.50 release files](RELEASE.md) for software download contents.

During all-atom and Martini preflight, Build shows how many `grompp` checks
have passed out of the total. For all-atom exports, identical MDPs and those differing
only in numeric velocity or stochastic dynamics seeds share one check. Each build
checks up to four inputs at once within its CPU allocation. A failed check stops
the build and identifies the affected MDP.

### 6.2 Run the generated package

```bash
unzip result.zip -d simulation
cd simulation
chmod +x run_md.sh
./run_md.sh
```

Stages run in order within each replica. Several replicas can run in parallel
when resources permit. In an interactive terminal, review the progress display
and check whether to resume or restart when previous output is detected.

Read `README.txt` and inspect every `grompp` and `mdrun` message. Do not suppress
warnings without understanding their physical and topology implications.

`README.txt` records the build seed and the velocity seed. The builder derives
a positive `gen-seed` from the build seed and writes it to the MDP. Under the
same conditions, reuse the seed to reproduce the initial velocities.

Every generated MDP file is validated after any advanced overrides have been
applied.
The validation covers the integrator, the timestep against the constraint
scheme in force, cutoff ordering, the CHARMM force-switch requirements, and the
clearance between the solute and the periodic faces. A rejected protocol stops
the build before the first MDP is written.

## 7. Troubleshooting

### 7.1 A lipid is unavailable

The selected backend lacks either an exact topology or a conformer that passed
the quality gates. Use the alternative shown by the UI or select another
validated composition.

### 7.2 Bilayer orientation or packing looks wrong

Do not continue. Recheck protein orientation, leaflet assignment, conformer
identity, composition, and the Step 5 quality report.

### 7.3 Automatic protein orientation is implausible

Treat the automatic score as a starting point. Use manual adjustment, Check
again, and verify that the subsequent Viewer matches the saved orientation.

### 7.4 Water layers appear unequal

For membranes, padding is measured from the membrane interfaces. A protruding
protein can make the visible solvent shape asymmetric without redefining the
requested membrane-relative padding. Check numerical box and interface values.

### 7.5 Ions cluster or water is missing from the Viewer

Re-run Ion Check, verify the selected replacement method and exclusion radius,
and inspect the exact complete-system Viewer. Do not proceed if coordinates do
not match the reported counts.

### 7.6 ZIP lacks MDP files or `run_md.sh`

A dry bilayer intentionally omits them. For a solvated system, ensure that at
least one simulation stage and MDP export were enabled, then rebuild from the
confirmed checkpoint.

### 7.7 A Task cannot be resumed

Check the 32-character ID and the server retention period. Task-private custom
lipids cannot be moved to another Task.

### 7.8 A pH is refused, or a build warns about the termini

See section 1.3. Inside pH 3.50 to 8.00 the build proceeds and states the
populated fraction; outside it the build stops. Select free termini or supported
caps according to the experimental construct and modeling objective.

### 7.9 A water model is refused as expert-unvalidated

The installed non-default pairing lacks regression coverage.
Choose the default water
model, or set `allow_unvalidated_water_model: true` after establishing that the
combination is appropriate for the system. The decision is recorded in the
exported metadata either way.

### 7.10 A size limit is reported

Section 1.4 lists the bounds. The message names the value that exceeded its
limit. For an upload limit raised through the environment, note that a value
above the hard maximum is clamped to that maximum and the refusal appears in
the service log; the effective limit is therefore not always the requested one.

### 7.11 Automatic installation cannot build GROMACS

Confirm that CMake, a C++17 compiler, Python `venv`, sufficient disk space, and
network access are available. To bypass a local CUDA-toolchain problem, retry
with `GMXBUILDER_GROMACS_FORCE_CPU=1`. To use an administrator-provided
compatible build, pass its `gmx` executable with `--gmx-bin`. Do not point the
installer to GROMACS older than 2026.0, because the bundled Amber ff14SB port
requires the newer preprocessing behavior.

## 8. Getting help

```bash
gmxbuilder --help
gmxbuilder list-ff
gmxbuilder list-water
gmxbuilder list-lipids
gmxbuilder lipid-library status
curl -fsS http://127.0.0.1:7788/health
```

When reporting a problem, include the GMXBUILDER version, workflow step and
complete error text with a screenshot or log excerpt free of sensitive structure
data. Share a Task ID only privately with a trusted administrator; do not include
it in a public issue or screenshot.

## Appendix A. Deployment configuration

1. Use a non-root service account. The default installation listens on `127.0.0.1:7788`.
2. Unauthenticated non-loopback `local` / `trusted-lan` listeners require explicit unsafe opt-in and a protected private network.
3. Authenticated public hosting uses `GMXBUILDER_DEPLOYMENT_MODE=public` with strong Basic or Bearer credentials.
4. Anonymous public hosting uses `GMXBUILDER_DEPLOYMENT_MODE=public-anonymous`, requires managed storage and computation isolation, and keeps `GMXBUILDER_ALLOW_UNSAFE_DEPLOYMENT=0`.
5. Both public modes require explicit HTTPS `GMXBUILDER_CORS_ORIGINS` and exact `GMXBUILDER_TRUSTED_PROXIES`. The proxy must replace untrusted forwarding headers. Set `FORWARDED_ALLOW_IPS=` empty so the application can validate the actual socket peer.
6. Configure a separate strong `GMXBUILDER_ADMIN_TOKEN`. Keep Task IDs, operation IDs and credentials out of public logs.
7. Use `GET /health/ready` to check service and quota storage readiness. Use `GET /health/live` for process liveness.
8. Managed defaults are 16 GiB memory per operation, 2 GiB storage per task, 100 GiB total storage and 24 hours from task creation. Inspect `/api/resource-policy` for actual values.

See [anonymous resource setup](anonymous-resources.md) and
[Web readiness and recovery](WEB_RELIABILITY.md) for installation, migration and
maintenance. These Web operations do not start or authorize an offline lipid
simulation queue.
