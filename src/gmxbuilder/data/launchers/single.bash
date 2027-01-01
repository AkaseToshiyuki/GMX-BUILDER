single_run=1; first=1; last=1; slots=1; action=ask; status_only=0
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
while (($#)); do
    case $1 in
        --extend-stages|--extend-steps) extension_option "$1" "${2-}"; shift 2 ;;
        --resume|--restart)
            [[ $action == ask ]] || die "Choose one recovery action."
            action=${1#--}; shift ;;
        --status) status_only=1; shift ;;
        --help|-h)
            printf '%s\n' "Usage: ./run_md.sh [--status | --resume | --restart | --extend-stages N | --extend-steps N] [topology coordinates index]" \
                "Interactive terminals show live progress. Q stops the simulation." \
                "Build defaults: CPU_THREADS=$DEFAULT_CPU_THREADS MPI_RANKS=$DEFAULT_MPI_RANKS USE_GPU=$default_gpu GPU_COUNT=$DEFAULT_GPU_COUNT"
            exit 0 ;;
        --) shift; break ;;
        -*) die "Unknown option: $1" ;;
        *) break ;;
    esac
done
(($# <= 3)) || die "Expected at most topology, coordinates and index."
# Explicit relative arguments are relative to the caller, even outside the package.
TOP=${1:-$root/topology/topol.top}; GRO=${2:-$root/structure/input.gro}; NDX=${3:-$root/structure/index.ndx}
for input in TOP GRO NDX; do
    if [[ ${!input} != /* ]]; then printf -v "$input" '%s/%s' "$PWD" "${!input}"; fi
done
cd -- "$root"
if (( ${#stages[@]} == 0 )); then
    shopt -s nullglob
    files=(mdp/equili_*.mdp mdp/production*.mdp)
    stages=(mini); stage_files[mini]=mini.mdp
    if (( ${#files[@]} )); then
        while IFS= read -r f; do f=${f##*/}; stages+=("${f%.mdp}"); stage_files[${f%.mdp}]=$f; done < <(printf '%s\n' "${files[@]}" | sort -V)
    fi
fi
if ((status_only)); then monitor_init; screen=0; dashboard; exit 0; fi

GMX_BIN="${GMX_BIN:-${GMX:-$default_gmx}}"
gmx=$GMX_BIN
exec {package_fd}<"$root"
flock -xn "$package_fd" || die "Another launcher is already using this project."
monitor_init
MPI_MODE="${MPI_MODE:-$default_mode}"
MPI_LAUNCHER="${MPI_LAUNCHER:-$default_launcher}"
MPI_RANKS="${MPI_RANKS:-${NTMPI:-$DEFAULT_MPI_RANKS}}"
OMP_THREADS="${OMP_THREADS:-${NTOMP:-}}"
CPU_THREADS="${CPU_THREADS:-}"
requested_gpu_ids="${GPU_IDS-$default_selection}"
GPU_IDS="${GPU_IDS:-$default_ids}"
USE_GPU="${USE_GPU:-$default_gpu}"
if [[ $USE_GPU == 1 && $DEFAULT_GPU_COUNT == 0 ]]; then DEFAULT_GPU_COUNT=1; fi
GPU_COUNT="${GPU_COUNT:-$DEFAULT_GPU_COUNT}"
PIN="${PIN:-$default_pin}"

if ! positive "$MPI_RANKS"; then
    echo "MPI_RANKS must be a positive integer" >&2
    exit 2
fi
if [[ -n $OMP_THREADS ]] && ! positive "$OMP_THREADS"; then die "OMP_THREADS must be a positive integer."; fi
cpu_pool
if (( DEFAULT_CPU_THREADS > budget )); then
    DEFAULT_CPU_THREADS=$((budget / MPI_RANKS * MPI_RANKS))
fi
if [ -z "$CPU_THREADS" ]; then
    if [ -n "$OMP_THREADS" ]; then
        CPU_THREADS=$((MPI_RANKS * OMP_THREADS))
    else
        CPU_THREADS=$DEFAULT_CPU_THREADS
    fi
fi
if ! positive "$CPU_THREADS"; then
    echo "CPU_THREADS must be a positive integer" >&2
    exit 2
fi
if [ -z "$OMP_THREADS" ]; then
    if (( CPU_THREADS % MPI_RANKS != 0 )); then
        echo "MPI_RANKS must divide CPU_THREADS exactly" >&2
        exit 2
    fi
    OMP_THREADS=$((CPU_THREADS / MPI_RANKS))
fi
if ! [[ "$OMP_THREADS" =~ ^[1-9][0-9]*$ ]] ||
   (( MPI_RANKS * OMP_THREADS != CPU_THREADS )); then
    echo "CPU_THREADS must equal MPI_RANKS times OMP_THREADS" >&2
    exit 2
fi
if [[ "$MPI_MODE" != "thread-mpi" && "$MPI_MODE" != "external-mpi" ]]; then
    echo "MPI_MODE must be thread-mpi or external-mpi" >&2
    exit 2
fi
if [[ "$PIN" != "auto" && "$PIN" != "on" && "$PIN" != "off" ]]; then
    echo "PIN must be auto, on, or off" >&2
    exit 2
fi

(( CPU_THREADS <= budget )) || die "CPU_THREADS exceeds the allocation ($budget)."
MDRUN=("$GMX_BIN" mdrun -ntomp "$OMP_THREADS" -pin "$PIN")
if [ "$USE_GPU" = "1" ]; then
    if [[ $requested_gpu_ids != auto ]] && ! [[ "$GPU_IDS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "GPU_IDS must be a comma-separated list of logical IDs" >&2
        exit 2
    fi
    if ! [[ "$GPU_COUNT" =~ ^[1-9][0-9]*$ ]]; then
        echo "GPU_COUNT must be a positive integer when GPU execution is enabled" >&2
        exit 2
    fi
    IFS=',' read -r -a GPU_ID_ARRAY <<< "$GPU_IDS"
    if [[ $requested_gpu_ids != auto ]] && (( ${#GPU_ID_ARRAY[@]} != GPU_COUNT )); then
        echo "GPU_COUNT must equal the number of entries in GPU_IDS" >&2
        exit 2
    fi
    if (( MPI_RANKS < GPU_COUNT )); then
        echo "MPI_RANKS must be at least GPU_COUNT; one rank cannot drive multiple GPUs" >&2
        exit 2
    fi
    declare -A SEEN_GPU_IDS=()
    for GPU_ID in "${GPU_ID_ARRAY[@]}"; do
        if [[ -n "${SEEN_GPU_IDS[$GPU_ID]+x}" ]]; then
            echo "GPU_IDS must not contain duplicate IDs" >&2
            exit 2
        fi
        SEEN_GPU_IDS[$GPU_ID]=1
    done
    gmx=$GMX_BIN
    single_gpu "$requested_gpu_ids" "$GPU_COUNT"
    MDRUN+=(-nb gpu)
    if (( GPU_COUNT == 1 && ${#GPU_IDS} > 1 )); then GPU_IDS+=","; fi
    MDRUN+=(-gpu_id "$GPU_IDS")
elif [ "$USE_GPU" = "0" ]; then
    MDRUN+=(-nb cpu)
else
    echo "USE_GPU must be 0 or 1" >&2
    exit 2
fi

if [ "$MPI_MODE" = "thread-mpi" ]; then
    MDRUN+=(-ntmpi "$MPI_RANKS")
else
    if [[ $USE_GPU == 1 ]]; then
        bindings=()
        for var in CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
            if [[ -v $var ]]; then bindings+=("$var=${!var}"); fi
        done
        MDRUN=(env "${bindings[@]}" "${MDRUN[@]}")
    fi
    case "$MPI_LAUNCHER" in
        mpirun|mpiexec)
            MDRUN=("$MPI_LAUNCHER" -np "$MPI_RANKS" "${MDRUN[@]}")
            ;;
        srun)
            MDRUN=(srun -n "$MPI_RANKS" "${MDRUN[@]}")
            ;;
        *)
            echo "MPI_LAUNCHER must be mpirun, mpiexec, or srun" >&2
            exit 2
            ;;
    esac
fi

export OMP_NUM_THREADS="$OMP_THREADS"

gmx=$GMX_BIN; mode=$MPI_MODE; output_dir=$root; error_log=$root/launcher.log
command -v "$gmx" >/dev/null || die "GROMACS executable not found: $gmx"
stop_grace=${GMX_STOP_GRACE_SECONDS:-60}
positive "$stop_grace" || die "GMX_STOP_GRACE_SECONDS must be positive."
open_screen
check_extension_request
# Archive only recognized stage output. Keep input files, the launcher and unrelated files.
outputs=()
for stage in "${stages[@]}"; do
    part_files=()
    if [[ $stage == production_ext_* ]]; then part_files=("$stage".part[0-9]*.*); fi
    for file in "${part_files[@]}" "$stage".{tpr,gro,cpt,edr,log,xtc,trr,tng,xvg,done,building.tpr} "${stage}_prev.cpt" "${stage}_out.mdp" "$stage"_*.xvg; do
        [[ -f $file ]] || continue
        [[ ! $file -ef $TOP && ! $file -ef $GRO && ! $file -ef $NDX ]] || die "Input overlaps stage output: $file"
        outputs+=("$file")
    done
done
for file in .gmx-extensions .gmx-state .gmx-inputs.sha256 launcher.log; do
    if [[ -f $file ]]; then outputs+=("$file"); fi
done
if ((${#outputs[@]})) || [[ $action == extend ]]; then
    if [[ $action == ask ]] && ((screen)); then resume_choice || exit 130; fi
    if [[ $action == restart ]]; then
        printf -v archive 'run.previous-%(%Y%m%d-%H%M%S)T-%s' -1 "$BASHPID"
        mkdir -- "$archive"; mv -- "${outputs[@]}" "$archive/"
        monitor_init
        printf 'Previous results archived in %s\n' "$archive"
    fi
fi

# Bind newly created results to the scientific inputs. GROMACS validates checkpoint
# and append checksums when continuing an existing stage with its original TPR.
input_hash() {
    local stage file
    shopt -s nullglob dotglob
    for file in "$GRO" "$TOP" "$NDX"; do
        sha256sum < "$file" || return 1
    done
    for stage in "${stages[@]:0:base_count}"; do
        printf '%s\0' "$stage"
        sha256sum < "mdp/${stage_files[$stage]}" || return 1
    done
    hash_tree topology
}
digest=$(input_hash | sha256sum) || die "Cannot fingerprint simulation inputs."
if [[ -e .gmx-inputs.sha256 ]]; then
    [[ $(<.gmx-inputs.sha256) == "$digest" ]] || die "Inputs changed. Use --restart to archive the old results."
else
    printf '%s\n' "$digest" > ".gmx-inputs.$BASHPID"; mv -- ".gmx-inputs.$BASHPID" .gmx-inputs.sha256
fi
if [[ $action == extend ]]; then save_extension; fi
if ((!screen)); then
    printf 'Single simulation | %s CPU threads | %s MPI ranks | GPU enabled: %s\n' "$CPU_THREADS" "$MPI_RANKS" "$USE_GPU"
fi
run_single() {
    set +m
    local stage mdp coord=$GRO checkpoint= interrupted=0 cpu_label=$CPU_THREADS
    local device_label=-- device_vendor=- device_key=- device_minor=- i
    local -a args
    local later idx next
    trap 'interrupted=1' INT TERM HUP
    if [[ $USE_GPU == 1 ]]; then
        printf -v device_label '%s,' "${single_devices[@]}"
        device_label=${device_label%,}
        device_vendor=${vendor[${single_devices[0]}]}
        local -a keys=() minors=()
        for i in "${single_devices[@]}"; do
            keys+=("${physical[i]}")
            if [[ $device_vendor == amd ]]; then minors+=("${amd_render_minor[${physical[i]}]:--}")
            else minors+=(-); fi
        done
        printf -v device_key '%s,' "${keys[@]}"; device_key=${device_key%,}
        printf -v device_minor '%s,' "${minors[@]}"; device_minor=${device_minor%,}
    fi
    for idx in "${!stages[@]}"; do
        stage=${stages[idx]}
        (( !interrupted )) || exit 130
        if ((idx >= base_count)); then
            run_extension "$stage" "${stages[idx-1]}" "${MDRUN[@]}" || exit $?
            continue
        fi
        if ! stage_finished "$stage"; then
            for ((next=idx+1; next<${#stages[@]}; next++)); do
                later=${stages[next]}
                if [[ -f $later.tpr || -f $later.cpt || -f $later.done ]]; then
                    die "$stage is incomplete but $later has results. Use --restart to archive this run."
                fi
            done
            if [[ -e $stage.cpt && ! -f $stage.tpr ]]; then die "Cannot resume $stage without its original TPR."; fi
            if [[ ! -f $stage.tpr ]]; then
                mdp=mdp/${stage_files[$stage]}
                args=("$gmx" grompp -f "$mdp" -c "$coord" -p "$TOP" -o "$stage.building.tpr" -po "${stage}_out.mdp")
                if ((atomistic)); then args+=(-r "$GRO"); fi
                args+=(-n "$NDX" -maxwarn 0)
                if [[ -n $checkpoint ]]; then args+=(-t "$checkpoint"); fi
                stage_command Preparing "${args[@]}" || exit $?
                mv -- "$stage.building.tpr" "$stage.tpr"
            fi
            args=("${MDRUN[@]}" -deffnm "$stage")
            if [[ -f $stage.cpt ]]; then args+=(-cpi "$stage.cpt" -append); fi
            if ((!screen)); then printf 'Running %s (log: %s/%s.log)\n' "$stage" "$root" "$stage"; fi
            stage_command Running "${args[@]}" || exit $?
            finish_stage "$stage"
        fi
        coord=$stage.gro
        if [[ $stage != mini ]]; then checkpoint=$stage.cpt; fi
    done
}
run_schedule() {
    local rc=0
    pids=(); stop_requested=0
    trap worker_cleanup EXIT
    trap 'stop_requested=1' INT TERM HUP QUIT TSTP
    set -m; check_owner
    run_single & pids[0]=$!
    while kill -0 "${pids[0]}" 2>/dev/null; do check_owner; sleep 0.15; done
    check_owner
    wait "${pids[0]}" || rc=$?
    unset 'pids[0]'
    if ((rc)); then printf 'Single simulation failed. See %s\n' "$error_log" >&2; fi
    exit "$rc"
}
