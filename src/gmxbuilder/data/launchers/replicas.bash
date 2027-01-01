usage() {
    cat <<'HELP'
Usage: ./run_md.sh [--jobs N] [--replica N] [--dry-run | --status] [--resume | --restart]
  --jobs N       Maximum simultaneous replicas; prompts in a terminal.
  --replica N    Run or resume just this replica (numbered from 1).
  --status       Read saved progress without starting jobs or reserving devices.
  --resume       Continue from saved checkpoints (default in batch).
  --extend-stages N  Add N segments of the last production length to every replica.
  --extend-steps N   Add one segment of N steps to every replica.
  --restart      Archive previous results and start over.
  --dry-run      Show the compute-node allocation without starting GROMACS stages.
Batch default: use all slots that fit the replicas, CPU budget and idle GPUs.
CPU_THREADS is the total per replica, divided evenly among MPI_RANKS.
USE_GPU=0|1, GPU_IDS (logical IDs), GMX_BIN, MPI_MODE, MPI_LAUNCHER and PIN
override build defaults. Linux, Bash 4.4+, coreutils, awk and util-linux are required.
HELP
}
jobs=; first=1; last=${#seeds[@]}; preview=0; status_only=0; only=0; action=ask
while (($#)); do
    case $1 in
        --extend-stages|--extend-steps) extension_option "$1" "${2-}"; shift 2 ;;
        --jobs|--replica)
            positive "${2-}" || die "$1 requires a positive integer."
            if [[ $1 == --jobs ]]; then jobs=$2
            else only=1; first=$2; last=$2; (( first <= ${#seeds[@]} )) || die "Replica outside this package."; fi
            shift 2 ;;
        --status) status_only=1; shift ;;
        --resume|--restart)
            [[ $action == ask ]] || die "Choose one recovery action."
            if [[ $1 == --resume ]]; then action=continue; else action=restart; fi
            shift ;;
        --dry-run) preview=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) die "Unknown option: $1" ;;
    esac
done
(( BASH_VERSINFO[0] > 4 || (BASH_VERSINFO[0] == 4 && BASH_VERSINFO[1] >= 4) )) || die "Requires Bash 4.4+."
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
shared=$root/runs/shared-em
if ((branch_index > 1)); then shared=$root/runs/shared-equilibration; fi
if ((status_only)); then
    monitor_init; screen=0; dashboard; exit 0
fi
gmx=${GMX_BIN:-${GMX:-$default_gmx}}
if [[ $gmx == */* ]]; then gmx=$(realpath -- "$gmx"); fi
screen=0
if ((!preview)); then
    command -v "$gmx" >/dev/null || die "GROMACS executable not found: $gmx"
    command -v taskset >/dev/null && command -v flock >/dev/null || die "Linux taskset and flock are required."
    exec {package_fd}<"$root"
    flock -sn "$package_fd" || die "Another launcher is archiving this project."
    monitor_init
fi
mode=${MPI_MODE:-$default_mode}; launcher=${MPI_LAUNCHER:-$default_launcher}; pin=${PIN:-$default_pin}
ranks=${MPI_RANKS:-$default_ranks}; gpu=${USE_GPU:-$default_gpu}
positive "$ranks" || die "MPI_RANKS must be a positive integer."
[[ $mode == thread-mpi || $mode == external-mpi ]] || die "Invalid MPI_MODE."
[[ $launcher == mpirun || $launcher == mpiexec || $launcher == srun ]] || die "Invalid MPI_LAUNCHER."
[[ $pin == auto || $pin == on || $pin == off ]] || die "Invalid PIN."
[[ $gpu == 1 || $gpu == 0 ]] || die "USE_GPU must be 0 or 1."
cpu_pool
default_threads=$((default_threads < budget ? default_threads : budget))
threads=${CPU_THREADS-$((default_threads / ranks * ranks))}
positive "$threads" && (( threads <= budget && threads % ranks == 0 )) ||
    die "CPU_THREADS must fit the allocation ($budget) and be divisible by MPI_RANKS ($ranks)."
export OMP_NUM_THREADS=$((threads / ranks))
capacity=$((budget / threads))
if ((gpu)); then
    gpu_pool
    if (( capacity > ${#available[@]} )); then capacity=${#available[@]}; fi
fi
if ((!preview)); then
    open_screen
    check_extension_request
fi
count=$((last-first+1))
suggested=$((capacity < count ? capacity : count))
if ((!screen)); then
    if ((gpu)); then
        printf 'Available GPUs (logical ID, device):\n'
        for i in "${available[@]}"; do printf '  %s  %s %s\n' "$i" "${vendor[i]}" "${physical[i]}"; done
    fi
    printf '%s allocatable CPU threads; %s per replica (%s ranks x %s). %s replica(s).\n' "$budget" "$threads" "$ranks" "$OMP_NUM_THREADS" "$count"
fi
if [[ -z $jobs && -t 0 && $preview == 0 ]]; then
    if ((screen)); then parallel_choice || exit 130
    else
        while true; do
            read -r -p "How many replicas in parallel (1-$suggested) [$suggested]? " jobs || die "Use --jobs N in batch."
            jobs=${jobs:-$suggested}
            if positive "$jobs" && (( jobs <= suggested )); then break; fi
            printf 'Enter an integer from 1 to %s.\n' "$suggested" >&2
        done
    fi
    if ((gpu)); then
        gpu_pool
        if (( capacity > ${#available[@]} )); then capacity=${#available[@]}; fi
    fi
fi
jobs=${jobs:-$suggested}
(( jobs <= capacity )) || die "--jobs $jobs exceeds the resource limit ($capacity)."
slots=$((jobs < count ? jobs : count))
masks=(); assigned=(); slot_fds=()
claim_devices() {
    local limit=$1 i fd
    for i in "${available[@]}"; do
        if (( ! preview )); then
            exec {fd}>>"$lockdir/${vendor[i]}-${physical[i]}"
            if ! flock -n "$fd"; then exec {fd}>&-; continue; fi
            slot_fds+=("$fd")
        fi
        assigned+=("$i")
        if (( ${#assigned[@]} >= limit )); then break; fi
    done
}
if ((gpu)); then
    initial_slots=$slots
    if ((branch_index > 1 && !preview)); then initial_slots=1; fi
    claim_devices "$initial_slots"
    (( ${#assigned[@]} == initial_slots )) || die "GPU availability changed. Rerun to select concurrency."
fi
for ((slot=0; slot<slots; slot++)); do
    chunk=("${cpus[@]:slot*threads:threads}"); masks+=("$(IFS=,; echo "${chunk[*]}")")
    target=CPU
    if ((gpu)); then
        if [[ ${assigned[slot]+set} ]]; then i=${assigned[slot]}; target="GPU $i (${vendor[i]} ${physical[i]})"
        else target="GPU at production start"; fi
    fi
    if ((!screen)); then printf 'Slot %s: %s; CPU IDs %s\n' "$((slot+1))" "$target" "${masks[slot]}"; fi
done
(( ! preview )) || exit 0

verify_inputs() {
    local digest old
    digest=$(cd "$root"; shopt -s nullglob dotglob
        { printf %s "$stamp_header"; hash_tree mdp structure/index.ndx structure/input.gro topology; } | sha256sum)
    digest=${digest%% *}
    if [[ -f inputs.sha256 ]]; then
        old=$(<inputs.sha256); [[ $old == "$digest" ]] || die "Package inputs changed. Move runs/ aside before starting a new run."
    else printf %s "$digest" > inputs.sha256.tmp; mv -- inputs.sha256.tmp inputs.sha256; fi
}
prepare_history
if [[ $shared == */shared-equilibration && -d $root/runs/shared-em ||
      $shared == */shared-em && -d $root/runs/shared-equilibration ]]; then
    die "Saved runs use another equilibration mode. Archive the full run with --restart."
fi
if [[ $action == extend ]]; then
    (cd "$shared" && verify_inputs)
    save_extension
fi
# Keep subsequent stochastic stages independent, using the original 64-bit SHA-256 seed rule.
effective_mdp() {
    local mdp=$1 velocity=$2 stage=$3 base hex seed
    base=$(awk -F'[=;]' 'tolower($1) ~ /^[[:space:]]*ld[-_]seed[[:space:]]*$/ {
        gsub(/^[[:space:]]+|[[:space:]]+$/, "", $2); print $2; exit}' "$mdp")
    hex=$(printf %s "GMXBUILDER.stochastic.v1/$velocity/$stage/${base:--1}" | sha256sum)
    seed=$(( (16#${hex:0:8} * 2 + 16#${hex:8:8}) % 2147483647 + 1 ))
    awk -v seed="$seed" '
        tolower($0) ~ /^[[:space:]]*ld[-_]seed[[:space:]]*=/ {print ""; next}
        {print} END{print "ld-seed = " seed}' "$mdp" > "$stage.mdp.tmp"
    mv -- "$stage.mdp.tmp" "$stage.mdp"
}
stage_run() {
    local stage=$1 mdp=$2 coord=$3 checkpoint=$4 ref=$5 generated=0
    local -a args=() topology=(-p "$root/topology/topol.top" -n "$root/structure/index.ndx" -maxwarn 0)
    (( !interrupted )) || exit 130
    if stage_finished "$stage"; then return 0; fi
    if [[ -e $stage.cpt && ! -f $stage.tpr ]]; then
        die "Cannot resume $stage: original TPR is missing."
    fi
    if [[ ! -e $stage.tpr ]]; then
        if ((ref)); then topology+=(-r "$root/structure/input.gro"); fi
        local initial_mdp=${mdp%/*}/initial-velocities.mdp
        if ((branch_index > 1)) && [[ $mdp == "$root"/mdp/replicas/* && -f $initial_mdp ]]; then
            generated=1
            stage_command Preparing taskset -c "$mask" env GMX_MAXBACKUP=-1 "$gmx" grompp -f "$initial_mdp" -c "$coord" \
                "${topology[@]}" -o initial-velocities.tpr -po initial-velocities_out.mdp
            stage_command Preparing taskset -c "$mask" env GMX_MAXBACKUP=-1 "$gmx" editconf -f initial-velocities.tpr -o initial-velocities.g96
            coord=$PWD/initial-velocities.g96
        fi
        args=("$gmx" grompp -f "$mdp" -c "$coord" "${topology[@]}" -o "$stage.building.tpr" -po "${stage}_out.mdp")
        if [[ -n $checkpoint ]]; then args+=(-t "$checkpoint"); fi
        stage_command Preparing taskset -c "$mask" "${args[@]}"
        mv -- "$stage.building.tpr" "$stage.tpr"
        if ((generated)); then rm -f -- initial-velocities.tpr initial-velocities.g96; fi
    fi
    args=("${mdrun[@]}" -deffnm "$stage")
    if [[ -f $stage.cpt ]]; then args+=(-cpi "$PWD/$stage.cpt" -append); fi
    stage_command Running "${args[@]}"
    finish_stage "$stage"
}
# Close only this process's descriptor. The lock lasts until the last owner
# of that slot (including any remaining solver child) closes its own copy.
close_slot_fd() {
    local slot=$1 descriptor=${slot_fds[$1]-}
    if [[ -n $descriptor ]]; then
        exec {descriptor}>&-
        unset 'slot_fds[slot]'
    fi
}
close_other_slot_fds() {
    local index
    for index in "${!slot_fds[@]}"; do
        if [[ $index != "$1" ]]; then close_slot_fd "$index"; fi
    done
}
run_work() {
    close_other_slot_fds "$1"
    set +m
    local interrupted=0
    trap 'interrupted=1' INT TERM HUP
    local slot=$1 number=$2 mask=${masks[$1]} work name index stage mdp coord checkpoint ref var
    local device_label=${assigned[$1]:--} cpu_label=$threads
    local device_vendor=- device_key=- device_minor=-
    local -a offload=(-nb cpu) bindings=() mdrun
    if ((gpu)); then
        device_vendor=${vendor[device_label]}; device_key=${physical[device_label]}
        if [[ $device_vendor == amd ]]; then device_minor=${amd_render_minor[$device_key]:--}; fi
        bind_devices "${assigned[slot]}"
        offload=(-nb gpu -gpu_id 0)
    else
        export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES=
    fi
    # Apply masks inside each MPI rank as step launchers can replace the inherited environment.
    for var in CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
        if [[ -v $var ]]; then bindings+=("$var=${!var}"); fi
    done
    mdrun=(taskset -c "$mask" env "${bindings[@]}" "$gmx" mdrun -ntomp "$OMP_NUM_THREADS" -pin "$pin" "${offload[@]}")
    if [[ $mode == thread-mpi ]]; then mdrun+=(-ntmpi "$ranks")
    elif [[ $launcher == srun ]]; then
        mdrun=(srun --overlap --cpu-bind=none -N1 -w "${SLURMD_NODENAME:-${HOSTNAME%%.*}}" -n "$ranks" "${mdrun[@]}")
    else
        mdrun=(taskset -c "$mask" "$launcher" -np "$ranks" "${mdrun[@]}")
    fi
    if ((number == 0)); then work=$shared
    else printf -v name 'replica-%03d' "$number"; work=$root/runs/$name; fi
    mkdir -p -- "$work"; cd -- "$work"; exec 9>>.lock; flock -x 9
    if ((screen)); then exec 2>>launcher.log; fi
    local start stop
    if ((number == 0)); then
        verify_inputs
        stage_run mini "$root/mdp/mini.mdp" "$root/structure/input.gro" "" "$atomistic"
        start=1; stop=$branch_index; coord=$work/mini.gro
    else
        if ((!screen)); then printf 'Starting %s on slot %s\n' "$name" "$((slot+1))"; fi
        start=$branch_index; stop=${#stages[@]}
        coord=$shared/${stages[branch_index-1]}.gro
    fi
    checkpoint=
    for ((index=start; index<stop; index++)); do
        stage=${stages[index]}
        if ((index >= base_count)); then
            run_extension "$stage" "${stages[index-1]}" "${mdrun[@]}" || exit $?
            continue
        fi
        mdp=$root/mdp/$stage.mdp
        if ((number > 0)); then
            if ((index == branch_index)); then mdp=$root/mdp/replicas/$name/$stage.mdp
            else effective_mdp "$mdp" "${seeds[number-1]}" "$stage"; mdp=$work/$stage.mdp; fi
        fi
        stage_run "$stage" "$mdp" "$coord" "$checkpoint" "$atomistic"
        coord=$work/$stage.gro; checkpoint=$work/$stage.cpt
    done
    if ((number == 0 && branch_index > 1)); then
        local digest origin=$root/runs/branch-origin.sha256
        digest=$(sha256sum -- "$coord"); digest=${digest%% *}
        if [[ -f $origin ]]; then
            [[ $(<"$origin") == "$digest" ]] || die "Shared branch coordinates changed. Use --restart for a new full run."
        else
            printf '%s\n' "$digest" > "$origin.tmp"; mv -- "$origin.tmp" "$origin"
        fi
    fi
}


# The scheduler owns its worker groups. It also checks the UI parent independently,
# so losing the terminal or killing the UI cannot detach simulations.
stop_grace=${GMX_STOP_GRACE_SECONDS:-60}
positive "$stop_grace" || die "GMX_STOP_GRACE_SECONDS must be a positive integer."

run_schedule() {
    local slot next pid rc
    pids=(); numbers=(); failed=0; stop_requested=0
    trap worker_cleanup EXIT
    # Defer signals through the fork / PID registration pair.
    trap 'stop_requested=1' INT TERM HUP QUIT TSTP
    set -m
    check_owner
    run_work 0 0 & pids[0]=$!
    while kill -0 "${pids[0]}" 2>/dev/null; do check_owner; sleep 0.15; done
    check_owner
    wait "${pids[0]}" || die "Shared preparation failed. See $shared/launcher.log."
    unset 'pids[0]'
    if ((gpu && branch_index > 1 && slots > 1)); then
        # Keep the preparation GPU. Acquire other idle cards only when production can start.
        local key=${physical[assigned[0]]} held= i
        gpu_pool allow_empty
        for i in "${!physical[@]}"; do
            if [[ ${physical[i]} == "$key" ]]; then held=$i; break; fi
        done
        [[ -n $held ]] || die "The shared-stage GPU is no longer visible."
        assigned[0]=$held
        claim_devices "$slots"
        slots=${#assigned[@]}
        if ((!screen)); then printf 'Production slots available: %d\n' "$slots"; fi
    fi
    next=$first
    while ((next<=last || ${#pids[@]})); do
        for ((slot=0;slot<slots;slot++)); do
            check_owner
            if [[ ${pids[slot]+set} ]]; then
                if kill -0 "${pids[slot]}" 2>/dev/null; then continue; fi
                if ! wait "${pids[slot]}"; then
                    printf 'Replica %d failed; see its launcher.log.\n' "${numbers[slot]}" >&2; failed=1
                fi
                unset 'pids[slot]'
            fi
            if ((next<=last)); then
                numbers[slot]=$next
                run_work "$slot" "$next" & pids[slot]=$!
                next=$((next+1))
            else
                close_slot_fd "$slot"
            fi
        done
        if ((${#pids[@]})); then sleep 0.15; fi
    done
    exit "$failed"
}
