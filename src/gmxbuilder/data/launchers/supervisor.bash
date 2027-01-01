# Linux process identity, including birth tick, prevents signalling recycled PIDs.
proc_identity() {
    local line; local -a fields
    { IFS= read -r line < "/proc/$1/stat"; } 2>/dev/null || return 1
    read -ra fields <<< "${line##*) }"
    [[ ${fields[0]} != Z && ${fields[0]} != X ]] || return 1
    birth=${fields[19]}; group=${fields[2]}
}
collect_children() {
    local pid=$1 birth group file children child
    proc_identity "$pid" || return 0
    [[ ! ${owned[$pid]+seen} ]] || return 0
    owned[$pid]=$birth
    if [[ ! ${groups[$group]+ours} ]]; then separate[$pid]=$birth; fi
    for file in "/proc/$pid"/task/*/children; do
        children=
        { IFS= read -r children < "$file"; } 2>/dev/null || :
        for child in $children; do collect_children "$child"; done
    done
}
signal_owned() {
    local sig=$1 pid birth group
    for pid in "${!groups[@]}"; do kill -s "$sig" -- "-$pid" 2>/dev/null || :; done
    for pid in "${!separate[@]}"; do
        if proc_identity "$pid" && [[ $birth == "${separate[$pid]}" ]]; then
            kill -s "$sig" "$pid" 2>/dev/null || :
        fi
    done
}
worker_cleanup() {
    local rc=$? pid birth group deadline escalated=0 living
    trap - EXIT; trap '' HUP INT TERM QUIT TSTP PIPE
    set +e
    local -A owned=() groups=() separate=()
    for pid in "${pids[@]}"; do groups[$pid]=1; done
    for pid in "${pids[@]}"; do collect_children "$pid"; done
    signal_owned TERM
    signal_owned CONT
    deadline=$((SECONDS+stop_grace))
    while ((${#owned[@]})); do
        living=0
        for pid in "${!owned[@]}"; do
            if proc_identity "$pid" && [[ $birth == "${owned[$pid]}" ]]; then living=1
            else unset 'owned[$pid]'; fi
        done
        ((living)) || break
        if ((SECONDS>=deadline && !escalated)); then
            printf 'Stop deadline reached. Forcing remaining workers to exit; use the last valid checkpoint.\n' >&2
            signal_owned KILL; escalated=1
        fi
        sleep 0.15
    done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || :; done
    exit "$rc"
}
check_owner() {
    local birth group
    if ((stop_requested)); then exit 130; fi
    if ((screen)); then
        if ! proc_identity "$ui_pid" || [[ $birth != "$ui_birth" ]]; then exit 130; fi
    fi
}
ui_cleanup() {
    local rc=$?
    trap - EXIT; trap '' HUP INT TERM QUIT TSTP PIPE
    set +e
    if [[ -n $scheduler ]]; then
        if ((screen)); then printf '\033[H\033[2KStopping simulations and waiting for workers to exit...\r\n'; fi
        kill -TERM "$scheduler" 2>/dev/null
        wait "$scheduler" 2>/dev/null
    fi
    close_screen
    if ((rc==130)); then printf 'Simulation stopped. Rerun ./run_md.sh to continue from saved checkpoints.\n'; fi
    exit "$rc"
}
if ((!screen)); then run_schedule; fi
ui_pid=$BASHPID; proc_identity "$ui_pid"; ui_birth=$birth
scheduler=; quit_ui=0
trap ui_cleanup EXIT
trap 'quit_ui=1' HUP INT TERM QUIT TSTP
# Give the supervisor its own process group, separate from terminal keyboard signals.
set -m
run_schedule & scheduler=$!
if [[ ${single_run:-0} != 1 ]]; then close_other_slot_fds -1; fi
while kill -0 "$scheduler" 2>/dev/null; do
    (( !quit_ui )) || exit 130
    if ((SECONDS!=last_draw)); then dashboard; last_draw=$SECONDS; fi
    key=; read_rc=0
    IFS= read -rsn1 -t 0.15 key || read_rc=$?
    ((read_rc!=1)) || exit 130
    case $key in
        q|Q|$'\004') exit 130 ;;
        $'\033')
            rest=; IFS= read -rsn2 -t 0.12 rest || :
            case $rest in '[A') page=$((page-1)); last_draw=-1 ;; '[B') page=$((page+1)); last_draw=-1 ;; '') exit 130 ;; esac ;;
        $'\t') if [[ $monitor_view == progress ]]; then monitor_view=hardware; else monitor_view=progress; fi
            page=0; last_draw=-1 ;;
        j|J) page=$((page+1)); last_draw=-1 ;;
        k|K) page=$((page-1)); last_draw=-1 ;;
    esac
done
rc=0; wait "$scheduler" || rc=$?; scheduler=
(( !quit_ui )) || exit 130
close_screen
if ((rc==0)); then printf 'Simulation completed. Outputs are in %s/.\n' "${output_dir:-$root/runs}"
elif ((rc!=130)); then printf 'Simulation stopped with errors. See %s.\n' "${error_log:-runs/*/launcher.log}" >&2; fi
exit "$rc"
