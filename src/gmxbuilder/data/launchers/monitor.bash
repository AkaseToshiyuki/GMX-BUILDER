# Runtime monitor for independent replica packages. The exporter embeds these functions in run_md.sh.
# All persistent records are tab-separated data, never sourced as shell code.
monitor_init() {
    screen=0; page=0; monitor_view=progress; prev_idle=0; prev_total=0; last_draw=-1
    if [[ -t 0 && -t 1 && ${TERM:-dumb} != dumb ]]; then screen=1; fi
    clock_ticks=0
    if ((screen)) && command -v getconf >/dev/null; then clock_ticks=$(getconf CLK_TCK) || clock_ticks=0; fi
    run_host=${HOSTNAME:-localhost}
    read -r boot_id < /proc/sys/kernel/random/boot_id
    declare -gA targets=() origins=() timesteps=() future_steps=() samples=() identities=() task_cpu_samples=()
    declare -gA gpu_load=() gpu_temp=()
    last_nvidia_sample=-5
    local stage i mdp total=0
    base_count=${base_count:-${#stages[@]}}
    stages=("${stages[@]:0:base_count}")
    for stage in "${stages[@]}"; do
        mdp=$stage.mdp
        if [[ ${single_run:-0} == 1 ]]; then mdp=${stage_files[$stage]}; fi
        read -r 'origins[$stage]' 'targets[$stage]' 'timesteps[$stage]' < <(
            awk 'BEGIN{s=0;n=-1;d=0} {sub(/;.*/,""); split($0,a,"="); k=tolower(a[1]);gsub(/[[:space:]]/,"",k)
                 if(k=="nsteps")n=a[2]+0; if(k=="dt")d=a[2]+0; if(k=="init-step"||k=="init_step")s=a[2]+0}
                 END{printf "%.0f %.0f %.12g\n",s,n,d}' "$root/mdp/$mdp")
    done
    load_extensions
    for ((i=${#stages[@]}-1; i>=0; i--)); do
        stage=${stages[i]}
        future_steps[$stage]=$total
        if (( targets[$stage] < 0 || total < 0 )); then total=-1
        else total=$((total + targets[$stage])); fi
    done
}
process_counters() {
    local line parts
    [[ $1 =~ ^[1-9][0-9]*$ ]] && { read -r line < "/proc/$1/stat"; } 2>/dev/null || return 1
    parts=${line##*) }; read -ra parts <<< "$parts"
    printf '%s %s\n' "${parts[19]}" "$((parts[11]+parts[12]))"
}
state_event() {
    local phase=$1 pid=${2:-0} stamp
    stamp=$(process_counters "$pid") || stamp=0
    stamp=${stamp%% *}
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$phase" "$pid" "$stamp" "$boot_id" "$run_host" \
        "$stage" "${device_label:--}" "${cpu_label:--}" "$device_vendor" "$device_key" "$device_minor" > ".gmx-state.$BASHPID"
    mv -f -- ".gmx-state.$BASHPID" .gmx-state
}
stage_command() {
    local phase=$1 pid rc; shift
    (( !interrupted )) || exit 130
    "$@" >> launcher.log 2>&1 & pid=$!
    state_event "$phase" "$pid"
    rc=0; wait "$pid" || rc=$?
    if ((interrupted)); then
        # mdrun handles TERM at a safe point. Keep the work lock until it exits.
        wait "$pid" 2>/dev/null || :
        state_event Paused
        exit 130
    fi
    if ((rc)); then state_event Failed; fi
    return "$rc"
}
checkpoint_step() {
    # dump prints the step before the large state arrays. Closing its pipe here is intentional.
    (set +o pipefail; "$gmx" dump -cp "$1" 2>/dev/null |
        awk '$1=="step" && $2=="=" && $3~/^[0-9]+$/ {print $3;exit}')
}
completed_dynamics() {
    local stage=$1 step stage_path
    stage_output "$stage" gro
    [[ -f $stage_path && -f $stage.cpt ]] || return 1
    (( targets[$stage] >= 0 )) || return 0
    step=$(checkpoint_step "$stage.cpt")
    [[ $step =~ ^[0-9]+$ ]] || die "Cannot verify checkpoint $PWD/$stage.cpt; see launcher.log."
    if [[ $stage == production_ext_* ]] && ((step > origins[$stage] + targets[$stage])); then
        die "Checkpoint for $stage exceeds the saved extension target."
    fi
    (( step >= origins[$stage] + targets[$stage] ))
}
# The exit code alone cannot distinguish convergence from an early EM stop.
# Inspect the last run only. Historical .done files are never evidence of Fmax.
em_converged() {
    local mdp="$root/mdp/mini.mdp"
    if [[ ${single_run:-0} == 1 ]]; then mdp="$root/mdp/${stage_files[mini]}"; fi
    [[ -s mini.log && -f mini.gro && -r $mdp ]] || return 1
    LC_ALL=C awk -v explain="${1:-0}" '
        function numeric(x) { return x ~ /^[+]?[0-9]*[.]?[0-9]+([Ee][+-]?[0-9]+)?$/ && x+0 < 1e300 }
        FILENAME==ARGV[1] {
            sub(/;.*/, ""); gsub(/[ \t\r]/, "")
            if (tolower($0) ~ /^emtol=/) {split($0,a,"="); tol=a[2]}
            next
        }
        /Starting mdrun|Log file opened/ { ok=done=got=0; reason="incomplete run" }
        /^[ \t]*emtol[ \t]*=/ {ok=done=got=0; compiled=$3}
        /converged to Fmax[ \t]+</ {
            ok=1; got=done=0; reason="missing or invalid final force, tolerance or completion record"
            sub(/^.*Fmax[ \t]+<[ \t]+/,""); limit=$1
        }
        /did not converge/ {ok=0;reason="Fmax target not reached"}
        /machine precision/ {ok=0;reason="stopped at machine precision"}
        /Fatal error|received the TERM signal/ {ok=0;reason="failed or interrupted run"}
        /^[ \t]*Maximum force[ \t]*=/ {
            sub(/^.*=[ \t]*/,""); force=$1; got=ok; done=0
        }
        /Finished mdrun/ {done=got}
        END {
            if (done && ok && numeric(tol) && numeric(limit) && numeric(force) &&
                tol+0>0 && limit+0>0 && force+0<tol+0 && force+0<limit+0 &&
                (compiled=="" || (numeric(compiled) && force+0<compiled+0))) exit 0
            if (explain) print "EM check: " (reason ? reason : "no convergence record") > "/dev/stderr"
            exit 1
        }
    ' "$mdp" mini.log
}
require_em() {
    if ! em_converged 1; then
        state_event Failed
        die "Minimization convergence not verified. Inspect $PWD/mini.log (termination, Fmax and emtol). Results preserved. Review the structure before restarting."
    fi
}
stage_finished() {
    local stage=$1 later after=0 stage_path
    stage_output "$stage" gro
    if [[ -f $stage.done ]]; then
        [[ -f $stage_path && ( $stage == mini || -f $stage.cpt ) ]] || die "Missing completed outputs: $PWD/$stage"
        if [[ $stage == mini ]]; then require_em; return 0; fi
        if completed_dynamics "$stage"; then return 0; fi
        # An older launcher could mark a clean, early mdrun exit as finished.
        for later in "${stages[@]}"; do
            if ((after)) && [[ -f $later.tpr || -f $later.cpt || -f $later.done ]]; then
                die "$stage ended early and $later already has results. Preserve the old run and use --restart to start a consistent trajectory."
            fi
            if [[ $later == "$stage" ]]; then after=1; fi
        done
        rm -f -- "$stage.done"
    elif [[ $stage != mini && -f $stage.tpr ]] && completed_dynamics "$stage"; then
        touch -- "$stage.done"; return 0
    elif [[ $stage == mini && -f mini.tpr && -f mini.gro ]]; then
        require_em
        touch -- mini.done; return 0
    fi
    return 1
}
finish_stage() {
    local stage=$1 stage_path
    stage_output "$stage" gro
    if [[ ! -f $stage_path || ( $stage != mini && ! -f $stage.cpt ) ]]; then
        state_event Failed; die "Missing stage outputs: $PWD/$stage"
    fi
    if [[ $stage == mini ]]; then require_em; fi
    if [[ $stage != mini ]] && ! completed_dynamics "$stage"; then
        state_event Paused; die "$stage stopped before its target; rerun to continue from its checkpoint."
    fi
    touch -- "$stage.done"; state_event Done
}
term_size() {
    local size
    size=$(stty size < /dev/tty 2>/dev/null) || size="24 100"
    read -r height width <<< "$size"
    (( height >= 1 && width >= 1 )) || { height=24; width=100; }
}
open_screen() {
    ((screen)) || return 0
    screen_owner=$BASHPID
    printf '\033[?1049h\033[?25l\033[2J\033[H'
    trap close_screen EXIT
}
parallel_choice() {
    local key rest typed= value=$suggested message= devices='CPU only' y x
    if ((gpu)); then
        if ((${#available[@]}<=8)); then devices="Idle GPU IDs: ${available[*]}"
        else devices="Idle GPUs: ${#available[@]}"; fi
    fi
    while true; do
        term_size; y=$((height/2-5)); x=$(((width-60)/2))
        ((y>0)) || y=1; ((x>0)) || x=1
        printf '\033[2J\033[%d;%dH\033[1;36mGMXBUILDER   /   RUN SETUP\033[0m' "$y" "$x"
        printf '\033[%d;%dH%s replicas   |   %s CPU threads   |   %s per replica' "$((y+2))" "$x" "$count" "$budget" "$threads"
        printf '\033[%d;%dH%s' "$((y+3))" "$x" "$devices"
        printf '\033[%d;%dHParallel replicas (1-%s)' "$((y+5))" "$x" "$suggested"
        printf '\033[%d;%dH\033[30;46m  <  %s  >  \033[0m' "$((y+6))" "$x" "${typed:-$value}"
        printf '\033[%d;%dH\033[33m%s\033[0m' "$((y+7))" "$x" "$message"
        printf '\033[%d;%dHArrows or digits   Enter confirms   Q cancels' "$((y+8))" "$x"
        IFS= read -rsn1 key || return 1
        case $key in
            q|Q|$'\004') return 1 ;;
            '') jobs=${typed:-$value}
                if positive "$jobs" && ((jobs<=suggested)); then return 0; fi
                typed=; message="Enter an integer from 1 to $suggested." ;;
            [0-9]) if ((${#typed}<4)); then typed+=$key; fi
                message= ;;
            $'\177'|$'\b') typed=${typed%?}; message= ;;
            $'\033') rest=; IFS= read -rsn2 -t 0.20 rest || :
                [[ -n $rest ]] || return 1
                if positive "$typed" && ((typed<=suggested)); then value=$typed; fi
                typed=; message=
                case $rest in '[A'|'[C') if ((value<suggested)); then value=$((value+1)); fi ;;
                    '[B'|'[D') if ((value>1)); then value=$((value-1)); fi ;; esac ;;
        esac
    done
}
close_screen() {
    if ((screen)); then printf '\033[0m\033[?25h\033[?1049l'; screen=0; fi
}
resume_choice() {
    local key rest choice=continue
    while true; do
        term_size
        local y=$((height/2-3)) x=$(((width-63)/2))
        ((y>1)) || y=2; ((x>1)) || x=2
        printf '\033[2J\033[%d;%dH\033[1;36mGMXBUILDER   /   RUN RECOVERY\033[0m' "$y" "$x"
        printf '\033[%d;%dH\033[1mPrevious simulation detected\033[0m' "$((y+2))" "$x"
        printf '\033[%d;%dHContinue from the last checkpoint?' "$((y+4))" "$x"
        printf '\033[%d;%dH' "$((y+6))" "$x"
        if [[ $choice == continue ]]; then printf '\033[30;46m  > Continue [Y]  \033[0m    Archive & restart [R]'
        else printf '    Continue [Y]      \033[30;43m  > Archive & restart [R]  \033[0m'; fi
        printf '\033[%d;%dH\033[2mArrows select   Enter confirms   Q cancels\033[0m' "$((y+8))" "$x"
        IFS= read -rsn1 key || return 1
        case $key in
            '') action=$choice; return 0 ;;
            y|Y) action=continue; return 0 ;;
            r|R) choice=restart ;;
            q|Q) return 1 ;;
            $'\033') IFS= read -rsn2 -t 0.25 rest || :
                case $rest in '[C'|'[D') if [[ $choice == continue ]]; then choice=restart; else choice=continue; fi;; *) return 1;; esac ;;
        esac
    done
}
prepare_history() {
    local target="$root/runs" stamp archive fd dir
    local -a oldlocks=()
    if ((only)); then printf -v target '%s/runs/replica-%03d' "$root" "$first"; fi
    [[ -d $target ]] || return 0
    if [[ $action == ask ]] && ((screen)); then resume_choice || exit 130; fi
    [[ $action == restart ]] || return 0
    flock -xn "$package_fd" || die "Stop the active simulation before archiving its results."
    for dir in "$target" "$target"/*; do
        [[ -d $dir && -f $dir/.lock ]] || continue
        exec {fd}<"$dir/.lock"
        flock -xn "$fd" || die "A previous launcher is still writing to $dir."
        oldlocks+=("$fd")
    done
    printf -v stamp '%(%Y%m%d-%H%M%S)T' -1
    archive="$root/runs.previous-$stamp-$BASHPID"
    mv -T -- "$target" "$archive"
    for fd in "${oldlocks[@]}"; do exec {fd}<&-; done
    flock -s "$package_fd"
    monitor_init
    printf 'Previous results archived in %s\n' "$archive"
}

# Read the last complete GROMACS step record. Energy minimization also logs "Step= ...".
log_step() {
    tail -c 131072 -- "$1" 2>/dev/null | awk '
        /^ *Step +Time( |$)/ {if (getline && $1 ~ /^[0-9]+$/ && NF>=2) step=$1}
        /^ *Step= *[0-9]+/ {s=$0;sub(/^ *Step= */,"",s);sub(/[^0-9].*/,"",s);step=s}
        END{if(step!="")print step}'
}
host_load() {
    local _ user nice sys idle io irq soft steal total delta
    read -r _ user nice sys idle io irq soft steal _ < /proc/stat
    total=$((user+nice+sys+idle+io+irq+soft+steal)); idle=$((idle+io))
    delta=$((total-prev_total)); cpu_pct=--
    if ((prev_total && delta>0)); then cpu_pct=$((100-100*(idle-prev_idle)/delta)); fi
    prev_total=$total; prev_idle=$idle
    mem_pct=$(awk '/^MemTotal:/{t=$2} /^MemAvailable:/{a=$2} END{if(t && a)printf "%.0f",100*(t-a)/t;else print "--"}' /proc/meminfo)
}
pretty_eta() {
    local sec=$1
    if ((sec<0)); then duration=--
    elif ((sec>=86400)); then printf -v duration '%dd%02dh' "$((sec/86400))" "$((sec%86400/3600))"
    elif ((sec>=3600)); then printf -v duration '%dh%02dm' "$((sec/3600))" "$((sec%3600/60))"
    elif ((sec>=60)); then printf -v duration '%dm%02ds' "$((sec/60))" "$((sec%60))"
    else duration=${sec}s; fi
}
recent_rate() {
    # Up to two minutes of monotonic samples. A new process or a backwards step starts a new window.
    local id=$1 key=$2 step=$3 now=$4 remaining=$5 point point_time elapsed change
    local -a keep=()
    if [[ ${identities[$id]-} != "$key" ]]; then samples[$id]=; identities[$id]=$key; fi
    local old_points=${samples[$id]-} last_point age
    last_point=${old_points##* }
    if [[ -n $last_point ]] && (( step < ${last_point#*:} )); then old_points=; last_point=; fi
    # Keep an anchor preceding the window so sparse log updates still have a valid interval.
    local anchor=
    for point in $old_points; do
        point_time=${point%:*}
        if ((now-point_time>120)); then anchor=$point; else keep+=("$point"); fi
    done
    if [[ -n $anchor ]]; then keep=("$anchor" "${keep[@]}"); fi
    if [[ -z $last_point || ${last_point#*:} != "$step" ]]; then
        if [[ -n $last_point && ${last_point%:*} == "$now" ]]; then unset 'keep[-1]'; fi
        keep+=("$now:$step")
    fi
    samples[$id]=${keep[*]}; point=${keep[0]}; last_point=${keep[-1]}
    elapsed=$((${last_point%:*}-${point%:*})); change=$((step-${point#*:})); age=$((now-${last_point%:*}))
    if ((elapsed>0 && change>0 && age<=elapsed+120)); then
        read -r speed stage_secs task_secs < <(awk -v e="$elapsed" -v c="$change" -v dt="${timesteps[$stage]}" \
            -v left="$((target-done_steps))" -v future="$remaining" \
            'BEGIN{printf "%.2f %.0f %.0f\n",86.4*dt*c/e,left<0?-1:left*e/c,(left<0||future<0)?-1:(left+future)*e/c}')
    fi
}
gpu_readings() {
    local vendor=$1 uuid=$2 minor=$3 data key load temp dir path
    row_load=--; row_temp=--
    case $vendor in
        nvidia)
            [[ $uuid =~ ^GPU-[A-Za-z0-9-]+$ ]] || return 0
            # One bounded inventory sample per refresh interval, joined by physical UUID.
            if ((SECONDS-last_nvidia_sample>=3)); then
                last_nvidia_sample=$SECONDS; gpu_load=(); gpu_temp=()
                data=$(timeout -s KILL 1 nvidia-smi --query-gpu=uuid,utilization.gpu,temperature.gpu \
                    --format=csv,noheader,nounits 2>/dev/null) || return 0
                while IFS=, read -r key load temp; do
                    key=${key//[[:space:]]/}; load=${load//[[:space:]]/}; temp=${temp//[[:space:]]/}
                    [[ $key =~ ^GPU-[A-Za-z0-9-]+$ ]] || continue
                    if [[ $load =~ ^(100|[1-9]?[0-9])$ ]]; then gpu_load[$key]=$load; fi
                    if [[ $temp =~ ^-?[0-9]{1,3}$ ]]; then gpu_temp[$key]=$temp; fi
                done <<< "$data"
            fi
            row_load=${gpu_load[$uuid]:---}; row_temp=${gpu_temp[$uuid]:---} ;;
        amd)
            [[ $minor =~ ^[0-9]{1,5}$ ]] || return 0
            dir=/sys/class/drm/renderD$minor/device
            if [[ -r $dir/gpu_busy_percent ]] && read -r load < "$dir/gpu_busy_percent" && [[ $load =~ ^(100|[1-9]?[0-9])$ ]]; then
                row_load=$load
            fi
            for path in "$dir"/hwmon/hwmon*/temp1_input; do
                [[ -r $path ]] && read -r temp < "$path" && [[ $temp =~ ^-?[0-9]{1,6}$ ]] || continue
                row_temp=$((temp/1000)); break
            done ;;
    esac
}
device_readings() {
    local kind=$1 key_list=$2 minor_list=$3 i
    if [[ $key_list != *,* ]]; then gpu_readings "$kind" "$key_list" "$minor_list"; return; fi
    local -a keys minors loads=() temperatures=()
    IFS=, read -ra keys <<< "$key_list"
    IFS=, read -ra minors <<< "$minor_list"
    for i in "${!keys[@]}"; do
        gpu_readings "$kind" "${keys[i]}" "${minors[i]:--}"
        loads+=("$row_load"); temperatures+=("$row_temp")
    done
    local IFS=/
    row_load=${loads[*]}; row_temp=${temperatures[*]}
}
row_data() {
    local id=$1 tick=0 boot=- host=- key=- work name record_stage actual_tick step now
    local busy=-- cpu_ticks=0 prior delta last_cpu last_time
    local phase= pid=-- device=-- cpu=-- stage=-- target=-1 done_steps=-- speed=-- stage_secs=-1 task_secs=-1
    local duration stage_eta task_eta index remaining next stop=${#stages[@]} status kind= uuid= minor=
    local start=${branch_index:-1}
    if [[ ${single_run:-0} == 1 ]]; then name=Simulation; work=$root; start=0
    elif ((id == 0)); then name="Shared"; work=$shared; start=0; stop=$branch_index
    else printf -v name 'replica-%03d' "$id"; work=$root/runs/$name; fi
    for ((index=start;index<stop;index++)); do
        stage=${stages[index]}
        [[ -f $work/$stage.done ]] || break
        if [[ $stage == mini && ${status_only:-0} == 1 ]] && ! (cd "$work" && em_converged); then
            phase=Failed; break
        fi
    done
    if [[ $phase == Failed ]]; then :
    elif ((index==stop)); then phase=Done
    elif [[ -f $work/$stage.tpr || -f $work/$stage.cpt ]]; then phase=Saved
    elif [[ ${single_run:-0} != 1 && $id != 0 && ${branch_index:-1} -gt 1 && ! -f $shared/${stages[branch_index-1]}.done ]]; then phase=Waiting
    else phase=Queued; fi
    if [[ -r $work/.gmx-state ]]; then
        IFS=$'\t' read -r status pid tick boot host record_stage device cpu kind uuid minor < "$work/.gmx-state" || :
        if [[ $stage == "$record_stage" && $phase != Done ]]; then
            case $status in
                Running|Preparing)
                    actual_tick=
                    if [[ $boot == "$boot_id" && $host == "$run_host" ]]; then
                        read -r actual_tick cpu_ticks < <(process_counters "$pid") || :
                    fi
                    if [[ -n $actual_tick && $tick == "$actual_tick" ]]; then phase=$status; key="$pid/$tick/$stage"
                    elif [[ $host != "$run_host" ]]; then phase=Remote; fi ;;
                Failed|Paused) phase=$status ;;
            esac
        fi
    fi
    case $phase in Running|Preparing|Remote) : ;; *) pid=--; cpu=--; device=-- ;; esac
    row_load=--; row_temp=--
    if [[ $phase == Running || $phase == Preparing ]]; then device_readings "$kind" "$uuid" "$minor"; fi
    if [[ $phase == Running && ${mode:-$default_mode} == thread-mpi && $cpu =~ ^[1-9][0-9]*$ && $clock_ticks -gt 0 ]]; then
        read -r now _ < /proc/uptime; now=${now/./}
        prior=${task_cpu_samples[$id]-}
        if [[ ${prior%% *} == "$key" ]]; then
            read -r _ last_time last_cpu <<< "$prior"; delta=$((now-last_time))
            if ((delta>0)); then busy=$((10000*(cpu_ticks-last_cpu)/(delta*clock_ticks*cpu))); fi
        fi
        task_cpu_samples[$id]="$key $now $cpu_ticks"
    fi
    target=${targets[$stage]}
    local stage_path
    stage_output "$stage" log "$work"
    if [[ -s $stage_path ]]; then
        step=$(log_step "$stage_path")
        if [[ $step =~ ^[0-9]+$ ]]; then done_steps=$((step-origins[$stage])); ((done_steps>=0)) || done_steps=--; fi
    elif [[ $phase == Done && $stage != mini && $target -ge 0 ]]; then done_steps=$target; fi
    if [[ $phase == Running && $stage != mini && $done_steps != -- && ${timesteps[$stage]} != 0 ]]; then
        read -r now _ < /proc/uptime; now=${now%.*}
        remaining=${future_steps[$stage]}
        if ((id == 0)) && [[ ${single_run:-0} != 1 ]]; then
            remaining=0
            for ((next=index+1;next<stop;next++)); do
                if ((targets[${stages[next]}]<0)); then remaining=-1; break; fi
                remaining=$((remaining+targets[${stages[next]}]))
            done
        fi
        recent_rate "$id" "$key" "$done_steps" "$now" "$remaining"
    elif [[ $phase == Done ]]; then stage_secs=0; task_secs=0; fi
    pretty_eta "$stage_secs"; stage_eta=$duration; pretty_eta "$task_secs"; task_eta=$duration
    ((target>=0)) || target=--
    row_name=$name; row_pid=$pid; row_state=$phase; row_gpu=$device; row_cpu=$cpu; row_busy=$busy
    row_stage=$stage; row_steps="$done_steps/$target"; row_speed=$speed; row_stage_eta=$stage_eta; row_task_eta=$task_eta
}
# Percent is relative to this stage. EM may finish before its step limit.
stage_progress() {
    local done=${row_steps%/*} target=${row_steps#*/} pct
    progress='   --'; progress_bar='        '
    if [[ $done =~ ^[0-9]{1,15}$ && $target =~ ^[0-9]{1,15}$ ]] && ((10#$target>0)); then
        pct=$((100*10#$done/(10#$target))); ((pct<=100)) || pct=100
        printf -v progress '%3d%%' "$pct"
        local filled=$((pct*8/100)) on='########' off='........'
        progress_bar="${on:0:filled}${off:filled}"
    fi
}
dashboard() {
    local i rows pages begin end y x current color columns label=REPLICA layout
    local display_first=$first show_shared=0
    if [[ ${single_run:-0} == 1 ]]; then label=TASK
    elif ((branch_index > 1)) && [[ ! -f $shared/${stages[branch_index-1]}.done ]]; then
        show_shared=1; display_first=$((first-1))
    fi
    if ((!screen)); then
        if [[ ${single_run:-0} != 1 ]] && ((branch_index > 1)); then printf 'Shared equilibration / branch at %s\r\n' "${stages[branch_index]}"; fi
        columns='  %-11s %7s %-9s %3s %4s %5s %3s %4s %-13s %-20s %7s %9s %9s'
        printf "$columns" "$label" PID STATE GPU GPU% 'deg C' THR CPU% STAGE 'STEPS / TARGET' 'ns/day' 'STAGE ETA' 'TASK ETA'
        printf '\r\n'
        for ((i=display_first;i<=last;i++)); do
            if ((show_shared && i==display_first)); then row_data 0; else row_data "$i"; fi
            printf "$columns" "$row_name" "$row_pid" "$row_state" "$row_gpu" "$row_load" "$row_temp" "$row_cpu" "$row_busy" "$row_stage" "$row_steps" "$row_speed" "$row_stage_eta" "$row_task_eta"
            printf '\r\n'
        done
        return
    fi

    term_size
    if ((width<60 || height<12)); then
        # Show one task at a time on split terminals; J/K still pages through all tasks.
        pages=$((last-display_first+1)); ((pages>0)) || pages=1
        page=$(((page%pages+pages)%pages))
        if ((show_shared && page==0)); then row_data 0; else row_data "$((display_first+page))"; fi
        printf '\033[H\033[J\033[1;36mGMXBUILDER\033[0m  Simulation monitor\r\n'
        printf '%s  %s  %s/%s\r\n' "$row_name" "$row_state" "$((page+1))" "$pages"
        if [[ ${monitor_view:-progress} == hardware ]]; then
            printf 'PID %s  THR %s  CPU %s%%\r\nGPU %s  %s%%  %s deg C' "$row_pid" "$row_cpu" "$row_busy" "$row_gpu" "$row_load" "$row_temp"
        else
            printf '%s  %s steps\r\n%s ns/day  ETA %s / %s' "$row_stage" "$row_steps" "$row_speed" "$row_stage_eta" "$row_task_eta"
        fi
        printf '\r\nTab view  J/K page  Q stop'
        return
    fi
    layout=compact; rows=$(((height-8)/2))
    if [[ ${monitor_view:-progress} == hardware ]]; then layout=hardware; rows=$((height-8))
    elif ((width>=136)); then layout=wide; rows=$((height-8)); fi
    pages=$(((last-display_first+rows)/rows)); ((pages>0)) || pages=1
    page=$(((page%pages+pages)%pages)); begin=$((display_first+page*rows)); end=$((begin+rows-1))
    ((end<=last)) || end=$last
    host_load; printf -v current '%(%H:%M:%S)T' -1
    printf '\033[H\033[1;36m  GMXBUILDER\033[0m  /  Simulation monitor\033[K'
    printf '\033[%dG\033[2m%s\033[0m\033[K\r\n' "$((width-9))" "$current"
    if [[ ${single_run:-0} == 1 ]]; then printf '  Single simulation'
    elif ((branch_index > 1)); then
        local noun=slots; if ((slots == 1)); then noun=slot; fi
        printf '  %s replicas  /  up to %s %s' "$((last-first+1))" "$slots" "$noun"
    else printf '  %s replicas  /  %s parallel slots' "$((last-first+1))" "$slots"; fi
    printf '   Page %s/%s\033[K\r\n' "$((page+1))" "$pages"
    if [[ $layout == hardware ]]; then
        printf '  Progress   \033[1;36m[ Hardware ]\033[0m'
    else printf '  \033[1;36m[ Progress ]\033[0m   Hardware'; fi
    if [[ ${single_run:-0} != 1 ]] && ((branch_index > 1 && width>=68)); then
        printf '    Shared equilibration / branch at %s' "${stages[branch_index]}"
    elif [[ ${single_run:-0} != 1 && ! -f $root/runs/shared-em/mini.done ]] && ((width>=86)); then
        printf '    Preparing minimized coordinates for all replicas'
    fi
    printf '\033[K\r\n\033[2;36m'
    case $layout in
        hardware)
            columns='  %-11s %-9s %7s %4s %4s %5s %3s %4s'
            printf "$columns" "$label" STATE PID GPU GPU% 'deg C' THR CPU% ;;
        wide)
            columns='  %-12s %-9s %-16s %5s  %-20s %7s %9s %9s  %7s %4s %5s %5s %4s %5s'
            printf "$columns" "$label" STATE STAGE 'STEP%' 'STEPS / TARGET' ns/day 'STAGE ETA' 'TASK ETA' PID GPU GPU% 'deg C' THR CPU% ;;
        compact)
            columns='  %-12s %-9s %-16.16s %5s  %8s'
            printf "$columns" "$label" STATE STAGE 'STEP%' ns/day
            if ((width>=72)); then printf '   STAGE PROGRESS'; fi ;;
    esac
    printf '\033[0m\033[K\r\n'
    for ((i=begin;i<=end;i++)); do
        if ((show_shared && i==display_first)); then row_data 0; else row_data "$i"; fi
        case $row_state in Running) color=32;; Failed) color=31;; Paused|Saved) color=33;; Preparing) color=36;; *) color=37;; esac
        local state_cell
        printf -v state_cell '\033[%sm%-9s\033[0m' "$color" "$row_state"
        if [[ $layout == hardware ]]; then
            printf "$columns" "$row_name" "$state_cell" "$row_pid" "$row_gpu" "$row_load" "$row_temp" "$row_cpu" "$row_busy"
        else
            stage_progress
            if [[ $layout == wide ]]; then
                printf "$columns" "$row_name" "$state_cell" "$row_stage" "$progress" "$row_steps" "$row_speed" "$row_stage_eta" "$row_task_eta" "$row_pid" "$row_gpu" "$row_load" "$row_temp" "$row_cpu" "$row_busy"
            else
                printf "$columns" "$row_name" "$state_cell" "$row_stage" "$progress" "$row_speed"
                if ((width>=72)); then printf '   \033[36m[%s]\033[0m' "$progress_bar"; fi
                printf '\033[K\r\n    %s steps   Stage %s   Task %s' "$row_steps" "$row_stage_eta" "$row_task_eta"
            fi
        fi
        printf '\033[K\r\n'
    done
    printf '\033[J'
    y=$((height-2)); x=$((width-16))
    printf '\033[%d;1H  \033[36mCPU\033[0m %s%%   \033[36mRAM\033[0m %s%%\033[%d;%dH\033[1;36m/G\\  GMXBUILDER\033[0m' "$y" "$cpu_pct" "$mem_pct" "$y" "$x"
    printf '\033[%d;1H  Tab view   J/K page   Q / Ctrl+C stop all\033[%d;%dH\033[2m     %s\033[0m' "$((y+1))" "$((y+1))" "$x" "$launcher_version"
}
