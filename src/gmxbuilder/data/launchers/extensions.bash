# An atomic list of additional segment lengths travels with the results. The
# original MDPs, per-replica seeds and input fingerprints stay valid.
extension_int() { [[ $1 =~ ^[1-9][0-9]{0,9}$ ]] && (( $1 <= 2147483647 )); }
extension_option() {
    [[ $action == ask ]] || die "Choose only one recovery or extension action."
    extension_int "${2-}" || die "$1 requires a positive integer (maximum 2147483647)."
    action=extend; extension_mode=${1#--extend-}; extension_value=$2
}
load_extensions() {
    local length last_stage stage
    base_production=${stages[base_count-1]}
    extension_plan=$root/runs/.gmx-extensions
    if [[ ${single_run:-0} == 1 ]]; then extension_plan=$root/.gmx-extensions; fi
    [[ -f $extension_plan ]] || return 0
    while IFS= read -r length || [[ -n $length ]]; do
        extension_int "$length" || die "Invalid production extension plan: $extension_plan"
        last_stage=${stages[-1]}
        stage=production_ext_$((${#stages[@]}-base_count+1))
        origins[$stage]=$((origins[$last_stage]+targets[$last_stage]))
        targets[$stage]=$length; timesteps[$stage]=${timesteps[$base_production]}
        stages+=("$stage")
    done < "$extension_plan"
}
# GROMACS gives every -noappend continuation its own native .partNNNN files.
# Part numbers keep advancing across interruptions and can exceed four digits.
stage_output() {
    local stage=$1 suffix=$2 f digits max=-1
    local work=${3:-.}
    stage_path=$work/$stage.$suffix
    [[ $stage == production_ext_* ]] || return 0
    for f in "$work/$stage".part*.log; do
        [[ -f $f ]] || continue
        digits=${f#"$work/$stage".part}; digits=${digits%.log}
        [[ $digits =~ ^[0-9]{1,10}$ ]] || continue
        if ((10#$digits > max)); then max=$((10#$digits)); stage_path=${f%.log}.$suffix; fi
    done
}
work_complete() (
    cd -- "$1" || exit 1
    local idx stage
    for ((idx=$2;idx<$3;idx++)); do
        stage=${stages[idx]}
        if [[ $stage == mini ]]; then
            [[ -f mini.done || -f mini.tpr ]] && em_converged || exit 1
        else
            [[ -f $stage.tpr || -f $stage.done ]] && completed_dynamics "$stage" || exit 1
        fi
    done
)
package_complete() {
    local i dir last_stage=${stages[-1]}
    [[ $base_production == production* && ${targets[$base_production]} -gt 0 ]] || return 1
    if [[ ${single_run:-0} == 1 ]]; then
        [[ -f $root/$last_stage.cpt ]] && work_complete "$root" 0 "${#stages[@]}"
    else
        (( !only )) || return 1
        for ((i=1;i<=last;i++)); do
            printf -v dir '%s/runs/replica-%03d' "$root" "$i"
            [[ -f $dir/$last_stage.cpt ]] || return 1
        done
        work_complete "$shared" 0 "$branch_index" || return 1
        for ((i=1;i<=last;i++)); do
            printf -v dir '%s/runs/replica-%03d' "$root" "$i"
            work_complete "$dir" "$branch_index" "${#stages[@]}" || return 1
        done
    fi
}
# Called inside the monitor's alternate screen. Position and highlight the
# choices on each redraw, including after a terminal resize.
extension_dialog() {
    local question=$1 line i
    term_size
    row=$((height/2-5)); col=$(((width-56)/2))
    ((row>0)) || row=1; ((col>0)) || col=1
    printf '\033[2J'
    if ((width>=62 && height>=13)); then
        ((row>=2)) || row=2
        printf -v line '%*s' 58 ''; line=${line// /-}
        printf '\033[36m\033[%d;%dH+%s+' "$((row-1))" "$((col-2))" "$line"
        for ((i=0;i<10;i++)); do
            printf '\033[%d;%dH|\033[%d;%dH|' "$((row+i))" "$((col-2))" "$((row+i))" "$((col+57))"
        done
        printf '\033[%d;%dH+%s+\033[0m' "$((row+10))" "$((col-2))" "$line"
    fi
    printf '\033[%d;%dH\033[1;36mGMXBUILDER   /   PRODUCTION EXTENSION\033[0m' "$row" "$col"
    printf '\033[%d;%dH\033[1m%s\033[0m' "$((row+2))" "$col" "$question"
}
extension_key() {
    local rest=
    IFS= read -rsn1 key || exit 130
    if [[ $key == $'\033' ]]; then
        IFS= read -rsn2 -t 0.25 rest || :
        case $rest in '[A'|'[D') key=prev ;; '[B'|'[C') key=next ;; '') key=q ;; *) key=ignore ;; esac
    fi
    case $key in q|Q|$'\004') exit 0 ;; esac
}
extension_menu() {
    local question=$1; shift
    local -a options=("$@")
    local key i row col
    selected=0
    while true; do
        extension_dialog "$question"
        for i in "${!options[@]}"; do
            printf '\033[%d;%dH' "$((row+4+i))" "$col"
            if ((i==selected)); then printf '\033[30;46m  > %s  \033[0m' "${options[i]}"
            else printf '    %s' "${options[i]}"; fi
        done
        printf '\033[%d;%dH\033[2mArrows select   Enter confirms   Q cancels\033[0m' "$((row+5+${#options[@]}))" "$col"
        extension_key
        case $key in
            prev) selected=$(((selected+${#options[@]}-1)%${#options[@]})) ;;
            next) selected=$(((selected+1)%${#options[@]})) ;;
            '') return ;;
            *) for i in "${!options[@]}"; do
                   if [[ ${options[i]} == *"[${key^^}]" ]]; then selected=$i; return; fi
               done ;;
        esac
    done
}
extension_popup() {
    local selected key row col typed= message= label
    extension_menu "All production stages are complete. Extend production?" \
        "Finish [N]" "Extend production [Y]" "Archive and restart [R]"
    case $selected in
        0) exit 0 ;;
        2) extension_menu "Archive results and restart the original run?" "Cancel [N]" "Restart [Y]"
           ((selected)) || exit 0
           action=restart; return ;;
    esac
    extension_menu "How would you like to extend production?" \
        "Add segments (${targets[${stages[-1]}]} steps each) [1]" "Add steps in one segment [2]"
    if ((selected==0)); then extension_mode=stages; label='Number of additional segments'
    else extension_mode=steps; label='Number of additional steps'; fi
    while true; do
        extension_dialog "$label"
        printf '\033[%d;%dH\033[30;46m  > %s  \033[0m' "$((row+4))" "$col" "${typed:-_}"
        printf '\033[%d;%dH\033[33m%s\033[0m' "$((row+6))" "$col" "$message"
        printf '\033[%d;%dH\033[2mType a number   Enter confirms   Q cancels\033[0m' "$((row+8))" "$col"
        extension_key
        case $key in
            [0-9]) typed+=$key; message= ;;
            $'\177'|$'\b') typed=${typed%?}; message= ;;
            '') if extension_int "$typed"; then extension_value=$typed; action=extend; return; fi
                message='Enter an integer from 1 to 2147483647.' ;;
        esac
    done
}
extension_prompt() {
    local key
    if ((screen)); then extension_popup; return; fi
    printf 'All production stages are complete. Extend production? [y/N]   R: archive and restart\n'
    IFS= read -rsn1 key || exit 130
    case $key in
        y|Y) ;;
        r|R)
            printf 'Archive results and restart the original run? [y/N] '
            IFS= read -rsn1 key && [[ $key == [Yy] ]] || exit 0
            action=restart; return ;;
        *) exit 0 ;;
    esac
    printf '\n1  Additional production segments (%s steps each)\n2  Additional steps in one segment\nChoose 1 or 2 (Q cancels): ' "${targets[${stages[-1]}]}"
    while IFS= read -rsn1 key; do
        case $key in 1) extension_mode=stages; break ;; 2) extension_mode=steps; break ;; q|Q) exit 0 ;; esac
    done
    [[ -n ${extension_mode:-} ]] || exit 130
    while true; do
        printf '\nAdditional %s (Q cancels): ' "$extension_mode"
        IFS= read -r extension_value || exit 130
        [[ $extension_value != [Qq] ]] || exit 0
        if extension_int "$extension_value"; then action=extend; return; fi
        printf 'Enter a positive integer up to 2147483647.\n'
    done
}
check_extension_request() {
    if [[ $action == extend || ( $action == ask && -t 0 ) ]]; then
        if package_complete; then
            if [[ $action == ask ]]; then extension_prompt; fi
            if [[ $action == extend && ${single_run:-0} != 1 ]]; then
                flock -xn "$package_fd" || die "Stop other launchers before extending the package."
                local previous_count=${#stages[@]}
                monitor_init
                ((previous_count == ${#stages[@]})) && package_complete ||
                    die "Production results changed. Run the launcher again."
            fi
        elif [[ $action == extend ]]; then
            die "All replicas and production stages must be complete before extending the package."
        fi
    fi
}
save_extension() {
    local count=1 length=$extension_value last_stage=${stages[-1]} tmp i dir next
    if [[ $extension_mode == stages ]]; then count=$extension_value; length=${targets[$last_stage]}; fi
    # convert-tpr -nsteps counts from the original TPR's init-step.
    ((length > 0 && origins[$last_stage]-origins[$base_production]+targets[$last_stage]+count*length <= 2147483647)) ||
        die "Extension exceeds the GROMACS convert-tpr step range."
    local previous_count=${#stages[@]}
    local -a existing
    for ((i=first;i<=last;i++)); do
        if [[ ${single_run:-0} == 1 ]]; then dir=$root; else printf -v dir '%s/runs/replica-%03d' "$root" "$i"; fi
        [[ -f $dir/$last_stage.tpr ]] || die "Missing completed production TPR: $dir/$last_stage.tpr"
        for ((next=previous_count-base_count+1;next<=previous_count-base_count+count;next++)); do
            existing=("$dir/production_ext_$next".*)
            if [[ -e ${existing[0]-} || -L ${existing[0]-} ]]; then die "Output already exists for production_ext_$next in $dir"; fi
        done
    done
    tmp=$extension_plan.tmp.$BASHPID
    {
        if [[ -f $extension_plan ]]; then cat -- "$extension_plan"; fi
        for ((i=0;i<count;i++)); do printf '%s\n' "$length"; done
    } > "$tmp"
    mv -T -- "$tmp" "$extension_plan"
    monitor_init
}
run_extension() {
    local stage=$1 previous=$2 interrupted_step total stage_path
    shift 2
    if stage_finished "$stage"; then return 0; fi
    local after=0 later
    for later in "${stages[@]}"; do
        if ((after)) && [[ -f $later.tpr || -f $later.cpt || -f $later.done ]]; then
            die "$stage is incomplete but $later already has results."
        fi
        if [[ $later == "$stage" ]]; then after=1; fi
    done
    [[ -f $previous.tpr && -f $previous.cpt ]] || die "Missing production TPR or checkpoint for $previous."
    interrupted_step=$(checkpoint_step "$previous.cpt")
    [[ $interrupted_step == "${origins[$stage]}" ]] || die "Unexpected final checkpoint step for $previous."
    total=$((origins[$stage]-origins[$base_production]+targets[$stage]))
    if [[ ! -f $stage.tpr ]]; then
        [[ ! -e $stage.cpt ]] || die "Cannot resume $stage without its TPR."
        stage_command Preparing "$gmx" convert-tpr -s "$previous.tpr" -o "$stage.building.tpr" -nsteps "$total" || return $?
        mv -- "$stage.building.tpr" "$stage.tpr" || return 1
    fi
    local cpi=$previous.cpt
    if [[ -f $stage.cpt ]]; then cpi=$stage.cpt; fi
    stage_command Running "$@" -s "$stage.tpr" -deffnm "$stage" -cpi "$cpi" -cpo "$stage.cpt" -noappend || return $?
    finish_stage "$stage"
}
