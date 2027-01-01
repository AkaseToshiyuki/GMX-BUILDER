# Resource discovery for one Linux compute-node allocation.
die() {
    if [[ ${screen_owner:-} == "$BASHPID" ]]; then close_screen; fi
    printf 'run_md.sh: %s\n' "$*" >&2; exit 2
}
positive() { [[ $1 =~ ^[1-9][0-9]{0,7}$ ]]; }
ordinal() { [[ $1 =~ ^(0|[1-9][0-9]{0,6})$ ]]; }

limit_budget() {
    if positive "$1" && (( $1 < budget )); then budget=$1; fi
}

cpu_pool() {
    local allowed part first last i siblings dir group ctr path root quota period cap
    local -A seen=()
    local -a secondary=() parts=()
    allowed=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
    [[ $allowed =~ ^[0-9,-]+$ ]] || die "Cannot read the process CPU affinity."
    IFS=, read -ra parts <<< "$allowed"
    cpus=()
    for part in "${parts[@]}"; do
        first=${part%-*}; last=${part#*-}
        for ((i=first; i<=last; i++)); do
            siblings=$i
            path=/sys/devices/system/cpu/cpu$i/topology/thread_siblings_list
            if [[ -r $path ]]; then read -r siblings < "$path"; fi
            if [[ ${seen[$siblings]+set} ]]; then secondary+=("$i")
            else cpus+=("$i"); seen[$siblings]=1; fi
        done
    done
    cpus+=("${secondary[@]}")
    budget=${#cpus[@]}
    # A parent cgroup can impose a tighter quota than the leaf.
    while IFS=: read -r _ ctr group; do
        if [[ -z $ctr ]]; then root=/sys/fs/cgroup
        elif [[ ,$ctr, == *,cpu,* ]]; then
            root=/sys/fs/cgroup/cpu
            [[ -d $root ]] || root=/sys/fs/cgroup/cpu,cpuacct
        else continue; fi
        dir=$root${group%/}
        while [[ $dir == "$root" || $dir == "$root/"* ]]; do
            quota=max; period=1
            if [[ -r $dir/cpu.max ]]; then read -r quota period < "$dir/cpu.max"
            elif [[ -r $dir/cpu.cfs_quota_us && -r $dir/cpu.cfs_period_us ]]; then
                read -r quota < "$dir/cpu.cfs_quota_us"; read -r period < "$dir/cpu.cfs_period_us"
            fi
            if [[ $quota =~ ^[0-9]+$ && $period =~ ^[1-9][0-9]*$ ]]; then
                cap=$((quota / period)); limit_budget "$((cap > 0 ? cap : 1))"
            fi
            [[ $dir != "$root" ]] || break
            dir=${dir%/*}
        done
    done < /proc/self/cgroup
    if positive "${SLURM_CPUS_PER_TASK:-}"; then
        cap=${SLURM_NTASKS_PER_NODE:-${SLURM_NTASKS:-1}}
        if positive "$cap"; then limit_budget "$((SLURM_CPUS_PER_TASK * cap))"; fi
    fi
    for cap in "${SLURM_CPUS_ON_NODE:-}" "${SLURM_STEP_CPUS_PER_NODE:-}" "${PBS_NP:-}"; do
        limit_budget "${cap%%(*}"
    done
}

# All masks are applied before assigning *logical* IDs. Busy entries retain their
# indices so GPU_IDS=1 still names the same device when GPU 0 is occupied.
select_devices() {
    local mask=$1 token i matched
    local -a tokens=() selection=()
    local -A used=()
    [[ -n $mask && $mask != -1 && $mask != none && $mask != void ]] || { visible=(); return; }
    [[ $mask != all ]] || return 0
    [[ $mask != *, && $mask != ,* && $mask != *,,* ]] || die "Invalid GPU visibility list: $mask"
    IFS=, read -ra tokens <<< "$mask"
    for token in "${tokens[@]}"; do
        [[ $token != -1 ]] || break
        matched=
        for i in "${!visible[@]}"; do
            if [[ $token == "$i" || ( $token == GPU-* && ${visible[i]} == "$token"* ) ]]; then
                [[ -z $matched ]] || die "Ambiguous GPU identifier: $token"
                matched=${visible[i]}
            fi
        done
        [[ -n $matched && ! ${used[$matched]+set} ]] || die "Unavailable or duplicate GPU: $token"
        used[$matched]=1; selection+=("$matched")
    done
    visible=("${selection[@]}")
}

nvidia_devices() {
    local data busy idx uuid
    data=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader,nounits) || die "NVIDIA inventory failed."
    busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits) || die "NVIDIA process query failed."
    visible=()
    local -a physical_order=()
    while IFS=, read -r idx uuid; do
        idx=${idx//[[:space:]]/}; uuid=${uuid//[[:space:]]/}
        [[ -n $idx ]] || continue
        ordinal "$idx" && [[ $uuid =~ ^GPU-[a-zA-Z0-9-]+$ ]] || die "Unexpected nvidia-smi device record."
        physical_order[idx]=$uuid
    done <<< "$data"
    local allocation=${SLURM_STEP_GPUS-${SLURM_JOB_GPUS-${NVIDIA_VISIBLE_DEVICES-all}}}
    local raw i token
    local -a inherited=() allowed=()
    visible=("${physical_order[@]}")
    if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
        raw=$CUDA_VISIBLE_DEVICES
        # A cgroup can renumber an allocated subset (e.g. physical 4,5 as CUDA 0,1).
        # Use global allocation IDs when they exist in the management inventory.
        if [[ $allocation =~ ^[0-9]+(,[0-9]+)*$ ]]; then
            IFS=, read -ra inherited <<< "$allocation"
            for token in "${inherited[@]}"; do
                ordinal "$token" || die "Invalid scheduler GPU ID."
                if [[ ${physical_order[token]+set} ]]; then allowed+=("${physical_order[token]}"); fi
            done
            if (( ${#allowed[@]} == ${#inherited[@]} )); then
                visible=("${allowed[@]}")
                if [[ $raw == "$allocation" ]]; then raw=all
                elif [[ $raw =~ ^[0-9]+(,[0-9]+)*$ ]]; then
                    local -a subset=() mapped=()
                    IFS=, read -ra subset <<< "$raw"
                    for token in "${subset[@]}"; do
                        ordinal "$token" || die "Invalid CUDA device."
                        if [[ ,$allocation, == *,"$token",* ]]; then mapped+=("${physical_order[token]}"); fi
                    done
                    if (( ${#mapped[@]} == ${#subset[@]} )); then
                        raw=$(IFS=,; echo "${mapped[*]}")
                    fi
                fi
            fi
        fi
        select_devices "$raw"
        # Preserve numeric CUDA tokens under a preexisting mask. A heterogeneous
        # node's CUDA ordering can differ from the management tool's PCI order.
        IFS=, read -ra inherited <<< "$CUDA_VISIBLE_DEVICES"
    elif [[ $allocation =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        # Scheduler and container allocation IDs refer to management indices.
        # A restricted nvidia-smi inventory need not begin at zero or be dense.
        IFS=, read -ra inherited <<< "$allocation"
        for token in "${inherited[@]}"; do
            ordinal "$token" && [[ ${physical_order[token]+set} ]] || die "Unavailable NVIDIA allocation ID: $token"
            allowed+=("${physical_order[token]}")
        done
        raw=$(IFS=,; echo "${allowed[*]}")
        select_devices "$raw"
    else
        select_devices "$allocation"
    fi
    i=0
    for uuid in "${visible[@]}"; do
        token=$uuid
        if [[ ${CUDA_VISIBLE_DEVICES+x} ]] && ordinal "${inherited[i]-}"; then token=${inherited[i]}; fi
        vendor+=("nvidia"); device+=("$token"); physical+=("$uuid"); i=$((i+1))
        if [[ $'\n'$busy$'\n' == *$'\n'"$uuid"$'\n'* ]]; then occupied+=(1); else occupied+=(0); fi
    done
}

amd_agent_rows() {
    awk '
            function emit(){if(type=="GPU") print uuid, bdf}
            /^[[:space:]]*Agent [0-9]+/{emit();type="";uuid="-";bdf="-"}
            $1=="Uuid:" {uuid=$2} $1=="BDFID:" {bdf=$2}
            $1=="Device" && $2=="Type:" {type=$3} END{emit()}'
}

# Prefer the ROCr UUID, otherwise use a KFD or PCI identity shared across masks.
amd_identity() {
    key=${by_uuid[$uuid]-${by_bdf[$bdf]-}}
    if [[ ! $uuid =~ ^GPU-[[:xdigit:]-]+$ || ${uuid//-/} =~ ^GPU0+$ ]]; then
        if [[ -n $key ]]; then uuid="kfd-$key"
        elif [[ $bdf =~ ^[0-9]+$ ]]; then uuid="bdf-$bdf"
        else die "ROCm did not report a stable GPU UUID or PCI address."; fi
    fi
}

amd_devices() {
    local dir id uuid loc minor props data mask key bdf i field val denied=0
    local -a agents=() entries=()
    local -A by_bdf=() by_uuid=() busy=() token_for=() active=()
    local -A minor_for=()
    declare -gA amd_render_minor=()
    if [[ -n ${SLURM_JOB_ID:-} && ! ${SLURM_STEP_GPUS+x} && ! ${SLURM_JOB_GPUS+x} &&
          ! ${HIP_VISIBLE_DEVICES+x} && ! ${ROCR_VISIBLE_DEVICES+x} && ! ${CUDA_VISIBLE_DEVICES+x} && ! ${GPU_DEVICE_ORDINAL+x} ]]; then
        die "Slurm did not expose a GPU allocation."
    fi
    # KFD reports actual compute queues and per-process VRAM per GPU.
    for field in /sys/class/kfd/kfd/proc/*/queues/*/gpuid /sys/class/kfd/kfd/proc/*/vram_*; do
        [[ -r $field ]] || continue
        if ! { read -r val < "$field"; } 2>/dev/null; then continue; fi
        if [[ $field == */gpuid ]]; then busy[$val]=1
        elif [[ $val =~ ^[1-9][0-9]*$ ]]; then busy[${field##*vram_}]=1; fi
    done
    for dir in /sys/class/kfd/kfd/topology/nodes/*; do
        # A device cgroup can reject the actual sysfs read even when -r succeeds.
        [[ -d $dir ]] || continue
        if ! { read -r id < "$dir/gpu_id"; } 2>/dev/null; then
            denied=$((denied+1)); continue
        fi
        [[ $id =~ ^[1-9][0-9]*$ ]] || continue
        if ! props=$(awk '$1=="location_id"{b=$2} $1=="drm_render_minor"{m=$2}
                         $1=="unique_id"{u=$2} END{print b,m,u+0==0?"0":u}' "$dir/properties" 2>/dev/null); then
            denied=$((denied+1)); continue
        fi
        read -r loc minor uuid <<< "$props"
        if [[ ! $loc =~ ^[0-9]+$ || ! $minor =~ ^[0-9]+$ ]]; then
            denied=$((denied+1)); continue
        fi
        by_bdf[$loc]=$id
        if [[ ! -r /dev/dri/renderD$minor || ! -w /dev/dri/renderD$minor ]]; then
            denied=$((denied+1)); continue
        fi
        if [[ $uuid =~ ^[1-9][0-9]*$ ]]; then printf -v uuid 'GPU-%016x' "$uuid"; else uuid="kfd-$id"; fi
        by_uuid[$uuid]=$id
        minor_for[$id]=$minor
        field=/sys/class/drm/renderD$minor/device/gpu_busy_percent
        if [[ -r $field ]] && read -r val < "$field" && [[ $val =~ ^[1-9][0-9]*$ ]]; then busy[$id]=1; fi
        entries+=("${dir##*/} $uuid $loc")
    done
    if ((denied)) && [[ ! ${kfd_notice_shown:-} ]]; then
        printf 'Skipped %d inaccessible AMD KFD entries. Only verified devices can be selected.\n' "$denied" >&2
        kfd_notice_shown=1
    fi
    if command -v rocminfo >/dev/null; then
        data=$(rocminfo) || die "ROCm device discovery failed."
        # rocminfo enumerates the HSA agents already filtered by ROCR_VISIBLE_DEVICES.
        mapfile -t agents < <(amd_agent_rows <<< "$data")
    else
        # Kernel fallback for ROCm installations without the optional rocminfo binary.
        [[ -r /dev/kfd && -w /dev/kfd ]] || return 0
        mapfile -t agents < <(printf '%s\n' "${entries[@]}" | sort -n | awk 'NF==3 {print $2,$3}')
    fi
    visible=()
    for data in "${agents[@]}"; do
        read -r uuid bdf <<< "$data"; amd_identity
        visible+=("$uuid")
        if [[ -n $key && ${minor_for[$key]-} =~ ^[0-9]+$ ]]; then amd_render_minor[$uuid]=${minor_for[$key]}; fi
        active[$uuid]=0
        # Preserve ROCr ordinals through the HIP and scheduler masks. An agent
        # with no accessible KFD mapping cannot be treated as an idle device.
        if ((denied)) && [[ -z $key || ! ${minor_for[$key]+set} ]]; then
            active[$uuid]=1
        elif [[ -n $key && ${busy[$key]+set} ]]; then
            active[$uuid]=1
        fi
    done
    local -a kernel_order=("${visible[@]}")
    if ! command -v rocminfo >/dev/null; then select_devices "${ROCR_VISIBLE_DEVICES-all}"; fi
    # HIP ordinals are relative to the already filtered ROCr agent list.
    for i in "${!visible[@]}"; do token_for[${visible[i]}]=$i; done
    mask=${HIP_VISIBLE_DEVICES-${CUDA_VISIBLE_DEVICES-${GPU_DEVICE_ORDINAL-all}}}
    local allocation=${SLURM_STEP_GPUS-${SLURM_JOB_GPUS-all}}
    if [[ $allocation != all ]]; then
        local -a inventory=("${visible[@]}") allocated_ids=() granted=() tokens=() mapped=()
        local -A global_ids=()
        if [[ ${ROCR_VISIBLE_DEVICES+x} ]] && command -v rocminfo >/dev/null; then
            # Enumerate the scheduler's allocation in a separate process, then intersect
            # physical identities with the inherited (possibly narrower) ROCr view.
            [[ $allocation =~ ^[0-9]+(,[0-9]+)*$ ]] || die "Invalid Slurm AMD allocation."
            data=$(ROCR_VISIBLE_DEVICES="$allocation" rocminfo) || die "Cannot verify the Slurm AMD allocation."
            while read -r uuid bdf; do
                amd_identity
                granted+=("$uuid")
            done < <(amd_agent_rows <<< "$data")
        else
            visible=("${kernel_order[@]}"); select_devices "$allocation"; granted=("${visible[@]}")
        fi
        IFS=, read -ra allocated_ids <<< "$allocation"
        (( ${#granted[@]} == ${#allocated_ids[@]} )) || die "Cannot map Slurm AMD IDs to ROCm devices."
        visible=()
        for i in "${!granted[@]}"; do
            uuid=${granted[i]}
            if [[ ${token_for[$uuid]+set} ]]; then
                global_ids[${allocated_ids[i]}]=$uuid; visible+=("$uuid")
            fi
        done
        if [[ ${ROCR_VISIBLE_DEVICES+x} && $mask != all ]]; then
            # HIP numbers normally index the original ROCr view, including reorderings.
            # Keep only those resolved devices that also belong to this Slurm step.
            visible=("${inventory[@]}"); select_devices "$mask"; mapped=()
            for uuid in "${visible[@]}"; do
                if [[ " ${granted[*]} " == *" $uuid "* ]]; then mapped+=("$uuid"); fi
            done
            visible=("${mapped[@]}"); mask=all
        elif [[ $mask =~ ^[0-9]+(,[0-9]+)*$ ]]; then
            # Without a ROCr mask, Slurm HIP IDs may be physical or step-local.
            IFS=, read -ra tokens <<< "$mask"
            for i in "${tokens[@]}"; do
                ordinal "$i" || die "Invalid HIP device."
                if [[ ${global_ids[$i]+set} ]]; then
                    uuid=${global_ids[$i]}
                    [[ " ${mapped[*]} " != *" $uuid "* ]] || die "Duplicate HIP device."
                    mapped+=("$uuid")
                fi
            done
            if (( ${#mapped[@]} == ${#tokens[@]} )); then
                visible=("${mapped[@]}"); mask=all
            fi
        fi
    fi
    select_devices "$mask"
    for uuid in "${visible[@]}"; do
        i=${token_for[$uuid]}
        vendor+=(amd); device+=("$i"); physical+=("$uuid"); occupied+=("${active[$uuid]}")
    done
}

gpu_pool() {
    local version backend i ids item
    local -a visible=() pick=()
    local -A requested=()
    vendor=(); device=(); physical=(); occupied=(); available=()
    version=$("$gmx" --version) || die "Cannot query the GROMACS GPU build."
    backend=$(awk -F: 'tolower($1) ~ /^ *gpu support *$/ {print tolower($2)}' <<< "$version")
    if [[ $backend == *sycl* ]]; then
        # AdaptiveCpp reports its target separately from the generic SYCL backend.
        # Keep existing HIP detection; narrow CUDA discovery for an explicit target.
        local targets
        targets=$(awk 'tolower($0) ~ /^[[:space:]]*sycl targets[[:space:]]*:/ {
            sub(/^[^:]*:[[:space:]]*/, ""); sub(/[[:space:]]*$/, ""); print tolower($0)
        }' <<< "$version")
        if [[ $targets =~ ^hip([:\;[:space:]]|$) ]]; then backend=hip
        elif [[ $targets =~ ^cuda(:[[:alnum:]_,.+-]+)?$ ]]; then backend=cuda; fi
    fi
    [[ $backend != *disabled* && $backend != *none* ]] || die "This GROMACS build has no GPU support."
    if [[ -n ${SLURM_JOB_ID:-} && ! ${SLURM_STEP_GPUS+x} && ! ${SLURM_JOB_GPUS+x} &&
          ! ${CUDA_VISIBLE_DEVICES+x} && ! ${ROCR_VISIBLE_DEVICES+x} && ! ${HIP_VISIBLE_DEVICES+x} && ! ${GPU_DEVICE_ORDINAL+x} ]]; then
        die "Slurm did not expose a GPU allocation."
    fi
    if [[ $backend != *hip* && $backend != *rocm* ]] && command -v nvidia-smi >/dev/null; then nvidia_devices; fi
    if [[ $backend != *cuda* ]] && { command -v rocminfo >/dev/null || [[ -d /sys/class/kfd ]]; }; then amd_devices; fi
    if [[ ${GPU_IDS+x} ]]; then
        ids=$GPU_IDS
        [[ $ids =~ ^[0-9]+(,[0-9]+)*$ ]] || die "GPU_IDS must list logical IDs."
        IFS=, read -ra pick <<< "$ids"
        for item in "${pick[@]}"; do
            ordinal "$item" && (( item < ${#device[@]} )) && [[ ! ${requested[$item]+set} ]] || die "Invalid GPU_IDS: $ids"
            requested[$item]=1
        done
    fi
    # flock is advisory between launches by this user and automatically releases on exit.
    lockdir=/tmp/gmxbuilder-gpu-$UID
    (umask 077; mkdir -p -- "$lockdir")
    [[ -d $lockdir && ! -L $lockdir && -O $lockdir && $(stat -c %a "$lockdir") == 700 ]] || die "Unsafe GPU lock directory."
    for i in "${!device[@]}"; do
        if [[ ${GPU_IDS+x} && ! ${requested[$i]+set} ]]; then continue; fi
        if (( ! occupied[i] )) && flock -n "$lockdir/${vendor[i]}-${physical[i]}" true; then available+=("$i"); fi
    done
    [[ ${1:-} == allow_empty ]] || (( ${#available[@]} )) || die "No idle GPU available within this allocation."
}

bind_devices() {
    local i kind=${vendor[$1]} uuids=() ordinals=() mapped=() all_uuid=1
    for i in "$@"; do
        [[ ${vendor[i]} == "$kind" ]] || die "One simulation must use devices from the same GPU backend."
        uuids+=("${physical[i]}"); ordinals+=("${device[i]}"); mapped+=("${#mapped[@]}")
        if [[ ${physical[i]} != GPU-* ]]; then all_uuid=0; fi
    done
    local IFS=,
    if [[ $kind == nvidia ]]; then
        export CUDA_VISIBLE_DEVICES="${ordinals[*]}" ROCR_VISIBLE_DEVICES=
    elif ((all_uuid)); then
        export CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES="${uuids[*]}" HIP_VISIBLE_DEVICES="${mapped[*]}" GPU_DEVICE_ORDINAL="${mapped[*]}"
    else
        export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES="${ordinals[*]}" GPU_DEVICE_ORDINAL="${ordinals[*]}"
    fi
}
single_gpu() {
    local requested=$1 needed=$2 i fd
    local -a selected=() logical=()
    positive "$needed" || die "GPU_COUNT must be positive."
    if [[ $requested == auto ]]; then unset GPU_IDS; else GPU_IDS=$requested; fi
    gpu_pool
    for i in "${available[@]}"; do
        exec {fd}>>"$lockdir/${vendor[i]}-${physical[i]}"
        if ! flock -n "$fd"; then exec {fd}>&-; continue; fi
        selected+=("$i"); logical+=("${#logical[@]}")
        if (( ${#selected[@]} == needed )); then break; fi
    done
    (( ${#selected[@]} == needed )) || die "Selected GPUs are unavailable."
    single_devices=("${selected[@]}")
    bind_devices "${selected[@]}"
    local IFS=,
    printf 'Assigned GPU IDs: %s\n' "${selected[*]}"
    GPU_IDS=${logical[*]}
}

# Match the existing input fingerprint, including the binary inner SHA-256 digests.
hash_tree() {
    local p digest hex
    for p in "$@"; do
        if [[ -d $p && ! -L $p ]]; then hash_tree "$p"/*
        elif [[ -f $p && ( $p != mdp/* || $p == *.mdp ) ]]; then
            digest=$(sha256sum < "$p") || return 1; hex=${digest%% *}
            printf '%s\0' "$p"
            printf '%b' "$(sed 's/../\\x&/g' <<< "$hex")"
        fi
    done
}
