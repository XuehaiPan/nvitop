#!/usr/bin/env bash
# ==============================================================================
#
# Usage: bash install-nvidia-driver.sh [--package=PKG] [--upgrade-only | --latest]
#                                      [--server] [--proprietary | --open]
#                                      [--force] [--dry-run] [--yes] [--help]
#
# Examples:
#
#     bash install-nvidia-driver.sh
#     bash install-nvidia-driver.sh --package=nvidia-driver-620
#     bash install-nvidia-driver.sh --package=nvidia-driver-620-open
#     bash install-nvidia-driver.sh --package=nvidia-driver-580-server
#     bash install-nvidia-driver.sh --package=nvidia-driver-580-server-open
#     bash install-nvidia-driver.sh --upgrade-only
#     bash install-nvidia-driver.sh --latest
#     bash install-nvidia-driver.sh --latest --open
#     bash install-nvidia-driver.sh --latest --server
#     bash install-nvidia-driver.sh --latest --server --open
#
# ==============================================================================
# This file is part of nvitop, the interactive NVIDIA-GPU process viewer.
#
# Copyright 2021-2026 Xuehai Pan. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

# shellcheck disable=SC2016,SC2310,SC2312

# shellcheck disable=SC2292
if [ -z "${BASH_VERSION:-}" ]; then
    echo "Bash is required to interpret this script." >&2
    exit 1
fi

set +o posix
set -euo pipefail
shopt -s inherit_errexit &>/dev/null || true

# Keep package matching case-sensitive and allow an empty `/dev/nvidia*` device list.
set +o noglob
unset GLOBIGNORE
shopt -u failglob nocaseglob nocasematch
shopt -s nullglob

### Check the environment ##########################################################################

function abort() {
    echo "$@" >&2
    exit 1
}

function require-commands() {
    local package="$1" command
    shift
    for command in "$@"; do
        if [[ ! -f "${command}" || ! -x "${command}" ]]; then
            abort "Missing executable \`${command}\`. Install the \`${package}\` APT package first."
        fi
    done
}

export LANGUAGE="C:en"

require-commands coreutils /bin/uname

# shellcheck disable=SC1091 # the target host provides `/etc/os-release` at runtime
if [[ "$(/bin/uname -s)" != "Linux" ]] || ! (
    unset NAME
    source /etc/os-release && [[ "${NAME:-}" == "Ubuntu" ]]
); then
    abort "This script only supports Ubuntu Linux."
fi

if ! KERNEL_RELEASE="$(/bin/uname -r)"; then
    abort 'Failed to read the kernel release with `uname -r`.'
fi
if [[ -n "${WSL_DISTRO_NAME:-}" || "${KERNEL_RELEASE,,}" == *microsoft* ]]; then
    abort "Please install the NVIDIA driver in the Windows host system rather than in WSL."
fi

### Parse the command line arguments ###############################################################

# Check stdout before command substitution redirects it to a pipe.
STDOUT_IS_TTY=''
if [[ -t 1 ]]; then
    STDOUT_IS_TTY=1
fi
function tty-escape() {
    if [[ -n "${STDOUT_IS_TTY}" ]]; then
        printf "\033[%sm" "$1"
    fi
}
function tty-mkbold() { tty-escape "1;$1"; }
TTY_BLUE="$(tty-mkbold 34)"
TTY_RED="$(tty-mkbold 31)"
TTY_GREEN="$(tty-mkbold 32)"
TTY_YELLOW="$(tty-mkbold 33)"
TTY_BOLD="$(tty-mkbold 39)"
TTY_DIM="$(tty-escape 90)"
TTY_RESET="$(tty-escape 0)"

SCRIPT_NAME="${0##*/}"
function usage() {
    require-commands coreutils /bin/cat
    /bin/cat <<EOS
Usage: bash ${SCRIPT_NAME} [--package=PKG] [--upgrade-only | --latest]
                                     [--server] [--proprietary | --open]
                                     [--force] [--dry-run] [--yes] [--help]

Options:
  --package PKG    Select a driver package, e.g. ${TTY_BOLD}nvidia-driver-620${TTY_RESET}.
  --upgrade-only   Keep the current driver. Fails on a fresh host.
                   APT chooses the version and may select an older one.
  --latest         Select the newest matching branch. \`--package\` takes precedence.
                   Allow fresh installs and driver switches. If the package resolves
                   to the installed driver, \`--latest\` acts like \`--upgrade-only\`.
  --server         Select server packages. Use \`--package=PKG\` to switch back to standard.
  --proprietary    Select a package name without the \`-open\` suffix.
  --open           Select a package name with the \`-open\` suffix.
  --force          Continue if GPU process inspection, termination or module removal fails.
                   A driver/library mismatch may require reloading the modules or rebooting.
  --dry-run, -n    Simulate changes using the local APT cache.
  --yes, -y        Skip confirmation, including \`kill -9\` for remaining GPU processes.
  --help, -h       Show this help and exit.

Examples:

    bash ${SCRIPT_NAME}
    bash ${SCRIPT_NAME} --package=nvidia-driver-620
    bash ${SCRIPT_NAME} --package=nvidia-driver-620-open
    bash ${SCRIPT_NAME} --package=nvidia-driver-580-server
    bash ${SCRIPT_NAME} --package=nvidia-driver-580-server-open
    bash ${SCRIPT_NAME} --upgrade-only
    bash ${SCRIPT_NAME} --latest
    bash ${SCRIPT_NAME} --latest --open
    bash ${SCRIPT_NAME} --latest --server
    bash ${SCRIPT_NAME} --latest --server --open

The installer keeps the installed package by default. On a fresh host it prefers the newest
standard package without \`-open\`. A transitional package can still install open kernel modules.

Even with a current driver, \`--latest\` and \`--upgrade-only\` add missing holds and remove stale ones.

${TTY_YELLOW}NOTE:${TTY_RESET} Stop GPU processes first. The installer unloads kernel modules and may stop display managers.
It restarts stopped services on exit unless APT removed them.

Without \`sudo\` access, the installer uses \`--dry-run\`. A privileged run refreshes APT and may
add the Graphics Drivers PPA before confirmation.

Switching drivers purges the outgoing driver packages. Some extra removals and purges are blocked.
Others require confirmation, so \`--yes\` aborts and \`--dry-run\` only reports them.
If the installation is broken, purge all NVIDIA-related packages and rerun this script.
EOS
}

DRIVER_PACKAGE_PATTERN='^nvidia-driver-[0-9]+(-server)?(-open)?$'
REQUESTED_PACKAGE=''
MODE=''
SERVER=''
FLAVOR=''
FORCE=''
DRY_RUN=''
YES=''
while [[ "$#" -gt 0 ]]; do
    ARG="$1"
    shift
    case "${ARG}" in
        --package | --package=*)
            if [[ "${ARG}" == '--package' ]]; then
                if [[ "$#" -eq 0 ]]; then
                    abort 'Option `--package` requires a driver package name.'
                fi
                REQUESTED_PACKAGE="$1"
                shift
            else
                REQUESTED_PACKAGE="${ARG#*=}"
            fi
            if [[ ! "${REQUESTED_PACKAGE}" =~ ${DRIVER_PACKAGE_PATTERN} ]]; then
                abort "Invalid NVIDIA driver package \`${REQUESTED_PACKAGE}\`." \
                    'Use a versioned name such as `nvidia-driver-620`.'
            fi
            ;;
        --upgrade-only | --latest)
            if [[ -n "${MODE}" && "${MODE}" != "${ARG#--}" ]]; then
                abort 'Both option `--upgrade-only` and `--latest` are set.'
            fi
            MODE="${ARG#--}"
            ;;
        --server)
            SERVER=1
            ;;
        --proprietary | --open)
            if [[ -n "${FLAVOR}" && "${FLAVOR}" != "${ARG#--}" ]]; then
                abort 'Both option `--proprietary` and `--open` are set.'
            fi
            FLAVOR="${ARG#--}"
            ;;
        --force)
            FORCE=1
            ;;
        --dry-run | -n)
            DRY_RUN=1
            ;;
        --yes | -y)
            YES=1
            ;;
        --help | -h)
            usage
            exit
            ;;
        *)
            usage >&2
            echo >&2
            abort "Invalid option \`${ARG}\`"
            ;;
    esac
done

### Output and user interaction ####################################################################

# From https://github.com/XuehaiPan/Dev-Setup.git
function exec-cmd() {
    if [[ -x "/usr/bin/awk" ]]; then
        printf "%s" "$@" | /usr/bin/awk \
            'BEGIN {
                RESET = "\033[0m";
                BOLD = "\033[1m";
                UNDERLINE = "\033[4m";
                UNDERLINEOFF = "\033[24m";
                RED = "\033[31m";
                GREEN = "\033[32m";
                YELLOW = "\033[33m";
                WHITE = "\033[37m";
                GRAY = "\033[90m";
                IDENTIFIER = "[_a-zA-Z][_a-zA-Z0-9]*";
                idx = 0;
                in_string = 0;
                double_quoted = 1;
                printf("%s$", RESET BOLD WHITE);
            }
            {
                for (i = 1; i <= NF; ++i) {
                    style = WHITE;
                    post_style = WHITE;
                    if (!in_string) {
                        if ($i ~ /^-/)
                            style = YELLOW;
                        else if ($i ~ /(^|\/)sudo$/ && idx == 0) {
                            style = UNDERLINE GREEN;
                            post_style = UNDERLINEOFF WHITE;
                        }
                        else if ($i ~ "^" IDENTIFIER "=" && idx == 0) {
                            style = GRAY;
                            '"if (\$i ~ \"^\" IDENTIFIER \"=[\\\"']\") {"'
                                in_string = 1;
                                double_quoted = ($i ~ "^" IDENTIFIER "=\"");
                            }
                        }
                        else if ($i ~ /^[12&]?>>?/ || $i == "\\")
                            style = RED;
                        else {
                            ++idx;
                            '"if (\$i ~ /^[\"']/) {"'
                                in_string = 1;
                                double_quoted = ($i ~ /^"/);
                            }
                            if (idx == 1)
                                style = GREEN;
                        }
                    }
                    if (in_string) {
                        if (style == WHITE)
                            style = "";
                        post_style = "";
                        '"if ((double_quoted && \$i ~ /\";?\$/ && \$i !~ /\\\\\";?\$/) || (!double_quoted && \$i ~ /';?\$/))"'
                            in_string = 0;
                    }
                    if (($i ~ /;$/ && $i !~ /\\;$/) || $i == "|" || $i == "||" || $i == "&&") {
                        if (!in_string) {
                            idx = 0;
                            if ($i !~ /;$/)
                                style = RED;
                        }
                    }
                    if ($i ~ /;$/ && $i !~ /\\;$/)
                        printf(" %s%s%s;%s", style, substr($i, 1, length($i) - 1), (in_string ? WHITE : RED), post_style);
                    else
                        printf(" %s%s%s", style, $i, post_style);
                    if ($i == "\\")
                        printf("\n\t");
                }
            }
            END {
                printf("%s\n", RESET);
            }' >&2 || true
    else
        echo "\$ $*" >&2 || true
    fi
    # Return failures outside `eval` so `bash -c` preserves the EXIT handler's function context.
    # shellcheck disable=SC2294
    eval "$@" || return "$?"
}

function ohai() {
    printf "${TTY_BLUE}==>${TTY_BOLD} %s${TTY_RESET}\n" "$*"
}

function warn() {
    printf "${TTY_RED}Warning:${TTY_RESET} %s\n" "$1" >&2
}

# From https://github.com/Homebrew/install.git
function ring-bell() {
    # Use the shell's audible bell.
    if [[ -t 1 ]]; then
        printf "\a"
    fi
}

function getc() {
    local status
    TERMINAL_STATE="$(/bin/stty -g)"
    /bin/stty raw -echo
    if IFS='' read -r -n 1 -d '' "$@"; then
        status=0
    else
        status="$?"
    fi
    /bin/stty "${TERMINAL_STATE}"
    TERMINAL_STATE=''
    return "${status}"
}

function wait-for-user() {
    local c
    ring-bell
    echo
    echo "Press ${TTY_BOLD}RETURN${TTY_RESET}/${TTY_BOLD}ENTER${TTY_RESET} to $1 or any other key to abort:"
    if [[ ! -t 0 ]]; then
        abort 'Confirmation requires an interactive terminal.'
    fi
    getc c
    if [[ "${c}" != $'\r' && "${c}" != $'\n' ]]; then
        exit 1
    fi
}

unset HAVE_SUDO_ACCESS

function have-sudo-access() {
    if [[ "${EUID:-"${UID}"}" == "0" ]]; then
        return 0
    fi

    if [[ ! -x "/usr/bin/sudo" ]]; then
        return 1
    fi

    local -a sudo_cmd=("/usr/bin/sudo")
    if [[ -n "${SUDO_ASKPASS-}" ]]; then
        sudo_cmd+=("-A")
    fi

    if [[ -z "${HAVE_SUDO_ACCESS-}" ]]; then
        ohai 'Checking `sudo` access. Use `--dry-run` to preview without privileges.' >&2
        # Probe the command itself because `sudo -v` can require a password with `NOPASSWD`.
        exec-cmd "${sudo_cmd[*]} /bin/mkdir -p /"
        HAVE_SUDO_ACCESS="$?"
    fi

    return "${HAVE_SUDO_ACCESS}"
}

### APT and driver packages ########################################################################

require-commands apt /usr/bin/apt-cache /usr/bin/apt-get /usr/bin/apt-mark
require-commands dpkg /usr/bin/dpkg /usr/bin/dpkg-query
require-commands mawk /usr/bin/awk
require-commands coreutils /usr/bin/sort /usr/bin/paste

# Keep versions, selections and incomplete packages in the snapshot checked after confirmation.
function apt-nvidia-state() {
    if ! /usr/bin/dpkg-query --show \
        --showformat='${binary:Package} ${Status} ${Version} ${source:Package} ${Provides}\n' |
        /usr/bin/awk '$1 ~ /nvidia/ && $1 ~ /-[0-9]+(-.+)?(:.+)?$/ &&
             $4 != "config-files" && $4 != "not-installed"'; then
        abort 'Failed to query installed packages with `dpkg-query`.'
    fi
}

function apt-list-nvidia-packages() {
    # Filter configured packages by dpkg selection, version or name.
    /usr/bin/awk "$@" '
        $3 != "ok" || $4 != "installed" { next }
        selection && $2 != selection { next }
        version && ($5 "") != (version "") { next }
        pattern && $1 !~ pattern { next }
        exclude && $1 ~ exclude { next }
        names && !index(" " names " ", " " $1 " ") { next }
        { print $1 }
    ' <<<"${NVIDIA_STATE}" | /usr/bin/sort | /usr/bin/paste -sd ' ' -
}

function stale-driver-holds() {
    local old_source=''
    # Older firmware and kernel builds can outlive the dependency that installed them.
    # Use source and provider metadata only for hold cleanup, never to authorize removals.
    if [[ -n "${INSTALLED_DRIVER}" && "${OLD_BRANCH}" != "${REQUESTED_BRANCH}" ]]; then
        old_source="${INSTALLED_SOURCES["${INSTALLED_DRIVER}"]}"
    fi
    /usr/bin/awk -v branch="${BRANCH_PATTERN}" -v exact="${EXACT_VERSION_PATTERN}" \
        -v managed=" ${MANAGED_PACKAGES[*]} " -v old_branch="${OLD_BRANCH_PATTERN}" \
        -v old_source="${old_source}" '
        $2 != "hold" || $3 != "ok" || $4 != "installed" { next }
        $1 ~ branch {
            if ($1 ~ exact) print $1
            next
        }
        index(managed, " " $1 " ") { print $1; next }
        !old_source || $1 !~ old_branch { next }
        $6 == old_source { print $1; next }
        # An old kernel build may provide a component of the other driver flavor.
        $1 ~ exact {
            for (i = 7; i <= NF; ++i) {
                sub(/,$/, "", $i)
                if ($i ~ /nvidia/ && $i ~ old_branch) {
                    print $1
                    next
                }
            }
        }
    ' <<<"${NVIDIA_STATE}" | /usr/bin/sort | /usr/bin/paste -sd ' ' -
}

function stale-hold-error() {
    warn 'Some old NVIDIA package holds may remain. Check `apt-mark showhold`.'
    exit "$1"
}

# Read Debian control records from `dpkg-query --status` or `apt-cache show`. Ubuntu can transition
# across branches and flavors, e.g. 615 -> 620 -> 620-open. Only a required dependency on another
# driver package establishes this relationship.
# Sort by package name in version order so both callers see the newest branch last.
function driver-targets() {
    /usr/bin/awk -v pattern="${DRIVER_PACKAGE_PATTERN}" -v arch="${NATIVE_ARCH}" '
        BEGIN { RS = ""; FS = "\n" }
        {
            # Unfold continuation lines before reading the fields of this control record.
            gsub(/\n[[:blank:]]+/, " ")
            package = depends = ver = ""
            for (i = 1; i <= NF; ++i) {
                if ($i ~ /^Architecture: / && $i != "Architecture: " arch &&
                    $i != "Architecture: all") next
                if ($i ~ /^Package: /) package = substr($i, 10)
                if ($i ~ /^Version: /) ver = substr($i, 10)
                if ($i ~ /^Depends:/) depends = substr($i, 9)
                # A partial local record can appear in APT without a repository candidate.
                if ($i ~ /^Status: / && $i !~ / ok installed$/) next
            }
            if (package !~ pattern) next
            version[package] = ver
            count = split(depends, deps, ",")
            for (i = 1; i <= count; ++i) {
                dep = deps[i]
                if (dep ~ /\|/) continue
                sub(/^[[:blank:]]+/, "", dep)
                sub(/[[:blank:]:(].*$/, "", dep)
                if (dep !~ pattern) continue
                if (package in redirect && redirect[package] != dep) {
                    print "Ambiguous NVIDIA driver dependencies for " package "." > "/dev/stderr"
                    exit 1
                }
                redirect[package] = dep
                dependency[dep] = 1
            }
        }
        END {
            for (package in version) {
                target = package
                chain = package
                while (target in redirect) {
                    if (seen[target] == package) {
                        print "Circular NVIDIA driver dependency at " target "." > "/dev/stderr"
                        exit 1
                    }
                    seen[target] = package
                    target = redirect[target]
                    chain = chain " " target
                }
                if (version[package] == "" || version[package] == "(none)") {
                    print "Missing version for " package "." > "/dev/stderr"
                    exit 1
                }
                role = package in dependency ? "dependency" : "root"
                print package, target, version[package], role, chain
            }
        }' | /usr/bin/sort -V
}

function driver-major() {
    # nvidia-driver-620             -> 620
    # nvidia-driver-620-open        -> 620
    # nvidia-driver-580-server      -> 580
    # nvidia-driver-580-server-open -> 580
    local d="${1#nvidia-driver-}"
    echo "${d%%-*}"
}

function driver-family() {
    if [[ "$1" == *-server || "$1" == *-server-open ]]; then
        echo 'server'
    else
        echo 'standard'
    fi
}

function driver-flavor() {
    # nvidia-driver-620             -> proprietary
    # nvidia-driver-620-open        -> open
    # nvidia-driver-580-server      -> proprietary
    # nvidia-driver-580-server-open -> open
    if [[ "$1" == *-open ]]; then
        echo 'open'
    else
        echo 'proprietary'
    fi
}

function driver-package() {
    local package
    package="nvidia-driver-$(driver-major "$1")"
    if [[ "$2" == server ]]; then
        package+='-server'
    fi
    if [[ "$3" == open ]]; then
        package+='-open'
    fi
    echo "${package}"
}

# Package names and APT arguments are whitespace-free words.
function contains-word() {
    [[ " $1 " == *" $2 "* ]]
}

function driver-available() {
    local target="${DRIVER_TARGETS["$1"]:-}"
    [[ -n "${target}" && -n "${DRIVER_VERSIONS["${target}"]:-}" ]]
}

function package-conflict() {
    local message="Option \`$1\` conflicts with package \`${REQUESTED_PACKAGE}\` ($2)."
    local suggested
    suggested="$(driver-package "${REQUESTED_PACKAGE}" "$3" "${FLAVOR:-${PACKAGE_FLAVOR}}")"
    if /usr/bin/apt-cache show --no-all-versions "${suggested}:${NATIVE_ARCH}" &>/dev/null; then
        message+=" Did you mean \`${suggested}\`?"
    fi
    abort "${message}"
}

# Read the installed dependency tree from dpkg status alone. Repository candidates can point
# to a different driver. Let APT decide which components actually need replacing.
function installed-driver-components() {
    "${APT_PREFIX[@]}" /usr/bin/apt-cache depends --recurse --important \
        -o Dir::State::lists=/dev/null -o Dir::Cache::pkgcache= "$@" |
        /usr/bin/awk -v packages=" ${NVIDIA_PACKAGES} " -v arch="${NATIVE_ARCH}" '
            /^nvidia-fabricmanager-/ { next }
            /^[^[:space:]]/ && NF == 1 && /nvidia/ {
                if (index(packages, " " $1 ":" arch " ")) $1 = $1 ":" arch
                if (index(packages, " " $1 " ")) print $1
            }' | /usr/bin/sort -u
}

# Keep only APT operation records. Preserve solver failures even without any operations.
function apt-operations() {
    # APT omits the native architecture even when dpkg qualifies a multiarch package.
    LC_ALL=C "${APT_PREFIX[@]}" /usr/bin/apt-get --simulate "$@" |
        /usr/bin/awk -v packages=" ${NVIDIA_PACKAGES} " -v arch="${NATIVE_ARCH}" '
            $1 == "Inst" || $1 == "Conf" || $1 == "Remv" || $1 == "Purg" {
                if (index(packages, " " $2 ":" arch " ")) $2 = $2 ":" arch
                print
            }'
}

# Only status 1 means the comparison is false. Other failures must stop selection.
function compare-versions() {
    if /usr/bin/dpkg --compare-versions "$1" "$2" "$3"; then
        return 0
    elif [[ "$?" -ne 1 ]]; then
        abort 'Failed to compare driver versions with `dpkg`.' "Check \`$1 $2 $3\`."
    fi
    return 1
}

# Server and standard releases on the same branch may have different patch levels.
function driver-is-older() {
    if [[ "${OLD_BRANCH}" == "${REQUESTED_BRANCH}" ]]; then
        compare-versions "${REQUESTED_DRIVER_VERSION}" lt "${INSTALLED_DRIVER_VERSION}"
    else
        compare-versions "${REQUESTED_BRANCH}" lt "${OLD_BRANCH}"
    fi
}

# Honor APT policy for an explicit alias. Only add other aliases when they can be upgraded.
function alias-needs-update() {
    local package="$1"
    if [[ "${DRIVER_TARGETS["${package}"]:-}" != "${INSTALLED_DRIVER}" ||
        "${INSTALLED_VERSIONS["${package}"]}" == "${DRIVER_VERSIONS["${package}"]}" ]]; then
        return 1
    elif [[ "${package}" == "${EXPLICIT_PACKAGE}" ]]; then
        return 0
    fi
    compare-versions "${INSTALLED_VERSIONS["${package}"]}" lt "${DRIVER_VERSIONS["${package}"]}"
}

function list-drivers() {
    local package target version installed prefix color status flavor suffix
    ohai "Available NVIDIA drivers (${PACKAGE_FAMILY} family):"
    for package in "${FAMILY_DRIVERS[@]}"; do
        target="${DRIVER_TARGETS["${package}"]}"
        version="${DRIVER_VERSIONS["${package}"]}"
        installed="${INSTALLED_VERSIONS["${package}"]:-}"
        flavor="$(driver-flavor "${package}")"
        color=''
        if [[ "${flavor}" != "${PACKAGE_FLAVOR}" ]]; then
            color="${TTY_DIM}"
        fi
        suffix=''
        if [[ -z "${installed}" && ("${package}" == "${LATEST_DRIVER}" ||
            "${package}" == "${LATEST_FALLBACK}") ]]; then
            suffix="${color} (latest ${PACKAGE_FAMILY} ${flavor})${TTY_RESET}"
        fi
        if [[ "${package}" != "${target}" ]]; then
            suffix+="${TTY_DIM} (transitional to ${target})${TTY_RESET}"
            if ! driver-available "${package}"; then
                suffix+="${TTY_DIM} (unavailable)${TTY_RESET}"
            fi
        fi

        prefix="    "
        if [[ "${package}" == "${REQUESTED_PACKAGE}" ]]; then
            prefix="--> "
        elif [[ "${package}" == "${INSTALLED_PACKAGE}" && -n "${REQUESTED_DRIVER:-}" &&
            "${INSTALLED_DRIVER}" != "${REQUESTED_DRIVER}" ]]; then
            prefix="<-- "
        fi
        if [[ "${package}" == "${LATEST_DRIVER}" &&
            (-z "${installed}" || "${installed}" == "${version}") ]]; then
            color="${TTY_GREEN}"
        elif [[ -n "${installed}" && -z "${color}" ]]; then
            color="${TTY_BOLD}"
        fi
        if [[ -n "${installed}" ]]; then
            if [[ "${version}" == "${installed}" ]]; then
                if [[ "${package}" == "${REQUESTED_PACKAGE}" ]]; then
                    prefix="--- "
                fi
                status="up-to-date"
            elif [[ "${package}" == "${REQUESTED_PACKAGE}" ]] &&
                compare-versions "${installed}" lt "${version}"; then
                status="upgradable to [${version}]"
            else
                status="candidate [${version}]"
            fi
            suffix=" ${TTY_YELLOW}[installed]${TTY_RESET} (${status})${suffix}"
            version="${installed}"
        fi
        echo "${prefix}${color}${package} [${version}]${TTY_RESET}${suffix}"
    done
}

function check-nvidia-state() {
    local state
    state="$(apt-nvidia-state)"
    if [[ "${state}" != "${NVIDIA_STATE}" ]]; then
        abort 'The installed NVIDIA packages changed. Rerun the installer to review a new plan.'
    fi
}

# A conflict alone does not make a package part of the installed driver.
function is-managed-removal() {
    local package="$1"
    # Only an unrequested alias can be retired while updating the same driver.
    if [[ "${package%%:*}" =~ ${DRIVER_PACKAGE_PATTERN} ]]; then
        if [[ "${INSTALLED_DRIVER}" != "${REQUESTED_DRIVER}" ]] ||
            contains-word "${REQUESTED_CHAIN}" "${package%%:*}"; then
            return 1
        fi
    fi
    if contains-word "${MANAGED_PACKAGES[*]}" "${package}"; then
        return 0
    fi
    # A co-installed architecture may go only if APT also removes the managed copy.
    [[ "${package}" == *:* ]] &&
        /usr/bin/awk -v prefix="${package%%:*}:" -v managed=" ${MANAGED_PACKAGES[*]} " '
            ($1 == "Remv" || $1 == "Purg") && index($2, prefix) == 1 &&
                index(managed, " " $2 " ") { found = 1 }
            END { exit !found }' <<<"${APT_PLAN}"
}

# Validate tentative upgrades and the accepted plan alike. Extra driver packages from an
# optional upgrade must not prevent the mandatory request from succeeding.
function check-planned-drivers() {
    local operation package name details requirements=''
    local -A installing=()
    local -a expected=("${REQUESTED_DRIVER}")
    if [[ -n "${ALIAS_ONLY}" ]]; then
        expected=("${APT_PACKAGES[@]}" "$@")
        for package in "${expected[@]}"; do
            requirements+="${DRIVER_CHAINS["${package%%:*}"]} "
        done
    fi
    while read -r operation package details; do
        # Optional and mandatory plans have separate removal checks.
        if [[ "${operation}" == Remv || "${operation}" == Purg ]]; then
            continue
        fi
        name="${package%%:*}"
        if [[ -n "${ALIAS_ONLY}" ]]; then
            if [[ "${name}" == "${REQUESTED_DRIVER}" ]] ||
                ! contains-word "${requirements}" "${name}"; then
                echo "APT would also change \`${package}\` during a metapackage upgrade." >&2
                return 1
            fi
        fi
        if [[ ! "${name}" =~ ${DRIVER_PACKAGE_PATTERN} ]]; then
            continue
        fi
        # `Conf` alone can configure an old unpacked driver with the new candidate listed.
        if [[ "${package}" == *:* && "${package##*:}" != "${NATIVE_ARCH}" ]]; then
            echo "APT would configure a foreign driver \`${package}\` on \`${NATIVE_ARCH}\`." >&2
            return 1
        fi
        if [[ "${DRIVER_TARGETS["${name}"]:-}" != "${REQUESTED_DRIVER}" ||
            ("${operation}" == Conf && "${installing["${name}"]:-}" != "${package}") ]]; then
            echo "APT would configure an unexpected driver \`${package}\`." \
                'Run `dpkg --audit` and repair the packages before retrying.' >&2
            return 1
        fi
        if [[ "${details}" != *"(${DRIVER_VERSIONS["${name}"]} "* ]]; then
            echo "APT did not select the expected version of \`${package}\`." \
                'Check `apt-cache policy` before retrying.' >&2
            return 1
        fi
        installing["${name}"]="${package}"
    done
    for package in "${expected[@]}"; do
        name="${package%%:*}"
        if [[ -z "${installing["${name}"]:-}" ]]; then
            echo "APT did not select \`${name}\` [${DRIVER_VERSIONS["${name}"]}]." \
                'Check `apt-cache policy` and repair the package state before retrying.' >&2
            return 1
        fi
    done
}

# Simulate the mandatory request plus any optional upgrades passed by the caller.
# Prefer a plan that respects existing holds, including alternate dependencies.
function driver-plan() {
    local plan operation package holds=''
    local -a request=("${APT_OPTIONS[@]}" "${APT_PACKAGES[@]}" "$@")
    if ! plan="$(apt-operations --allow-change-held-packages "${request[@]}")"; then
        if [[ -z "${HELD_PACKAGES}" || "${#APT_PACKAGES[@]}" -eq 0 ]]; then
            return 1
        fi
        # Ubuntu 26.04's default solver can keep holds even with `--ignore-hold`.
        ohai 'Retrying the APT simulation to check which NVIDIA holds need to be released.' >&2
        if ! plan="$(apt-operations --solver=internal --ignore-hold --allow-change-held-packages \
            "${request[@]}")"; then
            return 1
        fi
        if ! holds="$("${APT_PREFIX[@]}" /usr/bin/apt-mark showhold | /usr/bin/paste -sd ' ' -)"; then
            # A failed inspection must stop even a tentative optional upgrade.
            echo 'Failed to read `apt-mark showhold`.' >&2
            return 2
        fi
    fi

    if [[ "$#" -gt 0 ]] && ! check-planned-drivers "$@" <<<"${plan}" 2>/dev/null; then
        return 1
    fi
    while read -r operation package _; do
        # A solver retry ignores all holds. Off-branch applications must keep theirs even
        # when upgrading them would satisfy a new driver dependency.
        if [[ -n "${holds}" && "${operation}" != Conf ]] &&
            contains-word "${holds}" "${package}" &&
            ! contains-word "${HELD_PACKAGES}" "${package}"; then
            warn "APT would change the unrelated held package \`${package}\`."
            return 1
        fi
        if [[ "${operation}" == Inst && ! "${package}" =~ ${BRANCH_PATTERN} ]] &&
            contains-word "${HELD_PACKAGES}" "${package}" &&
            ! contains-word "${MANAGED_PACKAGES[*]}" "${package}"; then
            warn "APT would change the unrelated held package \`${package}\`."
            return 1
        fi
        # If optional upgrades introduce a removal, let APT try the required change alone.
        if [[ "$#" -gt 0 && ("${operation}" == Remv || "${operation}" == Purg) ]] &&
            ! contains-word "${APT_PACKAGES[*]}" "${package}-"; then
            return 1
        fi
    done <<<"${plan}"
    echo "${plan}"
}

function check-apt-plan() {
    if [[ "$1" != "${APT_PLAN}" ]]; then
        abort 'The APT transaction changed. Rerun the installer to review a new plan.'
    fi
}

function check-confirmed-plan() {
    local plan
    check-nvidia-state
    if ! plan="$(driver-plan)"; then
        abort 'Failed to recheck the APT transaction. Resolve the package errors before retrying.'
    fi
    check-apt-plan "${plan}"
}

function nvidia-pids() {
    local pids status
    local -a devices=(/dev/nvidia*)
    if [[ "${#devices[@]}" -eq 0 ]]; then
        return 0
    fi

    # `lsof` returns 1 if any device is idle, even when it lists PIDs for other devices.
    if pids="$(/usr/bin/sudo /usr/bin/lsof -t "${devices[@]}" 2>&1)"; then
        status=0
    else
        status="$?"
    fi
    if [[ "${status}" -gt 1 ||
        (-n "${pids}" && ! "${pids}" =~ ^[1-9][0-9]*($'\n'[1-9][0-9]*)*$) ]]; then
        echo "Failed to inspect NVIDIA devices with \`lsof\` (exit ${status}). ${pids}" >&2
        return 1
    fi
    # Compare PID sets across the confirmation prompt regardless of `lsof` output order.
    if [[ -n "${pids}" ]] && ! pids="$(/usr/bin/sort -nu <<<"${pids}")"; then
        echo 'Failed to sort NVIDIA process IDs.' >&2
        return 1
    fi
    echo "${pids//$'\n'/ }"
}

# `ps` can succeed with only some of the requested PIDs, in a different order from `lsof`.
function nvidia-processes() {
    /bin/ps --format=pid,user,comm --pid="$1" |
        /usr/bin/awk -v pids="$1" '
            { listed[$1] = 1; print }
            END {
                split(pids, requested)
                for (i in requested) if (!(requested[i] in listed)) exit 1
            }'
}

# Retry advice applies only when the installer stops.
function gpu-process-error() {
    if [[ -z "${FORCE}" ]]; then
        abort "$@"
    fi
    warn "$1 Continuing with \`--force\`."
}

function nvidia-modules() {
    # Only unload GPU driver modules. Leave platform drivers like `nvidia_wmi_ec_backlight` alone.
    /usr/bin/awk '$1 ~ /^nvidia(_(drm|modeset|peermem|uvm))?$/ { print $1 }' |
        /usr/bin/paste -sd ' ' -
}

function show-nvidia-module-tree() {
    ohai 'NVIDIA kernel module tree (reference counts in brackets)'
    /usr/bin/awk '
        function show(mod, indent, i, n, users) {
            printf "%s%s [%s]\n", indent, mod, (mod in refs ? refs[mod] : "?")
            if (mod in path) return
            path[mod] = 1
            n = split(held_by[mod], users, ",")
            for (i = 1; i <= n; ++i) show(users[i], indent "    ")
            delete path[mod]
        }
        { refs[$1] = $3; held_by[$1] = $4 }
        END { if ("nvidia" in refs) show("nvidia", "") }'
}

function service-activity() {
    local status
    if /usr/sbin/service "$1" status &>/dev/null; then
        echo "active"
        return
    else
        status="$?"
    fi

    # Status 3 means stopped. SysV also uses 1 and 2 for stale PID and lock files.
    if [[ "${status}" -eq 3 || (! -d "/run/systemd/system" && "${status}" -le 2) ]]; then
        echo "inactive"
    elif [[ -d "/run/systemd/system" && "${status}" -eq 4 ]]; then
        echo "not-found"
    else
        abort "Failed to check \`service $1 status\` (exit ${status})."
    fi
}

### Detect the installed driver ####################################################################

APT_FAILURE='APT simulation failed. Resolve the package errors before retrying.'
NATIVE_ARCH="$(/usr/bin/dpkg --print-architecture)"
NVIDIA_STATE="$(apt-nvidia-state)"
INSTALLED_DRIVERS=()
INCOMPLETE_DRIVERS=()
declare -A INSTALLED_SOURCES=()
while read -r PACKAGE _ PACKAGE_ERROR PACKAGE_STATE _ PACKAGE_SOURCE _; do
    if [[ ! "${PACKAGE%%:*}" =~ ${DRIVER_PACKAGE_PATTERN} ]]; then
        continue
    fi
    if [[ "${PACKAGE}" == *:* && "${PACKAGE##*:}" != "${NATIVE_ARCH}" ]]; then
        abort "Found foreign driver \`${PACKAGE}\`. Check the installed driver packages."
    fi
    if [[ "${PACKAGE_ERROR} ${PACKAGE_STATE}" == 'ok installed' ]]; then
        INSTALLED_DRIVERS+=("${PACKAGE}")
        INSTALLED_SOURCES["${PACKAGE%%:*}"]="${PACKAGE_SOURCE}"
    else
        INCOMPLETE_DRIVERS+=("${PACKAGE}")
    fi
done <<<"${NVIDIA_STATE}"

declare -A INSTALLED_VERSIONS=()
INSTALLED_PACKAGE=''
INSTALLED_DRIVER=''
INSTALLED_DRIVER_VERSION=''
if [[ "${#INSTALLED_DRIVERS[@]}" -gt 0 ]]; then
    # The installed version can have different dependencies from the current APT candidate.
    if ! INSTALLED_TARGETS="$(
        /usr/bin/dpkg-query --status "${INSTALLED_DRIVERS[@]}" | driver-targets
    )" || [[ -z "${INSTALLED_TARGETS}" ]]; then
        abort 'Failed to read installed driver dependencies.'
    fi
    # A dependency can have a different suffix. Preserve the top-level package name.
    # If several installed names lead to the same driver, prefer the newest top-level name.
    while read -r PACKAGE PACKAGE_TARGET PACKAGE_VERSION ROLE _; do
        if [[ -n "${INSTALLED_DRIVER}" && "${INSTALLED_DRIVER}" != "${PACKAGE_TARGET}" ]]; then
            abort "Multiple NVIDIA driver packages are installed: ${INSTALLED_DRIVERS[*]}." \
                "Check \`dpkg -l 'nvidia-driver-*'\` and resolve the conflict before retrying."
        fi
        INSTALLED_DRIVER="${PACKAGE_TARGET}"
        INSTALLED_VERSIONS["${PACKAGE}"]="${PACKAGE_VERSION}"
        if [[ "${ROLE}" == root ]]; then
            INSTALLED_PACKAGE="${PACKAGE}"
        fi
    done <<<"${INSTALLED_TARGETS}"
    # An alias can become unpacked between the initial snapshot and `dpkg-query --status`.
    if [[ "${#INSTALLED_VERSIONS[@]}" -ne "${#INSTALLED_DRIVERS[@]}" ]]; then
        abort 'The installed NVIDIA packages changed. Rerun the installer to review a new plan.'
    fi
    INSTALLED_DRIVER_VERSION="${INSTALLED_VERSIONS["${INSTALLED_DRIVER}"]:-}"
    if [[ -z "${INSTALLED_DRIVER_VERSION}" ]]; then
        abort "Missing driver dependency for ${INSTALLED_DRIVERS[*]}." \
            'Run `dpkg --audit` and repair the packages before retrying.'
    fi
fi
if [[ "${#INCOMPLETE_DRIVERS[@]}" -gt 0 ]]; then
    if [[ -z "${INSTALLED_DRIVER}" ]]; then
        abort "Incomplete NVIDIA driver installation: ${INCOMPLETE_DRIVERS[*]}." \
            'Run `dpkg --audit` and repair the packages before retrying.'
    fi
    warn "Incomplete driver packages: ${INCOMPLETE_DRIVERS[*]}. Using \`${INSTALLED_DRIVER}\`."
fi

if [[ "${MODE}" == "upgrade-only" && -z "${INSTALLED_DRIVER}" ]]; then
    abort 'Option `--upgrade-only` requires an installed NVIDIA driver.' \
        'Drop `--upgrade-only` to install one.'
fi

# Choose by package name. Resolve the selected name only for the actual driver transaction.
# An empty name has neither suffix, so a fresh host defaults to standard proprietary packages.
INSTALLED_PACKAGE_FLAVOR="$(driver-flavor "${INSTALLED_PACKAGE}")"
INSTALLED_PACKAGE_FAMILY="$(driver-family "${INSTALLED_PACKAGE}")"
PACKAGE_FLAVOR="${FLAVOR:-${INSTALLED_PACKAGE_FLAVOR}}"
PACKAGE_FAMILY="${INSTALLED_PACKAGE_FAMILY}"
if [[ -n "${REQUESTED_PACKAGE}" ]]; then
    PACKAGE_FAMILY="$(driver-family "${REQUESTED_PACKAGE}")"
    PACKAGE_FLAVOR="$(driver-flavor "${REQUESTED_PACKAGE}")"
    if [[ -n "${SERVER}" && "${PACKAGE_FAMILY}" != 'server' ]]; then
        package-conflict --server 'standard family' server
    elif [[ -n "${FLAVOR}" && "${PACKAGE_FLAVOR}" != "${FLAVOR}" ]]; then
        package-conflict "--${FLAVOR}" "${PACKAGE_FLAVOR} flavor" "${PACKAGE_FAMILY}"
    fi
elif [[ -n "${SERVER}" ]]; then
    PACKAGE_FAMILY='server'
fi

### Prepare APT ####################################################################################

if [[ -z "${DRY_RUN}" ]]; then
    require-commands coreutils /bin/mkdir
    if ! have-sudo-access; then
        warn 'No `sudo` access. Falling back to `--dry-run`. No changes will be made.'
        DRY_RUN=1
    fi
fi

# Read candidates and simulate with the same APT configuration used for installation.
APT_PREFIX=()
if [[ -z "${DRY_RUN}" ]]; then
    require-commands sudo /usr/bin/sudo
    require-commands coreutils /bin/sleep /bin/stty
    require-commands init-system-helpers /usr/sbin/service
    if [[ -d "/run/systemd/system" ]]; then
        require-commands systemd /bin/systemctl
    fi
    require-commands lsof /usr/bin/lsof
    require-commands procps /bin/ps /bin/kill
    require-commands kmod /bin/lsmod /sbin/modprobe

    APT_PREFIX=(/usr/bin/sudo)
    exec-cmd '/usr/bin/sudo /usr/bin/apt-get update'
    if ! APT_POLICY="$(/usr/bin/sudo /usr/bin/apt-cache policy)"; then
        abort 'Failed to read `apt-cache policy`.'
    fi
    if [[ "${APT_POLICY}" != *graphics-drivers/ppa/ubuntu* ]]; then
        require-commands software-properties-common /usr/bin/add-apt-repository
        exec-cmd '/usr/bin/sudo /usr/bin/add-apt-repository ppa:graphics-drivers/ppa --yes'
        exec-cmd '/usr/bin/sudo /usr/bin/apt-get update'
    fi
    echo
fi

### Query and list available driver packages #######################################################

declare -A DRIVER_TARGETS=() DRIVER_VERSIONS=() DRIVER_CHAINS=()
FAMILY_DRIVERS=()
if ! DRIVER_CANDIDATES="$(
    "${APT_PREFIX[@]}" /usr/bin/apt-cache show --no-all-versions "${DRIVER_PACKAGE_PATTERN}" |
        driver-targets
)"; then
    abort 'Failed to query NVIDIA driver candidates with `apt-cache show`.'
elif [[ -z "${DRIVER_CANDIDATES}" ]]; then
    abort 'No available drivers found from APT.'
fi
while read -r PACKAGE PACKAGE_TARGET PACKAGE_VERSION _ PACKAGE_CHAIN; do
    DRIVER_TARGETS["${PACKAGE}"]="${PACKAGE_TARGET}"
    DRIVER_CHAINS["${PACKAGE}"]="${PACKAGE_CHAIN}"
    DRIVER_VERSIONS["${PACKAGE}"]="${PACKAGE_VERSION}"
    if [[ "$(driver-family "${PACKAGE}")" == "${PACKAGE_FAMILY}" ]]; then
        FAMILY_DRIVERS+=("${PACKAGE}")
    fi
done <<<"${DRIVER_CANDIDATES}"

if [[ -n "${REQUESTED_PACKAGE}" ]] && ! driver-available "${REQUESTED_PACKAGE}"; then
    abort "Unable to locate a driver for package \`${REQUESTED_PACKAGE}\`."
fi

# Pick each flavor's latest branch within the effective family, never across families.
LATEST_DRIVER=''
LATEST_FALLBACK=''
for DRIVER in "${FAMILY_DRIVERS[@]}"; do
    # A transitional package is selectable when its final driver is available.
    if ! driver-available "${DRIVER}"; then
        continue
    fi
    if [[ "$(driver-flavor "${DRIVER}")" == "${PACKAGE_FLAVOR}" ]]; then
        LATEST_DRIVER="${DRIVER}"
    else
        LATEST_FALLBACK="${DRIVER}"
    fi
done

# Only a fresh install without an explicit flavor may fall back to another flavor.
if [[ -z "${LATEST_DRIVER}" && -n "${LATEST_FALLBACK}" &&
    -z "${FLAVOR}" && -z "${INSTALLED_DRIVER}" ]]; then
    warn "No \`${PACKAGE_FLAVOR}\` drivers available. Falling back to \`${LATEST_FALLBACK}\`."
    LATEST_DRIVER="${LATEST_FALLBACK}"
    PACKAGE_FLAVOR="$(driver-flavor "${LATEST_DRIVER}")"
fi
if [[ -z "${LATEST_DRIVER}" ]]; then
    if [[ -z "${LATEST_FALLBACK}" ]]; then
        abort "No \`${PACKAGE_FAMILY}\` driver candidates available from APT." \
            'Refresh the cache with `sudo apt-get update` or use `--package=PKG`.'
    fi
    list-drivers
    MISSING_FLAVOR="No \`${PACKAGE_FAMILY} ${PACKAGE_FLAVOR}\` driver candidates available"
    if [[ -n "${FLAVOR}" ]]; then
        abort "${MISSING_FLAVOR} from APT. Drop \`--${FLAVOR}\` or use \`--package=PKG\`."
    fi
    OPPOSITE_FLAVOR="$(driver-flavor "${LATEST_FALLBACK}")"
    abort "${MISSING_FLAVOR} from APT to upgrade \`${INSTALLED_DRIVER}\`." \
        "Use \`--${OPPOSITE_FLAVOR}\` to switch flavors or pass \`--package=PKG\`."
fi

EXPLICIT_PACKAGE="${REQUESTED_PACKAGE}"
if [[ -z "${REQUESTED_PACKAGE}" ]]; then
    if [[ "${MODE}" == "latest" || -z "${INSTALLED_DRIVER}" ]]; then
        REQUESTED_PACKAGE="${LATEST_DRIVER}"
    elif [[ "${INSTALLED_PACKAGE_FLAVOR}" != "${PACKAGE_FLAVOR}" ||
        "${INSTALLED_PACKAGE_FAMILY}" != "${PACKAGE_FAMILY}" ]]; then
        REQUESTED_PACKAGE="$(driver-package "${INSTALLED_DRIVER}" "${PACKAGE_FAMILY}" \
            "${PACKAGE_FLAVOR}")"
        if ! driver-available "${REQUESTED_PACKAGE}"; then
            abort "Cannot switch \`${INSTALLED_DRIVER}\` to the selected variant." \
                "\`${REQUESTED_PACKAGE}\` is unavailable. Use \`--latest\` to select another branch."
        fi
    else
        if ! driver-available "${INSTALLED_PACKAGE}" ||
            [[ "${DRIVER_TARGETS["${INSTALLED_PACKAGE}"]}" != "${INSTALLED_DRIVER}" ]]; then
            list-drivers
            abort "APT no longer offers \`${INSTALLED_PACKAGE}\` with the same underlying driver." \
                'Omit `--upgrade-only` and use `--latest` or `--package=PKG` to switch drivers.'
        fi
        REQUESTED_PACKAGE="${INSTALLED_PACKAGE}"
    fi
fi

REQUESTED_DRIVER="${DRIVER_TARGETS["${REQUESTED_PACKAGE}"]}"
if [[ "${REQUESTED_DRIVER}" != "${REQUESTED_PACKAGE}" ]]; then
    ohai "Package ${REQUESTED_PACKAGE} installs ${REQUESTED_DRIVER}."
fi
REQUESTED_DRIVER_VERSION="${DRIVER_VERSIONS["${REQUESTED_DRIVER}"]}"

# Compare effective drivers so an equivalent transitional package never triggers a purge.
if [[ "${MODE}" == "upgrade-only" && "${INSTALLED_DRIVER}" != "${REQUESTED_DRIVER}" ]]; then
    abort 'Option `--upgrade-only` cannot change the driver package from' \
        "\`${INSTALLED_DRIVER}\` to \`${REQUESTED_DRIVER}\`." \
        'Drop `--upgrade-only` to switch packages.'
fi

OLD_BRANCH="$(driver-major "${INSTALLED_DRIVER}")"
REQUESTED_BRANCH="$(driver-major "${REQUESTED_DRIVER}")"

list-drivers

# Match the whole branch before any suffix, architecture qualifier or end of name.
OLD_BRANCH_PATTERN="-${OLD_BRANCH}(-.+)?(:.+)?$"
BRANCH_PATTERN="-${REQUESTED_BRANCH}(-.+)?(:.+)?$"
EXACT_VERSION_PATTERN='(^|-)[0-9]+[.][0-9]+[.][0-9]+(-|:|$)'
HOLD_FILTER=(-v pattern="${BRANCH_PATTERN}" -v exclude="${EXACT_VERSION_PATTERN}")
REQUESTED_CHAIN="${DRIVER_CHAINS["${REQUESTED_PACKAGE}"]}"

### Plan the driver installation ###################################################################

NVIDIA_PACKAGES="$(apt-list-nvidia-packages)"
HELD_PACKAGES="$(apt-list-nvidia-packages -v selection=hold)"

# Keep mandatory driver changes separate from optional, installed companion upgrades. Pass names
# to APT and let it choose versions and dependencies. A trailing minus removes an outgoing package.
ALIAS_ONLY=''
APT_PACKAGES=()
OPTIONAL_PACKAGES=()
MANAGED_PACKAGES=("${INSTALLED_DRIVERS[@]}")
read -r -a CONFIGURED_PACKAGES <<<"${NVIDIA_PACKAGES}"
if [[ -z "${INSTALLED_DRIVER}" ]]; then
    APT_OPTIONS=(install --yes)
    APT_PACKAGES=("${REQUESTED_PACKAGE}")
elif [[ "${INSTALLED_DRIVER}" == "${REQUESTED_DRIVER}" ]]; then
    APT_OPTIONS=(install --only-upgrade --yes)
    if [[ "${INSTALLED_DRIVER_VERSION}" == "${REQUESTED_DRIVER_VERSION}" ]]; then
        ALIAS_ONLY=1
    fi
    # An installed alias outside the selected chain must never block a requested update,
    # even if the underlying driver is already current.
    for PACKAGE in "${INSTALLED_DRIVERS[@]}"; do
        PACKAGE_NAME="${PACKAGE%%:*}"
        if [[ "${PACKAGE_NAME}" == "${INSTALLED_DRIVER}" ]]; then
            if [[ -n "${ALIAS_ONLY}" ]]; then
                continue
            fi
        elif ! alias-needs-update "${PACKAGE_NAME}"; then
            continue
        fi
        if contains-word "${REQUESTED_CHAIN}" "${PACKAGE_NAME}"; then
            APT_PACKAGES+=("${PACKAGE}")
        else
            OPTIONAL_PACKAGES+=("${PACKAGE}")
        fi
    done
    if [[ -z "${MODE}" && ("${#APT_PACKAGES[@]}" -gt 0 || "${#OPTIONAL_PACKAGES[@]}" -gt 0) ]]; then
        echo
        ohai "The requested driver ${REQUESTED_DRIVER} is already installed." \
            'Rerun this command with `--upgrade-only` to upgrade.'
        exit
    fi
else
    APT_OPTIONS=(install --purge --yes)
    for PACKAGE in "${INSTALLED_DRIVERS[@]}"; do
        PACKAGE_NAME="${PACKAGE%%:*}"
        if [[ "${PACKAGE_NAME}" == "${REQUESTED_PACKAGE}" ]]; then
            continue
        elif contains-word "${REQUESTED_CHAIN}" "${PACKAGE_NAME}"; then
            # An installed name may become a link in the requested transition.
            APT_PACKAGES+=("${PACKAGE}")
        else
            APT_PACKAGES+=("${PACKAGE}-")
        fi
    done

    if [[ "${OLD_BRANCH}" != "${REQUESTED_BRANCH}" ]]; then
        for PACKAGE in "${CONFIGURED_PACKAGES[@]}"; do
            # The branch can follow a variant, as in `nvidia-fabricmanager-dev-580`.
            if [[ "${PACKAGE}" == nvidia-fabricmanager-* &&
                "${PACKAGE}" =~ ${OLD_BRANCH_PATTERN} ]]; then
                MANAGED_PACKAGES+=("${PACKAGE}")
                APT_PACKAGES+=("${PACKAGE}-")
                ohai "Removing ${PACKAGE} and its configuration files on this branch change."
            fi
        done
    fi
    APT_PACKAGES+=("${REQUESTED_PACKAGE}")
fi

if [[ -n "${INSTALLED_DRIVER}" && -z "${ALIAS_ONLY}" &&
    "${#CONFIGURED_PACKAGES[@]}" -gt "${#MANAGED_PACKAGES[@]}" ]]; then
    if ! COMPONENTS="$(installed-driver-components "${MANAGED_PACKAGES[@]}")"; then
        abort 'Failed to query installed driver dependencies with `apt-cache depends`.'
    fi
    while read -r PACKAGE; do
        if [[ -n "${PACKAGE}" && ! "${PACKAGE%%:*}" =~ ${DRIVER_PACKAGE_PATTERN} &&
            ("${OLD_BRANCH}" != "${REQUESTED_BRANCH}" || "${PACKAGE}" =~ ${BRANCH_PATTERN}) ]]; then
            MANAGED_PACKAGES+=("${PACKAGE}")
        fi
    done <<<"${COMPONENTS}"

    # Only offer same-branch upgrades for companions we are keeping.
    if [[ "${OLD_BRANCH}" == "${REQUESTED_BRANCH}" ]]; then
        if ! UPGRADABLE_PACKAGES="$(
            "${APT_PREFIX[@]}" /usr/bin/apt-cache policy '?and(?upgradable,?name(nvidia))' |
                /usr/bin/awk '/^[^[:space:]]+:$/ { sub(/:$/, ""); print }' |
                /usr/bin/paste -sd ' ' -
        )"; then
            abort 'Failed to query upgradable packages with `apt-cache policy`.'
        fi
        for PACKAGE in "${CONFIGURED_PACKAGES[@]}"; do
            # On a switch, let the new driver pull in any dependencies it still needs.
            if [[ "${INSTALLED_DRIVER}" != "${REQUESTED_DRIVER}" ]] &&
                contains-word "${MANAGED_PACKAGES[*]}" "${PACKAGE}"; then
                continue
            fi
            if [[ "${PACKAGE}" =~ ${BRANCH_PATTERN} &&
                ! "${PACKAGE%%:*}" =~ ${DRIVER_PACKAGE_PATTERN} ]] &&
                contains-word "${UPGRADABLE_PACKAGES}" "${PACKAGE%:"${NATIVE_ARCH}"}"; then
                OPTIONAL_PACKAGES+=("${PACKAGE}")
            fi
        done
    fi
fi

check-nvidia-state
if [[ "${#APT_PACKAGES[@]}" -eq 0 && "${#OPTIONAL_PACKAGES[@]}" -eq 0 ]]; then
    echo
    ohai "Your NVIDIA driver is already up-to-date."
elif APT_PLAN="$(driver-plan "${OPTIONAL_PACKAGES[@]}")"; then
    APT_PACKAGES+=("${OPTIONAL_PACKAGES[@]}")
elif [[ "$?" -eq 2 || "${#OPTIONAL_PACKAGES[@]}" -eq 0 ]]; then
    abort "${APT_FAILURE}"
else
    for PACKAGE in "${OPTIONAL_PACKAGES[@]}"; do
        warn "Skipping the optional upgrade of \`${PACKAGE}\`."
    done
    if [[ "${#APT_PACKAGES[@]}" -eq 0 ]]; then
        ohai 'No compatible metapackage upgrades are available.'
    elif ! APT_PLAN="$(driver-plan)"; then
        abort "${APT_FAILURE}"
    fi
fi

### Restore the terminal, services and holds on exit ################################################

SERVICES_TO_START=()
TERMINAL_STATE=''
APT_SUCCEEDED=''
RESTORE_APT_HOLDS=''

# APT may add or remove a service. A stopped service still exists.
function service-load-state() {
    if [[ -d "/run/systemd/system" ]]; then
        /bin/systemctl show -p LoadState --value "$1.service"
    elif [[ -x "/etc/init.d/$1" ]]; then
        echo "loaded"
    else
        echo "not-found"
    fi
}

# Restart services in reverse order. Roll back holds only until package changes are complete.
function restore-system-state() {
    local exit_status="$?"
    trap '' HUP INT TERM # finish all restarts and hold recovery even if interrupted
    local index service_name load_state activity holds

    # A signal can interrupt `getc` while the terminal is in raw mode.
    if [[ -n "${TERMINAL_STATE}" && "${exit_status}" -ne 0 ]]; then
        if ! /bin/stty "${TERMINAL_STATE}"; then
            warn 'Could not restore the terminal. Run `stty sane`.'
        fi
    fi

    for ((index = ${#SERVICES_TO_START[@]} - 1; index >= 0; --index)); do
        service_name="${SERVICES_TO_START[index]}"
        if ! load_state="$(service-load-state "${service_name}")" || [[ -z "${load_state}" ]]; then
            warn "Could not determine service state. Check \`service ${service_name} status\`."
        elif [[ "${load_state}" == "not-found" ]]; then
            # Use legacy persistence only after a successful install and a confirmed absence.
            if [[ "${service_name}" == nvidia-persistenced && -n "${APT_SUCCEEDED}" &&
                -x /usr/bin/nvidia-smi ]]; then
                exec-cmd "/usr/bin/sudo /usr/bin/nvidia-smi -pm 1 || true"
            fi
            continue
        elif activity="$(service-activity "${service_name}")"; then
            if [[ "${activity}" != inactive ]]; then
                continue
            fi
            if exec-cmd "/usr/bin/sudo /usr/sbin/service ${service_name} start"; then
                continue
            fi
            warn "Restart failed. Retry with \`sudo service ${service_name} start\`."
        fi
        if [[ "${exit_status}" -eq 0 ]]; then
            exit_status=1
        fi
    done

    # A failed install can partially remove packages. Never reuse an unverified pre-install list.
    if [[ "${exit_status}" -ne 0 && -n "${RESTORE_APT_HOLDS}" ]]; then
        if ! NVIDIA_STATE="$(apt-nvidia-state)" ||
            ! holds="$(apt-list-nvidia-packages -v names="${RESTORE_APT_HOLDS}")"; then
            warn 'Could not verify all NVIDIA package holds. Check `apt-mark showhold`.'
            holds="${APT_SUCCEEDED:+${SURVIVING_APT_HOLDS[*]}}"
        fi
        if [[ -n "${holds}" ]] && ! exec-cmd "/usr/bin/sudo /usr/bin/apt-mark hold ${holds}"; then
            warn 'Could not restore NVIDIA package holds. Check `apt-mark showhold`.'
        fi
    fi
    exit "${exit_status}"
}
trap restore-system-state EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ "${#APT_PACKAGES[@]}" -eq 0 ]]; then
    if [[ -z "${MODE}" ]]; then
        exit
    fi
    # A previous run may have installed the driver but failed to apply its holds.
    MISSING_HOLDS="$(apt-list-nvidia-packages "${HOLD_FILTER[@]}" -v selection=install)"
    OLD_HOLDS="$(stale-driver-holds)"
    if [[ -z "${MISSING_HOLDS}" && -z "${OLD_HOLDS}" ]]; then
        exit
    fi
    if [[ -n "${MISSING_HOLDS}" ]]; then
        ohai "Hold NVIDIA packages: ${MISSING_HOLDS}."
    fi
    if [[ -n "${OLD_HOLDS}" ]]; then
        ohai "Release stale NVIDIA package holds: ${OLD_HOLDS}."
    fi
    if [[ -n "${DRY_RUN}" ]]; then
        exit
    fi
    if [[ -z "${YES}" ]]; then
        wait-for-user 'update these holds'
    fi
    check-nvidia-state
    if [[ -n "${MISSING_HOLDS}" ]]; then
        exec-cmd "/usr/bin/sudo /usr/bin/apt-mark hold ${MISSING_HOLDS}"
    fi
    if [[ -n "${OLD_HOLDS}" ]]; then
        exec-cmd "/usr/bin/sudo /usr/bin/apt-mark unhold ${OLD_HOLDS}" || stale-hold-error "$?"
    fi
    exit
fi

check-planned-drivers <<<"${APT_PLAN}"
ADDITIONAL_REMOVALS=()
ADDITIONAL_PURGES=()
RELEASE_APT_HOLDS=()
SURVIVING_APT_HOLDS=()
while read -r OPERATION PACKAGE _; do
    PACKAGE_NAME="${PACKAGE%%:*}"

    if [[ "${OPERATION}" != Conf ]] && contains-word "${HELD_PACKAGES}" "${PACKAGE}"; then
        RELEASE_APT_HOLDS+=("${PACKAGE}")
        if [[ "${OPERATION}" == Inst ]]; then
            SURVIVING_APT_HOLDS+=("${PACKAGE}")
        fi
    fi

    if [[ "${OPERATION}" == Remv || "${OPERATION}" == Purg ]]; then
        if contains-word "${APT_PACKAGES[*]}" "${PACKAGE}-"; then
            continue
        fi
        if is-managed-removal "${PACKAGE}"; then
            if [[ "${OPERATION}" == Purg ]]; then
                ohai "APT will purge \`${PACKAGE}\` and its configuration files."
            else
                ohai "APT will remove \`${PACKAGE}\`."
            fi
            continue
        fi
        if [[ -z "${INSTALLED_DRIVER}" || "${INSTALLED_DRIVER}" == "${REQUESTED_DRIVER}" ||
            "${PACKAGE_NAME}" =~ ${DRIVER_PACKAGE_PATTERN} ]] ||
            contains-word "${HELD_PACKAGES}" "${PACKAGE}"; then
            abort "APT would unexpectedly remove \`${PACKAGE}\`. Check the package state."
        fi
        if [[ "${OPERATION}" == Purg ]]; then
            ADDITIONAL_PURGES+=("${PACKAGE}")
        else
            ADDITIONAL_REMOVALS+=("${PACKAGE}")
        fi
    fi
done <<<"${APT_PLAN}"
if [[ "${#ADDITIONAL_REMOVALS[@]}" -gt 0 ]]; then
    warn "APT would also remove these packages: ${ADDITIONAL_REMOVALS[*]}."
fi
if [[ "${#ADDITIONAL_PURGES[@]}" -gt 0 ]]; then
    warn "APT would also purge these packages and their configuration files: ${ADDITIONAL_PURGES[*]}."
fi
if [[ -n "${YES}" && -z "${DRY_RUN}" &&
    ("${#ADDITIONAL_REMOVALS[@]}" -gt 0 || "${#ADDITIONAL_PURGES[@]}" -gt 0) ]]; then
    abort 'Rerun without `--yes` to review and confirm the additional removals or purges.'
fi

### Show the installation plan #####################################################################

echo
if [[ -n "${ALIAS_ONLY}" ]]; then
    ohai "Update the installed metapackages ${APT_PACKAGES[*]}." \
        "Keep ${REQUESTED_DRIVER} [${REQUESTED_DRIVER_VERSION}] running."
elif [[ -z "${INSTALLED_DRIVER}" ]]; then
    ohai "Install the NVIDIA driver ${REQUESTED_DRIVER} [${REQUESTED_DRIVER_VERSION}]."
else
    if [[ "${OLD_BRANCH}" == "${REQUESTED_BRANCH}" &&
        "${INSTALLED_DRIVER_VERSION}" == "${REQUESTED_DRIVER_VERSION}" ]]; then
        DRIVER_ACTION='Switch'
    elif driver-is-older; then
        DRIVER_ACTION='Downgrade'
    else
        DRIVER_ACTION='Upgrade'
    fi
    ohai "${DRIVER_ACTION} the NVIDIA driver from" \
        "${INSTALLED_DRIVER} [${INSTALLED_DRIVER_VERSION}]" \
        "to ${REQUESTED_DRIVER} [${REQUESTED_DRIVER_VERSION}]."
fi

if [[ -n "${INSTALLED_DRIVER}" && "${INSTALLED_DRIVER}" != "${REQUESTED_DRIVER}" ]]; then
    INSTALLED_DRIVER_FAMILY="$(driver-family "${INSTALLED_DRIVER}")"
    TARGET_DRIVER_FAMILY="$(driver-family "${REQUESTED_DRIVER}")"
    INSTALLED_DRIVER_FLAVOR="$(driver-flavor "${INSTALLED_DRIVER}")"
    TARGET_DRIVER_FLAVOR="$(driver-flavor "${REQUESTED_DRIVER}")"
    if [[ "${INSTALLED_DRIVER_FAMILY}" != "${TARGET_DRIVER_FAMILY}" ]]; then
        ohai "Switching driver family from ${INSTALLED_DRIVER_FAMILY} to ${TARGET_DRIVER_FAMILY}."
    fi
    if [[ "${INSTALLED_DRIVER_FLAVOR}" != "${TARGET_DRIVER_FLAVOR}" ]]; then
        ohai "Switching kernel-module flavor from ${INSTALLED_DRIVER_FLAVOR}" \
            "to ${TARGET_DRIVER_FLAVOR}."
    fi
fi

if [[ -n "${DRY_RUN}" ]]; then
    exit 0
fi

if [[ -z "${ALIAS_ONLY}" ]]; then
    SERVICE_CANDIDATES=(nvidia-dcgm nvidia-fabricmanager nvidia-persistenced)
    SKIP_KILL=''
    if ! NVIDIA_PIDS="$(nvidia-pids)"; then
        gpu-process-error 'Leaving display managers running and skipping `kill -9` for this run.'
        SKIP_KILL=1
    elif [[ -n "${NVIDIA_PIDS}" ]]; then
        SERVICE_CANDIDATES=(gdm3 lightdm "${SERVICE_CANDIDATES[@]}")
    fi
    SERVICES_TO_STOP=()
    for SERVICE_NAME in "${SERVICE_CANDIDATES[@]}"; do
        ACTIVITY="$(service-activity "${SERVICE_NAME}")"
        if [[ "${ACTIVITY}" == active ]]; then
            SERVICES_TO_STOP+=("${SERVICE_NAME}")
        fi
    done
    if [[ "${#SERVICES_TO_STOP[@]}" -gt 0 ]]; then
        ohai "The installer will stop these services and restart them unless APT removes them:"
        printf "  - %s\n" "${SERVICES_TO_STOP[@]}"
        if [[ "${SERVICES_TO_STOP[0]}" == gdm3 || "${SERVICES_TO_STOP[0]}" == lightdm ]]; then
            echo "Stopping the display manager during installation may close your desktop session."
        fi
    fi
fi

if [[ -z "${YES}" ]]; then
    wait-for-user 'continue'
    check-confirmed-plan
fi

### Install or upgrade the requested driver package ################################################

if [[ -z "${ALIAS_ONLY}" ]]; then
    # Stop services before checking GPU users so their processes cannot be automatically respawned.
    for SERVICE_NAME in "${SERVICES_TO_STOP[@]}"; do
        SERVICES_TO_START+=("${SERVICE_NAME}")
        exec-cmd "/usr/bin/sudo /usr/sbin/service ${SERVICE_NAME} stop"
    done

    # Disable persistence mode
    NVIDIA_MODULES="$(/usr/bin/sudo /bin/lsmod | nvidia-modules)"
    if [[ -n "${NVIDIA_MODULES}" && -x /usr/bin/nvidia-smi ]]; then
        exec-cmd "/usr/bin/sudo /usr/bin/nvidia-smi -pm 0 || true"
    fi

    /bin/sleep 1 # ensure the processes are stopped

    # A failed initial inspection left the display managers running. Never signal their users.
    if [[ -z "${SKIP_KILL}" ]] && ! NVIDIA_PIDS="$(nvidia-pids)"; then
        gpu-process-error 'Cannot identify GPU processes. Skipping `kill -9`.'
    fi
    # Processes may exit while we collect the list. Never signal a replacement list.
    if [[ -n "${NVIDIA_PIDS}" ]] && ! NVIDIA_PROCESSES="$(nvidia-processes "${NVIDIA_PIDS}")"; then
        if [[ -n "${FORCE}" ]]; then
            warn 'Could not list all GPU processes. Skipping `kill -9` with `--force`.'
            NVIDIA_PIDS=''
        else
            NVIDIA_PIDS="$(nvidia-pids)"
            if [[ -n "${NVIDIA_PIDS}" ]]; then
                abort "Could not list processes using NVIDIA devices (PIDs: ${NVIDIA_PIDS}). Retry."
            fi
        fi
    fi
    if [[ -n "${NVIDIA_PIDS}" ]]; then
        echo >&2
        warn 'Some processes are still using the NVIDIA devices.'
        printf '\n%s\n' "${NVIDIA_PROCESSES}" >&2

        if [[ -z "${YES}" ]]; then
            wait-for-user 'kill (`kill -9`) and continue'
            check-confirmed-plan
            # Do not signal a stale list after an interactive delay.
            if ! CURRENT_PIDS="$(nvidia-pids)"; then
                gpu-process-error 'Cannot verify the GPU processes. Skipping `kill -9`.'
            elif [[ -z "${CURRENT_PIDS}" ]]; then
                warn 'No processes are using NVIDIA devices. Skipping `kill -9`.'
            elif [[ "${CURRENT_PIDS}" != "${NVIDIA_PIDS}" ]]; then
                gpu-process-error \
                    'The processes using NVIDIA devices changed. Skipping `kill -9`.' \
                    'Review them and retry.'
                CURRENT_PIDS=''
            fi
            NVIDIA_PIDS="${CURRENT_PIDS}"
        else
            warn 'Using `kill -9` on the listed processes because `--yes` was specified.'
        fi
    fi

    if [[ -n "${NVIDIA_PIDS}" ]]; then
        # Processes may exit between discovery and `kill`. Recheck device users afterward.
        if ! exec-cmd "/usr/bin/sudo /bin/kill -9 ${NVIDIA_PIDS}" && [[ -n "${FORCE}" ]]; then
            warn '`kill -9` failed. Rechecking GPU users before continuing with `--force`.'
        fi
        /bin/sleep 3 # ensure the processes are stopped

        if ! NVIDIA_PIDS="$(nvidia-pids)"; then
            gpu-process-error 'Cannot verify that the NVIDIA devices are free.'
        elif [[ -n "${NVIDIA_PIDS}" ]]; then
            gpu-process-error "NVIDIA devices still in use (PIDs: ${NVIDIA_PIDS})." \
                'Stop them and retry.'
        fi
    fi

    # Show all holders from the same snapshot, but unload only the GPU driver modules.
    LOADED_MODULES="$(/usr/bin/sudo /bin/lsmod)"
    NVIDIA_MODULES="$(nvidia-modules <<<"${LOADED_MODULES}")"
    if [[ -n "${NVIDIA_MODULES}" ]]; then
        show-nvidia-module-tree <<<"${LOADED_MODULES}"
        exec-cmd "/usr/bin/sudo /sbin/modprobe -r -f ${NVIDIA_MODULES}" || {
            STATUS="$?"
            if [[ -z "${FORCE}" ]]; then
                exit "${STATUS}"
            fi
            warn 'Modules failed to unload. Using `--force` risks a driver/library mismatch.'
        }
    fi
fi

if [[ "${#RELEASE_APT_HOLDS[@]}" -gt 0 ]]; then
    RESTORE_APT_HOLDS="${RELEASE_APT_HOLDS[*]}"
    exec-cmd "/usr/bin/sudo /usr/bin/apt-mark unhold ${RESTORE_APT_HOLDS}"
fi

# Releasing a hold can change dependency resolution. Compare the exact install request.
if ! FINAL_PLAN="$(apt-operations "${APT_OPTIONS[@]}" "${APT_PACKAGES[@]}")"; then
    abort "${APT_FAILURE}"
fi
check-apt-plan "${FINAL_PLAN}"
exec-cmd "/usr/bin/sudo /usr/bin/apt-get ${APT_OPTIONS[*]} ${APT_PACKAGES[*]}"
APT_SUCCEEDED=1

# Schedule persistence even if a later hold or driver check fails.
if ! contains-word "${SERVICES_TO_START[*]}" nvidia-persistenced; then
    SERVICES_TO_START+=(nvidia-persistenced)
fi

NVIDIA_STATE="$(apt-nvidia-state)"
CONFIGURED_DRIVER="$(apt-list-nvidia-packages -v version="${REQUESTED_DRIVER_VERSION}" \
    -v names="${REQUESTED_DRIVER} ${REQUESTED_DRIVER}:${NATIVE_ARCH}")"
if [[ -z "${CONFIGURED_DRIVER}" ]]; then
    abort "APT did not configure \`${REQUESTED_DRIVER}\` [${REQUESTED_DRIVER_VERSION}]." \
        'Check `dpkg --audit` and repair the packages before retrying.'
fi
PACKAGES_TO_HOLD="$(apt-list-nvidia-packages "${HOLD_FILTER[@]}")"
exec-cmd "/usr/bin/sudo /usr/bin/apt-mark hold ${PACKAGES_TO_HOLD}"
# The new branch holds are final. A cleanup failure must not restore obsolete holds.
RESTORE_APT_HOLDS=''

OLD_HOLDS="$(stale-driver-holds)"
if [[ -n "${OLD_HOLDS}" ]]; then
    exec-cmd "/usr/bin/sudo /usr/bin/apt-mark unhold ${OLD_HOLDS}" || stale-hold-error "$?"
fi

### Verify the driver #############################################################################

# The driver installation provides `nvidia-smi` on a fresh host.
DRIVER_VARIANT="${REQUESTED_DRIVER%-open}"
require-commands "nvidia-utils-${DRIVER_VARIANT#nvidia-driver-}" /usr/bin/nvidia-smi
exec-cmd '/usr/bin/nvidia-smi' || {
    STATUS="$?"
    if [[ -n "${FORCE}" ]]; then
        warn 'APT succeeded but `nvidia-smi` failed. Reload the NVIDIA modules or reboot.'
    fi
    exit "${STATUS}"
}
