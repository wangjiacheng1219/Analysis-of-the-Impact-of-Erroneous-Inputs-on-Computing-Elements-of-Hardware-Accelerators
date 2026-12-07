# RedMulE environment on Mamuthones.
# Usage (in bash, every new terminal):   source ~/setup_redmule.sh
# Do NOT run it as ./setup_redmule.sh: a script that is executed cannot change your current shell.

# ---- settings: change these two paths if needed -----------------------------------------
FI_ENV="${FI_ENV:-$HOME/reliable_lab/fi-env}"              # Python virtual environment used for fault injection
REDMULE_VSIM="${REDMULE_VSIM:-}"              # e.g. $HOME/redmule/vsim ; empty = stay where you are
# ------------------------------------------------------------------------------------------

# Must be sourced from bash
if [ -z "$BASH_VERSION" ]; then
    echo "setup_redmule.sh: please run 'bash' first, then 'source ~/setup_redmule.sh'"
    return 1 2>/dev/null || exit 1
fi

# Make the 'module' command available in bash (it is defined per shell)
if ! type module >/dev/null 2>&1; then
    for f in "$MODULESHOME/init/bash" /etc/profile.d/modules.sh /usr/share/Modules/init/bash \
             /usr/share/lmod/lmod/init/bash; do
        [ -f "$f" ] && . "$f" && break
    done
fi
if ! type module >/dev/null 2>&1; then
    echo "setup_redmule.sh: 'module' command not found; ask the system admins how to init modules in bash"
    return 1
fi

# Load the tools (same list as the course instructions)
for m in questasim/2024.3 bender/0.32.0 gcc/11.2.1 pulp-gcc9/2.6.0 python/3.12; do
    if module load "$m" 2>/dev/null; then
        echo "  loaded  $m"
    else
        echo "  FAILED  $m"
    fi
done

# Python environment with torch / numpy / pandas
if [ -f "$FI_ENV/bin/activate" ]; then
    . "$FI_ENV/bin/activate"
    echo "  python  $(command -v python3)  (venv: $FI_ENV)"
else
    echo "  note    no venv at $FI_ENV (set FI_ENV at the top of this file)"
fi

# Optional: go to the simulation directory
if [ -n "$REDMULE_VSIM" ] && [ -d "$REDMULE_VSIM" ]; then
    cd "$REDMULE_VSIM" && echo "  cwd     $PWD"
fi