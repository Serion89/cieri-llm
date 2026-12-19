#!/usr/bin/env python3
"""
CIERI-1.5B LINUX INSTALLER & DISTRIBUTION PACKAGER
Generates:
1. build/Cieri-Linux-Installer.run (Self-extracting standalone Linux installer)
2. build/Cieri-Linux-x86_64.tar.gz (Full release tarball with install.sh)
3. build/Cieri.AppDir (AppImage directory structure ready for AppRun)
"""

import os
import sys
import io
import tarfile
import shutil
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
BUILD_DIR = ROOT_DIR / "build"
FRONTEND_DIR = ROOT_DIR / "frontend"
CIERI_DIR = ROOT_DIR / "cieri"
ASSETS_DIR = FRONTEND_DIR / "assets"

def create_desktop_file():
    return """[Desktop Entry]
Version=1.0
Type=Application
Name=Cieri
GenericName=Sovereign AI Assistant
Comment=High-performance 100% sovereign local neural intelligence
Exec=cieri %U
Icon=cieri
Terminal=false
Categories=Utility;Development;ArtificialIntelligence;Science;
StartupWMClass=cieri
Keywords=AI;LLM;Cieri;Salivo;Local;Neural;
MimeType=x-scheme-handler/cieri;
"""

def create_apprun_script():
    return """#!/usr/bin/env bash
# Cieri AppImage Entry Point
set -e

HERE="$(dirname "$(readlink -f "${0}")")"
export PATH="${HERE}/bin:${PATH}"
export CIERI_DIR="${HERE}/share/cieri"

exec "${CIERI_DIR}/bin/cieri" "$@"
"""

def create_cieri_launcher():
    return """#!/usr/bin/env bash
# =============================================================================
# CIERI SOVEREIGN DESKTOP RUNNER (LINUX)
# =============================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
CIERI_HOME="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${CIERI_HOME}:${PYTHONPATH}"

# Check for Python 3
if ! command -v python3 >/dev/null 2>&1; then
    echo "[Error] Python 3 is required to run Cieri."
    exit 1
fi

# Function to check TCP port
check_port() {
    python3 -c "import socket; s = socket.socket(); s.settimeout(0.3); exit(0 if s.connect_ex(('127.0.0.1', $1)) == 0 else 1)" 2>/dev/null
}

# 1. Start Neural Engine on port 4242 if not already active
if ! check_port 4242; then
    echo "[Cieri] Launching neural engine daemon (port 4242)..."
    python3 "${CIERI_HOME}/cieri/engine_server.py" >/dev/null 2>&1 &
    ENGINE_PID=$!
    for i in $(seq 1 30); do
        if check_port 4242; then
            echo "[Cieri] Neural engine connected."
            break
        fi
        sleep 0.3
    done
fi

# 2. Check or compile Salivo server if sf is available, else run python engine directly
if [ -f "${CIERI_HOME}/bin/server" ]; then
    if ! check_port 8080; then
        echo "[Cieri] Launching native Salivo backend server..."
        "${CIERI_HOME}/bin/server" >/dev/null 2>&1 &
        SERVER_PID=$!
    fi
elif command -v sf >/dev/null 2>&1 && [ -f "${CIERI_HOME}/backend/server.sal" ]; then
    echo "[Cieri] Compiling Salivo server for Linux..."
    cd "${CIERI_HOME}"
    sf build backend/server.sal -o bin/server >/dev/null 2>&1 || true
    if [ -f "${CIERI_HOME}/bin/server" ] && ! check_port 8080; then
        "${CIERI_HOME}/bin/server" >/dev/null 2>&1 &
        SERVER_PID=$!
    fi
fi

# Fallback: if server not on port 8080, wait or start static server
if ! check_port 8080; then
    python3 -m http.server 8080 --directory "${CIERI_HOME}/frontend" >/dev/null 2>&1 &
    SERVER_PID=$!
fi

# Wait for frontend availability
for i in $(seq 1 20); do
    if check_port 8080; then
        break
    fi
    sleep 0.2
done

# 3. Launch dedicated standalone app window
URL="http://127.0.0.1:8080"
echo "[Cieri] Spawning application window..."

# Try standalone app mode in popular Linux web browsers
if command -v google-chrome >/dev/null 2>&1; then
    google-chrome --app="${URL}" --window-size=1280,820 --window-name="Cieri" "$@"
elif command -v chromium >/dev/null 2>&1; then
    chromium --app="${URL}" --window-size=1280,820 --window-name="Cieri" "$@"
elif command -v chromium-browser >/dev/null 2>&1; then
    chromium-browser --app="${URL}" --window-size=1280,820 --window-name="Cieri" "$@"
elif command -v brave-browser >/dev/null 2>&1; then
    brave-browser --app="${URL}" --window-size=1280,820 --window-name="Cieri" "$@"
elif command -v microsoft-edge >/dev/null 2>&1; then
    microsoft-edge --app="${URL}" --window-size=1280,820 --window-name="Cieri" "$@"
elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open "${URL}"
else
    python3 -m webbrowser "${URL}"
fi
"""

def create_install_script():
    return """#!/usr/bin/env bash
# =============================================================================
# CIERI SOVEREIGN INTELLIGENCE - LINUX INSTALLER
# =============================================================================
set -e

BOLD='\\033[1m'
NC='\\033[0m'
CYAN='\\033[0;36m'
GREEN='\\033[0;32m'

echo -e "${CYAN}=========================================================${NC}"
echo -e "${BOLD}       CIERI SOVEREIGN AI - LINUX INSTALLER              ${NC}"
echo -e "${CYAN}=========================================================${NC}"

# Target directories (user-level installation without sudo)
INSTALL_DIR="${HOME}/.local/share/cieri"
BIN_DIR="${HOME}/.local/bin"
DESKTOP_DIR="${HOME}/.local/share/applications"
ICON_DIR="${HOME}/.local/share/icons/hicolor/512x512/apps"
ICON_SCALABLE="${HOME}/.local/share/icons/hicolor/scalable/apps"

echo -e "[1/4] Preparing directories in ${INSTALL_DIR}..."
mkdir -p "${INSTALL_DIR}"
mkdir -p "${BIN_DIR}"
mkdir -p "${DESKTOP_DIR}"
mkdir -p "${ICON_DIR}"
mkdir -p "${ICON_SCALABLE}"

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"

echo -e "[2/4] Copying Cieri files and frontend assets..."
cp -r "${SCRIPT_DIR}/cieri" "${INSTALL_DIR}/"
cp -r "${SCRIPT_DIR}/frontend" "${INSTALL_DIR}/"
if [ -d "${SCRIPT_DIR}/backend" ]; then
    cp -r "${SCRIPT_DIR}/backend" "${INSTALL_DIR}/"
fi
if [ -d "${SCRIPT_DIR}/bin" ]; then
    cp -r "${SCRIPT_DIR}/bin" "${INSTALL_DIR}/"
fi
if [ -f "${SCRIPT_DIR}/salivo.toml" ]; then
    cp "${SCRIPT_DIR}/salivo.toml" "${INSTALL_DIR}/"
fi

# Ensure bin directory in INSTALL_DIR
mkdir -p "${INSTALL_DIR}/bin"
cp "${SCRIPT_DIR}/cieri-launcher" "${INSTALL_DIR}/bin/cieri"
chmod +x "${INSTALL_DIR}/bin/cieri"

# Symlink to ~/.local/bin/cieri
ln -sf "${INSTALL_DIR}/bin/cieri" "${BIN_DIR}/cieri"

echo -e "[3/4] Registering Desktop shortcuts and Cieri feather logo..."
# Copy Icons
if [ -f "${SCRIPT_DIR}/cieri.png" ]; then
    cp "${SCRIPT_DIR}/cieri.png" "${ICON_DIR}/cieri.png"
fi
if [ -f "${SCRIPT_DIR}/cieri.svg" ]; then
    cp "${SCRIPT_DIR}/cieri.svg" "${ICON_SCALABLE}/cieri.svg"
fi

# Install Desktop Entry
sed "s|cieri %U|${INSTALL_DIR}/bin/cieri %U|g" "${SCRIPT_DIR}/cieri.desktop" > "${DESKTOP_DIR}/cieri.desktop"
chmod +x "${DESKTOP_DIR}/cieri.desktop"

# Update icon and desktop databases if available
if command -v update-desktop-database >/dev/null 2>&1; then
    update-desktop-database "${DESKTOP_DIR}" >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
    gtk-update-icon-cache -f -t "${HOME}/.local/share/icons/hicolor" >/dev/null 2>&1 || true
fi

# Create Uninstaller
cat << 'EOF' > "${INSTALL_DIR}/uninstall.sh"
#!/usr/bin/env bash
echo "Uninstalling Cieri..."
rm -f "${HOME}/.local/bin/cieri"
rm -f "${HOME}/.local/share/applications/cieri.desktop"
rm -f "${HOME}/.local/share/icons/hicolor/512x512/apps/cieri.png"
rm -f "${HOME}/.local/share/icons/hicolor/scalable/apps/cieri.svg"
rm -rf "${HOME}/.local/share/cieri"
echo "Cieri has been completely uninstalled."
EOF
chmod +x "${INSTALL_DIR}/uninstall.sh"

echo -e "[4/4] ${GREEN}Installation complete!${NC}"
echo -e "You can launch Cieri from your applications menu or by typing ${BOLD}cieri${NC} in terminal."
echo -e "To uninstall later, run: ${INSTALL_DIR}/uninstall.sh"
echo ""

# Prompt or launch
if [ -t 0 ]; then
    read -p "Would you like to launch Cieri now? [Y/n] " -n 1 -r
    echo ""
    if [[ $REPLY =~ ^[Yy]$ ]] || [[ -z $REPLY ]]; then
        nohup "${INSTALL_DIR}/bin/cieri" >/dev/null 2>&1 &
    fi
fi
"""

def create_self_extracting_header():
    return """#!/usr/bin/env bash
# =============================================================================
# CIERI SOVEREIGN INTELLIGENCE - STANDALONE LINUX INSTALLER
# Self-extracting package for all Linux distributions (Ubuntu, Debian, Fedora, Arch)
# =============================================================================
set -e

echo "Extracting Cieri installer package..."
TMP_DIR=$(mktemp -d -t cieri-install-XXXXXX)

cleanup() {
    rm -rf "${TMP_DIR}"
}
trap cleanup EXIT

# Locate boundary and extract payload
ARCHIVE_LINE=$(awk '/^__CIERI_ARCHIVE_DATA_BELOW__/ {print NR + 1; exit 0; }' "$0")
tail -n +"${ARCHIVE_LINE}" "$0" | tar -xz -C "${TMP_DIR}"

# Execute embedded installer
bash "${TMP_DIR}/install.sh" "$@"
exit 0

__CIERI_ARCHIVE_DATA_BELOW__
"""

def main():
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    temp_pkg_dir = BUILD_DIR / "_linux_pkg_temp"
    if temp_pkg_dir.exists():
        shutil.rmtree(temp_pkg_dir)
    temp_pkg_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] Assembling Linux payload files...")
    
    # 1. Copy Frontend
    shutil.copytree(FRONTEND_DIR, temp_pkg_dir / "frontend", dirs_exist_ok=True)

    # 2. Copy Cieri engine
    shutil.copytree(CIERI_DIR, temp_pkg_dir / "cieri", dirs_exist_ok=True)

    # 2b. Copy Trained Model Weights (cieri_salivo_model/ with cieri-q6_k.gguf)
    model_dir = ROOT_DIR / "cieri_salivo_model"
    if model_dir.exists():
        (temp_pkg_dir / "cieri_salivo_model").mkdir(parents=True, exist_ok=True)
        for f in model_dir.iterdir():
            if f.is_file() and f.name != "model.safetensors":  # exclude 3GB fp16 training checkpoint
                shutil.copy(f, temp_pkg_dir / "cieri_salivo_model" / f.name)

    # 3. Copy Backend Salivo sources
    backend_dir = ROOT_DIR / "backend"
    if backend_dir.exists():
        shutil.copytree(backend_dir, temp_pkg_dir / "backend", dirs_exist_ok=True)

    # 4. Copy salivo.toml
    if (ROOT_DIR / "salivo.toml").exists():
        shutil.copy(ROOT_DIR / "salivo.toml", temp_pkg_dir / "salivo.toml")

    # 5. Icons
    icon_png = ASSETS_DIR / "cieri-icon-512.png"
    icon_svg = ASSETS_DIR / "cieri-icon.svg"
    if icon_png.exists():
        shutil.copy(icon_png, temp_pkg_dir / "cieri.png")
    if icon_svg.exists():
        shutil.copy(icon_svg, temp_pkg_dir / "cieri.svg")

    # 6. Scripts
    (temp_pkg_dir / "cieri-launcher").write_text(create_cieri_launcher().replace("\r\n", "\n"), encoding="utf-8")
    (temp_pkg_dir / "cieri.desktop").write_text(create_desktop_file().replace("\r\n", "\n"), encoding="utf-8")
    (temp_pkg_dir / "install.sh").write_text(create_install_script().replace("\r\n", "\n"), encoding="utf-8")

    print("[2/5] Creating AppDir structure...")
    appdir = BUILD_DIR / "Cieri.AppDir"
    if appdir.exists():
        shutil.rmtree(appdir)
    appdir.mkdir(parents=True, exist_ok=True)
    (appdir / "usr" / "share" / "cieri").mkdir(parents=True, exist_ok=True)
    (appdir / "usr" / "bin").mkdir(parents=True, exist_ok=True)

    # Populate AppDir
    shutil.copytree(temp_pkg_dir / "frontend", appdir / "usr" / "share" / "cieri" / "frontend", dirs_exist_ok=True)
    shutil.copytree(temp_pkg_dir / "cieri", appdir / "usr" / "share" / "cieri" / "cieri", dirs_exist_ok=True)
    if (temp_pkg_dir / "backend").exists():
        shutil.copytree(temp_pkg_dir / "backend", appdir / "usr" / "share" / "cieri" / "backend", dirs_exist_ok=True)
    if (temp_pkg_dir / "cieri_salivo_model").exists():
        shutil.copytree(temp_pkg_dir / "cieri_salivo_model", appdir / "usr" / "share" / "cieri" / "cieri_salivo_model", dirs_exist_ok=True)
    
    (appdir / "AppRun").write_text(create_apprun_script().replace("\r\n", "\n"), encoding="utf-8")
    (appdir / "cieri.desktop").write_text(create_desktop_file().replace("\r\n", "\n"), encoding="utf-8")
    if (temp_pkg_dir / "cieri.png").exists():
        shutil.copy(temp_pkg_dir / "cieri.png", appdir / "cieri.png")
        shutil.copy(temp_pkg_dir / "cieri.png", appdir / ".DirIcon")
    if (temp_pkg_dir / "cieri.svg").exists():
        shutil.copy(temp_pkg_dir / "cieri.svg", appdir / "cieri.svg")

    bin_dir = appdir / "usr" / "share" / "cieri" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(temp_pkg_dir / "cieri-launcher", bin_dir / "cieri")

    print("[3/5] Compressing Cieri-Linux-x86_64.tar.gz...")
    tar_path = BUILD_DIR / "Cieri-Linux-x86_64.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:
        for item in temp_pkg_dir.iterdir():
            tar.add(item, arcname=item.name)

    print(f"       -> Generated: {tar_path} ({tar_path.stat().st_size / 1024 / 1024:.2f} MB)")

    print("[4/5] Building self-extracting Cieri-Linux-Installer.run...")
    run_installer_path = BUILD_DIR / "Cieri-Linux-Installer.run"
    header = create_self_extracting_header().replace("\r\n", "\n").encode("utf-8")
    
    with open(run_installer_path, "wb") as f_out:
        f_out.write(header)
        with open(tar_path, "rb") as f_in:
            shutil.copyfileobj(f_in, f_out)

    print(f"       -> Generated: {run_installer_path} ({run_installer_path.stat().st_size / 1024 / 1024:.2f} MB)")

    print("[5/5] Cleaning temporary packaging files...")
    shutil.rmtree(temp_pkg_dir)
    print("Done! Linux installer packages successfully created in build/")

if __name__ == "__main__":
    main()
