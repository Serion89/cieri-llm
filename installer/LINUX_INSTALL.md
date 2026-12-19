# Installing Cieri on Linux

Cieri provides two standalone distribution formats for Linux (Ubuntu, Debian, Fedora, Arch Linux, Linux Mint, Pop!_OS, openSUSE):

---

## Option 1: Standalone Self-Extracting Installer (`.run`) — Recommended

The single-file installer installs Cieri, adds the desktop shortcut with the Cieri feather logo to your applications launcher, creates the `cieri` terminal command, and sets up the background engine.

```bash
# 1. Make the installer executable
chmod +x build/Cieri-Linux-Installer.run

# 2. Run the installer (No root/sudo required)
./build/Cieri-Linux-Installer.run
```

The installer will:
1. Extract files to `~/.local/share/cieri/`.
2. Install the Cieri feather icon to `~/.local/share/icons/hicolor/512x512/apps/cieri.png`.
3. Register the desktop launcher in `~/.local/share/applications/cieri.desktop`.
4. Create the global command in `~/.local/bin/cieri`.
5. Prompt you to launch Cieri immediately.

---

## Option 2: Portable AppDir / AppImage

The `build/Cieri.AppDir` directory can be executed directly or packaged into a `.AppImage`:

### Direct Portable Run:
```bash
./build/Cieri.AppDir/AppRun
```

### Packaging into `.AppImage`:
If you have `appimagetool` installed:
```bash
appimagetool build/Cieri.AppDir build/Cieri-x86_64.AppImage
chmod +x build/Cieri-x86_64.AppImage
./build/Cieri-x86_64.AppImage
```

---

## Option 3: Manual Tarball Extraction

```bash
tar -xzf build/Cieri-Linux-x86_64.tar.gz
cd Cieri-Linux-x86_64
./install.sh
```

---

## Uninstalling

To cleanly remove Cieri at any time:
```bash
~/.local/share/cieri/uninstall.sh
```
