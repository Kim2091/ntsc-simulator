#!/bin/sh
# Adds NTSC Composite Simulator to your application menu, with its icon.
# Run it from the unpacked release folder, and again if you move the folder.
# Nothing needs root. "./install.sh --remove" takes the menu entry out again.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
data=${XDG_DATA_HOME:-$HOME/.local/share}
entry=$data/applications/ntsc-gui.desktop
icon=$data/icons/hicolor/256x256/apps/ntsc-gui.png

if [ "${1:-}" = "--remove" ]; then
    rm -f "$entry" "$icon"
    echo "Removed the menu entry."
    exit 0
fi
[ -x "$here/ntsc-gui" ] || { echo "ntsc-gui is not next to this script." >&2; exit 1; }

mkdir -p "$(dirname "$entry")" "$(dirname "$icon")"
cp "$here/ntsc-gui.png" "$icon"
chmod 644 "$icon"
# The file name must stay ntsc-gui.desktop: Wayland desktops match it to the
# window's app id to find the icon.
cat > "$entry" <<EOF
[Desktop Entry]
Type=Application
Name=NTSC Composite Simulator
Comment=Make pictures and videos look like VHS, DVD and analog TV
Exec="$here/ntsc-gui" %f
Icon=ntsc-gui
Terminal=false
Categories=AudioVideo;Video;
MimeType=image/png;image/jpeg;video/mp4;video/x-matroska;video/x-msvideo;
StartupWMClass=ntsc-gui
EOF
echo "Added NTSC Composite Simulator to your application menu."
