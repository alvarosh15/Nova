#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
APP_DIR="$SCRIPT_DIR/Nova.app"
CONTENTS="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS/MacOS"
RES_DIR="$CONTENTS/Resources"
BUILD_TMP="$SCRIPT_DIR/build"

if [[ "${1:-}" != "--skip-cargo" ]]; then
  echo "==> Building Nova release binary (Rust std, 0 external crates)..."
  (cd "$REPO_ROOT" && cargo build --release --locked)
fi

# Extract workspace version dynamically from Cargo.toml
NOVA_VERSION="$(awk -F'"' '/^\[workspace\.package\]/{in_pkg=1; next} /^\[/{in_pkg=0} in_pkg && /^version[[:space:]]*=/{print $2; exit}' "$REPO_ROOT/Cargo.toml")"
NOVA_VERSION="${NOVA_VERSION:-0.4.0}"

echo "==> Packaging Nova.app (v$NOVA_VERSION)..."
rm -rf "$APP_DIR" "$BUILD_TMP"
mkdir -p "$MACOS_DIR" "$RES_DIR" "$BUILD_TMP"

cp "$REPO_ROOT/target/release/nova" "$MACOS_DIR/nova"

echo "==> Compiling native Swift AppKit viewer..."
swiftc -O \
  -framework AppKit \
  -framework CoreGraphics \
  -framework CoreImage \
  -framework UniformTypeIdentifiers \
  "$SCRIPT_DIR/Sources/"*.swift \
  -o "$MACOS_DIR/NovaViewer"

echo "==> Generating app icon..."
cat > "$BUILD_TMP/gen_icon.swift" <<'EOF'
import AppKit
import CoreGraphics

let outDir = CommandLine.arguments[1]
let sizes: [(String, Int)] = [
    ("icon_16x16.png", 16),
    ("icon_16x16@2x.png", 32),
    ("icon_32x32.png", 32),
    ("icon_32x32@2x.png", 64),
    ("icon_128x128.png", 128),
    ("icon_128x128@2x.png", 256),
    ("icon_256x256.png", 256),
    ("icon_256x256@2x.png", 512),
    ("icon_512x512.png", 512),
    ("icon_512x512@2x.png", 1024),
]

for (name, px) in sizes {
    let s = CGFloat(px)
    let rep = NSBitmapImageRep(
        bitmapDataPlanes: nil, pixelsWide: px, pixelsHigh: px,
        bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true, isPlanar: false,
        colorSpaceName: .deviceRGB, bytesPerRow: 0, bitsPerPixel: 0
    )!
    NSGraphicsContext.saveGraphicsState()
    NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
    let ctx = NSGraphicsContext.current!.cgContext

    let inset = s * 0.08
    let rect = CGRect(x: inset, y: inset, width: s - inset * 2, height: s - inset * 2)
    let path = CGPath(roundedRect: rect, cornerWidth: s * 0.22, cornerHeight: s * 0.22, transform: nil)
    ctx.addPath(path)
    ctx.clip()

    let colors = [
        CGColor(red: 0.09, green: 0.14, blue: 0.34, alpha: 1),
        CGColor(red: 0.20, green: 0.40, blue: 0.92, alpha: 1),
        CGColor(red: 0.38, green: 0.72, blue: 1.00, alpha: 1),
    ] as CFArray
    let grad = CGGradient(colorsSpace: CGColorSpaceCreateDeviceRGB(), colors: colors, locations: [0, 0.55, 1])!
    ctx.drawLinearGradient(grad, start: CGPoint(x: 0, y: 0), end: CGPoint(x: s, y: s), options: [])

    // Stylized "N"
    let attrs: [NSAttributedString.Key: Any] = [
        .font: NSFont.systemFont(ofSize: s * 0.54, weight: .heavy),
        .foregroundColor: NSColor.white,
    ]
    let str = NSAttributedString(string: "N", attributes: attrs)
    let strSize = str.size()
    str.draw(at: NSPoint(x: (s - strSize.width) / 2, y: (s - strSize.height) / 2 + s * 0.03))

    NSGraphicsContext.restoreGraphicsState()
    let data = rep.representation(using: .png, properties: [:])!
    try! data.write(to: URL(fileURLWithPath: "\(outDir)/\(name)"))
}
EOF

ICONSET="$BUILD_TMP/AppIcon.iconset"
mkdir -p "$ICONSET"
swift "$BUILD_TMP/gen_icon.swift" "$ICONSET"
iconutil -c icns "$ICONSET" -o "$RES_DIR/AppIcon.icns"

cat > "$CONTENTS/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>
    <string>Nova</string>
    <key>CFBundleDisplayName</key>
    <string>Nova</string>
    <key>CFBundleIdentifier</key>
    <string>dev.alvarosh15.nova</string>
    <key>CFBundleVersion</key>
    <string>${NOVA_VERSION}</string>
    <key>CFBundleShortVersionString</key>
    <string>${NOVA_VERSION}</string>
    <key>CFBundleExecutable</key>
    <string>NovaViewer</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>LSMinimumSystemVersion</key>
    <string>13.0</string>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>CFBundleDocumentTypes</key>
    <array>
        <dict>
            <key>CFBundleTypeName</key>
            <string>PDF Document</string>
            <key>CFBundleTypeRole</key>
            <string>Viewer</string>
            <key>LSHandlerRank</key>
            <string>Alternate</string>
            <key>LSItemContentTypes</key>
            <array>
                <string>com.adobe.pdf</string>
            </array>
        </dict>
    </array>
    <key>NSServices</key>
    <array>
        <dict>
            <key>NSMenuItem</key>
            <dict>
                <key>default</key>
                <string>Preview with Nova</string>
            </dict>
            <key>NSMessage</key>
            <string>quickLookFromService</string>
            <key>NSPortName</key>
            <string>Nova</string>
            <key>NSSendFileTypes</key>
            <array>
                <string>com.adobe.pdf</string>
            </array>
        </dict>
    </array>
</dict>
</plist>
EOF

rm -rf "$BUILD_TMP"
echo "==> Built: $APP_DIR"
echo "    Launch: open \"$APP_DIR\"  (or: open -a \"$APP_DIR\" path/to/file.pdf)"
