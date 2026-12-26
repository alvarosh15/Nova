import AppKit
import CoreGraphics
import Foundation
import UniformTypeIdentifiers

// MARK: - PPM P6 Loader (RGB24 -> CGImage)

func loadPPMImage(at url: URL) -> NSImage? {
    guard let data = try? Data(contentsOf: url) else { return nil }
    let count = data.count
    var i = 0

    return data.withUnsafeBytes { rawBuf -> NSImage? in
        guard let base = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return nil }

        func skipWSAndComments() {
            while i < count {
                let b = base[i]
                if b == 0x23 { // '#'
                    while i < count && base[i] != 0x0A { i += 1 }
                } else if b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D {
                    i += 1
                } else {
                    break
                }
            }
        }

        func nextToken() -> String? {
            skipWSAndComments()
            let start = i
            while i < count {
                let b = base[i]
                if b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D || b == 0x23 { break }
                i += 1
            }
            guard i > start else { return nil }
            let slice = UnsafeBufferPointer(start: base.advanced(by: start), count: i - start)
            return String(bytes: slice, encoding: .ascii)
        }

        guard nextToken() == "P6",
              let wStr = nextToken(), let width = Int(wStr), width > 0,
              let hStr = nextToken(), let height = Int(hStr), height > 0,
              let maxStr = nextToken(), maxStr == "255" else {
            return nil
        }
        if i < count && (base[i] == 0x0A || base[i] == 0x20 || base[i] == 0x09 || base[i] == 0x0D) {
            i += 1
        }
        let expected = width * height * 3
        guard i + expected <= count else { return nil }

        let rgbData = data.subdata(in: i..<(i + expected))
        guard let provider = CGDataProvider(data: rgbData as CFData),
              let cgImage = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 24,
                bytesPerRow: width * 3,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
              ) else {
            return nil
        }
        return NSImage(cgImage: cgImage, size: NSSize(width: width, height: height))
    }
}

func rotateImage(_ image: NSImage, degrees: Int) -> NSImage {
    let norm = ((degrees % 360) + 360) % 360
    guard norm != 0, let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        return image
    }
    let srcW = cg.width
    let srcH = cg.height
    let dstW = (norm == 90 || norm == 270) ? srcH : srcW
    let dstH = (norm == 90 || norm == 270) ? srcW : srcH

    guard let ctx = CGContext(
        data: nil,
        width: dstW,
        height: dstH,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { return image }

    ctx.translateBy(x: CGFloat(dstW) / 2, y: CGFloat(dstH) / 2)
    // CoreGraphics rotates counter-clockwise for positive radians; clockwise = negative.
    ctx.rotate(by: -CGFloat(norm) * .pi / 180.0)
    ctx.draw(cg, in: CGRect(x: -CGFloat(srcW) / 2, y: -CGFloat(srcH) / 2, width: CGFloat(srcW), height: CGFloat(srcH)))

    guard let outCG = ctx.makeImage() else { return image }
    return NSImage(cgImage: outCG, size: NSSize(width: dstW, height: dstH))
}

// MARK: - NovaPDF Persistent Engine Session

struct OpenResult {
    let engineName: String
    let engineVersion: String
    let pageCount: Int
    let openSeconds: Double
}

struct RenderResult {
    let page: Int
    let sidePx: Int
    let seconds: Double
    let widthPt: Double
    let heightPt: Double
    let widthPx: Int
    let heightPx: Int
    let image: NSImage
    let warnings: [String]
}

final class LineReader {
    private let handle: FileHandle
    private var buffer = Data()

    init(handle: FileHandle) {
        self.handle = handle
    }

    func readLine() -> String? {
        while true {
            if let nl = buffer.firstIndex(of: 0x0A) {
                let lineData = buffer.subdata(in: 0..<nl)
                buffer.removeSubrange(0...nl)
                return String(data: lineData, encoding: .utf8) ?? ""
            }
            let chunk = handle.availableData
            if chunk.isEmpty {
                if buffer.isEmpty { return nil }
                let last = String(data: buffer, encoding: .utf8) ?? ""
                buffer.removeAll()
                return last
            }
            buffer.append(chunk)
        }
    }
}

final class NovaSession {
    private let process: Process
    private let stdinHandle: FileHandle
    private let stdoutReader: LineReader
    private let stderrLock = NSLock()
    private var stderrLines: [String] = []
    private let tempDir: URL
    private var renderCounter: Int = 0
    private var closed = false
    private let closeLock = NSLock()

    private(set) var info = OpenResult(
        engineName: "NovaPDF",
        engineVersion: "0.1.0",
        pageCount: 0,
        openSeconds: 0
    )

    static func locateBinary() -> URL? {
        if let execURL = Bundle.main.executableURL {
            let bundled = execURL.deletingLastPathComponent().appendingPathComponent("novapdf")
            if FileManager.default.isExecutableFile(atPath: bundled.path) {
                return bundled
            }
        }
        var candidates: [String] = []
        if let envPath = ProcessInfo.processInfo.environment["NOVAPDF_BIN"], !envPath.isEmpty {
            candidates.append(envPath)
        }
        candidates.append(FileManager.default.currentDirectoryPath + "/target/release/novapdf")
        let bundleParent = Bundle.main.bundleURL
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent().path
        if !bundleParent.isEmpty {
            candidates.append(bundleParent + "/target/release/novapdf")
        }
        for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
            return URL(fileURLWithPath: path)
        }
        return nil
    }

    init(pdfURL: URL) throws {
        guard let binURL = Self.locateBinary() else {
            throw NSError(domain: "NovaPDF", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "No se encontró el binario 'novapdf'. Ejecuta apps/macos/build.sh."
            ])
        }

        let td = FileManager.default.temporaryDirectory
            .appendingPathComponent("novapdf-viewer-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: td, withIntermediateDirectories: true)
        self.tempDir = td

        let proc = Process()
        proc.executableURL = binURL
        proc.arguments = ["--serve", pdfURL.path]

        let inPipe = Pipe()
        let outPipe = Pipe()
        let errPipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        self.process = proc
        self.stdinHandle = inPipe.fileHandleForWriting
        self.stdoutReader = LineReader(handle: outPipe.fileHandleForReading)

        errPipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
            let lines = text.split(separator: "\n").map(String.init)
            self?.stderrLock.lock()
            self?.stderrLines.append(contentsOf: lines)
            self?.stderrLock.unlock()
        }

        try proc.run()

        guard let motorLine = stdoutReader.readLine(),
              let motorObj = Self.parseJSON(motorLine) else {
            self.close()
            throw NSError(domain: "NovaPDF", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "El motor NovaPDF cerró inesperadamente al iniciar."
            ])
        }
        let engineName = motorObj["nombre"] as? String ?? "NovaPDF"
        let engineVersion = motorObj["version"] as? String ?? "0.1.0"

        guard let openLine = stdoutReader.readLine(),
              let openObj = Self.parseJSON(openLine) else {
            self.close()
            throw NSError(domain: "NovaPDF", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "No se recibió respuesta al abrir el PDF."
            ])
        }
        if let err = openObj["error"] as? String {
            self.close()
            throw NSError(domain: "NovaPDF", code: 4, userInfo: [
                NSLocalizedDescriptionKey: err
            ])
        }
        let pages = openObj["paginas"] as? Int ?? 0
        let openS = openObj["s"] as? Double ?? 0
        self.info = OpenResult(
            engineName: engineName,
            engineVersion: engineVersion,
            pageCount: pages,
            openSeconds: openS
        )
    }

    func render(page: Int, sidePx: Int) throws -> RenderResult {
        closeLock.lock()
        let isClosed = closed
        closeLock.unlock()
        if isClosed {
            throw NSError(domain: "NovaPDF", code: 9, userInfo: [NSLocalizedDescriptionKey: "Sesión cerrada."])
        }

        stderrLock.lock()
        stderrLines.removeAll()
        stderrLock.unlock()

        renderCounter += 1
        let outURL = tempDir.appendingPathComponent("frame_\(renderCounter % 2).ppm")
        let req = "\(page)\t\(sidePx)\t\(outURL.path)\n"
        guard let reqData = req.data(using: .utf8) else {
            throw NSError(domain: "NovaPDF", code: 5, userInfo: [NSLocalizedDescriptionKey: "Error de codificación."])
        }
        try stdinHandle.write(contentsOf: reqData)

        guard let line = stdoutReader.readLine(),
              let obj = Self.parseJSON(line) else {
            throw NSError(domain: "NovaPDF", code: 6, userInfo: [
                NSLocalizedDescriptionKey: "El proceso NovaPDF se detuvo al renderizar la página \(page)."
            ])
        }
        if let err = obj["error"] as? String {
            throw NSError(domain: "NovaPDF", code: 7, userInfo: [NSLocalizedDescriptionKey: err])
        }

        let seconds = obj["s"] as? Double ?? 0
        let pt = obj["pt"] as? [Double] ?? [612, 792]
        let px = obj["px"] as? [Int] ?? [0, 0]

        guard let img = loadPPMImage(at: outURL) else {
            throw NSError(domain: "NovaPDF", code: 8, userInfo: [
                NSLocalizedDescriptionKey: "No se pudo leer la imagen PPM generada."
            ])
        }

        stderrLock.lock()
        let warns = stderrLines
        stderrLock.unlock()

        return RenderResult(
            page: page,
            sidePx: sidePx,
            seconds: seconds,
            widthPt: pt.first ?? 612,
            heightPt: pt.count > 1 ? pt[1] : 792,
            widthPx: px.first ?? Int(img.size.width),
            heightPx: px.count > 1 ? px[1] : Int(img.size.height),
            image: img,
            warnings: warns
        )
    }

    func close() {
        closeLock.lock()
        if closed {
            closeLock.unlock()
            return
        }
        closed = true
        closeLock.unlock()

        if let quit = "quit\n".data(using: .utf8) {
            try? stdinHandle.write(contentsOf: quit)
        }
        try? stdinHandle.close()
        if process.isRunning {
            process.terminate()
        }
        try? FileManager.default.removeItem(at: tempDir)
    }

    deinit {
        close()
    }

    private static func parseJSON(_ line: String) -> [String: Any]? {
        guard let data = line.data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            return nil
        }
        return obj
    }
}

// MARK: - Simple LRU Render Cache

private struct CacheKey: Hashable {
    let page: Int
    let sideBucket: Int
}

final class RenderCache {
    private let capacity: Int
    private var storage: [CacheKey: RenderResult] = [:]
    private var order: [CacheKey] = []

    init(capacity: Int = 14) {
        self.capacity = capacity
    }

    func bucket(for sidePx: Int) -> Int {
        // Snap sidePx to 32px buckets so tiny resize jitter reuses cached bitmaps
        return max(128, ((sidePx + 16) / 32) * 32)
    }

    func get(page: Int, sidePx: Int) -> RenderResult? {
        let k = CacheKey(page: page, sideBucket: bucket(for: sidePx))
        guard let val = storage[k] else { return nil }
        if let idx = order.firstIndex(of: k) {
            order.remove(at: idx)
            order.append(k)
        }
        return val
    }

    func put(_ res: RenderResult) {
        let k = CacheKey(page: res.page, sideBucket: bucket(for: res.sidePx))
        storage[k] = res
        if let idx = order.firstIndex(of: k) {
            order.remove(at: idx)
        }
        order.append(k)
        while order.count > capacity {
            let evicted = order.removeFirst()
            storage.removeValue(forKey: evicted)
        }
    }

    func clear() {
        storage.removeAll()
        order.removeAll()
    }
}

// MARK: - Thumbnail Sidebar Cell

final class ThumbnailRowView: NSTableCellView {
    let thumbImageView = NSImageView()
    let numberLabel = NSTextField(labelWithString: "")
    let frameBox = NSView()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)

        frameBox.translatesAutoresizingMaskIntoConstraints = false
        frameBox.wantsLayer = true
        frameBox.layer?.backgroundColor = NSColor(calibratedWhite: 0.22, alpha: 1.0).cgColor
        frameBox.layer?.cornerRadius = 6
        frameBox.layer?.borderWidth = 2.0
        frameBox.layer?.borderColor = NSColor.clear.cgColor
        frameBox.layer?.shadowColor = NSColor.black.cgColor
        frameBox.layer?.shadowOpacity = 0.35
        frameBox.layer?.shadowRadius = 4
        frameBox.layer?.shadowOffset = CGSize(width: 0, height: -2)

        thumbImageView.translatesAutoresizingMaskIntoConstraints = false
        thumbImageView.imageScaling = .scaleProportionallyUpOrDown
        thumbImageView.wantsLayer = true
        thumbImageView.layer?.cornerRadius = 4
        thumbImageView.layer?.masksToBounds = true

        numberLabel.translatesAutoresizingMaskIntoConstraints = false
        numberLabel.font = .monospacedDigitSystemFont(ofSize: 11, weight: .medium)
        numberLabel.textColor = NSColor(calibratedWhite: 0.78, alpha: 1.0)
        numberLabel.alignment = .center

        frameBox.addSubview(thumbImageView)
        addSubview(frameBox)
        addSubview(numberLabel)

        NSLayoutConstraint.activate([
            frameBox.topAnchor.constraint(equalTo: topAnchor, constant: 6),
            frameBox.centerXAnchor.constraint(equalTo: centerXAnchor),
            frameBox.widthAnchor.constraint(equalToConstant: 126),
            frameBox.heightAnchor.constraint(equalToConstant: 158),

            thumbImageView.topAnchor.constraint(equalTo: frameBox.topAnchor, constant: 3),
            thumbImageView.bottomAnchor.constraint(equalTo: frameBox.bottomAnchor, constant: -3),
            thumbImageView.leadingAnchor.constraint(equalTo: frameBox.leadingAnchor, constant: 3),
            thumbImageView.trailingAnchor.constraint(equalTo: frameBox.trailingAnchor, constant: -3),

            numberLabel.topAnchor.constraint(equalTo: frameBox.bottomAnchor, constant: 4),
            numberLabel.centerXAnchor.constraint(equalTo: centerXAnchor),
            numberLabel.bottomAnchor.constraint(lessThanOrEqualTo: bottomAnchor, constant: -4),
        ])
    }

    required init?(coder: NSCoder) { fatalError() }

    func configure(page: Int, image: NSImage?, selected: Bool) {
        numberLabel.stringValue = "\(page)"
        thumbImageView.image = image
        if selected {
            frameBox.layer?.borderColor = NSColor.controlAccentColor.cgColor
            numberLabel.textColor = .white
        } else {
            frameBox.layer?.borderColor = NSColor.clear.cgColor
            numberLabel.textColor = NSColor(calibratedWhite: 0.72, alpha: 1.0)
        }
    }
}

// MARK: - Interactive Canvas View (Drop + Shadow + Pan + Pinch + Keys + Wheel)

final class PageCanvasView: NSView {
    var onDropPDFs: (([URL]) -> Void)?
    var onZoomMagnify: ((CGFloat, NSEvent.Phase) -> Void)?
    var onNavigate: ((Int) -> Void)?
    var onDismissQuickLook: (() -> Void)?
    var quickLookMode: Bool = false

    private let imageView = NSImageView()
    private let pageBacking = NSView()
    private var currentDisplaySize = NSSize(width: 612, height: 792)
    private var wheelAccum: CGFloat = 0
    private var lastWheelTurn: TimeInterval = 0
    private var isPanning = false
    private var panStartPoint = NSPoint.zero
    private var panStartOrigin = NSPoint.zero

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor(calibratedWhite: 0.13, alpha: 1.0).cgColor

        pageBacking.wantsLayer = true
        pageBacking.layer?.backgroundColor = NSColor.white.cgColor
        pageBacking.layer?.cornerRadius = 2
        pageBacking.layer?.shadowColor = NSColor.black.cgColor
        pageBacking.layer?.shadowOpacity = 0.52
        pageBacking.layer?.shadowRadius = 22
        pageBacking.layer?.shadowOffset = CGSize(width: 0, height: -5)

        imageView.imageScaling = .scaleAxesIndependently
        imageView.animates = false

        pageBacking.addSubview(imageView)
        addSubview(pageBacking)

        registerForDraggedTypes([.fileURL])
    }

    required init?(coder: NSCoder) { fatalError() }

    func update(image: NSImage, displaySize: NSSize) {
        currentDisplaySize = displaySize
        imageView.image = image
        layoutPage()
    }

    func previewScale(displaySize: NSSize) {
        currentDisplaySize = displaySize
        layoutPage()
    }

    func clear() {
        imageView.image = nil
        pageBacking.isHidden = true
    }

    func layoutPage() {
        guard imageView.image != nil else {
            pageBacking.isHidden = true
            return
        }
        pageBacking.isHidden = false
        let pad: CGFloat = 28
        let clipSize = enclosingScrollView?.contentView.bounds.size ?? bounds.size
        let contentW = max(clipSize.width, currentDisplaySize.width + pad * 2)
        let contentH = max(clipSize.height, currentDisplaySize.height + pad * 2)
        frame = NSRect(x: 0, y: 0, width: contentW, height: contentH)

        let x = floor((contentW - currentDisplaySize.width) / 2)
        let y = floor((contentH - currentDisplaySize.height) / 2)
        pageBacking.frame = NSRect(x: x, y: y, width: currentDisplaySize.width, height: currentDisplaySize.height)
        imageView.frame = pageBacking.bounds
    }

    override func magnify(with event: NSEvent) {
        onZoomMagnify?(1.0 + event.magnification, event.phase)
    }

    override func scrollWheel(with event: NSEvent) {
        guard let sv = enclosingScrollView else {
            super.scrollWheel(with: event)
            return
        }
        let clip = sv.contentView.bounds
        let canScrollVertically = bounds.height > clip.height + 4

        if canScrollVertically {
            // Let standard scrolling happen; turn page only when overscrolling cleanly at top/bottom.
            super.scrollWheel(with: event)
            return
        }

        // Single-page fitted mode: crisp discrete wheel / trackpad swipe turns pages.
        let dy = event.hasPreciseScrollingDeltas ? event.scrollingDeltaY : event.scrollingDeltaY * 14
        if event.phase == .began || event.phase == .ended || event.phase == .cancelled {
            wheelAccum = 0
        }
        wheelAccum += dy
        let now = ProcessInfo.processInfo.systemUptime
        if abs(wheelAccum) > 48 && (now - lastWheelTurn) > 0.22 {
            let dir = wheelAccum < 0 ? 1 : -1
            wheelAccum = 0
            lastWheelTurn = now
            onNavigate?(dir)
        }
    }

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        guard let sv = enclosingScrollView else { return }
        let clip = sv.contentView.bounds
        if bounds.width > clip.width + 2 || bounds.height > clip.height + 2 {
            isPanning = true
            panStartPoint = event.locationInWindow
            panStartOrigin = clip.origin
            NSCursor.closedHand.push()
        }
    }

    override func mouseDragged(with event: NSEvent) {
        guard isPanning, let sv = enclosingScrollView else { return }
        let cur = event.locationInWindow
        let dx = cur.x - panStartPoint.x
        let dy = cur.y - panStartPoint.y
        let clip = sv.contentView.bounds
        let maxX = max(0, bounds.width - clip.width)
        let maxY = max(0, bounds.height - clip.height)
        let newX = max(0, min(maxX, panStartOrigin.x - dx))
        let newY = max(0, min(maxY, panStartOrigin.y + dy))
        sv.contentView.scroll(to: NSPoint(x: newX, y: newY))
        sv.reflectScrolledClipView(sv.contentView)
    }

    override func mouseUp(with event: NSEvent) {
        if isPanning {
            isPanning = false
            NSCursor.pop()
        }
    }

    override func keyDown(with event: NSEvent) {
        switch event.keyCode {
        case 53: // Escape
            if quickLookMode {
                onDismissQuickLook?()
            } else {
                super.keyDown(with: event)
            }
        case 49: // Space
            if quickLookMode {
                onDismissQuickLook?()
            } else if event.modifierFlags.contains(.shift) {
                onNavigate?(-1)
            } else {
                onNavigate?(1)
            }
        case 123, 126, 116: onNavigate?(-1) // Left / Up / Page Up
        case 124, 125, 121: onNavigate?(1)  // Right / Down / Page Down
        case 115: onNavigate?(-1_000_000)   // Home
        case 119: onNavigate?(1_000_000)    // End
        default: super.keyDown(with: event)
        }
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        return !extractPDFURLs(from: sender).isEmpty ? .copy : []
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let urls = extractPDFURLs(from: sender)
        guard !urls.isEmpty else { return false }
        onDropPDFs?(urls)
        return true
    }

    private func extractPDFURLs(from info: NSDraggingInfo) -> [URL] {
        guard let urls = info.draggingPasteboard.readObjects(forClasses: [NSURL.self], options: [
            .urlReadingFileURLsOnly: true
        ]) as? [URL] else { return [] }
        return urls.filter { $0.pathExtension.lowercased() == "pdf" }
    }
}

// MARK: - Welcome Drop Overlay

final class WelcomeView: NSView {
    var onOpenClick: (() -> Void)?
    var onDropPDFs: (([URL]) -> Void)?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor(calibratedWhite: 0.12, alpha: 1.0).cgColor
        registerForDraggedTypes([.fileURL])

        let card = NSView()
        card.translatesAutoresizingMaskIntoConstraints = false
        card.wantsLayer = true
        card.layer?.backgroundColor = NSColor(calibratedWhite: 0.17, alpha: 1.0).cgColor
        card.layer?.cornerRadius = 20
        card.layer?.borderWidth = 1.5
        card.layer?.borderColor = NSColor(calibratedRed: 0.36, green: 0.58, blue: 1.0, alpha: 0.42).cgColor
        card.layer?.shadowColor = NSColor.black.cgColor
        card.layer?.shadowOpacity = 0.35
        card.layer?.shadowRadius = 20

        let title = NSTextField(labelWithString: "NovaPDF")
        title.font = .systemFont(ofSize: 32, weight: .bold)
        title.textColor = .white
        title.alignment = .center
        title.translatesAutoresizingMaskIntoConstraints = false

        let badge = NSTextField(labelWithString: "Motor PDF 1.7 en Rust puro (std) · 0 crates externos · #![forbid(unsafe_code)]")
        badge.font = .monospacedSystemFont(ofSize: 11.5, weight: .medium)
        badge.textColor = NSColor(calibratedRed: 0.60, green: 0.78, blue: 1.0, alpha: 1.0)
        badge.alignment = .center
        badge.translatesAutoresizingMaskIntoConstraints = false

        let hint = NSTextField(labelWithString: "Arrastra y suelta uno o varios archivos .pdf aquí")
        hint.font = .systemFont(ofSize: 15, weight: .regular)
        hint.textColor = NSColor(calibratedWhite: 0.80, alpha: 1.0)
        hint.alignment = .center
        hint.translatesAutoresizingMaskIntoConstraints = false

        let button = NSButton(title: "Abrir PDF… (⌘O)", target: self, action: #selector(openTapped))
        button.bezelStyle = .rounded
        button.controlSize = .large
        button.keyEquivalent = "\r"
        button.translatesAutoresizingMaskIntoConstraints = false

        let keys = NSTextField(labelWithString: "← / → / Espacio navegar  ·  ⌘⌥1 miniaturas  ·  ⌘0 ajustar  ·  ⌘1 ancho  ·  ⌘R rotar")
        keys.font = .systemFont(ofSize: 11.5, weight: .regular)
        keys.textColor = NSColor(calibratedWhite: 0.56, alpha: 1.0)
        keys.alignment = .center
        keys.translatesAutoresizingMaskIntoConstraints = false

        card.addSubview(title)
        card.addSubview(badge)
        card.addSubview(hint)
        card.addSubview(button)
        card.addSubview(keys)
        addSubview(card)

        NSLayoutConstraint.activate([
            card.centerXAnchor.constraint(equalTo: centerXAnchor),
            card.centerYAnchor.constraint(equalTo: centerYAnchor),
            card.widthAnchor.constraint(equalToConstant: 580),

            title.topAnchor.constraint(equalTo: card.topAnchor, constant: 34),
            title.centerXAnchor.constraint(equalTo: card.centerXAnchor),

            badge.topAnchor.constraint(equalTo: title.bottomAnchor, constant: 8),
            badge.centerXAnchor.constraint(equalTo: card.centerXAnchor),

            hint.topAnchor.constraint(equalTo: badge.bottomAnchor, constant: 24),
            hint.centerXAnchor.constraint(equalTo: card.centerXAnchor),

            button.topAnchor.constraint(equalTo: hint.bottomAnchor, constant: 18),
            button.centerXAnchor.constraint(equalTo: card.centerXAnchor),

            keys.topAnchor.constraint(equalTo: button.bottomAnchor, constant: 24),
            keys.centerXAnchor.constraint(equalTo: card.centerXAnchor),
            keys.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -28)
        ])
    }

    required init?(coder: NSCoder) { fatalError() }

    @objc private func openTapped() { onOpenClick?() }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        return !extractPDFURLs(from: sender).isEmpty ? .copy : []
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        let urls = extractPDFURLs(from: sender)
        guard !urls.isEmpty else { return false }
        onDropPDFs?(urls)
        return true
    }

    private func extractPDFURLs(from info: NSDraggingInfo) -> [URL] {
        guard let urls = info.draggingPasteboard.readObjects(forClasses: [NSURL.self], options: [
            .urlReadingFileURLsOnly: true
        ]) as? [URL] else { return [] }
        return urls.filter { $0.pathExtension.lowercased() == "pdf" }
    }
}

// MARK: - Zoom Mode

enum ZoomMode {
    case fitWindow
    case fitWidth
    case custom
}

// MARK: - Main Viewer Window Controller

final class ViewerWindowController: NSWindowController, NSWindowDelegate, NSTextFieldDelegate,
                                    NSTableViewDataSource, NSTableViewDelegate {
    private let workerQueue = DispatchQueue(label: "dev.novapdf.worker", qos: .userInitiated)
    private let thumbQueue = DispatchQueue(label: "dev.novapdf.thumbs", qos: .utility)
    private let requestLock = NSLock()
    private var latestRequestID: UInt64 = 0
    private var sessionEpoch: UInt64 = 0

    private var session: NovaSession?
    private var thumbSession: NovaSession?
    private let renderCache = RenderCache(capacity: 14)
    private var thumbnails: [Int: NSImage] = [:]
    private var thumbnailsInFlight: Set<Int> = []

    private(set) var currentURL: URL?
    private var currentPage: Int = 1
    private var pageCount: Int = 0
    private var lastPageSizePt = NSSize(width: 612, height: 792)
    private var lastRenderedImage: NSImage?
    private var zoomMode: ZoomMode = .fitWindow
    private var zoomScale: CGFloat = 1.0
    private var rotationDegrees: Int = 0
    private var lastWarnings: [String] = []
    private var sidebarVisible: Bool = false
    private var magnifyDebounceWork: DispatchWorkItem?
    private var resizeDebounceWork: DispatchWorkItem?
    private let quickLookMode: Bool

    var onWindowClosed: ((ViewerWindowController) -> Void)?
    var onOpenAdditionalURLs: (([URL]) -> Void)?

    // UI elements
    private let splitView = NSSplitView()
    private let sidebarContainer = NSView()
    private let thumbScrollView = NSScrollView()
    private let thumbTableView = NSTableView()
    private let contentContainer = NSView()
    private let scrollView = NSScrollView()
    private let canvasView = PageCanvasView()
    private let welcomeView = WelcomeView()

    private let statusLabel = NSTextField(labelWithString: "Sin documento abierto — arrastra un PDF o pulsa ⌘O")
    private let warningsButton = NSButton(title: "", target: nil, action: nil)
    private let sidebarButton = NSButton(title: "☰", target: nil, action: nil)
    private let openButton = NSButton(title: "Abrir…", target: nil, action: nil)
    private let prevButton = NSButton(title: "◀", target: nil, action: nil)
    private let nextButton = NSButton(title: "▶", target: nil, action: nil)
    private let pageField = NSTextField()
    private let pageTotalLabel = NSTextField(labelWithString: "/ 0")
    private let rotateLeftButton = NSButton(title: "↺", target: nil, action: nil)
    private let rotateRightButton = NSButton(title: "↻", target: nil, action: nil)
    private let zoomOutButton = NSButton(title: "−", target: nil, action: nil)
    private let zoomInButton = NSButton(title: "+", target: nil, action: nil)
    private let zoomFitButton = NSButton(title: "Ajustar", target: nil, action: nil)
    private let zoomWidthButton = NSButton(title: "Ancho", target: nil, action: nil)
    private let zoomLabel = NSTextField(labelWithString: "—")
    private let spinner = NSProgressIndicator()

    init(quickLookMode: Bool = false) {
        self.quickLookMode = quickLookMode
        let rect = quickLookMode
            ? NSRect(x: 0, y: 0, width: 920, height: 860)
            : NSRect(x: 0, y: 0, width: 1160, height: 840)
        let style: NSWindow.StyleMask = [.titled, .closable, .miniaturizable, .resizable]
        let win = NSWindow(contentRect: rect, styleMask: style, backing: .buffered, defer: false)
        win.title = quickLookMode ? "NovaPDF — Vista Rápida (Espacio/Esc para cerrar)" : "NovaPDF"
        win.minSize = NSSize(width: 680, height: 480)
        win.center()
        win.appearance = NSAppearance(named: .darkAqua)
        win.tabbingMode = quickLookMode ? .disallowed : .preferred
        if quickLookMode {
            win.level = .floating
        }
        super.init(window: win)
        win.delegate = self
        canvasView.quickLookMode = quickLookMode
        setupUI()
    }

    required init?(coder: NSCoder) { fatalError() }

    private func setupUI() {
        guard let root = window?.contentView else { return }

        // Top control bar
        let topBar = NSVisualEffectView()
        topBar.material = .titlebar
        topBar.blendingMode = .withinWindow
        topBar.translatesAutoresizingMaskIntoConstraints = false

        sidebarButton.bezelStyle = .rounded
        sidebarButton.toolTip = "Mostrar/ocultar miniaturas (⌘⌥1)"
        sidebarButton.target = self
        sidebarButton.action = #selector(toggleSidebar)
        sidebarButton.isEnabled = false
        sidebarButton.translatesAutoresizingMaskIntoConstraints = false

        openButton.bezelStyle = .rounded
        openButton.toolTip = "Abrir PDF (⌘O)"
        openButton.target = self
        openButton.action = #selector(openDocumentDialog)
        openButton.translatesAutoresizingMaskIntoConstraints = false

        prevButton.bezelStyle = .rounded
        prevButton.target = self
        prevButton.action = #selector(prevPage)
        prevButton.isEnabled = false
        prevButton.translatesAutoresizingMaskIntoConstraints = false

        nextButton.bezelStyle = .rounded
        nextButton.target = self
        nextButton.action = #selector(nextPage)
        nextButton.isEnabled = false
        nextButton.translatesAutoresizingMaskIntoConstraints = false

        pageField.stringValue = "0"
        pageField.alignment = .right
        pageField.font = .monospacedDigitSystemFont(ofSize: 13, weight: .medium)
        pageField.delegate = self
        pageField.isEnabled = false
        pageField.translatesAutoresizingMaskIntoConstraints = false

        pageTotalLabel.font = .monospacedDigitSystemFont(ofSize: 13, weight: .regular)
        pageTotalLabel.textColor = .secondaryLabelColor
        pageTotalLabel.translatesAutoresizingMaskIntoConstraints = false

        rotateLeftButton.bezelStyle = .rounded
        rotateLeftButton.toolTip = "Rotar izquierda (⌘L)"
        rotateLeftButton.target = self
        rotateLeftButton.action = #selector(rotateLeft)
        rotateLeftButton.isEnabled = false
        rotateLeftButton.translatesAutoresizingMaskIntoConstraints = false

        rotateRightButton.bezelStyle = .rounded
        rotateRightButton.toolTip = "Rotar derecha (⌘R)"
        rotateRightButton.target = self
        rotateRightButton.action = #selector(rotateRight)
        rotateRightButton.isEnabled = false
        rotateRightButton.translatesAutoresizingMaskIntoConstraints = false

        zoomOutButton.bezelStyle = .rounded
        zoomOutButton.target = self
        zoomOutButton.action = #selector(zoomOut)
        zoomOutButton.isEnabled = false
        zoomOutButton.translatesAutoresizingMaskIntoConstraints = false

        zoomInButton.bezelStyle = .rounded
        zoomInButton.target = self
        zoomInButton.action = #selector(zoomIn)
        zoomInButton.isEnabled = false
        zoomInButton.translatesAutoresizingMaskIntoConstraints = false

        zoomFitButton.bezelStyle = .rounded
        zoomFitButton.toolTip = "Ajustar página completa (⌘0)"
        zoomFitButton.target = self
        zoomFitButton.action = #selector(zoomResetFit)
        zoomFitButton.isEnabled = false
        zoomFitButton.translatesAutoresizingMaskIntoConstraints = false

        zoomWidthButton.bezelStyle = .rounded
        zoomWidthButton.toolTip = "Ajustar al ancho (⌘1)"
        zoomWidthButton.target = self
        zoomWidthButton.action = #selector(zoomFitWidth)
        zoomWidthButton.isEnabled = false
        zoomWidthButton.translatesAutoresizingMaskIntoConstraints = false

        zoomLabel.font = .monospacedDigitSystemFont(ofSize: 12.5, weight: .medium)
        zoomLabel.alignment = .center
        zoomLabel.textColor = .labelColor
        zoomLabel.translatesAutoresizingMaskIntoConstraints = false

        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false
        spinner.translatesAutoresizingMaskIntoConstraints = false

        for v in [sidebarButton, openButton, rotateLeftButton, rotateRightButton,
                  prevButton, pageField, pageTotalLabel, nextButton, spinner,
                  zoomOutButton, zoomLabel, zoomInButton, zoomWidthButton, zoomFitButton] {
            topBar.addSubview(v)
        }

        // Thumbnail Sidebar
        sidebarContainer.wantsLayer = true
        sidebarContainer.layer?.backgroundColor = NSColor(calibratedWhite: 0.10, alpha: 1.0).cgColor

        let col = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("thumb"))
        col.width = 156
        thumbTableView.addTableColumn(col)
        thumbTableView.headerView = nil
        thumbTableView.rowHeight = 188
        thumbTableView.backgroundColor = NSColor(calibratedWhite: 0.10, alpha: 1.0)
        thumbTableView.selectionHighlightStyle = .none
        thumbTableView.dataSource = self
        thumbTableView.delegate = self

        thumbScrollView.documentView = thumbTableView
        thumbScrollView.hasVerticalScroller = true
        thumbScrollView.drawsBackground = false
        thumbScrollView.translatesAutoresizingMaskIntoConstraints = false
        sidebarContainer.addSubview(thumbScrollView)
        NSLayoutConstraint.activate([
            thumbScrollView.topAnchor.constraint(equalTo: sidebarContainer.topAnchor),
            thumbScrollView.bottomAnchor.constraint(equalTo: sidebarContainer.bottomAnchor),
            thumbScrollView.leadingAnchor.constraint(equalTo: sidebarContainer.leadingAnchor),
            thumbScrollView.trailingAnchor.constraint(equalTo: sidebarContainer.trailingAnchor),
        ])

        // Main ScrollView + Canvas
        scrollView.hasVerticalScroller = true
        scrollView.hasHorizontalScroller = true
        scrollView.backgroundColor = NSColor(calibratedWhite: 0.13, alpha: 1.0)
        scrollView.documentView = canvasView
        scrollView.translatesAutoresizingMaskIntoConstraints = false

        canvasView.onDropPDFs = { [weak self] urls in self?.handleDroppedURLs(urls) }
        canvasView.onZoomMagnify = { [weak self] factor, phase in self?.applyMagnify(factor: factor, phase: phase) }
        canvasView.onNavigate = { [weak self] delta in self?.navigate(delta: delta) }
        canvasView.onDismissQuickLook = { [weak self] in self?.window?.performClose(nil) }

        welcomeView.translatesAutoresizingMaskIntoConstraints = false
        welcomeView.onOpenClick = { [weak self] in self?.openDocumentDialog() }
        welcomeView.onDropPDFs = { [weak self] urls in self?.handleDroppedURLs(urls) }

        contentContainer.addSubview(scrollView)
        contentContainer.addSubview(welcomeView)
        NSLayoutConstraint.activate([
            scrollView.topAnchor.constraint(equalTo: contentContainer.topAnchor),
            scrollView.leadingAnchor.constraint(equalTo: contentContainer.leadingAnchor),
            scrollView.trailingAnchor.constraint(equalTo: contentContainer.trailingAnchor),
            scrollView.bottomAnchor.constraint(equalTo: contentContainer.bottomAnchor),
            welcomeView.topAnchor.constraint(equalTo: contentContainer.topAnchor),
            welcomeView.leadingAnchor.constraint(equalTo: contentContainer.leadingAnchor),
            welcomeView.trailingAnchor.constraint(equalTo: contentContainer.trailingAnchor),
            welcomeView.bottomAnchor.constraint(equalTo: contentContainer.bottomAnchor),
        ])

        // SplitView
        splitView.isVertical = true
        splitView.dividerStyle = .thin
        splitView.translatesAutoresizingMaskIntoConstraints = false
        splitView.addArrangedSubview(sidebarContainer)
        splitView.addArrangedSubview(contentContainer)
        sidebarContainer.isHidden = true

        // Bottom HUD bar
        let bottomBar = NSVisualEffectView()
        bottomBar.material = .sidebar
        bottomBar.blendingMode = .withinWindow
        bottomBar.translatesAutoresizingMaskIntoConstraints = false

        statusLabel.font = .monospacedSystemFont(ofSize: 11.5, weight: .regular)
        statusLabel.textColor = NSColor(calibratedWhite: 0.85, alpha: 1.0)
        statusLabel.lineBreakMode = .byTruncatingTail
        statusLabel.translatesAutoresizingMaskIntoConstraints = false

        warningsButton.bezelStyle = .inline
        warningsButton.target = self
        warningsButton.action = #selector(showWarnings)
        warningsButton.isHidden = true
        warningsButton.translatesAutoresizingMaskIntoConstraints = false

        bottomBar.addSubview(statusLabel)
        bottomBar.addSubview(warningsButton)

        root.addSubview(topBar)
        root.addSubview(splitView)
        root.addSubview(bottomBar)

        NSLayoutConstraint.activate([
            topBar.topAnchor.constraint(equalTo: root.topAnchor),
            topBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            topBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            topBar.heightAnchor.constraint(equalToConstant: 44),

            sidebarButton.leadingAnchor.constraint(equalTo: topBar.leadingAnchor, constant: 12),
            sidebarButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            openButton.leadingAnchor.constraint(equalTo: sidebarButton.trailingAnchor, constant: 6),
            openButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            rotateLeftButton.leadingAnchor.constraint(equalTo: openButton.trailingAnchor, constant: 10),
            rotateLeftButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            rotateRightButton.leadingAnchor.constraint(equalTo: rotateLeftButton.trailingAnchor, constant: 4),
            rotateRightButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            prevButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            pageField.leadingAnchor.constraint(equalTo: prevButton.trailingAnchor, constant: 6),
            pageField.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            pageField.widthAnchor.constraint(equalToConstant: 68),
            pageField.centerXAnchor.constraint(equalTo: topBar.centerXAnchor, constant: -18),

            pageTotalLabel.leadingAnchor.constraint(equalTo: pageField.trailingAnchor, constant: 6),
            pageTotalLabel.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            nextButton.leadingAnchor.constraint(equalTo: pageTotalLabel.trailingAnchor, constant: 8),
            nextButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            spinner.leadingAnchor.constraint(equalTo: nextButton.trailingAnchor, constant: 10),
            spinner.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            zoomFitButton.trailingAnchor.constraint(equalTo: topBar.trailingAnchor, constant: -12),
            zoomFitButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            zoomWidthButton.trailingAnchor.constraint(equalTo: zoomFitButton.leadingAnchor, constant: -6),
            zoomWidthButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            zoomInButton.trailingAnchor.constraint(equalTo: zoomWidthButton.leadingAnchor, constant: -8),
            zoomInButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            zoomLabel.trailingAnchor.constraint(equalTo: zoomInButton.leadingAnchor, constant: -6),
            zoomLabel.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            zoomLabel.widthAnchor.constraint(equalToConstant: 52),

            zoomOutButton.trailingAnchor.constraint(equalTo: zoomLabel.leadingAnchor, constant: -6),
            zoomOutButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            bottomBar.bottomAnchor.constraint(equalTo: root.bottomAnchor),
            bottomBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            bottomBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            bottomBar.heightAnchor.constraint(equalToConstant: 28),

            statusLabel.leadingAnchor.constraint(equalTo: bottomBar.leadingAnchor, constant: 12),
            statusLabel.centerYAnchor.constraint(equalTo: bottomBar.centerYAnchor),
            statusLabel.trailingAnchor.constraint(lessThanOrEqualTo: warningsButton.leadingAnchor, constant: -10),

            warningsButton.trailingAnchor.constraint(equalTo: bottomBar.trailingAnchor, constant: -12),
            warningsButton.centerYAnchor.constraint(equalTo: bottomBar.centerYAnchor),

            splitView.topAnchor.constraint(equalTo: topBar.bottomAnchor),
            splitView.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            splitView.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            splitView.bottomAnchor.constraint(equalTo: bottomBar.topAnchor),
        ])
    }

    private func handleDroppedURLs(_ urls: [URL]) {
        guard let first = urls.first else { return }
        if currentURL == nil {
            openPDF(url: first)
            if urls.count > 1 {
                onOpenAdditionalURLs?(Array(urls.dropFirst()))
            }
        } else {
            onOpenAdditionalURLs?(urls)
        }
    }

    @objc func openDocumentDialog() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType.pdf]
        panel.allowsMultipleSelection = true
        panel.canChooseDirectories = false
        panel.prompt = "Abrir"
        if panel.runModal() == .OK, !panel.urls.isEmpty {
            handleDroppedURLs(panel.urls)
        }
    }

    func openPDF(url: URL) {
        NSDocumentController.shared.noteNewRecentDocumentURL(url)
        statusLabel.stringValue = "Abriendo \(url.lastPathComponent)…"
        spinner.startAnimation(nil)
        warningsButton.isHidden = true

        sessionEpoch &+= 1
        let epoch = sessionEpoch
        let oldSession = self.session
        let oldThumb = self.thumbSession
        self.session = nil
        self.thumbSession = nil
        self.renderCache.clear()
        self.thumbnails.removeAll()
        self.thumbnailsInFlight.removeAll()
        self.lastRenderedImage = nil
        self.rotationDegrees = 0

        thumbQueue.async { oldThumb?.close() }
        workerQueue.async { [weak self] in
            oldSession?.close()
            do {
                let newSession = try NovaSession(pdfURL: url)
                DispatchQueue.main.async {
                    guard let self, self.sessionEpoch == epoch else {
                        newSession.close()
                        return
                    }
                    self.session = newSession
                    self.currentURL = url
                    self.pageCount = newSession.info.pageCount
                    self.currentPage = 1
                    self.zoomMode = .fitWindow
                    self.zoomScale = 1.0
                    self.welcomeView.isHidden = true
                    self.window?.title = self.quickLookMode
                        ? "\(url.lastPathComponent) — NovaPDF Vista Rápida (Espacio/Esc)"
                        : "\(url.lastPathComponent) — NovaPDF"
                    self.window?.representedURL = url
                    self.thumbTableView.reloadData()
                    // Automatically show thumbnail sidebar for multi-page docs in normal mode
                    if !self.quickLookMode && self.pageCount > 1 && self.pageCount <= 500 && !self.sidebarVisible {
                        self.setSidebarVisible(true)
                    } else if self.pageCount <= 1 && self.sidebarVisible {
                        self.setSidebarVisible(false)
                    }
                    self.updateControls()
                    self.window?.makeFirstResponder(self.canvasView)
                    self.scheduleRender()
                }
            } catch {
                DispatchQueue.main.async {
                    guard let self, self.sessionEpoch == epoch else { return }
                    self.spinner.stopAnimation(nil)
                    self.statusLabel.stringValue = "Error al abrir: \(error.localizedDescription)"
                    let alert = NSAlert()
                    alert.messageText = "No se pudo abrir el PDF"
                    alert.informativeText = error.localizedDescription
                    alert.alertStyle = .warning
                    alert.runModal()
                }
            }
        }
    }

    // MARK: - Thumbnail Sidebar

    @objc func toggleSidebar() {
        setSidebarVisible(!sidebarVisible)
    }

    private func setSidebarVisible(_ visible: Bool) {
        sidebarVisible = visible
        sidebarContainer.isHidden = !visible
        if visible {
            splitView.setPosition(168, ofDividerAt: 0)
            thumbTableView.reloadData()
            scrollSidebarToCurrentPage()
        }
        if zoomMode != .custom && session != nil {
            scheduleRender()
        } else {
            canvasView.layoutPage()
        }
    }

    private func scrollSidebarToCurrentPage() {
        guard sidebarVisible, currentPage >= 1, currentPage <= pageCount else { return }
        let row = currentPage - 1
        thumbTableView.scrollRowToVisible(row)
        thumbTableView.reloadData(forRowIndexes: IndexSet(integersIn: max(0, row - 2)...min(pageCount - 1, row + 2)),
                                  columnIndexes: IndexSet(integer: 0))
    }

    private func requestThumbnail(for page: Int) {
        guard sidebarVisible, let url = currentURL, page >= 1, page <= pageCount else { return }
        if thumbnails[page] != nil || thumbnailsInFlight.contains(page) { return }
        thumbnailsInFlight.insert(page)
        let epoch = sessionEpoch

        thumbQueue.async { [weak self] in
            guard let self else { return }
            if self.thumbSession == nil {
                self.thumbSession = try? NovaSession(pdfURL: url)
            }
            guard let ts = self.thumbSession, let res = try? ts.render(page: page, sidePx: 260) else {
                DispatchQueue.main.async { self.thumbnailsInFlight.remove(page) }
                return
            }
            DispatchQueue.main.async {
                self.thumbnailsInFlight.remove(page)
                guard self.sessionEpoch == epoch else { return }
                self.thumbnails[page] = res.image
                let row = page - 1
                if row >= 0 && row < self.pageCount {
                    self.thumbTableView.reloadData(forRowIndexes: IndexSet(integer: row),
                                                   columnIndexes: IndexSet(integer: 0))
                }
            }
        }
    }

    func numberOfRows(in tableView: NSTableView) -> Int {
        pageCount
    }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        let id = NSUserInterfaceItemIdentifier("ThumbCell")
        let cell = (tableView.makeView(withIdentifier: id, owner: self) as? ThumbnailRowView) ?? {
            let v = ThumbnailRowView(frame: .zero)
            v.identifier = id
            return v
        }()
        let page = row + 1
        cell.configure(page: page, image: thumbnails[page], selected: page == currentPage)
        if thumbnails[page] == nil {
            requestThumbnail(for: page)
        }
        return cell
    }

    func tableViewSelectionDidChange(_ notification: Notification) {
        let row = thumbTableView.selectedRow
        guard row >= 0 && row < pageCount else { return }
        let target = row + 1
        if target != currentPage {
            currentPage = target
            scheduleRender()
        }
        window?.makeFirstResponder(canvasView)
    }

    // MARK: - Rendering & Prefetch

    private func effectivePageSizePt() -> NSSize {
        let rot = ((rotationDegrees % 360) + 360) % 360
        if rot == 90 || rot == 270 {
            return NSSize(width: lastPageSizePt.height, height: lastPageSizePt.width)
        }
        return lastPageSizePt
    }

    private func computeDisplayAndSidePx() -> (NSSize, Int) {
        let avail = scrollView.contentView.bounds.size
        let pad: CGFloat = 56
        let eff = effectivePageSizePt()
        let ptW = max(1, eff.width)
        let ptH = max(1, eff.height)

        let scale: CGFloat
        switch zoomMode {
        case .fitWindow:
            let sx = max(100, avail.width - pad) / ptW
            let sy = max(100, avail.height - pad) / ptH
            scale = max(0.1, min(sx, sy))
            zoomScale = scale
        case .fitWidth:
            scale = max(0.1, max(100, avail.width - pad) / ptW)
            zoomScale = scale
        case .custom:
            scale = zoomScale
        }

        let displaySize = NSSize(width: floor(ptW * scale), height: floor(ptH * scale))
        let backingScale = window?.backingScaleFactor ?? 2.0
        let maxDisplaySide = max(displaySize.width, displaySize.height)
        let rawSide = max(128, min(6000, Int(ceil(maxDisplaySide * backingScale))))
        let sidePx = renderCache.bucket(for: rawSide)
        return (displaySize, sidePx)
    }

    private func presentResult(_ res: RenderResult, fromCache: Bool, openSeconds: Double, engineName: String, engineVersion: String) {
        spinner.stopAnimation(nil)
        lastPageSizePt = NSSize(width: res.widthPt, height: res.heightPt)
        let (finalDisplay, _) = computeDisplayAndSidePx()
        let shown = rotateImage(res.image, degrees: rotationDegrees)
        lastRenderedImage = shown
        canvasView.update(image: shown, displaySize: finalDisplay)
        updateZoomLabel()
        scrollSidebarToCurrentPage()

        let openMs = openSeconds * 1000.0
        let renderMs = res.seconds * 1000.0
        let openStr = openMs < 10 ? String(format: "%.2f ms", openMs) : String(format: "%.1f ms", openMs)
        let renderStr = renderMs < 10 ? String(format: "%.2f ms", renderMs) : String(format: "%.1f ms", renderMs)
        let cacheTag = fromCache ? " (caché)" : ""
        statusLabel.stringValue =
            "Abrir: \(openStr)  ·  Pág \(res.page)/\(pageCount): \(renderStr)\(cacheTag)  ·  \(res.widthPx)×\(res.heightPx) px  ·  \(Int(round(res.widthPt)))×\(Int(round(res.heightPt))) pt  ·  \(engineName) \(engineVersion)"

        lastWarnings = res.warnings
        if res.warnings.isEmpty {
            warningsButton.isHidden = true
        } else {
            warningsButton.title = "⚠ \(res.warnings.count) aviso\(res.warnings.count == 1 ? "" : "s")"
            warningsButton.isHidden = false
        }
    }

    private func scheduleRender() {
        guard let activeSession = session, pageCount > 0 else { return }
        let page = max(1, min(pageCount, currentPage))
        currentPage = page
        updateControls()

        let (_, sidePx) = computeDisplayAndSidePx()

        if let cached = renderCache.get(page: page, sidePx: sidePx) {
            presentResult(
                cached,
                fromCache: true,
                openSeconds: activeSession.info.openSeconds,
                engineName: activeSession.info.engineName,
                engineVersion: activeSession.info.engineVersion
            )
            schedulePrefetch(around: page, sidePx: sidePx, activeSession: activeSession)
            return
        }

        let reqID: UInt64
        requestLock.lock()
        latestRequestID &+= 1
        reqID = latestRequestID
        requestLock.unlock()
        let epoch = sessionEpoch

        spinner.startAnimation(nil)

        workerQueue.async { [weak self] in
            guard let self else { return }
            self.requestLock.lock()
            let stale = reqID != self.latestRequestID
            self.requestLock.unlock()
            if stale { return }

            do {
                let res = try activeSession.render(page: page, sidePx: sidePx)
                DispatchQueue.main.async {
                    guard self.sessionEpoch == epoch else { return }
                    self.renderCache.put(res)
                    self.requestLock.lock()
                    let isLatest = reqID == self.latestRequestID
                    self.requestLock.unlock()
                    guard isLatest else { return }

                    self.presentResult(
                        res,
                        fromCache: false,
                        openSeconds: activeSession.info.openSeconds,
                        engineName: activeSession.info.engineName,
                        engineVersion: activeSession.info.engineVersion
                    )
                    self.schedulePrefetch(around: page, sidePx: sidePx, activeSession: activeSession)
                }
            } catch {
                DispatchQueue.main.async {
                    guard self.sessionEpoch == epoch else { return }
                    self.spinner.stopAnimation(nil)
                    self.statusLabel.stringValue = "Error en pág \(page): \(error.localizedDescription)"
                }
            }
        }
    }

    private func schedulePrefetch(around page: Int, sidePx: Int, activeSession: NovaSession) {
        let neighbors = [page + 1, page - 1].filter { $0 >= 1 && $0 <= pageCount }
        let epoch = sessionEpoch
        let reqIDSnapshot: UInt64
        requestLock.lock()
        reqIDSnapshot = latestRequestID
        requestLock.unlock()

        for target in neighbors {
            if renderCache.get(page: target, sidePx: sidePx) != nil { continue }
            workerQueue.async { [weak self] in
                guard let self else { return }
                self.requestLock.lock()
                let superseded = reqIDSnapshot != self.latestRequestID
                self.requestLock.unlock()
                if superseded { return }

                guard let res = try? activeSession.render(page: target, sidePx: sidePx) else { return }
                DispatchQueue.main.async {
                    guard self.sessionEpoch == epoch else { return }
                    self.renderCache.put(res)
                }
            }
        }
    }

    // MARK: - Controls & Actions

    private func updateControls() {
        let hasDoc = session != nil && pageCount > 0
        sidebarButton.isEnabled = hasDoc
        prevButton.isEnabled = hasDoc && currentPage > 1
        nextButton.isEnabled = hasDoc && currentPage < pageCount
        pageField.isEnabled = hasDoc
        pageField.stringValue = hasDoc ? "\(currentPage)" : "0"
        pageTotalLabel.stringValue = "/ \(pageCount)"
        rotateLeftButton.isEnabled = hasDoc
        rotateRightButton.isEnabled = hasDoc
        zoomOutButton.isEnabled = hasDoc
        zoomInButton.isEnabled = hasDoc
        zoomFitButton.isEnabled = hasDoc
        zoomWidthButton.isEnabled = hasDoc
        updateZoomLabel()
    }

    private func updateZoomLabel() {
        zoomLabel.stringValue = session == nil ? "—" : "\(Int(round(zoomScale * 100)))%"
    }

    @objc func prevPage() { navigate(delta: -1) }
    @objc func nextPage() { navigate(delta: 1) }

    func navigate(delta: Int) {
        guard pageCount > 0 else { return }
        let target = max(1, min(pageCount, currentPage + delta))
        guard target != currentPage else { return }
        currentPage = target
        scheduleRender()
    }

    @objc func focusPageField() {
        guard session != nil else { return }
        window?.makeFirstResponder(pageField)
        pageField.selectText(nil)
    }

    @objc func rotateLeft() {
        guard session != nil else { return }
        rotationDegrees = (rotationDegrees + 270) % 360
        scheduleRender()
    }

    @objc func rotateRight() {
        guard session != nil else { return }
        rotationDegrees = (rotationDegrees + 90) % 360
        scheduleRender()
    }

    @objc func zoomIn() {
        guard session != nil else { return }
        zoomMode = .custom
        zoomScale = min(6.0, zoomScale * 1.25)
        scheduleRender()
    }

    @objc func zoomOut() {
        guard session != nil else { return }
        zoomMode = .custom
        zoomScale = max(0.2, zoomScale / 1.25)
        scheduleRender()
    }

    @objc func zoomResetFit() {
        guard session != nil else { return }
        zoomMode = .fitWindow
        scheduleRender()
    }

    @objc func zoomFitWidth() {
        guard session != nil else { return }
        zoomMode = .fitWidth
        scheduleRender()
    }

    @objc func zoomActualSize() {
        guard session != nil else { return }
        zoomMode = .custom
        zoomScale = 1.0
        scheduleRender()
    }

    @objc func revealInFinder() {
        guard let url = currentURL else { return }
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    @objc func exportPageAsPNG() {
        guard let img = lastRenderedImage,
              let tiff = img.tiffRepresentation,
              let rep = NSBitmapImageRep(data: tiff),
              let png = rep.representation(using: .png, properties: [:]) else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        let base = currentURL?.deletingPathExtension().lastPathComponent ?? "pagina"
        panel.nameFieldStringValue = "\(base)_p\(currentPage).png"
        if panel.runModal() == .OK, let outURL = panel.url {
            try? png.write(to: outURL)
        }
    }

    private func applyMagnify(factor: CGFloat, phase: NSEvent.Phase) {
        guard session != nil else { return }
        zoomMode = .custom
        zoomScale = max(0.2, min(6.0, zoomScale * factor))
        let (previewSize, _) = computeDisplayAndSidePx()
        canvasView.previewScale(displaySize: previewSize)
        updateZoomLabel()

        magnifyDebounceWork?.cancel()
        if phase == .ended || phase == .cancelled {
            scheduleRender()
        } else {
            let work = DispatchWorkItem { [weak self] in self?.scheduleRender() }
            magnifyDebounceWork = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.09, execute: work)
        }
    }

    @objc private func showWarnings() {
        let alert = NSAlert()
        alert.messageText = "Avisos en la página \(currentPage)"
        alert.informativeText = lastWarnings.prefix(20).joined(separator: "\n")
        alert.runModal()
    }

    func controlTextDidEndEditing(_ obj: Notification) {
        guard pageCount > 0 else { return }
        if let n = Int(pageField.stringValue.trimmingCharacters(in: .whitespaces)) {
            currentPage = max(1, min(pageCount, n))
            scheduleRender()
        } else {
            pageField.stringValue = "\(currentPage)"
        }
        window?.makeFirstResponder(canvasView)
    }

    func windowDidResize(_ notification: Notification) {
        guard session != nil else { return }
        if zoomMode != .custom {
            let (previewSize, _) = computeDisplayAndSidePx()
            canvasView.previewScale(displaySize: previewSize)
            updateZoomLabel()
            resizeDebounceWork?.cancel()
            let work = DispatchWorkItem { [weak self] in self?.scheduleRender() }
            resizeDebounceWork = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.08, execute: work)
        } else {
            canvasView.layoutPage()
        }
    }

    func windowWillClose(_ notification: Notification) {
        let s = session
        let ts = thumbSession
        session = nil
        thumbSession = nil
        workerQueue.async { s?.close() }
        thumbQueue.async { ts?.close() }
        onWindowClosed?(self)
    }
}

// MARK: - App Delegate, Multi-Window & Finder Service Provider

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var controllers: [ViewerWindowController] = []
    private var pendingURLs: [URL] = []
    private var launchQuickLook = false
    private var didFinishLaunching = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        didFinishLaunching = true
        setupMenus()
        NSApp.servicesProvider = self
        NSUpdateDynamicServices()

        var cliURLs: [URL] = []
        for arg in CommandLine.arguments.dropFirst() {
            if arg == "--quicklook" {
                launchQuickLook = true
            } else if !arg.hasPrefix("-"), FileManager.default.fileExists(atPath: arg) {
                cliURLs.append(URL(fileURLWithPath: arg))
            }
        }

        let initialURLs = pendingURLs + cliURLs
        pendingURLs.removeAll()

        if initialURLs.isEmpty {
            _ = makeWindow(quickLook: false)
        } else {
            openURLs(initialURLs, quickLook: launchQuickLook)
        }
        NSApp.activate(ignoringOtherApps: true)
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        if didFinishLaunching {
            openURLs(urls, quickLook: false)
            NSApp.activate(ignoringOtherApps: true)
        } else {
            pendingURLs.append(contentsOf: urls)
        }
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        if !flag {
            _ = makeWindow(quickLook: false)
        }
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    // Finder Service: "Previsualizar con NovaPDF" (bindable to any keyboard shortcut in macOS Settings)
    @objc func quickLookFromService(_ pboard: NSPasteboard, userData: String?, error: AutoreleasingUnsafeMutablePointer<NSString?>) {
        let urls = (pboard.readObjects(forClasses: [NSURL.self], options: [
            .urlReadingFileURLsOnly: true
        ]) as? [URL] ?? []).filter { $0.pathExtension.lowercased() == "pdf" }
        guard !urls.isEmpty else { return }
        openURLs(urls, quickLook: true)
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc func newWindowAction() {
        _ = makeWindow(quickLook: false)
    }

    private func makeWindow(quickLook: Bool) -> ViewerWindowController {
        let vc = ViewerWindowController(quickLookMode: quickLook)
        vc.onWindowClosed = { [weak self] closed in
            self?.controllers.removeAll { $0 === closed }
        }
        vc.onOpenAdditionalURLs = { [weak self] more in
            self?.openURLs(more, quickLook: false)
        }
        if let top = controllers.last?.window, !quickLook {
            let cascaded = top.cascadeTopLeft(from: NSPoint(x: top.frame.origin.x + 24, y: top.frame.maxY - 24))
            vc.window?.setFrameTopLeftPoint(cascaded)
        }
        controllers.append(vc)
        vc.showWindow(nil)
        return vc
    }

    private func openURLs(_ urls: [URL], quickLook: Bool) {
        for url in urls {
            // Focus existing window if same PDF is already open
            if let existing = controllers.first(where: { $0.currentURL == url }) {
                existing.showWindow(nil)
                existing.window?.makeKeyAndOrderFront(nil)
                continue
            }
            // Reuse empty welcome window if available (in normal mode)
            if !quickLook, let empty = controllers.first(where: { $0.currentURL == nil }) {
                empty.openPDF(url: url)
                empty.showWindow(nil)
                continue
            }
            let vc = makeWindow(quickLook: quickLook)
            vc.openPDF(url: url)
        }
    }

    private func setupMenus() {
        let mainMenu = NSMenu()

        // App menu
        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Acerca de NovaPDF", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Ocultar NovaPDF", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Salir de NovaPDF", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        // File menu
        let fileItem = NSMenuItem()
        let fileMenu = NSMenu(title: "Archivo")
        fileMenu.addItem(withTitle: "Nueva ventana", action: #selector(newWindowAction), keyEquivalent: "n")
        fileMenu.addItem(withTitle: "Abrir PDF…", action: #selector(ViewerWindowController.openDocumentDialog), keyEquivalent: "o")
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Mostrar en Finder", action: #selector(ViewerWindowController.revealInFinder), keyEquivalent: "R")
        fileMenu.addItem(withTitle: "Exportar página como PNG…", action: #selector(ViewerWindowController.exportPageAsPNG), keyEquivalent: "E")
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Cerrar ventana", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        fileItem.submenu = fileMenu
        mainMenu.addItem(fileItem)

        // View menu
        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: "Visualización")
        let sidebarItem = NSMenuItem(title: "Mostrar/ocultar miniaturas", action: #selector(ViewerWindowController.toggleSidebar), keyEquivalent: "1")
        sidebarItem.keyEquivalentModifierMask = [.command, .option]
        viewMenu.addItem(sidebarItem)
        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Acercar", action: #selector(ViewerWindowController.zoomIn), keyEquivalent: "+")
        viewMenu.addItem(withTitle: "Alejar", action: #selector(ViewerWindowController.zoomOut), keyEquivalent: "-")
        viewMenu.addItem(withTitle: "Ajustar a la ventana", action: #selector(ViewerWindowController.zoomResetFit), keyEquivalent: "0")
        viewMenu.addItem(withTitle: "Ajustar al ancho", action: #selector(ViewerWindowController.zoomFitWidth), keyEquivalent: "1")
        viewMenu.addItem(withTitle: "Tamaño real (100%)", action: #selector(ViewerWindowController.zoomActualSize), keyEquivalent: "2")
        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Rotar a la izquierda", action: #selector(ViewerWindowController.rotateLeft), keyEquivalent: "l")
        viewMenu.addItem(withTitle: "Rotar a la derecha", action: #selector(ViewerWindowController.rotateRight), keyEquivalent: "r")
        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Página anterior", action: #selector(ViewerWindowController.prevPage), keyEquivalent: "[")
        viewMenu.addItem(withTitle: "Página siguiente", action: #selector(ViewerWindowController.nextPage), keyEquivalent: "]")
        viewMenu.addItem(withTitle: "Ir a página…", action: #selector(ViewerWindowController.focusPageField), keyEquivalent: "g")
        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Pantalla completa", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)

        // Window menu
        let winItem = NSMenuItem()
        let winMenu = NSMenu(title: "Ventana")
        winMenu.addItem(withTitle: "Minimizar", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        winMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        winItem.submenu = winMenu
        mainMenu.addItem(winItem)
        NSApp.windowsMenu = winMenu

        NSApp.mainMenu = mainMenu
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
