import AppKit
import CoreGraphics
import Foundation
import UniformTypeIdentifiers

// MARK: - PPM P6 Loader (Zero-Copy RGB24 -> CGImage)

func loadPPMImage(at url: URL) -> NSImage? {
    guard let data = try? Data(contentsOf: url) else { return nil }
    let bytes = [UInt8](data)
    let count = bytes.count
    var i = 0

    func skipWSAndComments() {
        while i < count {
            let b = bytes[i]
            if b == 0x23 { // '#'
                while i < count && bytes[i] != 0x0A { i += 1 }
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
            let b = bytes[i]
            if b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D || b == 0x23 { break }
            i += 1
        }
        guard i > start else { return nil }
        return String(bytes: bytes[start..<i], encoding: .ascii)
    }

    guard nextToken() == "P6",
          let wStr = nextToken(), let width = Int(wStr), width > 0,
          let hStr = nextToken(), let height = Int(hStr), height > 0,
          let maxStr = nextToken(), maxStr == "255" else {
        return nil
    }
    // Single whitespace byte after maxval
    if i < count && (bytes[i] == 0x0A || bytes[i] == 0x20 || bytes[i] == 0x09 || bytes[i] == 0x0D) {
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

// MARK: - NovaPDF Persistent Engine Session

struct OpenResult {
    let engineName: String
    let engineVersion: String
    let pageCount: Int
    let openSeconds: Double
}

struct RenderResult {
    let page: Int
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

    private(set) var info = OpenResult(
        engineName: "NovaPDF",
        engineVersion: "0.1.0",
        pageCount: 0,
        openSeconds: 0
    )

    static func locateBinary() -> URL? {
        // 1. Inside app bundle: NovaPDF.app/Contents/MacOS/novapdf
        if let execURL = Bundle.main.executableURL {
            let bundled = execURL.deletingLastPathComponent().appendingPathComponent("novapdf")
            if FileManager.default.isExecutableFile(atPath: bundled.path) {
                return bundled
            }
        }
        // 2. Fallback: explicit environment override or workspace release binary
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

        // Read "motor" and "abrir" lines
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
        guard !closed else { return }
        closed = true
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

// MARK: - Interactive Canvas View (Drop + Shadow + Magnify + Keys)

final class PageCanvasView: NSView {
    var onDropPDF: ((URL) -> Void)?
    var onZoomDelta: ((CGFloat) -> Void)?
    var onNavigate: ((Int) -> Void)?

    private let imageView = NSImageView()
    private let pageBacking = NSView()
    private var currentDisplaySize = NSSize(width: 612, height: 792)

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor(calibratedWhite: 0.14, alpha: 1.0).cgColor

        pageBacking.wantsLayer = true
        pageBacking.layer?.backgroundColor = NSColor.white.cgColor
        pageBacking.layer?.shadowColor = NSColor.black.cgColor
        pageBacking.layer?.shadowOpacity = 0.45
        pageBacking.layer?.shadowRadius = 18
        pageBacking.layer?.shadowOffset = CGSize(width: 0, height: -4)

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
        onZoomDelta?(1.0 + event.magnification)
    }

    override func keyDown(with event: NSEvent) {
        switch event.keyCode {
        case 123, 116: onNavigate?(-1) // Left arrow / Page Up
        case 124, 121: onNavigate?(1)  // Right arrow / Page Down
        case 115: onNavigate?(-1_000_000) // Home
        case 119: onNavigate?(1_000_000)  // End
        default: super.keyDown(with: event)
        }
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        return extractPDFURL(from: sender) != nil ? .copy : []
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let url = extractPDFURL(from: sender) else { return false }
        onDropPDF?(url)
        return true
    }

    private func extractPDFURL(from info: NSDraggingInfo) -> URL? {
        guard let urls = info.draggingPasteboard.readObjects(forClasses: [NSURL.self], options: [
            .urlReadingFileURLsOnly: true
        ]) as? [URL] else { return nil }
        return urls.first { $0.pathExtension.lowercased() == "pdf" }
    }
}

// MARK: - Welcome Drop Overlay

final class WelcomeView: NSView {
    var onOpenClick: (() -> Void)?
    var onDropPDF: ((URL) -> Void)?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor(calibratedWhite: 0.13, alpha: 1.0).cgColor
        registerForDraggedTypes([.fileURL])

        let card = NSView()
        card.translatesAutoresizingMaskIntoConstraints = false
        card.wantsLayer = true
        card.layer?.backgroundColor = NSColor(calibratedWhite: 0.18, alpha: 1.0).cgColor
        card.layer?.cornerRadius = 18
        card.layer?.borderWidth = 1.5
        card.layer?.borderColor = NSColor(calibratedRed: 0.38, green: 0.56, blue: 1.0, alpha: 0.45).cgColor

        let title = NSTextField(labelWithString: "NovaPDF Viewer")
        title.font = .systemFont(ofSize: 28, weight: .bold)
        title.textColor = .white
        title.alignment = .center
        title.translatesAutoresizingMaskIntoConstraints = false

        let badge = NSTextField(labelWithString: "Motor PDF 1.7 en Rust puro (std) · 0 crates externos · #![forbid(unsafe_code)]")
        badge.font = .monospacedSystemFont(ofSize: 12, weight: .medium)
        badge.textColor = NSColor(calibratedRed: 0.62, green: 0.78, blue: 1.0, alpha: 1.0)
        badge.alignment = .center
        badge.translatesAutoresizingMaskIntoConstraints = false

        let hint = NSTextField(labelWithString: "Arrastra y suelta cualquier archivo .pdf aquí")
        hint.font = .systemFont(ofSize: 15, weight: .regular)
        hint.textColor = NSColor(calibratedWhite: 0.78, alpha: 1.0)
        hint.alignment = .center
        hint.translatesAutoresizingMaskIntoConstraints = false

        let button = NSButton(title: "Abrir PDF… (⌘O)", target: self, action: #selector(openTapped))
        button.bezelStyle = .rounded
        button.controlSize = .large
        button.keyEquivalent = "\r"
        button.translatesAutoresizingMaskIntoConstraints = false

        let keys = NSTextField(labelWithString: "← / → pasar página   ·   ⌘+ / ⌘− / pinch zoom   ·   ⌘0 ajustar")
        keys.font = .systemFont(ofSize: 11.5, weight: .regular)
        keys.textColor = NSColor(calibratedWhite: 0.55, alpha: 1.0)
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
            card.widthAnchor.constraint(equalToConstant: 560),

            title.topAnchor.constraint(equalTo: card.topAnchor, constant: 34),
            title.centerXAnchor.constraint(equalTo: card.centerXAnchor),

            badge.topAnchor.constraint(equalTo: title.bottomAnchor, constant: 8),
            badge.centerXAnchor.constraint(equalTo: card.centerXAnchor),

            hint.topAnchor.constraint(equalTo: badge.bottomAnchor, constant: 24),
            hint.centerXAnchor.constraint(equalTo: card.centerXAnchor),

            button.topAnchor.constraint(equalTo: hint.bottomAnchor, constant: 18),
            button.centerXAnchor.constraint(equalTo: card.centerXAnchor),

            keys.topAnchor.constraint(equalTo: button.bottomAnchor, constant: 22),
            keys.centerXAnchor.constraint(equalTo: card.centerXAnchor),
            keys.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -28)
        ])
    }

    required init?(coder: NSCoder) { fatalError() }

    @objc private func openTapped() {
        onOpenClick?()
    }

    override func draggingEntered(_ sender: NSDraggingInfo) -> NSDragOperation {
        return extractPDFURL(from: sender) != nil ? .copy : []
    }

    override func performDragOperation(_ sender: NSDraggingInfo) -> Bool {
        guard let url = extractPDFURL(from: sender) else { return false }
        onDropPDF?(url)
        return true
    }

    private func extractPDFURL(from info: NSDraggingInfo) -> URL? {
        guard let urls = info.draggingPasteboard.readObjects(forClasses: [NSURL.self], options: [
            .urlReadingFileURLsOnly: true
        ]) as? [URL] else { return nil }
        return urls.first { $0.pathExtension.lowercased() == "pdf" }
    }
}

// MARK: - Main Viewer Window Controller

final class ViewerWindowController: NSWindowController, NSWindowDelegate, NSTextFieldDelegate {
    private let workerQueue = DispatchQueue(label: "dev.novapdf.worker", qos: .userInitiated)
    private let requestLock = NSLock()
    private var latestRequestID: UInt64 = 0

    private var session: NovaSession?
    private var currentURL: URL?
    private var currentPage: Int = 1
    private var pageCount: Int = 0
    private var lastPageSizePt = NSSize(width: 612, height: 792)
    private var zoomScale: CGFloat = 1.0
    private var fitToWindow: Bool = true
    private var lastWarnings: [String] = []

    // UI elements
    private let scrollView = NSScrollView()
    private let canvasView = PageCanvasView()
    private let welcomeView = WelcomeView()
    private let statusLabel = NSTextField(labelWithString: "Sin documento abierto — arrastra un PDF o pulsa ⌘O")
    private let warningsButton = NSButton(title: "", target: nil, action: nil)
    private let prevButton = NSButton(title: "◀", target: nil, action: nil)
    private let nextButton = NSButton(title: "▶", target: nil, action: nil)
    private let pageField = NSTextField()
    private let pageTotalLabel = NSTextField(labelWithString: "/ 0")
    private let zoomOutButton = NSButton(title: "−", target: nil, action: nil)
    private let zoomInButton = NSButton(title: "+", target: nil, action: nil)
    private let zoomFitButton = NSButton(title: "Ajustar", target: nil, action: nil)
    private let zoomLabel = NSTextField(labelWithString: "Ajustar")
    private let openButton = NSButton(title: "Abrir PDF…", target: nil, action: nil)
    private let spinner = NSProgressIndicator()

    init() {
        let win = NSWindow(
            contentRect: NSRect(x: 0, y: 0, width: 1080, height: 820),
            styleMask: [.titled, .closable, .miniaturizable, .resizable],
            backing: .buffered,
            defer: false
        )
        win.title = "NovaPDF Viewer"
        win.minSize = NSSize(width: 680, height: 480)
        win.center()
        win.appearance = NSAppearance(named: .darkAqua)
        super.init(window: win)
        win.delegate = self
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

        openButton.bezelStyle = .rounded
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
        zoomFitButton.target = self
        zoomFitButton.action = #selector(zoomResetFit)
        zoomFitButton.isEnabled = false
        zoomFitButton.translatesAutoresizingMaskIntoConstraints = false

        zoomLabel.font = .monospacedDigitSystemFont(ofSize: 12.5, weight: .medium)
        zoomLabel.alignment = .center
        zoomLabel.textColor = .labelColor
        zoomLabel.translatesAutoresizingMaskIntoConstraints = false

        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false
        spinner.translatesAutoresizingMaskIntoConstraints = false

        for v in [openButton, prevButton, pageField, pageTotalLabel, nextButton,
                  zoomOutButton, zoomLabel, zoomInButton, zoomFitButton, spinner] {
            topBar.addSubview(v)
        }

        // Scroll view + canvas
        scrollView.hasVerticalScroller = true
        scrollView.hasHorizontalScroller = true
        scrollView.backgroundColor = NSColor(calibratedWhite: 0.14, alpha: 1.0)
        scrollView.documentView = canvasView
        scrollView.translatesAutoresizingMaskIntoConstraints = false

        canvasView.onDropPDF = { [weak self] url in self?.openPDF(url: url) }
        canvasView.onZoomDelta = { [weak self] factor in self?.applyMagnify(factor: factor) }
        canvasView.onNavigate = { [weak self] delta in self?.navigate(delta: delta) }

        welcomeView.translatesAutoresizingMaskIntoConstraints = false
        welcomeView.onOpenClick = { [weak self] in self?.openDocumentDialog() }
        welcomeView.onDropPDF = { [weak self] url in self?.openPDF(url: url) }

        // Bottom HUD status bar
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
        root.addSubview(scrollView)
        root.addSubview(welcomeView)
        root.addSubview(bottomBar)

        NSLayoutConstraint.activate([
            topBar.topAnchor.constraint(equalTo: root.topAnchor),
            topBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            topBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            topBar.heightAnchor.constraint(equalToConstant: 44),

            openButton.leadingAnchor.constraint(equalTo: topBar.leadingAnchor, constant: 12),
            openButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            prevButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            pageField.leadingAnchor.constraint(equalTo: prevButton.trailingAnchor, constant: 6),
            pageField.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            pageField.widthAnchor.constraint(equalToConstant: 72),
            pageField.centerXAnchor.constraint(equalTo: topBar.centerXAnchor, constant: -24),

            pageTotalLabel.leadingAnchor.constraint(equalTo: pageField.trailingAnchor, constant: 6),
            pageTotalLabel.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            nextButton.leadingAnchor.constraint(equalTo: pageTotalLabel.trailingAnchor, constant: 8),
            nextButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            spinner.leadingAnchor.constraint(equalTo: nextButton.trailingAnchor, constant: 10),
            spinner.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            zoomFitButton.trailingAnchor.constraint(equalTo: topBar.trailingAnchor, constant: -12),
            zoomFitButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            zoomInButton.trailingAnchor.constraint(equalTo: zoomFitButton.leadingAnchor, constant: -8),
            zoomInButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            zoomLabel.trailingAnchor.constraint(equalTo: zoomInButton.leadingAnchor, constant: -6),
            zoomLabel.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            zoomLabel.widthAnchor.constraint(equalToConstant: 56),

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

            scrollView.topAnchor.constraint(equalTo: topBar.bottomAnchor),
            scrollView.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            scrollView.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            scrollView.bottomAnchor.constraint(equalTo: bottomBar.topAnchor),

            welcomeView.topAnchor.constraint(equalTo: scrollView.topAnchor),
            welcomeView.leadingAnchor.constraint(equalTo: scrollView.leadingAnchor),
            welcomeView.trailingAnchor.constraint(equalTo: scrollView.trailingAnchor),
            welcomeView.bottomAnchor.constraint(equalTo: scrollView.bottomAnchor)
        ])
    }

    @objc func openDocumentDialog() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = [UTType.pdf]
        panel.allowsMultipleSelection = false
        panel.canChooseDirectories = false
        panel.prompt = "Abrir"
        if panel.runModal() == .OK, let url = panel.url {
            openPDF(url: url)
        }
    }

    func openPDF(url: URL) {
        statusLabel.stringValue = "Abriendo \(url.lastPathComponent)…"
        spinner.startAnimation(nil)
        warningsButton.isHidden = true

        let oldSession = self.session
        self.session = nil

        workerQueue.async { [weak self] in
            oldSession?.close()
            do {
                let newSession = try NovaSession(pdfURL: url)
                DispatchQueue.main.async {
                    guard let self else { newSession.close(); return }
                    self.session = newSession
                    self.currentURL = url
                    self.pageCount = newSession.info.pageCount
                    self.currentPage = 1
                    self.fitToWindow = true
                    self.zoomScale = 1.0
                    self.welcomeView.isHidden = true
                    self.window?.title = "\(url.lastPathComponent) — NovaPDF Viewer"
                    self.updateControls()
                    self.window?.makeFirstResponder(self.canvasView)
                    self.scheduleRender()
                }
            } catch {
                DispatchQueue.main.async {
                    guard let self else { return }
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

    private func computeDisplayAndSidePx() -> (NSSize, Int) {
        let avail = scrollView.contentView.bounds.size
        let pad: CGFloat = 56
        let ptW = max(1, lastPageSizePt.width)
        let ptH = max(1, lastPageSizePt.height)

        let scale: CGFloat
        if fitToWindow {
            let sx = max(100, avail.width - pad) / ptW
            let sy = max(100, avail.height - pad) / ptH
            scale = max(0.1, min(sx, sy))
            zoomScale = scale
        } else {
            scale = zoomScale
        }

        let displaySize = NSSize(width: floor(ptW * scale), height: floor(ptH * scale))
        let backingScale = window?.backingScaleFactor ?? 2.0
        let maxDisplaySide = max(displaySize.width, displaySize.height)
        let sidePx = max(120, min(6000, Int(ceil(maxDisplaySide * backingScale))))
        return (displaySize, sidePx)
    }

    private func scheduleRender() {
        guard let activeSession = session, pageCount > 0 else { return }
        let page = max(1, min(pageCount, currentPage))
        currentPage = page
        updateControls()

        let (_, sidePx) = computeDisplayAndSidePx()
        let reqID: UInt64
        requestLock.lock()
        latestRequestID &+= 1
        reqID = latestRequestID
        requestLock.unlock()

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
                    self.requestLock.lock()
                    let isLatest = reqID == self.latestRequestID
                    self.requestLock.unlock()
                    guard isLatest else { return }

                    self.spinner.stopAnimation(nil)
                    self.lastPageSizePt = NSSize(width: res.widthPt, height: res.heightPt)
                    let (finalDisplay, _) = self.computeDisplayAndSidePx()
                    self.canvasView.update(image: res.image, displaySize: finalDisplay)
                    self.updateZoomLabel()

                    let openMs = activeSession.info.openSeconds * 1000.0
                    let renderMs = res.seconds * 1000.0
                    let openStr = openMs < 10 ? String(format: "%.2f ms", openMs) : String(format: "%.1f ms", openMs)
                    let renderStr = renderMs < 10 ? String(format: "%.2f ms", renderMs) : String(format: "%.1f ms", renderMs)
                    self.statusLabel.stringValue =
                        "Abrir: \(openStr)  ·  Pág \(res.page)/\(self.pageCount): \(renderStr)  ·  \(res.widthPx)×\(res.heightPx) px  ·  \(Int(round(res.widthPt)))×\(Int(round(res.heightPt))) pt  ·  \(activeSession.info.engineName) \(activeSession.info.engineVersion) (Rust std · 0 crates)"

                    self.lastWarnings = res.warnings
                    if res.warnings.isEmpty {
                        self.warningsButton.isHidden = true
                    } else {
                        self.warningsButton.title = "⚠ \(res.warnings.count) aviso\(res.warnings.count == 1 ? "" : "s")"
                        self.warningsButton.isHidden = false
                    }
                }
            } catch {
                DispatchQueue.main.async {
                    self.spinner.stopAnimation(nil)
                    self.statusLabel.stringValue = "Error en pág \(page): \(error.localizedDescription)"
                }
            }
        }
    }

    private func updateControls() {
        let hasDoc = session != nil && pageCount > 0
        prevButton.isEnabled = hasDoc && currentPage > 1
        nextButton.isEnabled = hasDoc && currentPage < pageCount
        pageField.isEnabled = hasDoc
        pageField.stringValue = hasDoc ? "\(currentPage)" : "0"
        pageTotalLabel.stringValue = "/ \(pageCount)"
        zoomOutButton.isEnabled = hasDoc
        zoomInButton.isEnabled = hasDoc
        zoomFitButton.isEnabled = hasDoc
        updateZoomLabel()
    }

    private func updateZoomLabel() {
        if session == nil {
            zoomLabel.stringValue = "—"
        } else if fitToWindow {
            zoomLabel.stringValue = "\(Int(round(zoomScale * 100)))%"
        } else {
            zoomLabel.stringValue = "\(Int(round(zoomScale * 100)))%"
        }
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

    @objc func zoomIn() {
        guard session != nil else { return }
        fitToWindow = false
        zoomScale = min(6.0, zoomScale * 1.25)
        scheduleRender()
    }

    @objc func zoomOut() {
        guard session != nil else { return }
        fitToWindow = false
        zoomScale = max(0.2, zoomScale / 1.25)
        scheduleRender()
    }

    @objc func zoomResetFit() {
        guard session != nil else { return }
        fitToWindow = true
        scheduleRender()
    }

    private func applyMagnify(factor: CGFloat) {
        guard session != nil else { return }
        fitToWindow = false
        zoomScale = max(0.2, min(6.0, zoomScale * factor))
        scheduleRender()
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
            let clamped = max(1, min(pageCount, n))
            currentPage = clamped
            scheduleRender()
        } else {
            pageField.stringValue = "\(currentPage)"
        }
        window?.makeFirstResponder(canvasView)
    }

    func windowDidResize(_ notification: Notification) {
        if fitToWindow && session != nil {
            scheduleRender()
        } else {
            canvasView.layoutPage()
        }
    }

    func windowWillClose(_ notification: Notification) {
        let s = session
        session = nil
        workerQueue.async { s?.close() }
    }
}

// MARK: - App Delegate & Menu Bar

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var controller: ViewerWindowController?
    private var pendingURL: URL?

    func applicationDidFinishLaunching(_ notification: Notification) {
        setupMenus()
        let vc = ViewerWindowController()
        self.controller = vc
        vc.showWindow(nil)
        NSApp.activate(ignoringOtherApps: true)

        if let url = pendingURL {
            pendingURL = nil
            vc.openPDF(url: url)
        } else if CommandLine.arguments.count > 1 {
            let arg = CommandLine.arguments[1]
            if !arg.hasPrefix("-"), FileManager.default.fileExists(atPath: arg) {
                vc.openPDF(url: URL(fileURLWithPath: arg))
            }
        }
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        guard let pdf = urls.first else { return }
        if let vc = controller {
            vc.openPDF(url: pdf)
        } else {
            pendingURL = pdf
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    private func setupMenus() {
        let mainMenu = NSMenu()

        // App menu
        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Acerca de NovaPDF Viewer", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Salir de NovaPDF Viewer", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        // File menu
        let fileItem = NSMenuItem()
        let fileMenu = NSMenu(title: "Archivo")
        fileMenu.addItem(withTitle: "Abrir PDF…", action: #selector(ViewerWindowController.openDocumentDialog), keyEquivalent: "o")
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Cerrar ventana", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        fileItem.submenu = fileMenu
        mainMenu.addItem(fileItem)

        // View menu
        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: "Visualización")
        viewMenu.addItem(withTitle: "Acercar", action: #selector(ViewerWindowController.zoomIn), keyEquivalent: "+")
        viewMenu.addItem(withTitle: "Alejar", action: #selector(ViewerWindowController.zoomOut), keyEquivalent: "-")
        viewMenu.addItem(withTitle: "Ajustar a la ventana", action: #selector(ViewerWindowController.zoomResetFit), keyEquivalent: "0")
        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Página anterior", action: #selector(ViewerWindowController.prevPage), keyEquivalent: "[")
        viewMenu.addItem(withTitle: "Página siguiente", action: #selector(ViewerWindowController.nextPage), keyEquivalent: "]")
        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)

        NSApp.mainMenu = mainMenu
    }
}

let app = NSApplication.shared
app.setActivationPolicy(.regular)
let delegate = AppDelegate()
app.delegate = delegate
app.run()
