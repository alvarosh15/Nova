import AppKit
import Foundation

// MARK: - Line Reader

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

// MARK: - Nova Persistent Engine Session

final class NovaSession {
    private let process: Process
    private let stdinHandle: FileHandle
    private let stdoutReader: LineReader
    private let ioLock = NSLock()
    private let stderrLock = NSLock()
    private var stderrLines: [String] = []
    private let tempDir: URL
    private var renderCounter: Int = 0
    private var closed = false
    private let closeLock = NSLock()

    private let asyncQueue = DispatchQueue(label: "dev.alvarosh15.nova.session.async", qos: .userInitiated)

    // Per-session LRU caches for metadata
    private let textCache = LRUCache<Int, [TextSpan]>(capacity: 64)
    private let linksCache = LRUCache<Int, [PDFLinkItem]>(capacity: 64)
    private var cachedOutline: [OutlineItem]?
    private let outlineLock = NSLock()

    private(set) var info = OpenResult(
        engineName: "Nova",
        engineVersion: "0.4.0",
        pageCount: 0,
        openSeconds: 0
    )

    static func locateBinary() -> URL? {
        if let execURL = Bundle.main.executableURL {
            let bundled = execURL.deletingLastPathComponent().appendingPathComponent("nova")
            if FileManager.default.isExecutableFile(atPath: bundled.path) {
                return bundled
            }
        }
        var candidates: [String] = []
        if let envPath = ProcessInfo.processInfo.environment["NOVA_BIN"], !envPath.isEmpty {
            candidates.append(envPath)
        }
        candidates.append(FileManager.default.currentDirectoryPath + "/target/release/nova")
        let bundleParent = Bundle.main.bundleURL
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent().path
        if !bundleParent.isEmpty {
            candidates.append(bundleParent + "/target/release/nova")
        }
        for path in candidates where FileManager.default.isExecutableFile(atPath: path) {
            return URL(fileURLWithPath: path)
        }
        return nil
    }

    init(pdfURL: URL) throws {
        guard let binURL = Self.locateBinary() else {
            throw NSError(domain: "Nova", code: 1, userInfo: [
                NSLocalizedDescriptionKey: "No se encontró el binario 'nova'. Ejecuta apps/macos/build.sh."
            ])
        }

        let td = FileManager.default.temporaryDirectory
            .appendingPathComponent("nova-viewer-\(UUID().uuidString)", isDirectory: true)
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
            throw NSError(domain: "Nova", code: 2, userInfo: [
                NSLocalizedDescriptionKey: "El motor Nova cerró inesperadamente al iniciar."
            ])
        }
        let engineName = motorObj["nombre"] as? String ?? "Nova"
        let engineVersion = motorObj["version"] as? String ?? "0.4.0"

        guard let openLine = stdoutReader.readLine(),
              let openObj = Self.parseJSON(openLine) else {
            self.close()
            throw NSError(domain: "Nova", code: 3, userInfo: [
                NSLocalizedDescriptionKey: "No se recibió respuesta al abrir el PDF."
            ])
        }
        if let err = openObj["error"] as? String {
            self.close()
            throw NSError(domain: "Nova", code: 4, userInfo: [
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

    private func isClosed() -> Bool {
        closeLock.lock()
        defer { closeLock.unlock() }
        return closed
    }

    private func sendCommandLocked(_ command: String) -> [String: Any]? {
        guard !isClosed(), let reqData = (command + "\n").data(using: .utf8) else {
            return nil
        }
        do {
            try stdinHandle.write(contentsOf: reqData)
        } catch {
            return nil
        }
        guard let line = stdoutReader.readLine() else { return nil }
        return Self.parseJSON(line)
    }

    // MARK: - Page Rendering

    func render(page: Int, sidePx: Int) throws -> RenderResult {
        if isClosed() {
            throw NSError(domain: "Nova", code: 9, userInfo: [NSLocalizedDescriptionKey: "Sesión cerrada."])
        }

        ioLock.lock()
        defer { ioLock.unlock() }

        if isClosed() {
            throw NSError(domain: "Nova", code: 9, userInfo: [NSLocalizedDescriptionKey: "Sesión cerrada."])
        }

        stderrLock.lock()
        stderrLines.removeAll()
        stderrLock.unlock()

        renderCounter += 1
        let outURL = tempDir.appendingPathComponent("frame_\(renderCounter % 2).ppm")
        let req = "\(page)\t\(sidePx)\t\(outURL.path)"

        guard let obj = sendCommandLocked(req) else {
            throw NSError(domain: "Nova", code: 6, userInfo: [
                NSLocalizedDescriptionKey: "El proceso Nova se detuvo al renderizar la página \(page)."
            ])
        }
        if let err = obj["error"] as? String {
            throw NSError(domain: "Nova", code: 7, userInfo: [NSLocalizedDescriptionKey: err])
        }

        let seconds = obj["s"] as? Double ?? 0
        let pt = obj["pt"] as? [Double] ?? [612, 792]
        let px = obj["px"] as? [Int] ?? [0, 0]

        guard let img = loadPPMImage(at: outURL) else {
            throw NSError(domain: "Nova", code: 8, userInfo: [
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

    // MARK: - Outline (TOC)

    func getOutline() -> [OutlineItem] {
        outlineLock.lock()
        if let cached = cachedOutline {
            outlineLock.unlock()
            return cached
        }
        outlineLock.unlock()

        ioLock.lock()
        let obj = sendCommandLocked("outline")
        ioLock.unlock()

        guard let obj, obj["error"] == nil,
              let rawItems = obj["items"] as? [[String: Any]] else {
            outlineLock.lock()
            cachedOutline = []
            outlineLock.unlock()
            return []
        }

        var parsed: [OutlineItem] = []
        parsed.reserveCapacity(rawItems.count)
        for item in rawItems {
            let title = (item["title"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            guard !title.isEmpty else { continue }
            let page = item["page"] as? Int
            let level = max(0, item["level"] as? Int ?? 0)
            parsed.append(OutlineItem(title: title, page: page, level: level))
        }

        outlineLock.lock()
        cachedOutline = parsed
        outlineLock.unlock()
        return parsed
    }

    func fetchOutline(completion: @escaping ([OutlineItem]) -> Void) {
        outlineLock.lock()
        if let cached = cachedOutline {
            outlineLock.unlock()
            DispatchQueue.main.async { completion(cached) }
            return
        }
        outlineLock.unlock()

        asyncQueue.async { [weak self] in
            guard let self else { return }
            let items = self.getOutline()
            DispatchQueue.main.async { completion(items) }
        }
    }

    // MARK: - Page Links

    func cachedLinks(for page: Int) -> [PDFLinkItem]? {
        linksCache.get(page)
    }

    func getLinks(page: Int) -> [PDFLinkItem] {
        if let cached = linksCache.get(page) {
            return cached
        }

        ioLock.lock()
        let obj = sendCommandLocked("links\t\(page)")
        ioLock.unlock()

        guard let obj, obj["error"] == nil,
              let rawItems = obj["items"] as? [[String: Any]] else {
            linksCache.put([], for: page)
            return []
        }

        var parsed: [PDFLinkItem] = []
        parsed.reserveCapacity(rawItems.count)
        for item in rawItems {
            guard let rectArr = Self.extractDoubleArray(item["rect"]),
                  let rect = NormalizedRect(array: rectArr) else { continue }
            let targetPage = item["page"] as? Int
            let uri = item["uri"] as? String
            if targetPage != nil || (uri != nil && !uri!.isEmpty) {
                parsed.append(PDFLinkItem(rect: rect, page: targetPage, uri: uri))
            }
        }

        linksCache.put(parsed, for: page)
        return parsed
    }

    func fetchLinks(page: Int, completion: @escaping ([PDFLinkItem]) -> Void) {
        if let cached = linksCache.get(page) {
            DispatchQueue.main.async { completion(cached) }
            return
        }
        asyncQueue.async { [weak self] in
            guard let self else { return }
            let items = self.getLinks(page: page)
            DispatchQueue.main.async { completion(items) }
        }
    }

    // MARK: - Page Text Spans

    func cachedText(for page: Int) -> [TextSpan]? {
        textCache.get(page)
    }

    func getText(page: Int) -> [TextSpan] {
        if let cached = textCache.get(page) {
            return cached
        }

        ioLock.lock()
        let obj = sendCommandLocked("text\t\(page)")
        ioLock.unlock()

        guard let obj, obj["error"] == nil,
              let rawSpans = obj["spans"] as? [[String: Any]] else {
            textCache.put([], for: page)
            return []
        }

        var parsed: [TextSpan] = []
        parsed.reserveCapacity(rawSpans.count)
        for item in rawSpans {
            guard let text = item["text"] as? String, !text.isEmpty,
                  let rectArr = Self.extractDoubleArray(item["rect"]),
                  let rect = NormalizedRect(array: rectArr) else { continue }
            let line = item["line"] as? Int ?? 0
            parsed.append(TextSpan(text: text, rect: rect, line: line))
        }

        textCache.put(parsed, for: page)
        return parsed
    }

    func fetchText(page: Int, completion: @escaping ([TextSpan]) -> Void) {
        if let cached = textCache.get(page) {
            DispatchQueue.main.async { completion(cached) }
            return
        }
        asyncQueue.async { [weak self] in
            guard let self else { return }
            let spans = self.getText(page: page)
            DispatchQueue.main.async { completion(spans) }
        }
    }

    // MARK: - Full-Document Search

    func search(query: String) -> [SearchPageMatch] {
        let sanitized = query
            .replacingOccurrences(of: "\t", with: " ")
            .replacingOccurrences(of: "\r", with: " ")
            .replacingOccurrences(of: "\n", with: " ")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !sanitized.isEmpty else { return [] }

        ioLock.lock()
        let obj = sendCommandLocked("search\t\(sanitized)")
        ioLock.unlock()

        guard let obj, obj["error"] == nil,
              let rawMatches = obj["matches"] as? [[String: Any]] else {
            return []
        }

        var parsed: [SearchPageMatch] = []
        parsed.reserveCapacity(rawMatches.count)
        for m in rawMatches {
            guard let page = m["n"] as? Int, page >= 1 else { continue }
            let count = max(1, m["count"] as? Int ?? 1)
            let snippet = (m["snippet"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            parsed.append(SearchPageMatch(page: page, count: count, snippet: snippet))
        }
        return parsed
    }

    func search(query: String, completion: @escaping ([SearchPageMatch]) -> Void) {
        asyncQueue.async { [weak self] in
            guard let self else { return }
            let matches = self.search(query: query)
            DispatchQueue.main.async { completion(matches) }
        }
    }

    // MARK: - Lifecycle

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

    private static func extractDoubleArray(_ raw: Any?) -> [Double]? {
        if let arr = raw as? [Double] { return arr }
        if let nums = raw as? [NSNumber] { return nums.map { $0.doubleValue } }
        return nil
    }
}
