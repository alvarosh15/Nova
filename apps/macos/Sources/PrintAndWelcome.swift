import AppKit
import CoreGraphics
import Foundation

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

        let title = NSTextField(labelWithString: "Nova")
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

        let keys = NSTextField(labelWithString: "⌘F buscar · ⌘1/⌘2 vista libro · ⌘[/⌘] historial · ⌘C copiar texto · ⌘P imprimir")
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
            card.widthAnchor.constraint(equalToConstant: 600),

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
            keys.bottomAnchor.constraint(equalTo: card.bottomAnchor, constant: -28),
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

// MARK: - Pure-Nova Print View (Zero PDFKit, Direct Rust Engine Rendering)

final class NovaPrintView: NSView {
    private let session: NovaSession
    private let pageCount: Int
    private let pageRectSize: NSSize
    private let rotationDegrees: Int
    private let printSidePx: Int

    init(session: NovaSession, pageCount: Int, printInfo: NSPrintInfo, rotationDegrees: Int, printSidePx: Int = 2200) {
        self.session = session
        self.pageCount = max(1, pageCount)
        let imageable = printInfo.imageablePageBounds.size
        self.pageRectSize = NSSize(
            width: max(200, imageable.width),
            height: max(200, imageable.height)
        )
        self.rotationDegrees = rotationDegrees
        self.printSidePx = printSidePx
        super.init(frame: NSRect(
            x: 0,
            y: 0,
            width: pageRectSize.width,
            height: pageRectSize.height * CGFloat(self.pageCount)
        ))
    }

    required init?(coder: NSCoder) { fatalError() }

    override var isFlipped: Bool { true }

    override func knowsPageRange(_ range: NSRangePointer) -> Bool {
        range.pointee = NSRange(location: 1, length: pageCount)
        return true
    }

    override func rectForPage(_ page: Int) -> NSRect {
        let idx = max(0, min(pageCount - 1, page - 1))
        return NSRect(
            x: 0,
            y: CGFloat(idx) * pageRectSize.height,
            width: pageRectSize.width,
            height: pageRectSize.height
        )
    }

    override func draw(_ dirtyRect: NSRect) {
        let firstPage = max(1, Int(floor(dirtyRect.minY / pageRectSize.height)) + 1)
        let lastPage = min(pageCount, Int(ceil(dirtyRect.maxY / pageRectSize.height)))
        guard firstPage <= lastPage else { return }

        for page in firstPage...lastPage {
            let slot = rectForPage(page)
            guard slot.intersects(dirtyRect) else { continue }
            guard let res = try? session.render(page: page, sidePx: printSidePx) else { continue }
            let img = rotateImage(res.image, degrees: rotationDegrees)
            guard let cg = img.cgImage(forProposedRect: nil, context: nil, hints: nil) else { continue }

            let imgW = CGFloat(cg.width)
            let imgH = CGFloat(cg.height)
            guard imgW > 0 && imgH > 0 else { continue }

            let scale = min(slot.width / imgW, slot.height / imgH)
            let drawW = imgW * scale
            let drawH = imgH * scale
            let dest = NSRect(
                x: slot.minX + (slot.width - drawW) * 0.5,
                y: slot.minY + (slot.height - drawH) * 0.5,
                width: drawW,
                height: drawH
            )
            img.draw(in: dest, from: .zero, operation: .sourceOver, fraction: 1.0, respectFlipped: true, hints: nil)
        }
    }
}
