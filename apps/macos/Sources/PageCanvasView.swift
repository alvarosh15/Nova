import AppKit
import CoreGraphics
import Foundation

// MARK: - Page Slot Data

struct PageDisplayItem {
    let page: Int
    let image: NSImage
    let displaySize: NSSize
    let spans: [TextSpan]
    let links: [PDFLinkItem]
    let highlights: [PageSearchHighlight]
    let activeHighlightIndex: Int?
}

// MARK: - Lightweight Vector Overlay (Selection + Search Highlights + Link Hover)

private final class PageOverlayView: NSView {
    var rotationDegrees: Int = 0
    var selectionRects: [NormalizedRect] = []
    var highlights: [PageSearchHighlight] = []
    var activeHighlightIndex: Int?
    var hoveredLink: PDFLinkItem?

    override var isFlipped: Bool { true }
    override func hitTest(_ point: NSPoint) -> NSView? { nil }

    override func draw(_ dirtyRect: NSRect) {
        let size = bounds.size
        guard size.width > 1 && size.height > 1 else { return }

        // 1. Search highlights (warm yellow for all matches, bright orange for active match)
        for (idx, hl) in highlights.enumerated() {
            let isActive = (idx == activeHighlightIndex)
            let fill = isActive
                ? NSColor.systemOrange.withAlphaComponent(0.55)
                : NSColor.systemYellow.withAlphaComponent(0.38)
            fill.setFill()
            for normRect in hl.rects {
                let r = normRect.toViewRect(in: size, rotationDegrees: rotationDegrees).insetBy(dx: -1.5, dy: -1.0)
                let path = NSBezierPath(roundedRect: r, xRadius: 2.5, yRadius: 2.5)
                path.fill()
                if isActive {
                    NSColor.systemOrange.withAlphaComponent(0.88).setStroke()
                    path.lineWidth = 1.5
                    path.stroke()
                }
            }
        }

        // 2. Text selection rectangles (crisp translucent system accent)
        if !selectionRects.isEmpty {
            NSColor.controlAccentColor.withAlphaComponent(0.34).setFill()
            for normRect in selectionRects {
                let r = normRect.toViewRect(in: size, rotationDegrees: rotationDegrees).insetBy(dx: -0.5, dy: -0.5)
                NSBezierPath(roundedRect: r, xRadius: 1.5, yRadius: 1.5).fill()
            }
        }

        // 3. Hovered link tint + crisp underline
        if let link = hoveredLink {
            let r = link.rect.toViewRect(in: size, rotationDegrees: rotationDegrees).insetBy(dx: -1.0, dy: -1.0)
            NSColor.linkColor.withAlphaComponent(0.14).setFill()
            NSBezierPath(roundedRect: r, xRadius: 2.5, yRadius: 2.5).fill()

            NSColor.linkColor.withAlphaComponent(0.85).setStroke()
            let underline = NSBezierPath()
            underline.lineWidth = 1.4
            underline.move(to: NSPoint(x: r.minX + 1, y: r.maxY))
            underline.line(to: NSPoint(x: r.maxX - 1, y: r.maxY))
            underline.stroke()
        }
    }
}

// MARK: - Single Page Backing + Image + Overlay

private final class PageSlotView: NSView {
    let imageView = NSImageView()
    let overlayView = PageOverlayView()
    var pageNumber: Int = 0
    var spans: [TextSpan] = []
    var links: [PDFLinkItem] = []

    override var isFlipped: Bool { true }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor.white.cgColor
        layer?.cornerRadius = 2
        layer?.shadowColor = NSColor.black.cgColor
        layer?.shadowOpacity = 0.50
        layer?.shadowRadius = 20
        layer?.shadowOffset = CGSize(width: 0, height: -5)

        imageView.imageScaling = .scaleAxesIndependently
        imageView.animates = false

        addSubview(imageView)
        addSubview(overlayView)
    }

    required init?(coder: NSCoder) { fatalError() }

    override func layout() {
        super.layout()
        imageView.frame = bounds
        overlayView.frame = bounds
    }

    func applyPaperColor(_ color: NSColor) {
        layer?.backgroundColor = color.cgColor
    }
}

// MARK: - Interactive Page Canvas View (Single & Spread + Selection + Links + Highlights + Pinch)

final class PageCanvasView: NSView, NSMenuItemValidation {
    // Callbacks to WindowController
    var onDropPDFs: (([URL]) -> Void)?
    var onZoomMagnify: ((CGFloat, NSEvent.Phase, NSPoint) -> Void)?
    var onNavigate: ((Int) -> Void)?
    var onDismissQuickLook: (() -> Void)?
    var onEscapePressed: (() -> Void)?
    var onActivateLink: ((PDFLinkItem) -> Void)?
    var onSearchSelectedText: ((String) -> Void)?
    var onContextAction: ((ContextAction) -> Void)?
    var canGoBackProvider: (() -> Bool)?
    var canGoForwardProvider: (() -> Bool)?
    var layoutModeProvider: (() -> PageLayoutMode)?
    var appearanceProvider: (() -> ReadingAppearance)?

    enum ContextAction {
        case prevPage
        case nextPage
        case historyBack
        case historyForward
        case setLayout(PageLayoutMode)
        case setAppearance(ReadingAppearance)
        case exportPNG
        case printDoc
    }

    var quickLookMode: Bool = false

    private let spreadGutter: CGFloat = 18
    private var slots: [PageSlotView] = []
    private var currentDisplaySizes: [NSSize] = []
    private var rotationDegrees: Int = 0
    private var readingAppearance: ReadingAppearance = .original

    // Selection state
    private var selection: TextSelection?
    private var isSelectingText = false
    private var selectionAnchor: TextPosition?

    // Link hover / click state
    private var hoveredSlotPage: Int?
    private var hoveredLink: PDFLinkItem?
    private var pendingLink: PDFLinkItem?
    private var mouseDownWindowPoint = NSPoint.zero
    private var mouseDownSlot: PageSlotView?

    // Pan & wheel state
    private var wheelAccum: CGFloat = 0
    private var lastWheelTurn: TimeInterval = 0
    private var isPanning = false
    private var panStartPoint = NSPoint.zero
    private var panStartOrigin = NSPoint.zero

    // Context-menu temporary link
    private var contextMenuLink: PDFLinkItem?

    private var trackingArea: NSTrackingArea?

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = readingAppearance.canvasBackgroundColor.cgColor
        registerForDraggedTypes([.fileURL])
    }

    required init?(coder: NSCoder) { fatalError() }

    override func updateTrackingAreas() {
        super.updateTrackingAreas()
        if let ta = trackingArea {
            removeTrackingArea(ta)
        }
        let ta = NSTrackingArea(
            rect: bounds,
            options: [.mouseMoved, .mouseEnteredAndExited, .activeInKeyWindow, .inVisibleRect],
            owner: self,
            userInfo: nil
        )
        addTrackingArea(ta)
        trackingArea = ta
    }

    // MARK: - Public Updates

    func setAppearance(_ mode: ReadingAppearance) {
        readingAppearance = mode
        layer?.backgroundColor = mode.canvasBackgroundColor.cgColor
        enclosingScrollView?.backgroundColor = mode.canvasBackgroundColor
        for slot in slots {
            slot.applyPaperColor(mode.paperBackgroundColor)
        }
    }

    func updatePages(_ items: [PageDisplayItem], rotationDegrees: Int, preserveSelection: Bool = false) {
        let oldPages = Set(slots.map { $0.pageNumber })
        let newPages = Set(items.map { $0.page })
        self.rotationDegrees = rotationDegrees

        if !preserveSelection && oldPages != newPages {
            selection = nil
            hoveredLink = nil
            hoveredSlotPage = nil
            toolTip = nil
        }

        // Ensure exact number of slot views
        while slots.count < items.count {
            let slot = PageSlotView(frame: .zero)
            slot.applyPaperColor(readingAppearance.paperBackgroundColor)
            addSubview(slot)
            slots.append(slot)
        }
        while slots.count > items.count {
            let removed = slots.removeLast()
            removed.removeFromSuperview()
        }

        currentDisplaySizes = items.map { $0.displaySize }

        for (idx, item) in items.enumerated() {
            let slot = slots[idx]
            slot.pageNumber = item.page
            slot.imageView.image = item.image
            slot.spans = item.spans
            slot.links = item.links
            slot.applyPaperColor(readingAppearance.paperBackgroundColor)
            slot.overlayView.rotationDegrees = rotationDegrees
            slot.overlayView.highlights = item.highlights
            slot.overlayView.activeHighlightIndex = item.activeHighlightIndex
            slot.overlayView.hoveredLink = (hoveredSlotPage == item.page) ? hoveredLink : nil
        }

        layoutPages()
        refreshSelectionOverlays()
    }

    func updateMetadata(for page: Int, spans: [TextSpan]? = nil, links: [PDFLinkItem]? = nil, highlights: [PageSearchHighlight]? = nil, activeHighlightIndex: Int?? = nil) {
        guard let slot = slots.first(where: { $0.pageNumber == page }) else { return }
        if let spans { slot.spans = spans }
        if let links { slot.links = links }
        if let highlights { slot.overlayView.highlights = highlights }
        if let activeIdx = activeHighlightIndex { slot.overlayView.activeHighlightIndex = activeIdx }
        refreshSelectionOverlays()
    }

    func updateSearchHighlights(byPage: [Int: [PageSearchHighlight]], activePage: Int?, activeIndexOnPage: Int?) {
        for slot in slots {
            slot.overlayView.highlights = byPage[slot.pageNumber] ?? []
            slot.overlayView.activeHighlightIndex = (slot.pageNumber == activePage) ? activeIndexOnPage : nil
            slot.overlayView.needsDisplay = true
        }
    }

    func previewScale(displaySizes: [NSSize], anchorWindowPoint: NSPoint? = nil) {
        guard displaySizes.count == slots.count, !slots.isEmpty else { return }

        // Capture normalized anchor inside the union of pages so pinch-zoom stays anchored under cursor
        var anchorRatio: NSPoint?
        var clipCursor: NSPoint?
        if let winPt = anchorWindowPoint, let sv = enclosingScrollView {
            let oldUnion = pagesUnionFrame()
            if oldUnion.width > 1 && oldUnion.height > 1 {
                let docPt = convert(winPt, from: nil)
                anchorRatio = NSPoint(
                    x: (docPt.x - oldUnion.minX) / oldUnion.width,
                    y: (docPt.y - oldUnion.minY) / oldUnion.height
                )
                clipCursor = sv.contentView.convert(winPt, from: nil)
            }
        }

        currentDisplaySizes = displaySizes
        layoutPages()

        if let ratio = anchorRatio, let cursorInClip = clipCursor, let sv = enclosingScrollView {
            let newUnion = pagesUnionFrame()
            let targetDocX = newUnion.minX + ratio.x * newUnion.width
            let targetDocY = newUnion.minY + ratio.y * newUnion.height
            let clipSize = sv.contentView.bounds.size
            let maxX = max(0, bounds.width - clipSize.width)
            let maxY = max(0, bounds.height - clipSize.height)
            let newOriginX = max(0, min(maxX, targetDocX - cursorInClip.x))
            let newOriginY = max(0, min(maxY, targetDocY - cursorInClip.y))
            sv.contentView.scroll(to: NSPoint(x: newOriginX, y: newOriginY))
            sv.reflectScrolledClipView(sv.contentView)
        }
    }

    func clear() {
        for slot in slots {
            slot.removeFromSuperview()
        }
        slots.removeAll()
        currentDisplaySizes.removeAll()
        selection = nil
        hoveredLink = nil
        hoveredSlotPage = nil
        toolTip = nil
    }

    func layoutPages() {
        guard !slots.isEmpty, slots.count == currentDisplaySizes.count else { return }
        let pad: CGFloat = 28
        let clipSize = enclosingScrollView?.contentView.bounds.size ?? bounds.size

        let totalPagesW: CGFloat
        let maxPageH: CGFloat
        if slots.count == 1 {
            totalPagesW = currentDisplaySizes[0].width
            maxPageH = currentDisplaySizes[0].height
        } else {
            totalPagesW = currentDisplaySizes.reduce(0) { $0 + $1.width } + spreadGutter * CGFloat(slots.count - 1)
            maxPageH = currentDisplaySizes.map { $0.height }.max() ?? 100
        }

        let contentW = max(clipSize.width, totalPagesW + pad * 2)
        let contentH = max(clipSize.height, maxPageH + pad * 2)
        frame = NSRect(x: 0, y: 0, width: contentW, height: contentH)

        var cursorX = floor((contentW - totalPagesW) * 0.5)
        for (idx, slot) in slots.enumerated() {
            let sz = currentDisplaySizes[idx]
            let y = floor((contentH - sz.height) * 0.5)
            slot.frame = NSRect(x: cursorX, y: y, width: sz.width, height: sz.height)
            slot.imageView.frame = slot.bounds
            slot.overlayView.frame = slot.bounds
            slot.overlayView.needsDisplay = true
            cursorX += sz.width + spreadGutter
        }
    }

    private func pagesUnionFrame() -> NSRect {
        guard let first = slots.first else { return .zero }
        var u = first.frame
        for slot in slots.dropFirst() {
            u = u.union(slot.frame)
        }
        return u
    }

    func scrollToHighlight(_ highlight: PageSearchHighlight) {
        guard let sv = enclosingScrollView,
              let slot = slots.first(where: { $0.pageNumber == highlight.page }),
              let firstNorm = highlight.rects.first else { return }

        var unionRect = firstNorm.toViewRect(in: slot.bounds.size, rotationDegrees: rotationDegrees)
        for r in highlight.rects.dropFirst() {
            unionRect = unionRect.union(r.toViewRect(in: slot.bounds.size, rotationDegrees: rotationDegrees))
        }
        let targetInCanvas = NSRect(
            x: slot.frame.minX + unionRect.minX,
            y: slot.frame.minY + unionRect.minY,
            width: unionRect.width,
            height: unionRect.height
        )

        let clip = sv.contentView.bounds
        let safeClip = clip.insetBy(dx: min(40, clip.width * 0.15), dy: min(40, clip.height * 0.15))
        if safeClip.contains(targetInCanvas) {
            return
        }

        let maxX = max(0, bounds.width - clip.width)
        let maxY = max(0, bounds.height - clip.height)
        let destX = max(0, min(maxX, targetInCanvas.midX - clip.width * 0.5))
        let destY = max(0, min(maxY, targetInCanvas.midY - clip.height * 0.5))

        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.18
            ctx.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            sv.contentView.animator().setBoundsOrigin(NSPoint(x: destX, y: destY))
        } completionHandler: { [weak sv] in
            guard let sv else { return }
            sv.reflectScrolledClipView(sv.contentView)
        }
    }

    // MARK: - Selection & Copy / Select All

    var hasSelection: Bool {
        guard let sel = selection else { return false }
        return !sel.isEmpty
    }

    func selectedText() -> String {
        guard let sel = selection, !sel.isEmpty else { return "" }
        var map: [Int: [TextSpan]] = [:]
        for slot in slots {
            map[slot.pageNumber] = slot.spans
        }
        return PageTextEngine.extractText(selection: sel, spansByPage: map)
    }

    func clearSelection() {
        guard selection != nil else { return }
        selection = nil
        refreshSelectionOverlays()
    }

    private func refreshSelectionOverlays() {
        for slot in slots {
            if let sel = selection, !sel.isEmpty {
                slot.overlayView.selectionRects = PageTextEngine.selectionRects(
                    for: slot.pageNumber,
                    spans: slot.spans,
                    selection: sel
                )
            } else {
                slot.overlayView.selectionRects = []
            }
            slot.overlayView.needsDisplay = true
        }
    }

    @objc func copy(_ sender: Any?) {
        let text = selectedText()
        guard !text.isEmpty else { return }
        let pb = NSPasteboard.general
        pb.clearContents()
        pb.setString(text, forType: .string)
    }

    override func selectAll(_ sender: Any?) {
        let nonEmptySlots = slots.filter { !$0.spans.isEmpty }.sorted { $0.pageNumber < $1.pageNumber }
        guard let first = nonEmptySlots.first, let last = nonEmptySlots.last,
              let lastSpan = last.spans.last else { return }
        selection = TextSelection(
            anchor: TextPosition(page: first.pageNumber, spanIndex: 0, charOffset: 0),
            focus: TextPosition(page: last.pageNumber, spanIndex: last.spans.count - 1, charOffset: lastSpan.text.count)
        )
        refreshSelectionOverlays()
    }

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        if menuItem.action == #selector(copy(_:)) {
            return hasSelection
        }
        if menuItem.action == #selector(selectAll(_:)) {
            return slots.contains { !$0.spans.isEmpty }
        }
        return true
    }

    // MARK: - Coordinate Hit-Testing Helpers

    private func slotAndUnrotatedPoint(for windowPoint: NSPoint) -> (PageSlotView, NSPoint)? {
        let canvasPt = convert(windowPoint, from: nil)
        for slot in slots where slot.frame.contains(canvasPt) {
            let local = NSPoint(x: canvasPt.x - slot.frame.minX, y: canvasPt.y - slot.frame.minY)
            guard slot.bounds.width > 1 && slot.bounds.height > 1 else { continue }
            let normRotated = NSPoint(
                x: max(0, min(1, local.x / slot.bounds.width)),
                y: max(0, min(1, local.y / slot.bounds.height))
            )
            let unrotated = NormalizedRect.unrotatePoint(normRotated, degrees: rotationDegrees)
            return (slot, unrotated)
        }
        return nil
    }

    private func nearestSlotAndUnrotatedPoint(for windowPoint: NSPoint) -> (PageSlotView, NSPoint)? {
        if let exact = slotAndUnrotatedPoint(for: windowPoint) {
            return exact
        }
        guard !slots.isEmpty else { return nil }
        let canvasPt = convert(windowPoint, from: nil)
        var bestSlot = slots[0]
        var bestDist = CGFloat.greatestFiniteMagnitude
        for slot in slots {
            let dx = max(slot.frame.minX - canvasPt.x, 0, canvasPt.x - slot.frame.maxX)
            let dy = max(slot.frame.minY - canvasPt.y, 0, canvasPt.y - slot.frame.maxY)
            let d = dx * dx + dy * dy
            if d < bestDist {
                bestDist = d
                bestSlot = slot
            }
        }
        guard bestSlot.bounds.width > 1 && bestSlot.bounds.height > 1 else { return nil }
        let localX = max(0, min(bestSlot.bounds.width, canvasPt.x - bestSlot.frame.minX))
        let localY = max(0, min(bestSlot.bounds.height, canvasPt.y - bestSlot.frame.minY))
        let normRotated = NSPoint(x: localX / bestSlot.bounds.width, y: localY / bestSlot.bounds.height)
        let unrotated = NormalizedRect.unrotatePoint(normRotated, degrees: rotationDegrees)
        return (bestSlot, unrotated)
    }

    private func hitTestLink(in slot: PageSlotView, unrotatedPoint p: NSPoint) -> PDFLinkItem? {
        for link in slot.links {
            if link.rect.contains(point: p, paddingX: 0.002, paddingY: 0.002) {
                return link
            }
        }
        return nil
    }

    // MARK: - Hover Tracking & Cursor

    override func mouseMoved(with event: NSEvent) {
        updateHover(at: event.locationInWindow)
    }

    override func mouseExited(with event: NSEvent) {
        clearLinkHover()
        NSCursor.arrow.set()
    }

    private func clearLinkHover() {
        if hoveredLink != nil {
            hoveredLink = nil
            hoveredSlotPage = nil
            toolTip = nil
            for slot in slots {
                slot.overlayView.hoveredLink = nil
                slot.overlayView.needsDisplay = true
            }
        }
    }

    private func updateHover(at windowPoint: NSPoint) {
        guard let (slot, unrot) = slotAndUnrotatedPoint(for: windowPoint) else {
            clearLinkHover()
            NSCursor.arrow.set()
            return
        }

        if let link = hitTestLink(in: slot, unrotatedPoint: unrot) {
            if hoveredLink != link || hoveredSlotPage != slot.pageNumber {
                hoveredLink = link
                hoveredSlotPage = slot.pageNumber
                toolTip = link.tooltipText
                for s in slots {
                    s.overlayView.hoveredLink = (s.pageNumber == slot.pageNumber) ? link : nil
                    s.overlayView.needsDisplay = true
                }
            }
            NSCursor.pointingHand.set()
            return
        }

        clearLinkHover()

        if PageTextEngine.hitTest(unrotatedPoint: unrot, page: slot.pageNumber, spans: slot.spans) != nil {
            NSCursor.iBeam.set()
        } else {
            NSCursor.arrow.set()
        }
    }

    // MARK: - Mouse Down / Drag / Up

    override func mouseDown(with event: NSEvent) {
        window?.makeFirstResponder(self)
        mouseDownWindowPoint = event.locationInWindow
        pendingLink = nil
        mouseDownSlot = nil
        isSelectingText = false
        selectionAnchor = nil

        let forcePan = event.modifierFlags.contains(.option)

        if !forcePan, let (slot, unrot) = slotAndUnrotatedPoint(for: event.locationInWindow) {
            mouseDownSlot = slot

            // 1. Link hit (on single click)
            if event.clickCount == 1, let link = hitTestLink(in: slot, unrotatedPoint: unrot) {
                pendingLink = link
                return
            }

            // 2. Text hit (single / double / triple click)
            if let hitPos = PageTextEngine.hitTest(unrotatedPoint: unrot, page: slot.pageNumber, spans: slot.spans) {
                if event.clickCount == 2 {
                    selection = PageTextEngine.wordSelection(at: hitPos, spans: slot.spans)
                    refreshSelectionOverlays()
                    return
                } else if event.clickCount >= 3 {
                    selection = PageTextEngine.lineSelection(at: hitPos, spans: slot.spans)
                    refreshSelectionOverlays()
                    return
                } else {
                    isSelectingText = true
                    selectionAnchor = hitPos
                    selection = TextSelection(anchor: hitPos, focus: hitPos)
                    refreshSelectionOverlays()
                    return
                }
            }
        }

        // Clicked empty space: clear selection & start pan if zoomed/scrollable
        clearSelection()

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
        if isPanning, let sv = enclosingScrollView {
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
            return
        }

        // If user started on a link but dragged > 4px, cancel link activation and try text selection
        if pendingLink != nil {
            let dx = event.locationInWindow.x - mouseDownWindowPoint.x
            let dy = event.locationInWindow.y - mouseDownWindowPoint.y
            if hypot(dx, dy) > 4.0 {
                pendingLink = nil
                if let (slot, unrot) = slotAndUnrotatedPoint(for: mouseDownWindowPoint),
                   let anchor = PageTextEngine.nearestPosition(unrotatedPoint: unrot, page: slot.pageNumber, spans: slot.spans) {
                    isSelectingText = true
                    selectionAnchor = anchor
                }
            } else {
                return
            }
        }

        if isSelectingText, let anchor = selectionAnchor,
           let (slot, unrot) = nearestSlotAndUnrotatedPoint(for: event.locationInWindow),
           let focus = PageTextEngine.nearestPosition(unrotatedPoint: unrot, page: slot.pageNumber, spans: slot.spans) {
            selection = TextSelection(anchor: anchor, focus: focus)
            refreshSelectionOverlays()
        }
    }

    override func mouseUp(with event: NSEvent) {
        if isPanning {
            isPanning = false
            NSCursor.pop()
            return
        }

        if let link = pendingLink {
            pendingLink = nil
            clearSelection()
            onActivateLink?(link)
            return
        }

        if isSelectingText {
            isSelectingText = false
            if let sel = selection, sel.isEmpty {
                clearSelection()
            }
        }
    }

    // MARK: - Right-Click Context Menu

    override func menu(for event: NSEvent) -> NSMenu? {
        guard !slots.isEmpty else { return nil }
        let menu = NSMenu(title: "Página")
        contextMenuLink = nil

        if let (slot, unrot) = slotAndUnrotatedPoint(for: event.locationInWindow),
           let link = hitTestLink(in: slot, unrotatedPoint: unrot) {
            contextMenuLink = link
            if let targetPage = link.page {
                let goItem = NSMenuItem(title: "Ir a la página \(targetPage)", action: #selector(ctxOpenLink), keyEquivalent: "")
                goItem.target = self
                menu.addItem(goItem)
            } else if let uri = link.uri {
                let openItem = NSMenuItem(title: "Abrir enlace", action: #selector(ctxOpenLink), keyEquivalent: "")
                openItem.target = self
                menu.addItem(openItem)

                let copyURL = NSMenuItem(title: "Copiar dirección (\(uri.prefix(32))\(uri.count > 32 ? "…" : ""))", action: #selector(ctxCopyLinkURL), keyEquivalent: "")
                copyURL.target = self
                menu.addItem(copyURL)
            }
            menu.addItem(.separator())
        }

        if hasSelection {
            let copyItem = NSMenuItem(title: "Copiar", action: #selector(copy(_:)), keyEquivalent: "c")
            copyItem.target = self
            menu.addItem(copyItem)

            let snippet = selectedText().trimmingCharacters(in: .whitespacesAndNewlines)
            if !snippet.isEmpty {
                let short = snippet.count > 26 ? String(snippet.prefix(26)) + "…" : snippet
                let searchItem = NSMenuItem(title: "Buscar «\(short)»", action: #selector(ctxSearchSelection), keyEquivalent: "")
                searchItem.target = self
                menu.addItem(searchItem)
            }
        }

        if slots.contains(where: { !$0.spans.isEmpty }) {
            let selAll = NSMenuItem(title: "Seleccionar todo", action: #selector(selectAll(_:)), keyEquivalent: "a")
            selAll.target = self
            menu.addItem(selAll)
        }

        if !menu.items.isEmpty {
            menu.addItem(.separator())
        }

        if canGoBackProvider?() == true {
            let back = NSMenuItem(title: "Atrás", action: #selector(ctxBack), keyEquivalent: "")
            back.target = self
            menu.addItem(back)
        }
        if canGoForwardProvider?() == true {
            let fwd = NSMenuItem(title: "Adelante", action: #selector(ctxForward), keyEquivalent: "")
            fwd.target = self
            menu.addItem(fwd)
        }

        let prev = NSMenuItem(title: "Página anterior", action: #selector(ctxPrevPage), keyEquivalent: "")
        prev.target = self
        menu.addItem(prev)

        let next = NSMenuItem(title: "Página siguiente", action: #selector(ctxNextPage), keyEquivalent: "")
        next.target = self
        menu.addItem(next)

        menu.addItem(.separator())

        let currentLayout = layoutModeProvider?() ?? .singlePage
        let singleItem = NSMenuItem(title: "Una página", action: #selector(ctxSinglePage), keyEquivalent: "")
        singleItem.target = self
        singleItem.state = currentLayout == .singlePage ? .on : .off
        menu.addItem(singleItem)

        let spreadItem = NSMenuItem(title: "Dos páginas (libro)", action: #selector(ctxTwoPageSpread), keyEquivalent: "")
        spreadItem.target = self
        spreadItem.state = currentLayout == .twoPageSpread ? .on : .off
        menu.addItem(spreadItem)

        let themeRoot = NSMenuItem(title: "Apariencia de lectura", action: nil, keyEquivalent: "")
        let themeMenu = NSMenu(title: "Apariencia")
        let curTheme = appearanceProvider?() ?? .original
        for mode in ReadingAppearance.allCases {
            let item = NSMenuItem(title: mode.title, action: #selector(ctxSelectAppearance(_:)), keyEquivalent: "")
            item.target = self
            item.tag = mode.rawValue
            item.state = (mode == curTheme) ? .on : .off
            themeMenu.addItem(item)
        }
        themeRoot.submenu = themeMenu
        menu.addItem(themeRoot)

        menu.addItem(.separator())

        let exportItem = NSMenuItem(title: "Exportar página como PNG…", action: #selector(ctxExportPNG), keyEquivalent: "")
        exportItem.target = self
        menu.addItem(exportItem)

        let printItem = NSMenuItem(title: "Imprimir…", action: #selector(ctxPrint), keyEquivalent: "")
        printItem.target = self
        menu.addItem(printItem)

        return menu
    }

    @objc private func ctxOpenLink() {
        if let link = contextMenuLink { onActivateLink?(link) }
    }
    @objc private func ctxCopyLinkURL() {
        guard let uri = contextMenuLink?.uri else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(uri, forType: .string)
    }
    @objc private func ctxSearchSelection() {
        let text = selectedText().trimmingCharacters(in: .whitespacesAndNewlines)
        if !text.isEmpty { onSearchSelectedText?(text) }
    }
    @objc private func ctxBack() { onContextAction?(.historyBack) }
    @objc private func ctxForward() { onContextAction?(.historyForward) }
    @objc private func ctxPrevPage() { onContextAction?(.prevPage) }
    @objc private func ctxNextPage() { onContextAction?(.nextPage) }
    @objc private func ctxSinglePage() { onContextAction?(.setLayout(.singlePage)) }
    @objc private func ctxTwoPageSpread() { onContextAction?(.setLayout(.twoPageSpread)) }
    @objc private func ctxSelectAppearance(_ sender: NSMenuItem) {
        if let mode = ReadingAppearance(rawValue: sender.tag) {
            onContextAction?(.setAppearance(mode))
        }
    }
    @objc private func ctxExportPNG() { onContextAction?(.exportPNG) }
    @objc private func ctxPrint() { onContextAction?(.printDoc) }

    // MARK: - Pinch-to-Zoom, Scroll Wheel & Keyboard

    override func magnify(with event: NSEvent) {
        onZoomMagnify?(1.0 + event.magnification, event.phase, event.locationInWindow)
    }

    override func scrollWheel(with event: NSEvent) {
        guard let sv = enclosingScrollView else {
            super.scrollWheel(with: event)
            return
        }
        let clip = sv.contentView.bounds
        let canScrollVertically = bounds.height > clip.height + 4

        if canScrollVertically {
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

    override func keyDown(with event: NSEvent) {
        switch event.keyCode {
        case 53: // Escape
            if quickLookMode {
                onDismissQuickLook?()
            } else if hasSelection {
                clearSelection()
            } else {
                onEscapePressed?()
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

    // MARK: - Drag & Drop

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
