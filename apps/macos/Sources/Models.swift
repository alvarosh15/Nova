import AppKit
import CoreGraphics
import Foundation

// MARK: - Core Data Models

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

/// Normalized rectangle in top-left `[0, 1]` page coordinates (unrotated).
struct NormalizedRect: Hashable {
    let x: CGFloat
    let y: CGFloat
    let w: CGFloat
    let h: CGFloat

    var minX: CGFloat { x }
    var minY: CGFloat { y }
    var maxX: CGFloat { x + w }
    var maxY: CGFloat { y + h }
    var midX: CGFloat { x + w * 0.5 }
    var midY: CGFloat { y + h * 0.5 }

    init(x: CGFloat, y: CGFloat, w: CGFloat, h: CGFloat) {
        self.x = x
        self.y = y
        self.w = max(0, w)
        self.h = max(0, h)
    }

    init?(array: [Double]) {
        guard array.count >= 4 else { return nil }
        self.init(
            x: CGFloat(array[0]),
            y: CGFloat(array[1]),
            w: CGFloat(array[2]),
            h: CGFloat(array[3])
        )
    }

    /// Transform this unrotated normalized rect into clockwise-rotated normalized coordinates (top-left origin).
    func rotated(by degrees: Int) -> NormalizedRect {
        let norm = ((degrees % 360) + 360) % 360
        switch norm {
        case 90:
            return NormalizedRect(x: 1.0 - y - h, y: x, w: h, h: w)
        case 180:
            return NormalizedRect(x: 1.0 - x - w, y: 1.0 - y - h, w: w, h: h)
        case 270:
            return NormalizedRect(x: y, y: 1.0 - x - w, w: h, h: w)
        default:
            return self
        }
    }

    func toViewRect(in size: NSSize, rotationDegrees: Int) -> NSRect {
        let r = rotated(by: rotationDegrees)
        return NSRect(
            x: r.x * size.width,
            y: r.y * size.height,
            width: r.w * size.width,
            height: r.h * size.height
        )
    }

    func contains(point: NSPoint, paddingX: CGFloat = 0, paddingY: CGFloat = 0) -> Bool {
        point.x >= (x - paddingX) && point.x <= (x + w + paddingX) &&
        point.y >= (y - paddingY) && point.y <= (y + h + paddingY)
    }

    /// Convert a point in rotated normalized `[0, 1]` top-left coordinates back to unrotated normalized coordinates.
    static func unrotatePoint(_ p: NSPoint, degrees: Int) -> NSPoint {
        let norm = ((degrees % 360) + 360) % 360
        switch norm {
        case 90:
            return NSPoint(x: p.y, y: 1.0 - p.x)
        case 180:
            return NSPoint(x: 1.0 - p.x, y: 1.0 - p.y)
        case 270:
            return NSPoint(x: 1.0 - p.y, y: p.x)
        default:
            return p
        }
    }
}

struct OutlineItem: Equatable {
    let title: String
    let page: Int?
    let level: Int
}

struct PDFLinkItem: Equatable {
    let rect: NormalizedRect
    let page: Int?
    let uri: String?

    var tooltipText: String {
        if let p = page {
            return "Ir a la página \(p)"
        }
        if let u = uri, !u.isEmpty {
            return u
        }
        return "Enlace"
    }
}

struct TextSpan: Equatable {
    let text: String
    let rect: NormalizedRect
    let line: Int
}

struct SearchPageMatch: Equatable {
    let page: Int
    let count: Int
    let snippet: String
}

struct PageSearchHighlight: Equatable {
    let page: Int
    let rects: [NormalizedRect]
}

// MARK: - Text Selection Model

struct TextPosition: Comparable, Hashable {
    let page: Int
    let spanIndex: Int
    let charOffset: Int

    static func < (lhs: TextPosition, rhs: TextPosition) -> Bool {
        if lhs.page != rhs.page { return lhs.page < rhs.page }
        if lhs.spanIndex != rhs.spanIndex { return lhs.spanIndex < rhs.spanIndex }
        return lhs.charOffset < rhs.charOffset
    }
}

struct TextSelection: Equatable {
    let anchor: TextPosition
    let focus: TextPosition

    var start: TextPosition { min(anchor, focus) }
    var end: TextPosition { max(anchor, focus) }
    var isEmpty: Bool { anchor == focus }
}

// MARK: - View Modes & Themes

enum ZoomMode {
    case fitWindow
    case fitWidth
    case custom
}

enum PageLayoutMode: Int {
    case singlePage = 0
    case twoPageSpread = 1
}

enum ReadingAppearance: Int, CaseIterable {
    case original = 0
    case sepia = 1
    case smartDark = 2

    var title: String {
        switch self {
        case .original: return "Original"
        case .sepia: return "Sepia"
        case .smartDark: return "Oscuro inteligente"
        }
    }

    var paperBackgroundColor: NSColor {
        switch self {
        case .original: return NSColor.white
        case .sepia: return NSColor(calibratedRed: 0.965, green: 0.933, blue: 0.855, alpha: 1.0)
        case .smartDark: return NSColor(calibratedRed: 0.11, green: 0.115, blue: 0.13, alpha: 1.0)
        }
    }

    var canvasBackgroundColor: NSColor {
        switch self {
        case .original: return NSColor(calibratedWhite: 0.13, alpha: 1.0)
        case .sepia: return NSColor(calibratedRed: 0.15, green: 0.135, blue: 0.115, alpha: 1.0)
        case .smartDark: return NSColor(calibratedWhite: 0.08, alpha: 1.0)
        }
    }
}

enum SidebarTab: Int {
    case thumbnails = 0
    case outline = 1
    case search = 2
}

// MARK: - Thread-Safe Generic LRU Cache

final class LRUCache<Key: Hashable, Value> {
    private let capacity: Int
    private let lock = NSLock()
    private var storage: [Key: Value] = [:]
    private var order: [Key] = []

    init(capacity: Int) {
        self.capacity = max(1, capacity)
    }

    func get(_ key: Key) -> Value? {
        lock.lock()
        defer { lock.unlock() }
        guard let value = storage[key] else { return nil }
        if let idx = order.firstIndex(of: key) {
            order.remove(at: idx)
            order.append(key)
        }
        return value
    }

    func put(_ value: Value, for key: Key) {
        lock.lock()
        defer { lock.unlock() }
        storage[key] = value
        if let idx = order.firstIndex(of: key) {
            order.remove(at: idx)
        }
        order.append(key)
        while order.count > capacity {
            let evicted = order.removeFirst()
            storage.removeValue(forKey: evicted)
        }
    }

    func clear() {
        lock.lock()
        defer { lock.unlock() }
        storage.removeAll()
        order.removeAll()
    }
}

// MARK: - Render LRU Cache

private struct RenderCacheKey: Hashable {
    let page: Int
    let sideBucket: Int
}

final class RenderCache {
    private let cache: LRUCache<RenderCacheKey, RenderResult>

    init(capacity: Int = 20) {
        self.cache = LRUCache(capacity: capacity)
    }

    func bucket(for sidePx: Int) -> Int {
        // Snap sidePx to 32px buckets so tiny resize jitter reuses cached bitmaps
        return max(128, ((sidePx + 16) / 32) * 32)
    }

    func get(page: Int, sidePx: Int) -> RenderResult? {
        cache.get(RenderCacheKey(page: page, sideBucket: bucket(for: sidePx)))
    }

    func put(_ res: RenderResult) {
        let key = RenderCacheKey(page: res.page, sideBucket: bucket(for: res.sidePx))
        cache.put(res, for: key)
    }

    func clear() {
        cache.clear()
    }
}

// MARK: - Page Text Engine (Hit-Testing, Word/Line Selection, Copy, Search Highlighting)

enum PageTextEngine {
    static func subRect(for span: TextSpan, startChar: Int, endChar: Int) -> NormalizedRect {
        let count = span.text.count
        guard count > 0 else { return span.rect }
        let s = max(0, min(count, startChar))
        let e = max(s, min(count, endChar))
        if s == 0 && e == count {
            return span.rect
        }
        let f0 = CGFloat(s) / CGFloat(count)
        let f1 = CGFloat(e) / CGFloat(count)
        return NormalizedRect(
            x: span.rect.x + span.rect.w * f0,
            y: span.rect.y,
            w: max(0.001, span.rect.w * (f1 - f0)),
            h: span.rect.h
        )
    }

    /// Strict hit test (returns a position only if the unrotated normalized point is on/near a span).
    static func hitTest(unrotatedPoint p: NSPoint, page: Int, spans: [TextSpan]) -> TextPosition? {
        for (idx, span) in spans.enumerated() {
            let padY = max(0.003, span.rect.h * 0.2)
            if span.rect.contains(point: p, paddingX: 0.003, paddingY: padY) {
                let count = span.text.count
                let frac = span.rect.w > 1e-6 ? max(0, min(1, (p.x - span.rect.x) / span.rect.w)) : 0
                let offset = max(0, min(count, Int(round(frac * CGFloat(count)))))
                return TextPosition(page: page, spanIndex: idx, charOffset: offset)
            }
        }
        return nil
    }

    /// Nearest text position in reading order for drag selection (always returns a position if spans is non-empty).
    static func nearestPosition(unrotatedPoint p: NSPoint, page: Int, spans: [TextSpan]) -> TextPosition? {
        guard !spans.isEmpty else { return nil }
        if let exact = hitTest(unrotatedPoint: p, page: page, spans: spans) {
            return exact
        }

        // Find the line whose vertical center is closest to p.y
        var bestLine = spans[0].line
        var bestYDist = CGFloat.greatestFiniteMagnitude
        for span in spans {
            let dy: CGFloat
            if p.y < span.rect.minY {
                dy = span.rect.minY - p.y
            } else if p.y > span.rect.maxY {
                dy = p.y - span.rect.maxY
            } else {
                dy = 0
            }
            if dy < bestYDist {
                bestYDist = dy
                bestLine = span.line
            }
        }

        let lineIndices = spans.indices.filter { spans[$0].line == bestLine }
        guard let firstIdx = lineIndices.first, let lastIdx = lineIndices.last else {
            return TextPosition(page: page, spanIndex: 0, charOffset: 0)
        }

        // If cursor is above the entire document or well above this line, clamp cleanly
        if p.x <= spans[firstIdx].rect.minX {
            return TextPosition(page: page, spanIndex: firstIdx, charOffset: 0)
        }
        if p.x >= spans[lastIdx].rect.maxX {
            return TextPosition(page: page, spanIndex: lastIdx, charOffset: spans[lastIdx].text.count)
        }

        var closestIdx = firstIdx
        var bestXDist = CGFloat.greatestFiniteMagnitude
        for idx in lineIndices {
            let r = spans[idx].rect
            let dx: CGFloat
            if p.x < r.minX {
                dx = r.minX - p.x
            } else if p.x > r.maxX {
                dx = p.x - r.maxX
            } else {
                dx = 0
            }
            if dx < bestXDist {
                bestXDist = dx
                closestIdx = idx
            }
        }

        let span = spans[closestIdx]
        let count = span.text.count
        let frac = span.rect.w > 1e-6 ? max(0, min(1, (p.x - span.rect.x) / span.rect.w)) : 0
        let offset = max(0, min(count, Int(round(frac * CGFloat(count)))))
        return TextPosition(page: page, spanIndex: closestIdx, charOffset: offset)
    }

    /// Double-click word selection around a hit position.
    static func wordSelection(at pos: TextPosition, spans: [TextSpan]) -> TextSelection? {
        guard pos.spanIndex >= 0 && pos.spanIndex < spans.count else { return nil }
        let targetLine = spans[pos.spanIndex].line
        let lineIndices = spans.indices.filter { spans[$0].line == targetLine }
        guard !lineIndices.isEmpty else { return nil }

        // Build character map for this line
        struct CharSlot {
            let char: Character
            let spanIndex: Int
            let charOffset: Int
            let isSyntheticSpace: Bool
        }

        var slots: [CharSlot] = []
        var targetSlotIndex: Int?
        var prevSpan: TextSpan?

        for idx in lineIndices {
            let span = spans[idx]
            if let prev = prevSpan, shouldInsertSpace(between: prev, and: span) {
                slots.append(CharSlot(char: " ", spanIndex: idx, charOffset: 0, isSyntheticSpace: true))
            }
            let chars = Array(span.text)
            for (cIdx, ch) in chars.enumerated() {
                if idx == pos.spanIndex {
                    let clamped = min(max(0, pos.charOffset), max(0, chars.count - 1))
                    if cIdx == clamped {
                        targetSlotIndex = slots.count
                    }
                }
                slots.append(CharSlot(char: ch, spanIndex: idx, charOffset: cIdx, isSyntheticSpace: false))
            }
            prevSpan = span
        }

        guard !slots.isEmpty else { return nil }
        let pivot = targetSlotIndex ?? min(slots.count - 1, max(0, pos.charOffset))

        func isWordChar(_ ch: Character) -> Bool {
            ch.isLetter || ch.isNumber || ch == "_" || ch == "'" || ch == "’" || ch == "-"
        }

        let targetIsWord = isWordChar(slots[pivot].char)
        var left = pivot
        var right = pivot

        if targetIsWord {
            while left > 0 && isWordChar(slots[left - 1].char) { left -= 1 }
            while right + 1 < slots.count && isWordChar(slots[right + 1].char) { right += 1 }
        } else {
            // Select the whole clicked span if clicked on punctuation/whitespace
            let s = spans[pos.spanIndex]
            return TextSelection(
                anchor: TextPosition(page: pos.page, spanIndex: pos.spanIndex, charOffset: 0),
                focus: TextPosition(page: pos.page, spanIndex: pos.spanIndex, charOffset: s.text.count)
            )
        }

        let startSlot = slots[left]
        let endSlot = slots[right]
        let startPos = TextPosition(page: pos.page, spanIndex: startSlot.spanIndex, charOffset: startSlot.charOffset)
        let endPos = TextPosition(page: pos.page, spanIndex: endSlot.spanIndex, charOffset: endSlot.charOffset + 1)
        return TextSelection(anchor: startPos, focus: endPos)
    }

    /// Triple-click full line selection.
    static func lineSelection(at pos: TextPosition, spans: [TextSpan]) -> TextSelection? {
        guard pos.spanIndex >= 0 && pos.spanIndex < spans.count else { return nil }
        let targetLine = spans[pos.spanIndex].line
        let lineIndices = spans.indices.filter { spans[$0].line == targetLine }
        guard let first = lineIndices.first, let last = lineIndices.last else { return nil }
        return TextSelection(
            anchor: TextPosition(page: pos.page, spanIndex: first, charOffset: 0),
            focus: TextPosition(page: pos.page, spanIndex: last, charOffset: spans[last].text.count)
        )
    }

    /// Selection rectangles for a single page given an active `TextSelection`.
    static func selectionRects(for page: Int, spans: [TextSpan], selection: TextSelection) -> [NormalizedRect] {
        guard !selection.isEmpty, !spans.isEmpty else { return [] }
        let start = selection.start
        let end = selection.end
        if page < start.page || page > end.page { return [] }

        var rects: [NormalizedRect] = []
        let firstIdx = (page == start.page) ? max(0, start.spanIndex) : 0
        let lastIdx = (page == end.page) ? min(spans.count - 1, end.spanIndex) : (spans.count - 1)
        guard firstIdx <= lastIdx else { return [] }

        for idx in firstIdx...lastIdx {
            let span = spans[idx]
            let count = span.text.count
            let sChar = (page == start.page && idx == start.spanIndex) ? start.charOffset : 0
            let eChar = (page == end.page && idx == end.spanIndex) ? end.charOffset : count
            guard eChar > sChar || (count == 0 && idx > firstIdx && idx < lastIdx) else { continue }
            rects.append(subRect(for: span, startChar: sChar, endChar: eChar))
        }
        return rects
    }

    /// Extract clean text from a selection across one or more pages.
    static func extractText(selection: TextSelection, spansByPage: [Int: [TextSpan]]) -> String {
        guard !selection.isEmpty else { return "" }
        let start = selection.start
        let end = selection.end
        let pages = spansByPage.keys.filter { $0 >= start.page && $0 <= end.page }.sorted()

        var pageOutputs: [String] = []
        for page in pages {
            guard let spans = spansByPage[page], !spans.isEmpty else { continue }
            let firstIdx = (page == start.page) ? max(0, start.spanIndex) : 0
            let lastIdx = (page == end.page) ? min(spans.count - 1, end.spanIndex) : (spans.count - 1)
            guard firstIdx <= lastIdx else { continue }

            var out = ""
            var prevSpan: TextSpan?
            for idx in firstIdx...lastIdx {
                let span = spans[idx]
                let chars = Array(span.text)
                let sChar = max(0, min(chars.count, (page == start.page && idx == start.spanIndex) ? start.charOffset : 0))
                let eChar = max(sChar, min(chars.count, (page == end.page && idx == end.spanIndex) ? end.charOffset : chars.count))
                let slice = String(chars[sChar..<eChar])
                guard !slice.isEmpty else { continue }

                if let prev = prevSpan {
                    if prev.line != span.line {
                        out.append("\n")
                    } else if shouldInsertSpace(between: prev, and: span),
                              let lastCh = out.last, !lastCh.isWhitespace,
                              let firstCh = slice.first, !firstCh.isWhitespace {
                        out.append(" ")
                    }
                }
                out.append(slice)
                prevSpan = span
            }
            if !out.isEmpty {
                pageOutputs.append(out)
            }
        }
        return pageOutputs.joined(separator: "\n\n")
    }

    /// Find all occurrences of `query` on a page and return their exact highlight rectangles.
    static func searchHighlights(query: String, page: Int, spans: [TextSpan]) -> [PageSearchHighlight] {
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !spans.isEmpty else { return [] }

        struct MappedChar {
            let spanIndex: Int?
            let charOffset: Int
        }

        var fullText = ""
        var mapping: [MappedChar] = []
        var prevSpan: TextSpan?

        for (idx, span) in spans.enumerated() {
            if let prev = prevSpan {
                if prev.line != span.line {
                    fullText.append("\n")
                    mapping.append(MappedChar(spanIndex: nil, charOffset: 0))
                } else if shouldInsertSpace(between: prev, and: span) {
                    fullText.append(" ")
                    mapping.append(MappedChar(spanIndex: nil, charOffset: 0))
                }
            }
            for (cIdx, ch) in span.text.enumerated() {
                fullText.append(ch)
                mapping.append(MappedChar(spanIndex: idx, charOffset: cIdx))
            }
            prevSpan = span
        }

        var highlights: [PageSearchHighlight] = []
        var searchStart = fullText.startIndex
        let options: String.CompareOptions = [.caseInsensitive, .diacriticInsensitive]

        while searchStart < fullText.endIndex,
              let range = fullText.range(of: trimmed, options: options, range: searchStart..<fullText.endIndex) {
            let startOffset = fullText.distance(from: fullText.startIndex, to: range.lowerBound)
            let endOffset = fullText.distance(from: fullText.startIndex, to: range.upperBound)

            // Group matched characters by spanIndex
            var spanRanges: [(spanIndex: Int, startChar: Int, endChar: Int)] = []
            for pos in startOffset..<endOffset where pos < mapping.count {
                let m = mapping[pos]
                guard let sIdx = m.spanIndex else { continue }
                if let last = spanRanges.last, last.spanIndex == sIdx {
                    spanRanges[spanRanges.count - 1].endChar = max(last.endChar, m.charOffset + 1)
                } else {
                    spanRanges.append((sIdx, m.charOffset, m.charOffset + 1))
                }
            }

            let rects = spanRanges.map { seg in
                subRect(for: spans[seg.spanIndex], startChar: seg.startChar, endChar: seg.endChar)
            }
            if !rects.isEmpty {
                highlights.append(PageSearchHighlight(page: page, rects: rects))
            }
            searchStart = range.upperBound
        }

        return highlights
    }

    private static func shouldInsertSpace(between prev: TextSpan, and next: TextSpan) -> Bool {
        if let last = prev.text.last, last.isWhitespace { return false }
        if let first = next.text.first, first.isWhitespace { return false }
        let gap = next.rect.minX - prev.rect.maxX
        let refH = max(0.001, min(prev.rect.h, next.rect.h))
        // If both are single-character glyph spans directly touching, don't split the word
        if prev.text.count == 1 && next.text.count == 1 && gap < refH * 0.14 {
            return false
        }
        return true
    }
}
