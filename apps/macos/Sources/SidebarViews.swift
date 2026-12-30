import AppKit
import Foundation

// MARK: - Thumbnail Sidebar Cell

final class ThumbnailRowView: NSTableCellView {
    private let thumbImageView = NSImageView()
    private let numberLabel = NSTextField(labelWithString: "")
    private let frameBox = NSView()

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

// MARK: - Outline (TOC) Row Cell

final class OutlineRowView: NSTableCellView {
    private let bgBox = NSView()
    private let titleLabel = NSTextField(labelWithString: "")
    private let pageLabel = NSTextField(labelWithString: "")
    private var leadingConstraint: NSLayoutConstraint!

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)

        bgBox.translatesAutoresizingMaskIntoConstraints = false
        bgBox.wantsLayer = true
        bgBox.layer?.cornerRadius = 5

        titleLabel.translatesAutoresizingMaskIntoConstraints = false
        titleLabel.lineBreakMode = .byTruncatingTail
        titleLabel.maximumNumberOfLines = 1
        titleLabel.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)

        pageLabel.translatesAutoresizingMaskIntoConstraints = false
        pageLabel.font = .monospacedDigitSystemFont(ofSize: 11, weight: .regular)
        pageLabel.alignment = .right
        pageLabel.setContentHuggingPriority(.required, for: .horizontal)
        pageLabel.setContentCompressionResistancePriority(.required, for: .horizontal)

        addSubview(bgBox)
        addSubview(titleLabel)
        addSubview(pageLabel)

        leadingConstraint = titleLabel.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 10)

        NSLayoutConstraint.activate([
            bgBox.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 6),
            bgBox.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -6),
            bgBox.topAnchor.constraint(equalTo: topAnchor, constant: 1),
            bgBox.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -1),

            leadingConstraint,
            titleLabel.centerYAnchor.constraint(equalTo: centerYAnchor),
            titleLabel.trailingAnchor.constraint(lessThanOrEqualTo: pageLabel.leadingAnchor, constant: -6),

            pageLabel.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
            pageLabel.centerYAnchor.constraint(equalTo: centerYAnchor),
        ])
    }

    required init?(coder: NSCoder) { fatalError() }

    func configure(item: OutlineItem, isActive: Bool) {
        let indent = CGFloat(min(item.level, 6)) * 14.0
        leadingConstraint.constant = 12 + indent
        titleLabel.stringValue = item.title
        titleLabel.toolTip = item.title

        if item.level == 0 {
            titleLabel.font = .systemFont(ofSize: 12.5, weight: .semibold)
        } else if item.level == 1 {
            titleLabel.font = .systemFont(ofSize: 12, weight: .regular)
        } else {
            titleLabel.font = .systemFont(ofSize: 11.5, weight: .regular)
        }

        if let p = item.page {
            pageLabel.stringValue = "\(p)"
        } else {
            pageLabel.stringValue = ""
        }

        if isActive {
            bgBox.layer?.backgroundColor = NSColor.controlAccentColor.withAlphaComponent(0.28).cgColor
            titleLabel.textColor = .white
            pageLabel.textColor = NSColor(calibratedWhite: 0.92, alpha: 1.0)
        } else {
            bgBox.layer?.backgroundColor = NSColor.clear.cgColor
            titleLabel.textColor = item.page == nil
                ? NSColor(calibratedWhite: 0.55, alpha: 1.0)
                : NSColor(calibratedWhite: 0.86, alpha: 1.0)
            pageLabel.textColor = NSColor(calibratedWhite: 0.56, alpha: 1.0)
        }
    }
}

// MARK: - Search Result Row Cell

final class SearchResultRowView: NSTableCellView {
    private let card = NSView()
    private let pageBadge = NSTextField(labelWithString: "")
    private let countBadge = NSTextField(labelWithString: "")
    private let snippetLabel = NSTextField(wrappingLabelWithString: "")

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)

        card.translatesAutoresizingMaskIntoConstraints = false
        card.wantsLayer = true
        card.layer?.cornerRadius = 6

        pageBadge.translatesAutoresizingMaskIntoConstraints = false
        pageBadge.font = .monospacedDigitSystemFont(ofSize: 11.5, weight: .semibold)
        pageBadge.textColor = .white

        countBadge.translatesAutoresizingMaskIntoConstraints = false
        countBadge.font = .monospacedDigitSystemFont(ofSize: 10.5, weight: .medium)
        countBadge.textColor = NSColor(calibratedWhite: 0.78, alpha: 1.0)
        countBadge.alignment = .right

        snippetLabel.translatesAutoresizingMaskIntoConstraints = false
        snippetLabel.font = .systemFont(ofSize: 11.5, weight: .regular)
        snippetLabel.textColor = NSColor(calibratedWhite: 0.78, alpha: 1.0)
        snippetLabel.maximumNumberOfLines = 2
        snippetLabel.lineBreakMode = .byTruncatingTail

        card.addSubview(pageBadge)
        card.addSubview(countBadge)
        card.addSubview(snippetLabel)
        addSubview(card)

        NSLayoutConstraint.activate([
            card.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 8),
            card.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -8),
            card.topAnchor.constraint(equalTo: topAnchor, constant: 3),
            card.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -3),

            pageBadge.topAnchor.constraint(equalTo: card.topAnchor, constant: 6),
            pageBadge.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 8),

            countBadge.centerYAnchor.constraint(equalTo: pageBadge.centerYAnchor),
            countBadge.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -8),

            snippetLabel.topAnchor.constraint(equalTo: pageBadge.bottomAnchor, constant: 3),
            snippetLabel.leadingAnchor.constraint(equalTo: card.leadingAnchor, constant: 8),
            snippetLabel.trailingAnchor.constraint(equalTo: card.trailingAnchor, constant: -8),
            snippetLabel.bottomAnchor.constraint(lessThanOrEqualTo: card.bottomAnchor, constant: -6),
        ])
    }

    required init?(coder: NSCoder) { fatalError() }

    func configure(match: SearchPageMatch, query: String, isActive: Bool) {
        pageBadge.stringValue = "Página \(match.page)"
        countBadge.stringValue = match.count == 1 ? "1 coincidencia" : "\(match.count) coincidencias"

        if isActive {
            card.layer?.backgroundColor = NSColor.controlAccentColor.withAlphaComponent(0.28).cgColor
        } else {
            card.layer?.backgroundColor = NSColor(calibratedWhite: 0.15, alpha: 1.0).cgColor
        }

        let text = match.snippet.isEmpty ? "Coincidencia en página \(match.page)" : match.snippet
        let attr = NSMutableAttributedString(string: text, attributes: [
            .font: NSFont.systemFont(ofSize: 11.5, weight: .regular),
            .foregroundColor: NSColor(calibratedWhite: 0.80, alpha: 1.0),
        ])
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            let ns = text as NSString
            var range = NSRange(location: 0, length: ns.length)
            while range.length > 0 {
                let found = ns.range(of: trimmed, options: [.caseInsensitive, .diacriticInsensitive], range: range)
                if found.location == NSNotFound { break }
                attr.addAttributes([
                    .font: NSFont.systemFont(ofSize: 11.5, weight: .bold),
                    .foregroundColor: NSColor.systemYellow,
                ], range: found)
                let nextLoc = found.location + found.length
                range = NSRange(location: nextLoc, length: ns.length - nextLoc)
            }
        }
        snippetLabel.attributedStringValue = attr
    }
}

// MARK: - Sidebar Switcher Container (Thumbnails | Outline | Search)

final class SidebarContainerView: NSView, NSTableViewDataSource, NSTableViewDelegate {
    var onSelectPageFromThumb: ((Int) -> Void)?
    var onSelectPageFromOutline: ((Int) -> Void)?
    var onSelectSearchResult: ((Int) -> Void)?
    var onRequestThumbnail: ((Int) -> Void)?
    var onTabChanged: ((SidebarTab) -> Void)?

    private(set) var activeTab: SidebarTab = .thumbnails

    private let headerBar = NSView()
    private let segmentedControl = NSSegmentedControl(labels: ["Miniaturas", "Índice", "Buscar"], trackingMode: .selectOne, target: nil, action: nil)
    private let divider = NSView()

    // Thumbnails
    private let thumbScrollView = NSScrollView()
    private let thumbTableView = NSTableView()

    // Outline
    private let outlineScrollView = NSScrollView()
    private let outlineTableView = NSTableView()
    private let outlineEmptyLabel = NSTextField(labelWithString: "Sin índice de contenidos")

    // Search
    private let searchScrollView = NSScrollView()
    private let searchTableView = NSTableView()
    private let searchEmptyLabel = NSTextField(wrappingLabelWithString: "Pulsa ⌘F para buscar en el documento")

    // State
    private var pageCount: Int = 0
    private var visiblePages: Set<Int> = []
    private var currentPage: Int = 1
    private var thumbnails: [Int: NSImage] = [:]
    private var outlineItems: [OutlineItem] = []
    private var searchMatches: [SearchPageMatch] = []
    private var searchQuery: String = ""
    private var activeSearchPage: Int?

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        wantsLayer = true
        layer?.backgroundColor = NSColor(calibratedWhite: 0.10, alpha: 1.0).cgColor
        setupUI()
    }

    required init?(coder: NSCoder) { fatalError() }

    private func setupUI() {
        headerBar.translatesAutoresizingMaskIntoConstraints = false

        segmentedControl.translatesAutoresizingMaskIntoConstraints = false
        segmentedControl.segmentStyle = .rounded
        segmentedControl.controlSize = .small
        segmentedControl.selectedSegment = 0
        segmentedControl.target = self
        segmentedControl.action = #selector(segmentChanged)

        divider.translatesAutoresizingMaskIntoConstraints = false
        divider.wantsLayer = true
        divider.layer?.backgroundColor = NSColor(calibratedWhite: 0.22, alpha: 1.0).cgColor

        headerBar.addSubview(segmentedControl)
        headerBar.addSubview(divider)
        addSubview(headerBar)

        // 1. Thumbnails table
        let thumbCol = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("thumb"))
        thumbCol.resizingMask = .autoresizingMask
        thumbTableView.addTableColumn(thumbCol)
        thumbTableView.headerView = nil
        thumbTableView.rowHeight = 188
        thumbTableView.backgroundColor = NSColor(calibratedWhite: 0.10, alpha: 1.0)
        thumbTableView.selectionHighlightStyle = .none
        thumbTableView.columnAutoresizingStyle = .uniformColumnAutoresizingStyle
        thumbTableView.dataSource = self
        thumbTableView.delegate = self

        thumbScrollView.documentView = thumbTableView
        thumbScrollView.hasVerticalScroller = true
        thumbScrollView.drawsBackground = false
        thumbScrollView.translatesAutoresizingMaskIntoConstraints = false
        addSubview(thumbScrollView)

        // 2. Outline table
        let outCol = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("outline"))
        outCol.resizingMask = .autoresizingMask
        outlineTableView.addTableColumn(outCol)
        outlineTableView.headerView = nil
        outlineTableView.rowHeight = 28
        outlineTableView.backgroundColor = NSColor(calibratedWhite: 0.10, alpha: 1.0)
        outlineTableView.selectionHighlightStyle = .none
        outlineTableView.columnAutoresizingStyle = .uniformColumnAutoresizingStyle
        outlineTableView.dataSource = self
        outlineTableView.delegate = self

        outlineScrollView.documentView = outlineTableView
        outlineScrollView.hasVerticalScroller = true
        outlineScrollView.drawsBackground = false
        outlineScrollView.translatesAutoresizingMaskIntoConstraints = false
        outlineScrollView.isHidden = true
        addSubview(outlineScrollView)

        outlineEmptyLabel.translatesAutoresizingMaskIntoConstraints = false
        outlineEmptyLabel.font = .systemFont(ofSize: 12.5, weight: .regular)
        outlineEmptyLabel.textColor = NSColor(calibratedWhite: 0.52, alpha: 1.0)
        outlineEmptyLabel.alignment = .center
        outlineEmptyLabel.isHidden = true
        addSubview(outlineEmptyLabel)

        // 3. Search table
        let searchCol = NSTableColumn(identifier: NSUserInterfaceItemIdentifier("search"))
        searchCol.resizingMask = .autoresizingMask
        searchTableView.addTableColumn(searchCol)
        searchTableView.headerView = nil
        searchTableView.rowHeight = 64
        searchTableView.backgroundColor = NSColor(calibratedWhite: 0.10, alpha: 1.0)
        searchTableView.selectionHighlightStyle = .none
        searchTableView.columnAutoresizingStyle = .uniformColumnAutoresizingStyle
        searchTableView.dataSource = self
        searchTableView.delegate = self

        searchScrollView.documentView = searchTableView
        searchScrollView.hasVerticalScroller = true
        searchScrollView.drawsBackground = false
        searchScrollView.translatesAutoresizingMaskIntoConstraints = false
        searchScrollView.isHidden = true
        addSubview(searchScrollView)

        searchEmptyLabel.translatesAutoresizingMaskIntoConstraints = false
        searchEmptyLabel.font = .systemFont(ofSize: 12.5, weight: .regular)
        searchEmptyLabel.textColor = NSColor(calibratedWhite: 0.52, alpha: 1.0)
        searchEmptyLabel.alignment = .center
        searchEmptyLabel.isHidden = true
        addSubview(searchEmptyLabel)

        NSLayoutConstraint.activate([
            headerBar.topAnchor.constraint(equalTo: topAnchor),
            headerBar.leadingAnchor.constraint(equalTo: leadingAnchor),
            headerBar.trailingAnchor.constraint(equalTo: trailingAnchor),
            headerBar.heightAnchor.constraint(equalToConstant: 36),

            segmentedControl.centerYAnchor.constraint(equalTo: headerBar.centerYAnchor),
            segmentedControl.leadingAnchor.constraint(equalTo: headerBar.leadingAnchor, constant: 8),
            segmentedControl.trailingAnchor.constraint(equalTo: headerBar.trailingAnchor, constant: -8),

            divider.leadingAnchor.constraint(equalTo: headerBar.leadingAnchor),
            divider.trailingAnchor.constraint(equalTo: headerBar.trailingAnchor),
            divider.bottomAnchor.constraint(equalTo: headerBar.bottomAnchor),
            divider.heightAnchor.constraint(equalToConstant: 1),

            thumbScrollView.topAnchor.constraint(equalTo: headerBar.bottomAnchor),
            thumbScrollView.leadingAnchor.constraint(equalTo: leadingAnchor),
            thumbScrollView.trailingAnchor.constraint(equalTo: trailingAnchor),
            thumbScrollView.bottomAnchor.constraint(equalTo: bottomAnchor),

            outlineScrollView.topAnchor.constraint(equalTo: headerBar.bottomAnchor),
            outlineScrollView.leadingAnchor.constraint(equalTo: leadingAnchor),
            outlineScrollView.trailingAnchor.constraint(equalTo: trailingAnchor),
            outlineScrollView.bottomAnchor.constraint(equalTo: bottomAnchor),

            outlineEmptyLabel.centerXAnchor.constraint(equalTo: outlineScrollView.centerXAnchor),
            outlineEmptyLabel.centerYAnchor.constraint(equalTo: outlineScrollView.centerYAnchor),
            outlineEmptyLabel.leadingAnchor.constraint(greaterThanOrEqualTo: leadingAnchor, constant: 16),
            outlineEmptyLabel.trailingAnchor.constraint(lessThanOrEqualTo: trailingAnchor, constant: -16),

            searchScrollView.topAnchor.constraint(equalTo: headerBar.bottomAnchor),
            searchScrollView.leadingAnchor.constraint(equalTo: leadingAnchor),
            searchScrollView.trailingAnchor.constraint(equalTo: trailingAnchor),
            searchScrollView.bottomAnchor.constraint(equalTo: bottomAnchor),

            searchEmptyLabel.centerXAnchor.constraint(equalTo: searchScrollView.centerXAnchor),
            searchEmptyLabel.centerYAnchor.constraint(equalTo: searchScrollView.centerYAnchor),
            searchEmptyLabel.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 18),
            searchEmptyLabel.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -18),
        ])
    }

    @objc private func segmentChanged() {
        let tab = SidebarTab(rawValue: segmentedControl.selectedSegment) ?? .thumbnails
        selectTab(tab, notify: true)
    }

    func selectTab(_ tab: SidebarTab, notify: Bool = false) {
        activeTab = tab
        segmentedControl.selectedSegment = tab.rawValue
        updateTabVisibility()
        if notify {
            onTabChanged?(tab)
        }
    }

    private func updateTabVisibility() {
        thumbScrollView.isHidden = activeTab != .thumbnails
        outlineScrollView.isHidden = activeTab != .outline
        outlineEmptyLabel.isHidden = activeTab != .outline || !outlineItems.isEmpty
        searchScrollView.isHidden = activeTab != .search
        searchEmptyLabel.isHidden = activeTab != .search || !searchMatches.isEmpty
    }

    // MARK: - Data Updates

    func resetDocument(pageCount: Int) {
        self.pageCount = pageCount
        self.visiblePages = pageCount > 0 ? [1] : []
        self.currentPage = 1
        self.thumbnails.removeAll()
        self.outlineItems.removeAll()
        self.searchMatches.removeAll()
        self.searchQuery = ""
        self.activeSearchPage = nil
        searchEmptyLabel.stringValue = "Pulsa ⌘F para buscar en el documento"
        thumbTableView.reloadData()
        outlineTableView.reloadData()
        searchTableView.reloadData()
        updateTabVisibility()
    }

    func setThumbnail(_ image: NSImage, for page: Int) {
        thumbnails[page] = image
        let row = page - 1
        if row >= 0 && row < pageCount {
            thumbTableView.reloadData(forRowIndexes: IndexSet(integer: row), columnIndexes: IndexSet(integer: 0))
        }
    }

    func setCurrentPages(primary: Int, visible: Set<Int>) {
        let prevVisible = visiblePages
        currentPage = primary
        visiblePages = visible

        if pageCount > 0 {
            let changedPages = prevVisible.union(visible)
            var rows = IndexSet()
            for p in changedPages where p >= 1 && p <= pageCount {
                rows.insert(p - 1)
            }
            if !rows.isEmpty {
                thumbTableView.reloadData(forRowIndexes: rows, columnIndexes: IndexSet(integer: 0))
            }
            if activeTab == .thumbnails && primary >= 1 && primary <= pageCount {
                thumbTableView.scrollRowToVisible(primary - 1)
            }
        }
        if !outlineItems.isEmpty {
            outlineTableView.reloadData()
            if activeTab == .outline, let activeIdx = activeOutlineRowIndex() {
                outlineTableView.scrollRowToVisible(activeIdx)
            }
        }
    }

    func setOutline(_ items: [OutlineItem]) {
        outlineItems = items
        outlineTableView.reloadData()
        updateTabVisibility()
    }

    func setSearchResults(query: String, matches: [SearchPageMatch], activePage: Int?, isSearching: Bool = false) {
        searchQuery = query
        searchMatches = matches
        activeSearchPage = activePage
        let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            searchEmptyLabel.stringValue = "Pulsa ⌘F para buscar en el documento"
        } else if isSearching {
            searchEmptyLabel.stringValue = "Buscando «\(trimmed)»…"
        } else if matches.isEmpty {
            searchEmptyLabel.stringValue = "Sin coincidencias para «\(trimmed)»"
        }
        searchTableView.reloadData()
        updateTabVisibility()
    }

    func setActiveSearchPage(_ page: Int?) {
        activeSearchPage = page
        searchTableView.reloadData()
        if let p = page, let idx = searchMatches.firstIndex(where: { $0.page == p }), activeTab == .search {
            searchTableView.scrollRowToVisible(idx)
        }
    }

    func reloadThumbnails() {
        thumbTableView.reloadData()
        if currentPage >= 1 && currentPage <= pageCount {
            thumbTableView.scrollRowToVisible(currentPage - 1)
        }
    }

    private func activeOutlineRowIndex() -> Int? {
        var best: Int?
        for (idx, item) in outlineItems.enumerated() {
            if let p = item.page, p <= currentPage {
                best = idx
            }
        }
        return best
    }

    // MARK: - NSTableViewDataSource / NSTableViewDelegate

    func numberOfRows(in tableView: NSTableView) -> Int {
        if tableView === thumbTableView { return pageCount }
        if tableView === outlineTableView { return outlineItems.count }
        if tableView === searchTableView { return searchMatches.count }
        return 0
    }

    func tableView(_ tableView: NSTableView, viewFor tableColumn: NSTableColumn?, row: Int) -> NSView? {
        if tableView === thumbTableView {
            let id = NSUserInterfaceItemIdentifier("ThumbCell")
            let cell = (tableView.makeView(withIdentifier: id, owner: self) as? ThumbnailRowView) ?? {
                let v = ThumbnailRowView(frame: .zero)
                v.identifier = id
                return v
            }()
            let page = row + 1
            cell.configure(page: page, image: thumbnails[page], selected: visiblePages.contains(page))
            if thumbnails[page] == nil {
                onRequestThumbnail?(page)
            }
            return cell
        }

        if tableView === outlineTableView {
            let id = NSUserInterfaceItemIdentifier("OutlineCell")
            let cell = (tableView.makeView(withIdentifier: id, owner: self) as? OutlineRowView) ?? {
                let v = OutlineRowView(frame: .zero)
                v.identifier = id
                return v
            }()
            let item = outlineItems[row]
            let isActive = activeOutlineRowIndex() == row
            cell.configure(item: item, isActive: isActive)
            return cell
        }

        if tableView === searchTableView {
            let id = NSUserInterfaceItemIdentifier("SearchCell")
            let cell = (tableView.makeView(withIdentifier: id, owner: self) as? SearchResultRowView) ?? {
                let v = SearchResultRowView(frame: .zero)
                v.identifier = id
                return v
            }()
            let match = searchMatches[row]
            cell.configure(match: match, query: searchQuery, isActive: match.page == activeSearchPage)
            return cell
        }

        return nil
    }

    func tableViewSelectionDidChange(_ notification: Notification) {
        guard let tv = notification.object as? NSTableView else { return }
        let row = tv.selectedRow
        guard row >= 0 else { return }

        if tv === thumbTableView && row < pageCount {
            onSelectPageFromThumb?(row + 1)
            tv.deselectAll(nil)
        } else if tv === outlineTableView && row < outlineItems.count {
            if let page = outlineItems[row].page {
                onSelectPageFromOutline?(page)
            }
            tv.deselectAll(nil)
        } else if tv === searchTableView && row < searchMatches.count {
            onSelectSearchResult?(searchMatches[row].page)
            tv.deselectAll(nil)
        }
    }
}
