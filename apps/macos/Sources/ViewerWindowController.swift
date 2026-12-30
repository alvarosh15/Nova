import AppKit
import CoreGraphics
import Foundation
import UniformTypeIdentifiers

// MARK: - Main Viewer Window Controller

final class ViewerWindowController: NSWindowController, NSWindowDelegate, NSTextFieldDelegate, NSMenuItemValidation {
    private let workerQueue = DispatchQueue(label: "dev.alvarosh15.nova.worker", qos: .userInitiated)
    private let thumbQueue = DispatchQueue(label: "dev.alvarosh15.nova.thumbs", qos: .utility)
    private let searchQueue = DispatchQueue(label: "dev.alvarosh15.nova.search", qos: .userInitiated)

    private let requestLock = NSLock()
    private var latestRequestID: UInt64 = 0
    private var latestSearchID: UInt64 = 0
    private var sessionEpoch: UInt64 = 0

    private var session: NovaSession?
    private var thumbSession: NovaSession?
    private var searchSession: NovaSession?

    private let renderCache = RenderCache(capacity: 24)
    private var thumbnailsInFlight: Set<Int> = []
    private var pageSizesPt: [Int: NSSize] = [:]
    private var lastRawResults: [Int: RenderResult] = [:]

    private(set) var currentURL: URL?
    private var currentPage: Int = 1
    private var pageCount: Int = 0
    private var lastPageSizePt = NSSize(width: 612, height: 792)
    private var lastRenderedPrimaryImage: NSImage?
    private var zoomMode: ZoomMode = .fitWindow
    private var zoomScale: CGFloat = 1.0
    private var rotationDegrees: Int = 0
    private var layoutMode: PageLayoutMode = .singlePage
    private var readingAppearance: ReadingAppearance = .original
    private var lastWarnings: [String] = []
    private var sidebarVisible: Bool = false

    // Navigation history (⌘[ / ⌘])
    private var backStack: [Int] = []
    private var forwardStack: [Int] = []

    // Live Search state
    private var searchBarVisible: Bool = false
    private var searchQuery: String = ""
    private var searchMatches: [SearchPageMatch] = []
    private var pageHighlightsCache: [Int: [PageSearchHighlight]] = [:]
    private var activeMatchPage: Int?
    private var activeMatchIndexOnPage: Int = 0
    private var pendingScrollToActiveMatch: Bool = false
    private var searchDebounceWork: DispatchWorkItem?

    private var magnifyDebounceWork: DispatchWorkItem?
    private var resizeDebounceWork: DispatchWorkItem?
    private let quickLookMode: Bool

    var onWindowClosed: ((ViewerWindowController) -> Void)?
    var onOpenAdditionalURLs: (([URL]) -> Void)?

    // UI elements
    private let splitView = NSSplitView()
    private let sidebarView = SidebarContainerView()
    private let contentContainer = NSView()
    private let scrollView = NSScrollView()
    private let canvasView = PageCanvasView()
    private let welcomeView = WelcomeView()
    private let searchBar = SearchBarView()
    private var searchBarHeightConstraint: NSLayoutConstraint!

    private let statusLabel = NSTextField(labelWithString: "Sin documento abierto — arrastra un PDF o pulsa ⌘O")
    private let warningsButton = NSButton(title: "", target: nil, action: nil)

    // Top toolbar controls
    private let sidebarButton = NSButton(title: "☰", target: nil, action: nil)
    private let backButton = NSButton(title: "‹", target: nil, action: nil)
    private let forwardButton = NSButton(title: "›", target: nil, action: nil)
    private let openButton = NSButton(title: "Abrir…", target: nil, action: nil)
    private let rotateLeftButton = NSButton(title: "↺", target: nil, action: nil)
    private let rotateRightButton = NSButton(title: "↻", target: nil, action: nil)

    private let prevButton = NSButton(title: "◀", target: nil, action: nil)
    private let pageField = NSTextField()
    private let pageTotalLabel = NSTextField(labelWithString: "/ 0")
    private let nextButton = NSButton(title: "▶", target: nil, action: nil)
    private let spinner = NSProgressIndicator()

    private let layoutSegment = NSSegmentedControl(labels: ["1 pág", "2 pág"], trackingMode: .selectOne, target: nil, action: nil)
    private let appearancePopup = NSPopUpButton(frame: .zero, pullsDown: false)
    private let searchToggleButton = NSButton(title: "Buscar", target: nil, action: nil)

    private let zoomOutButton = NSButton(title: "−", target: nil, action: nil)
    private let zoomLabel = NSTextField(labelWithString: "—")
    private let zoomInButton = NSButton(title: "+", target: nil, action: nil)
    private let zoomFitButton = NSButton(title: "Ajustar", target: nil, action: nil)

    init(quickLookMode: Bool = false) {
        self.quickLookMode = quickLookMode
        let rect = quickLookMode
            ? NSRect(x: 0, y: 0, width: 960, height: 860)
            : NSRect(x: 0, y: 0, width: 1240, height: 860)
        let style: NSWindow.StyleMask = [.titled, .closable, .miniaturizable, .resizable]
        let win = NSWindow(contentRect: rect, styleMask: style, backing: .buffered, defer: false)
        win.title = quickLookMode ? "Nova — Vista Rápida (Espacio/Esc para cerrar)" : "Nova"
        win.minSize = NSSize(width: 820, height: 500)
        win.center()
        win.appearance = NSAppearance(named: .darkAqua)
        win.tabbingMode = quickLookMode ? .disallowed : .preferred
        win.tabbingIdentifier = quickLookMode ? "" : "dev.alvarosh15.nova.document"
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
        sidebarButton.toolTip = "Mostrar/ocultar barra lateral (⌘⌥1)"
        sidebarButton.target = self
        sidebarButton.action = #selector(toggleSidebar)
        sidebarButton.isEnabled = false
        sidebarButton.translatesAutoresizingMaskIntoConstraints = false

        backButton.bezelStyle = .rounded
        backButton.toolTip = "Atrás en el historial (⌘[)"
        backButton.target = self
        backButton.action = #selector(historyBack)
        backButton.isEnabled = false
        backButton.translatesAutoresizingMaskIntoConstraints = false

        forwardButton.bezelStyle = .rounded
        forwardButton.toolTip = "Adelante en el historial (⌘])"
        forwardButton.target = self
        forwardButton.action = #selector(historyForward)
        forwardButton.isEnabled = false
        forwardButton.translatesAutoresizingMaskIntoConstraints = false

        openButton.bezelStyle = .rounded
        openButton.toolTip = "Abrir PDF (⌘O)"
        openButton.target = self
        openButton.action = #selector(openDocumentDialog)
        openButton.translatesAutoresizingMaskIntoConstraints = false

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

        prevButton.bezelStyle = .rounded
        prevButton.toolTip = "Página anterior (←)"
        prevButton.target = self
        prevButton.action = #selector(prevPage)
        prevButton.isEnabled = false
        prevButton.translatesAutoresizingMaskIntoConstraints = false

        nextButton.bezelStyle = .rounded
        nextButton.toolTip = "Página siguiente (→)"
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

        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false
        spinner.translatesAutoresizingMaskIntoConstraints = false

        layoutSegment.segmentStyle = .rounded
        layoutSegment.controlSize = .small
        layoutSegment.selectedSegment = 0
        layoutSegment.toolTip = "Una página (⌘1) / Dos páginas (⌘2)"
        layoutSegment.target = self
        layoutSegment.action = #selector(layoutSegmentChanged)
        layoutSegment.isEnabled = false
        layoutSegment.translatesAutoresizingMaskIntoConstraints = false

        appearancePopup.controlSize = .small
        appearancePopup.bezelStyle = .rounded
        appearancePopup.toolTip = "Apariencia de lectura"
        for mode in ReadingAppearance.allCases {
            appearancePopup.addItem(withTitle: mode.title)
            appearancePopup.lastItem?.tag = mode.rawValue
        }
        appearancePopup.selectItem(at: 0)
        appearancePopup.target = self
        appearancePopup.action = #selector(appearancePopupChanged)
        appearancePopup.isEnabled = false
        appearancePopup.translatesAutoresizingMaskIntoConstraints = false

        searchToggleButton.bezelStyle = .rounded
        searchToggleButton.controlSize = .small
        searchToggleButton.toolTip = "Buscar en el documento (⌘F)"
        searchToggleButton.target = self
        searchToggleButton.action = #selector(toggleSearchBar)
        searchToggleButton.isEnabled = false
        searchToggleButton.translatesAutoresizingMaskIntoConstraints = false

        zoomOutButton.bezelStyle = .rounded
        zoomOutButton.toolTip = "Alejar (⌘−)"
        zoomOutButton.target = self
        zoomOutButton.action = #selector(zoomOut)
        zoomOutButton.isEnabled = false
        zoomOutButton.translatesAutoresizingMaskIntoConstraints = false

        zoomInButton.bezelStyle = .rounded
        zoomInButton.toolTip = "Acercar (⌘+)"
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

        zoomLabel.font = .monospacedDigitSystemFont(ofSize: 12, weight: .medium)
        zoomLabel.alignment = .center
        zoomLabel.textColor = .labelColor
        zoomLabel.translatesAutoresizingMaskIntoConstraints = false

        for v in [sidebarButton, backButton, forwardButton, openButton, rotateLeftButton, rotateRightButton,
                  prevButton, pageField, pageTotalLabel, nextButton, spinner,
                  layoutSegment, appearancePopup, searchToggleButton,
                  zoomOutButton, zoomLabel, zoomInButton, zoomFitButton] {
            topBar.addSubview(v)
        }

        // Search bar (slides below toolbar)
        searchBar.translatesAutoresizingMaskIntoConstraints = false
        searchBar.isHidden = true
        searchBar.onQueryChanged = { [weak self] q in self?.handleSearchQueryTyped(q) }
        searchBar.onNextMatch = { [weak self] in self?.searchNext() }
        searchBar.onPreviousMatch = { [weak self] in self?.searchPrevious() }
        searchBar.onClose = { [weak self] in self?.closeSearchBar() }
        searchBar.onOpenSidebarResults = { [weak self] in self?.showSidebarTab(.search) }

        // Sidebar (Thumbnails | Outline | Search)
        sidebarView.onSelectPageFromThumb = { [weak self] page in
            self?.jumpToPage(page, recordHistory: true)
            self?.window?.makeFirstResponder(self?.canvasView)
        }
        sidebarView.onSelectPageFromOutline = { [weak self] page in
            self?.jumpToPage(page, recordHistory: true)
            self?.window?.makeFirstResponder(self?.canvasView)
        }
        sidebarView.onSelectSearchResult = { [weak self] page in
            self?.jumpToSearchMatchPage(page)
            self?.window?.makeFirstResponder(self?.canvasView)
        }
        sidebarView.onRequestThumbnail = { [weak self] page in
            self?.requestThumbnail(for: page)
        }

        // Main ScrollView + Canvas
        scrollView.hasVerticalScroller = true
        scrollView.hasHorizontalScroller = true
        scrollView.backgroundColor = readingAppearance.canvasBackgroundColor
        scrollView.documentView = canvasView
        scrollView.translatesAutoresizingMaskIntoConstraints = false

        canvasView.onDropPDFs = { [weak self] urls in self?.handleDroppedURLs(urls) }
        canvasView.onZoomMagnify = { [weak self] factor, phase, pt in
            self?.applyMagnify(factor: factor, phase: phase, windowPoint: pt)
        }
        canvasView.onNavigate = { [weak self] delta in self?.navigate(delta: delta) }
        canvasView.onDismissQuickLook = { [weak self] in self?.window?.performClose(nil) }
        canvasView.onEscapePressed = { [weak self] in
            if self?.searchBarVisible == true {
                self?.closeSearchBar()
            }
        }
        canvasView.onActivateLink = { [weak self] link in self?.handleLinkActivation(link) }
        canvasView.onSearchSelectedText = { [weak self] text in self?.startSearch(with: text) }
        canvasView.canGoBackProvider = { [weak self] in !(self?.backStack.isEmpty ?? true) }
        canvasView.canGoForwardProvider = { [weak self] in !(self?.forwardStack.isEmpty ?? true) }
        canvasView.layoutModeProvider = { [weak self] in self?.layoutMode ?? .singlePage }
        canvasView.appearanceProvider = { [weak self] in self?.readingAppearance ?? .original }
        canvasView.onContextAction = { [weak self] action in
            guard let self else { return }
            switch action {
            case .prevPage: self.prevPage()
            case .nextPage: self.nextPage()
            case .historyBack: self.historyBack()
            case .historyForward: self.historyForward()
            case .setLayout(let mode): self.setLayoutMode(mode)
            case .setAppearance(let mode): self.setReadingAppearance(mode)
            case .exportPNG: self.exportPageAsPNG()
            case .printDoc: self.printDocument()
            }
        }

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
        splitView.addArrangedSubview(sidebarView)
        splitView.addArrangedSubview(contentContainer)
        sidebarView.isHidden = true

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
        root.addSubview(searchBar)
        root.addSubview(splitView)
        root.addSubview(bottomBar)

        searchBarHeightConstraint = searchBar.heightAnchor.constraint(equalToConstant: 0)
        let pageFieldCenterX = pageField.centerXAnchor.constraint(equalTo: topBar.centerXAnchor, constant: -52)
        pageFieldCenterX.priority = .defaultHigh

        NSLayoutConstraint.activate([
            topBar.topAnchor.constraint(equalTo: root.topAnchor),
            topBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            topBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            topBar.heightAnchor.constraint(equalToConstant: 44),

            // Left controls
            sidebarButton.leadingAnchor.constraint(equalTo: topBar.leadingAnchor, constant: 10),
            sidebarButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            backButton.leadingAnchor.constraint(equalTo: sidebarButton.trailingAnchor, constant: 6),
            backButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            forwardButton.leadingAnchor.constraint(equalTo: backButton.trailingAnchor, constant: 2),
            forwardButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            openButton.leadingAnchor.constraint(equalTo: forwardButton.trailingAnchor, constant: 8),
            openButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            rotateLeftButton.leadingAnchor.constraint(equalTo: openButton.trailingAnchor, constant: 6),
            rotateLeftButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            rotateRightButton.leadingAnchor.constraint(equalTo: rotateLeftButton.trailingAnchor, constant: 2),
            rotateRightButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            // Center navigation
            prevButton.leadingAnchor.constraint(greaterThanOrEqualTo: rotateRightButton.trailingAnchor, constant: 10),
            prevButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            pageField.leadingAnchor.constraint(equalTo: prevButton.trailingAnchor, constant: 4),
            pageField.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            pageField.widthAnchor.constraint(equalToConstant: 54),
            pageFieldCenterX,

            pageTotalLabel.leadingAnchor.constraint(equalTo: pageField.trailingAnchor, constant: 5),
            pageTotalLabel.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            nextButton.leadingAnchor.constraint(equalTo: pageTotalLabel.trailingAnchor, constant: 6),
            nextButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            spinner.leadingAnchor.constraint(equalTo: nextButton.trailingAnchor, constant: 6),
            spinner.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            // Right controls
            zoomFitButton.trailingAnchor.constraint(equalTo: topBar.trailingAnchor, constant: -10),
            zoomFitButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            zoomInButton.trailingAnchor.constraint(equalTo: zoomFitButton.leadingAnchor, constant: -6),
            zoomInButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            zoomLabel.trailingAnchor.constraint(equalTo: zoomInButton.leadingAnchor, constant: -4),
            zoomLabel.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            zoomLabel.widthAnchor.constraint(equalToConstant: 46),

            zoomOutButton.trailingAnchor.constraint(equalTo: zoomLabel.leadingAnchor, constant: -4),
            zoomOutButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            searchToggleButton.trailingAnchor.constraint(equalTo: zoomOutButton.leadingAnchor, constant: -8),
            searchToggleButton.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            appearancePopup.trailingAnchor.constraint(equalTo: searchToggleButton.leadingAnchor, constant: -6),
            appearancePopup.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),

            layoutSegment.trailingAnchor.constraint(equalTo: appearancePopup.leadingAnchor, constant: -6),
            layoutSegment.centerYAnchor.constraint(equalTo: topBar.centerYAnchor),
            layoutSegment.leadingAnchor.constraint(greaterThanOrEqualTo: spinner.trailingAnchor, constant: 8),

            // Search bar
            searchBar.topAnchor.constraint(equalTo: topBar.bottomAnchor),
            searchBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            searchBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            searchBarHeightConstraint,

            // Bottom HUD bar
            bottomBar.bottomAnchor.constraint(equalTo: root.bottomAnchor),
            bottomBar.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            bottomBar.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            bottomBar.heightAnchor.constraint(equalToConstant: 28),

            statusLabel.leadingAnchor.constraint(equalTo: bottomBar.leadingAnchor, constant: 12),
            statusLabel.centerYAnchor.constraint(equalTo: bottomBar.centerYAnchor),
            statusLabel.trailingAnchor.constraint(lessThanOrEqualTo: warningsButton.leadingAnchor, constant: -10),

            warningsButton.trailingAnchor.constraint(equalTo: bottomBar.trailingAnchor, constant: -12),
            warningsButton.centerYAnchor.constraint(equalTo: bottomBar.centerYAnchor),

            // SplitView
            splitView.topAnchor.constraint(equalTo: searchBar.bottomAnchor),
            splitView.leadingAnchor.constraint(equalTo: root.leadingAnchor),
            splitView.trailingAnchor.constraint(equalTo: root.trailingAnchor),
            splitView.bottomAnchor.constraint(equalTo: bottomBar.topAnchor),
        ])
    }

    // MARK: - Opening Documents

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
        let oldSearch = self.searchSession
        self.session = nil
        self.thumbSession = nil
        self.searchSession = nil
        self.renderCache.clear()
        self.thumbnailsInFlight.removeAll()
        self.pageSizesPt.removeAll()
        self.lastRawResults.removeAll()
        self.lastRenderedPrimaryImage = nil
        self.rotationDegrees = 0
        self.backStack.removeAll()
        self.forwardStack.removeAll()
        self.resetSearchState(keepBarOpen: false)

        thumbQueue.async { oldThumb?.close() }
        searchQueue.async { oldSearch?.close() }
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
                        ? "\(url.lastPathComponent) — Nova Vista Rápida (Espacio/Esc)"
                        : "\(url.lastPathComponent) — Nova"
                    self.window?.representedURL = url
                    self.sidebarView.resetDocument(pageCount: self.pageCount)

                    if !self.quickLookMode && self.pageCount > 1 && self.pageCount <= 500 && !self.sidebarVisible {
                        self.setSidebarVisible(true)
                    } else if self.pageCount <= 1 && self.sidebarVisible {
                        self.setSidebarVisible(false)
                    }

                    self.updateControls()
                    self.window?.makeFirstResponder(self.canvasView)
                    self.scheduleRender()

                    // Load Outline (TOC) once asynchronously
                    newSession.fetchOutline { [weak self] items in
                        guard let self, self.sessionEpoch == epoch else { return }
                        self.sidebarView.setOutline(items)
                    }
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

    // MARK: - Sidebar (Thumbnails | Outline | Search)

    @objc func toggleSidebar() {
        setSidebarVisible(!sidebarVisible)
    }

    @objc func showThumbnailsSidebar() { showSidebarTab(.thumbnails) }
    @objc func showOutlineSidebar() { showSidebarTab(.outline) }
    @objc func showSearchSidebar() { showSidebarTab(.search) }

    func showSidebarTab(_ tab: SidebarTab) {
        if !sidebarVisible {
            setSidebarVisible(true)
        }
        sidebarView.selectTab(tab)
    }

    private func setSidebarVisible(_ visible: Bool) {
        sidebarVisible = visible
        sidebarView.isHidden = !visible
        if visible {
            splitView.setPosition(232, ofDividerAt: 0)
            sidebarView.reloadThumbnails()
            sidebarView.setCurrentPages(primary: currentPage, visible: Set(visiblePageNumbers()))
        }
        if zoomMode != .custom && session != nil {
            scheduleRender()
        } else {
            canvasView.layoutPages()
        }
    }

    private func requestThumbnail(for page: Int) {
        guard sidebarVisible, let url = currentURL, page >= 1, page <= pageCount else { return }
        if thumbnailsInFlight.contains(page) { return }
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
                self.sidebarView.setThumbnail(res.image, for: page)
            }
        }
    }

    // MARK: - Page Spread Calculation & Rendering

    private func visiblePageNumbers() -> [Int] {
        guard pageCount > 0 else { return [] }
        let p = max(1, min(pageCount, currentPage))
        if layoutMode == .twoPageSpread && pageCount > 1 {
            let left = ((p - 1) / 2) * 2 + 1
            let right = left + 1
            return right <= pageCount ? [left, right] : [left]
        }
        return [p]
    }

    private func effectiveSizePt(for page: Int) -> NSSize {
        let base = pageSizesPt[page] ?? lastPageSizePt
        let rot = ((rotationDegrees % 360) + 360) % 360
        if rot == 90 || rot == 270 {
            return NSSize(width: base.height, height: base.width)
        }
        return base
    }

    private func computeDisplaySizesAndSidePx(for pages: [Int]) -> ([NSSize], Int) {
        let avail = scrollView.contentView.bounds.size
        let pad: CGFloat = 56
        let gutter: CGFloat = pages.count > 1 ? 18 : 0
        let effSizes = pages.map { effectiveSizePt(for: $0) }
        let totalPtW = max(1, effSizes.reduce(0) { $0 + $1.width })
        let maxPtH = max(1, effSizes.map { $0.height }.max() ?? 792)

        let scale: CGFloat
        switch zoomMode {
        case .fitWindow:
            let sx = max(100, avail.width - pad - gutter) / totalPtW
            let sy = max(100, avail.height - pad) / maxPtH
            scale = max(0.1, min(sx, sy))
            zoomScale = scale
        case .fitWidth:
            scale = max(0.1, max(100, avail.width - pad - gutter) / totalPtW)
            zoomScale = scale
        case .custom:
            scale = zoomScale
        }

        let displaySizes = effSizes.map { NSSize(width: floor($0.width * scale), height: floor($0.height * scale)) }
        let backingScale = window?.backingScaleFactor ?? 2.0
        let maxDisplaySide = displaySizes.map { max($0.width, $0.height) }.max() ?? 800
        let rawSide = max(128, min(6000, Int(ceil(maxDisplaySide * backingScale))))
        let sidePx = renderCache.bucket(for: rawSide)
        return (displaySizes, sidePx)
    }

    private func presentPages(
        _ results: [RenderResult],
        fromCache: Bool,
        activeSession: NovaSession,
        preserveSelection: Bool = false
    ) {
        spinner.stopAnimation(nil)
        guard !results.isEmpty else { return }

        for res in results {
            let sz = NSSize(width: res.widthPt, height: res.heightPt)
            pageSizesPt[res.page] = sz
            lastRawResults[res.page] = res
        }
        if let primary = results.first(where: { $0.page == currentPage }) ?? results.first {
            lastPageSizePt = NSSize(width: primary.widthPt, height: primary.heightPt)
        }

        let pages = results.map { $0.page }
        let (displaySizes, _) = computeDisplaySizesAndSidePx(for: pages)

        var displayItems: [PageDisplayItem] = []
        for (idx, res) in results.enumerated() {
            let rotated = rotateImage(res.image, degrees: rotationDegrees)
            let themed = applyReadingAppearance(rotated, mode: readingAppearance)
            if idx == 0 || res.page == currentPage {
                lastRenderedPrimaryImage = themed
            }
            let cachedSpans = activeSession.cachedText(for: res.page) ?? []
            let cachedLinks = activeSession.cachedLinks(for: res.page) ?? []
            let highlights = computeHighlightsIfNeeded(for: res.page, spans: cachedSpans)
            let activeIdx = (res.page == activeMatchPage && !highlights.isEmpty)
                ? min(activeMatchIndexOnPage, highlights.count - 1)
                : nil

            displayItems.append(PageDisplayItem(
                page: res.page,
                image: themed,
                displaySize: displaySizes[idx],
                spans: cachedSpans,
                links: cachedLinks,
                highlights: highlights,
                activeHighlightIndex: activeIdx
            ))
        }

        canvasView.updatePages(displayItems, rotationDegrees: rotationDegrees, preserveSelection: preserveSelection)
        updateZoomLabel()
        sidebarView.setCurrentPages(primary: currentPage, visible: Set(pages))

        // Scroll to active highlight if we just jumped to a search match
        if pendingScrollToActiveMatch,
           let targetPage = activeMatchPage,
           let hls = pageHighlightsCache[targetPage], !hls.isEmpty {
            let idx = max(0, min(hls.count - 1, activeMatchIndexOnPage))
            pendingScrollToActiveMatch = false
            canvasView.scrollToHighlight(hls[idx])
        }

        // Update telemetry HUD
        let openMs = activeSession.info.openSeconds * 1000.0
        let totalRenderMs = results.reduce(0.0) { $0 + $1.seconds } * 1000.0
        let openStr = openMs < 10 ? String(format: "%.2f ms", openMs) : String(format: "%.1f ms", openMs)
        let renderStr = totalRenderMs < 10 ? String(format: "%.2f ms", totalRenderMs) : String(format: "%.1f ms", totalRenderMs)
        let cacheTag = fromCache ? " (caché)" : ""
        let pageLabel = pages.count == 2 ? "Págs \(pages[0])–\(pages[1])/\(pageCount)" : "Pág \(pages[0])/\(pageCount)"
        let primary = results[0]
        statusLabel.stringValue =
            "Abrir: \(openStr)  ·  \(pageLabel): \(renderStr)\(cacheTag)  ·  \(primary.widthPx)×\(primary.heightPx) px  ·  \(Int(round(primary.widthPt)))×\(Int(round(primary.heightPt))) pt  ·  \(activeSession.info.engineName) \(activeSession.info.engineVersion)"

        let warns = results.flatMap { $0.warnings }
        lastWarnings = warns
        if warns.isEmpty {
            warningsButton.isHidden = true
        } else {
            warningsButton.title = "⚠ \(warns.count) aviso\(warns.count == 1 ? "" : "s")"
            warningsButton.isHidden = false
        }

        // Fetch text spans & links asynchronously for each visible page
        let epoch = sessionEpoch
        for page in pages {
            activeSession.fetchText(page: page) { [weak self] spans in
                guard let self, self.sessionEpoch == epoch else { return }
                let hls = self.computeHighlightsIfNeeded(for: page, spans: spans)
                let activeIdx: Int? = (page == self.activeMatchPage && !hls.isEmpty)
                    ? max(0, min(hls.count - 1, self.activeMatchIndexOnPage))
                    : nil
                self.canvasView.updateMetadata(
                    for: page,
                    spans: spans,
                    highlights: hls,
                    activeHighlightIndex: .some(activeIdx)
                )
                if self.pendingScrollToActiveMatch, page == self.activeMatchPage, !hls.isEmpty {
                    let clamped = max(0, min(hls.count - 1, self.activeMatchIndexOnPage))
                    self.pendingScrollToActiveMatch = false
                    self.canvasView.scrollToHighlight(hls[clamped])
                }
            }
            activeSession.fetchLinks(page: page) { [weak self] links in
                guard let self, self.sessionEpoch == epoch else { return }
                self.canvasView.updateMetadata(for: page, links: links)
            }
        }
    }

    private func scheduleRender() {
        guard let activeSession = session, pageCount > 0 else { return }
        currentPage = max(1, min(pageCount, currentPage))
        let pages = visiblePageNumbers()
        updateControls()

        let (_, sidePx) = computeDisplaySizesAndSidePx(for: pages)

        let cachedResults = pages.compactMap { renderCache.get(page: $0, sidePx: sidePx) }
        if cachedResults.count == pages.count {
            presentPages(cachedResults, fromCache: true, activeSession: activeSession)
            schedulePrefetch(around: pages, sidePx: sidePx, activeSession: activeSession)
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
                var rendered: [RenderResult] = []
                for page in pages {
                    if let hit = self.renderCache.get(page: page, sidePx: sidePx) {
                        rendered.append(hit)
                    } else {
                        let res = try activeSession.render(page: page, sidePx: sidePx)
                        self.renderCache.put(res)
                        rendered.append(res)
                    }
                }
                DispatchQueue.main.async {
                    guard self.sessionEpoch == epoch else { return }
                    self.requestLock.lock()
                    let isLatest = reqID == self.latestRequestID
                    self.requestLock.unlock()
                    guard isLatest else { return }

                    self.presentPages(rendered, fromCache: false, activeSession: activeSession)
                    self.schedulePrefetch(around: pages, sidePx: sidePx, activeSession: activeSession)
                }
            } catch {
                DispatchQueue.main.async {
                    guard self.sessionEpoch == epoch else { return }
                    self.spinner.stopAnimation(nil)
                    self.statusLabel.stringValue = "Error en pág \(self.currentPage): \(error.localizedDescription)"
                }
            }
        }
    }

    private func schedulePrefetch(around pages: [Int], sidePx: Int, activeSession: NovaSession) {
        guard let first = pages.first, let last = pages.last else { return }
        var candidates: [Int] = []
        if layoutMode == .twoPageSpread {
            candidates = [last + 1, last + 2, first - 1, first - 2]
        } else {
            candidates = [last + 1, first - 1]
        }
        let neighbors = candidates.filter { $0 >= 1 && $0 <= pageCount }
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

    private func rePresentWithCurrentAppearance() {
        guard let activeSession = session else { return }
        let pages = visiblePageNumbers()
        let raw = pages.compactMap { lastRawResults[$0] }
        if raw.count == pages.count {
            presentPages(raw, fromCache: true, activeSession: activeSession, preserveSelection: true)
        } else {
            scheduleRender()
        }
    }

    // MARK: - Live Search (⌘F, ⌘G, ⇧⌘G, Esc)

    @objc func openSearchBar() {
        guard session != nil else { return }
        if !searchBarVisible {
            setSearchBarVisible(true)
        }
        let sel = canvasView.selectedText().trimmingCharacters(in: .whitespacesAndNewlines)
        if !sel.isEmpty && sel.count <= 80 && !sel.contains("\n") {
            searchBar.setQueryText(sel)
            runSearchNow(sel)
        }
        searchBar.focusField()
    }

    @objc func toggleSearchBar() {
        guard session != nil else { return }
        if searchBarVisible {
            closeSearchBar()
        } else {
            openSearchBar()
        }
    }

    func startSearch(with text: String) {
        guard session != nil else { return }
        if !searchBarVisible {
            setSearchBarVisible(true)
        }
        searchBar.setQueryText(text)
        runSearchNow(text)
    }

    func closeSearchBar() {
        resetSearchState(keepBarOpen: false)
        window?.makeFirstResponder(canvasView)
    }

    private func setSearchBarVisible(_ visible: Bool) {
        searchBarVisible = visible
        if visible {
            searchBar.isHidden = false
        }
        NSAnimationContext.runAnimationGroup { ctx in
            ctx.duration = 0.16
            ctx.timingFunction = CAMediaTimingFunction(name: .easeInEaseOut)
            searchBarHeightConstraint.animator().constant = visible ? 38 : 0
        } completionHandler: { [weak self] in
            guard let self else { return }
            if !self.searchBarVisible {
                self.searchBar.isHidden = true
            }
            if self.zoomMode != .custom && self.session != nil {
                self.scheduleRender()
            } else {
                self.canvasView.layoutPages()
            }
        }
    }

    private func resetSearchState(keepBarOpen: Bool) {
        searchDebounceWork?.cancel()
        requestLock.lock()
        latestSearchID &+= 1
        requestLock.unlock()

        searchQuery = ""
        searchMatches.removeAll()
        pageHighlightsCache.removeAll()
        activeMatchPage = nil
        activeMatchIndexOnPage = 0
        pendingScrollToActiveMatch = false
        searchBar.setQueryText("")
        searchBar.updateStatus(activeIndex: nil, totalMatches: 0, isSearching: false)
        sidebarView.setSearchResults(query: "", matches: [], activePage: nil)
        canvasView.updateSearchHighlights(byPage: [:], activePage: nil, activeIndexOnPage: nil)

        if !keepBarOpen && searchBarVisible {
            setSearchBarVisible(false)
        }
    }

    private func handleSearchQueryTyped(_ rawQuery: String) {
        searchDebounceWork?.cancel()
        let trimmed = rawQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            resetSearchState(keepBarOpen: true)
            return
        }
        searchBar.updateStatus(activeIndex: nil, totalMatches: 0, isSearching: true)
        sidebarView.setSearchResults(query: trimmed, matches: [], activePage: nil, isSearching: true)

        let work = DispatchWorkItem { [weak self] in
            self?.runSearchNow(trimmed)
        }
        searchDebounceWork = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.16, execute: work)
    }

    private func runSearchNow(_ rawQuery: String) {
        guard let url = currentURL else { return }
        let query = rawQuery.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else {
            resetSearchState(keepBarOpen: true)
            return
        }

        searchQuery = query
        pageHighlightsCache.removeAll()

        requestLock.lock()
        latestSearchID &+= 1
        let searchID = latestSearchID
        requestLock.unlock()
        let epoch = sessionEpoch

        searchBar.updateStatus(activeIndex: nil, totalMatches: 0, isSearching: true)
        sidebarView.setSearchResults(query: query, matches: [], activePage: nil, isSearching: true)

        searchQueue.async { [weak self] in
            guard let self else { return }
            if self.searchSession == nil {
                self.searchSession = try? NovaSession(pdfURL: url)
            }
            let results = self.searchSession?.search(query: query) ?? []

            DispatchQueue.main.async {
                guard self.sessionEpoch == epoch else { return }
                self.requestLock.lock()
                let isLatest = searchID == self.latestSearchID
                self.requestLock.unlock()
                guard isLatest else { return }

                // Fallback: if older binary returned empty for `search`, check local visible page spans
                var finalMatches = results
                if finalMatches.isEmpty, let activeSess = self.session {
                    for p in self.visiblePageNumbers() {
                        if let spans = activeSess.cachedText(for: p) {
                            let local = PageTextEngine.searchHighlights(query: query, page: p, spans: spans)
                            if !local.isEmpty {
                                finalMatches.append(SearchPageMatch(page: p, count: local.count, snippet: query))
                            }
                        }
                    }
                }

                self.searchMatches = finalMatches
                self.applySearchResultsInitialSelection()
            }
        }
    }

    private func computeHighlightsIfNeeded(for page: Int, spans: [TextSpan]) -> [PageSearchHighlight] {
        guard !searchQuery.isEmpty else { return [] }
        if let cached = pageHighlightsCache[page], (!cached.isEmpty || spans.isEmpty) {
            return cached
        }
        let hls = PageTextEngine.searchHighlights(query: searchQuery, page: page, spans: spans)
        if !spans.isEmpty {
            pageHighlightsCache[page] = hls
        }
        return hls
    }

    private func totalSearchMatchCount() -> Int {
        searchMatches.reduce(0) { $0 + max(1, $1.count) }
    }

    private func globalSearchMatchIndex() -> Int? {
        guard let targetPage = activeMatchPage else { return nil }
        var offset = 0
        for m in searchMatches {
            if m.page == targetPage {
                let count = max(1, effectiveOccurrenceCount(for: m))
                return offset + min(activeMatchIndexOnPage, count - 1) + 1
            }
            offset += max(1, m.count)
        }
        return nil
    }

    private func effectiveOccurrenceCount(for match: SearchPageMatch) -> Int {
        if let hls = pageHighlightsCache[match.page], !hls.isEmpty {
            return hls.count
        }
        return max(1, match.count)
    }

    private func applySearchResultsInitialSelection() {
        guard !searchMatches.isEmpty else {
            activeMatchPage = nil
            activeMatchIndexOnPage = 0
            searchBar.updateStatus(activeIndex: nil, totalMatches: 0, isSearching: false)
            sidebarView.setSearchResults(query: searchQuery, matches: [], activePage: nil)
            canvasView.updateSearchHighlights(byPage: [:], activePage: nil, activeIndexOnPage: nil)
            return
        }

        // Prefer a match on a currently visible page, else first match at or after currentPage, else first match
        let visible = Set(visiblePageNumbers())
        let chosen: SearchPageMatch
        if let visMatch = searchMatches.first(where: { visible.contains($0.page) }) {
            chosen = visMatch
        } else if let ahead = searchMatches.first(where: { $0.page >= currentPage }) {
            chosen = ahead
        } else {
            chosen = searchMatches[0]
        }

        activeMatchPage = chosen.page
        activeMatchIndexOnPage = 0
        pendingScrollToActiveMatch = true

        sidebarView.setSearchResults(query: searchQuery, matches: searchMatches, activePage: chosen.page)
        refreshSearchHighlightsOnCanvas(jumpIfNeeded: true)
    }

    private func jumpToSearchMatchPage(_ page: Int) {
        guard !searchMatches.isEmpty else { return }
        activeMatchPage = page
        activeMatchIndexOnPage = 0
        pendingScrollToActiveMatch = true
        sidebarView.setActiveSearchPage(page)
        refreshSearchHighlightsOnCanvas(jumpIfNeeded: true, recordHistory: true)
    }

    @objc func searchNext() {
        guard session != nil else { return }
        if !searchBarVisible {
            openSearchBar()
            return
        }
        stepSearchMatch(forward: true)
    }

    @objc func searchPrevious() {
        guard session != nil else { return }
        if !searchBarVisible {
            openSearchBar()
            return
        }
        stepSearchMatch(forward: false)
    }

    private func stepSearchMatch(forward: Bool) {
        guard !searchMatches.isEmpty else { return }
        guard let curPage = activeMatchPage,
              let curIdx = searchMatches.firstIndex(where: { $0.page == curPage }) else {
            activeMatchPage = searchMatches[0].page
            activeMatchIndexOnPage = 0
            pendingScrollToActiveMatch = true
            refreshSearchHighlightsOnCanvas(jumpIfNeeded: true)
            return
        }

        let countOnCur = effectiveOccurrenceCount(for: searchMatches[curIdx])
        if forward {
            if activeMatchIndexOnPage + 1 < countOnCur {
                activeMatchIndexOnPage += 1
            } else {
                let nextIdx = (curIdx + 1) % searchMatches.count
                activeMatchPage = searchMatches[nextIdx].page
                activeMatchIndexOnPage = 0
            }
        } else {
            if activeMatchIndexOnPage > 0 {
                activeMatchIndexOnPage -= 1
            } else {
                let prevIdx = (curIdx - 1 + searchMatches.count) % searchMatches.count
                let prevMatch = searchMatches[prevIdx]
                activeMatchPage = prevMatch.page
                activeMatchIndexOnPage = max(0, effectiveOccurrenceCount(for: prevMatch) - 1)
            }
        }

        pendingScrollToActiveMatch = true
        sidebarView.setActiveSearchPage(activeMatchPage)
        refreshSearchHighlightsOnCanvas(jumpIfNeeded: true)
    }

    private func refreshSearchHighlightsOnCanvas(jumpIfNeeded: Bool, recordHistory: Bool = false) {
        let total = totalSearchMatchCount()
        searchBar.updateStatus(activeIndex: globalSearchMatchIndex(), totalMatches: total, isSearching: false)

        if jumpIfNeeded, let target = activeMatchPage, !visiblePageNumbers().contains(target) {
            jumpToPage(target, recordHistory: recordHistory)
            return
        }

        guard let activeSession = session else { return }
        var map: [Int: [PageSearchHighlight]] = [:]
        for p in visiblePageNumbers() {
            let spans = activeSession.cachedText(for: p) ?? []
            map[p] = computeHighlightsIfNeeded(for: p, spans: spans)
        }
        canvasView.updateSearchHighlights(
            byPage: map,
            activePage: activeMatchPage,
            activeIndexOnPage: activeMatchIndexOnPage
        )

        if pendingScrollToActiveMatch,
           let target = activeMatchPage,
           let hls = map[target], !hls.isEmpty {
            let idx = max(0, min(hls.count - 1, activeMatchIndexOnPage))
            pendingScrollToActiveMatch = false
            canvasView.scrollToHighlight(hls[idx])
        }
    }

    // MARK: - Links & Navigation History (⌘[ / ⌘])

    private func handleLinkActivation(_ link: PDFLinkItem) {
        if let targetPage = link.page, targetPage >= 1, targetPage <= pageCount {
            jumpToPage(targetPage, recordHistory: true)
            return
        }
        if let uriStr = link.uri?.trimmingCharacters(in: .whitespacesAndNewlines),
           !uriStr.isEmpty,
           let url = URL(string: uriStr),
           let scheme = url.scheme?.lowercased(),
           ["http", "https", "mailto"].contains(scheme) {
            NSWorkspace.shared.open(url)
        }
    }

    private func jumpToPage(_ target: Int, recordHistory: Bool) {
        guard pageCount > 0 else { return }
        let clamped = max(1, min(pageCount, target))
        guard clamped != currentPage else { return }

        if recordHistory {
            if backStack.last != currentPage {
                backStack.append(currentPage)
                if backStack.count > 100 {
                    backStack.removeFirst()
                }
            }
            forwardStack.removeAll()
        }

        currentPage = clamped
        scheduleRender()
    }

    @objc func historyBack() {
        guard let target = backStack.popLast() else { return }
        forwardStack.append(currentPage)
        currentPage = max(1, min(pageCount, target))
        scheduleRender()
    }

    @objc func historyForward() {
        guard let target = forwardStack.popLast() else { return }
        backStack.append(currentPage)
        currentPage = max(1, min(pageCount, target))
        scheduleRender()
    }

    // MARK: - Controls & Actions

    private func updateControls() {
        let hasDoc = session != nil && pageCount > 0
        let visible = visiblePageNumbers()
        sidebarButton.isEnabled = hasDoc
        backButton.isEnabled = hasDoc && !backStack.isEmpty
        forwardButton.isEnabled = hasDoc && !forwardStack.isEmpty
        prevButton.isEnabled = hasDoc && (visible.first ?? currentPage) > 1
        nextButton.isEnabled = hasDoc && (visible.last ?? currentPage) < pageCount
        pageField.isEnabled = hasDoc
        pageField.stringValue = hasDoc ? "\(currentPage)" : "0"
        pageTotalLabel.stringValue = "/ \(pageCount)"
        rotateLeftButton.isEnabled = hasDoc
        rotateRightButton.isEnabled = hasDoc
        layoutSegment.isEnabled = hasDoc
        layoutSegment.selectedSegment = layoutMode.rawValue
        appearancePopup.isEnabled = hasDoc
        appearancePopup.selectItem(withTag: readingAppearance.rawValue)
        searchToggleButton.isEnabled = hasDoc
        zoomOutButton.isEnabled = hasDoc
        zoomInButton.isEnabled = hasDoc
        zoomFitButton.isEnabled = hasDoc
        updateZoomLabel()
    }

    private func updateZoomLabel() {
        zoomLabel.stringValue = session == nil ? "—" : "\(Int(round(zoomScale * 100)))%"
    }

    @objc func prevPage() { navigate(delta: -1) }
    @objc func nextPage() { navigate(delta: 1) }

    func navigate(delta: Int) {
        guard pageCount > 0 else { return }
        let isBigJump = abs(delta) >= 1000
        let step: Int
        if layoutMode == .twoPageSpread && abs(delta) == 1 {
            step = delta * 2
        } else {
            step = delta
        }
        let target = max(1, min(pageCount, currentPage + step))
        guard target != currentPage else { return }
        jumpToPage(target, recordHistory: isBigJump)
    }

    @objc func focusPageField() {
        guard session != nil else { return }
        window?.makeFirstResponder(pageField)
        pageField.selectText(nil)
    }

    // View Modes (⌘1 Single Page / ⌘2 Two-Page Spread)
    @objc private func layoutSegmentChanged() {
        let mode = PageLayoutMode(rawValue: layoutSegment.selectedSegment) ?? .singlePage
        setLayoutMode(mode)
    }

    @objc func setSinglePageMode() { setLayoutMode(.singlePage) }
    @objc func setTwoPageSpreadMode() { setLayoutMode(.twoPageSpread) }

    func setLayoutMode(_ mode: PageLayoutMode) {
        guard layoutMode != mode else { return }
        layoutMode = mode
        layoutSegment.selectedSegment = mode.rawValue
        if session != nil {
            scheduleRender()
        }
    }

    // Reading Appearance (Original / Sepia / Smart Dark)
    @objc private func appearancePopupChanged() {
        if let tag = appearancePopup.selectedItem?.tag,
           let mode = ReadingAppearance(rawValue: tag) {
            setReadingAppearance(mode)
        }
    }

    @objc func setAppearanceOriginal() { setReadingAppearance(.original) }
    @objc func setAppearanceSepia() { setReadingAppearance(.sepia) }
    @objc func setAppearanceSmartDark() { setReadingAppearance(.smartDark) }

    func setReadingAppearance(_ mode: ReadingAppearance) {
        readingAppearance = mode
        appearancePopup.selectItem(withTag: mode.rawValue)
        canvasView.setAppearance(mode)
        if session != nil {
            rePresentWithCurrentAppearance()
        }
    }

    // Rotation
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

    // Zoom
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

    // Edit Forwarding
    @objc func copy(_ sender: Any?) {
        canvasView.copy(sender)
    }

    override func selectAll(_ sender: Any?) {
        canvasView.selectAll(sender)
    }

    // File Actions: Reveal, Export PNG, Print
    @objc func revealInFinder() {
        guard let url = currentURL else { return }
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    @objc func exportPageAsPNG() {
        guard let img = lastRenderedPrimaryImage,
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

    @objc func printDocument() {
        guard let activeSession = session, pageCount > 0, let win = window else { return }
        let printInfo = (NSPrintInfo.shared.copy() as? NSPrintInfo) ?? NSPrintInfo.shared
        printInfo.topMargin = 18
        printInfo.bottomMargin = 18
        printInfo.leftMargin = 18
        printInfo.rightMargin = 18
        printInfo.isHorizontallyCentered = true
        printInfo.isVerticallyCentered = true

        let printView = NovaPrintView(
            session: activeSession,
            pageCount: pageCount,
            printInfo: printInfo,
            rotationDegrees: rotationDegrees
        )
        let op = NSPrintOperation(view: printView, printInfo: printInfo)
        op.showsPrintPanel = true
        op.showsProgressPanel = true
        op.jobTitle = currentURL?.lastPathComponent ?? "Documento Nova"
        op.runModal(for: win, delegate: nil, didRun: nil, contextInfo: nil)
    }

    // Trackpad Pinch-to-Zoom anchored around cursor
    private func applyMagnify(factor: CGFloat, phase: NSEvent.Phase, windowPoint: NSPoint) {
        guard session != nil else { return }
        zoomMode = .custom
        zoomScale = max(0.2, min(6.0, zoomScale * factor))
        let pages = visiblePageNumbers()
        let (previewSizes, _) = computeDisplaySizesAndSidePx(for: pages)
        canvasView.previewScale(displaySizes: previewSizes, anchorWindowPoint: windowPoint)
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

    // MARK: - Menu Item Validation

    func validateMenuItem(_ menuItem: NSMenuItem) -> Bool {
        let hasDoc = session != nil && pageCount > 0
        switch menuItem.action {
        case #selector(copy(_:)):
            return hasDoc && canvasView.hasSelection
        case #selector(selectAll(_:)):
            return hasDoc
        case #selector(historyBack):
            return hasDoc && !backStack.isEmpty
        case #selector(historyForward):
            return hasDoc && !forwardStack.isEmpty
        case #selector(setSinglePageMode):
            menuItem.state = layoutMode == .singlePage ? .on : .off
            return hasDoc
        case #selector(setTwoPageSpreadMode):
            menuItem.state = layoutMode == .twoPageSpread ? .on : .off
            return hasDoc
        case #selector(setAppearanceOriginal):
            menuItem.state = readingAppearance == .original ? .on : .off
            return hasDoc
        case #selector(setAppearanceSepia):
            menuItem.state = readingAppearance == .sepia ? .on : .off
            return hasDoc
        case #selector(setAppearanceSmartDark):
            menuItem.state = readingAppearance == .smartDark ? .on : .off
            return hasDoc
        case #selector(openSearchBar), #selector(searchNext), #selector(searchPrevious),
             #selector(printDocument), #selector(exportPageAsPNG), #selector(revealInFinder),
             #selector(toggleSidebar), #selector(showThumbnailsSidebar), #selector(showOutlineSidebar),
             #selector(showSearchSidebar), #selector(zoomIn), #selector(zoomOut),
             #selector(zoomResetFit), #selector(zoomFitWidth), #selector(zoomActualSize),
             #selector(rotateLeft), #selector(rotateRight), #selector(prevPage),
             #selector(nextPage), #selector(focusPageField):
            return hasDoc
        default:
            return true
        }
    }

    // MARK: - Delegates

    func controlTextDidEndEditing(_ obj: Notification) {
        guard pageCount > 0 else { return }
        if let n = Int(pageField.stringValue.trimmingCharacters(in: .whitespaces)) {
            jumpToPage(n, recordHistory: true)
        } else {
            pageField.stringValue = "\(currentPage)"
        }
        window?.makeFirstResponder(canvasView)
    }

    func windowDidResize(_ notification: Notification) {
        guard session != nil else { return }
        if zoomMode != .custom {
            let pages = visiblePageNumbers()
            let (previewSizes, _) = computeDisplaySizesAndSidePx(for: pages)
            canvasView.previewScale(displaySizes: previewSizes)
            updateZoomLabel()
            resizeDebounceWork?.cancel()
            let work = DispatchWorkItem { [weak self] in self?.scheduleRender() }
            resizeDebounceWork = work
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.08, execute: work)
        } else {
            canvasView.layoutPages()
        }
    }

    func windowWillClose(_ notification: Notification) {
        let s = session
        let ts = thumbSession
        let ss = searchSession
        session = nil
        thumbSession = nil
        searchSession = nil
        workerQueue.async { s?.close() }
        thumbQueue.async { ts?.close() }
        searchQueue.async { ss?.close() }
        onWindowClosed?(self)
    }
}
