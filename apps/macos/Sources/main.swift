import AppKit
import Foundation

// MARK: - App Delegate, Native Tabs, Multi-Window & Finder Service Provider

final class AppDelegate: NSObject, NSApplicationDelegate {
    private var controllers: [ViewerWindowController] = []
    private var pendingURLs: [URL] = []
    private var launchQuickLook = false
    private var didFinishLaunching = false

    func applicationDidFinishLaunching(_ notification: Notification) {
        didFinishLaunching = true
        NSWindow.allowsAutomaticWindowTabbing = true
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
        activateApp()
    }

    func application(_ application: NSApplication, open urls: [URL]) {
        if didFinishLaunching {
            openURLs(urls, quickLook: false)
            activateApp()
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

    private func activateApp() {
        if #available(macOS 14.0, *) {
            NSApp.activate()
        } else {
            NSApp.activate(ignoringOtherApps: true)
        }
    }

    // Finder Service: "Preview with Nova" (bindable to any keyboard shortcut in macOS Settings)
    @objc func quickLookFromService(_ pboard: NSPasteboard, userData: String?, error: AutoreleasingUnsafeMutablePointer<NSString?>) {
        let urls = (pboard.readObjects(forClasses: [NSURL.self], options: [
            .urlReadingFileURLsOnly: true
        ]) as? [URL] ?? []).filter { $0.pathExtension.lowercased() == "pdf" }
        guard !urls.isEmpty else { return }
        openURLs(urls, quickLook: true)
        activateApp()
    }

    @objc func newWindowAction() {
        _ = makeWindow(quickLook: false, tabbedWith: nil)
    }

    @objc func newTabAction() {
        let parent = NSApp.keyWindow ?? controllers.last?.window
        _ = makeWindow(quickLook: false, tabbedWith: parent)
    }

    private func makeWindow(quickLook: Bool, tabbedWith parentWindow: NSWindow? = nil) -> ViewerWindowController {
        let vc = ViewerWindowController(quickLookMode: quickLook)
        vc.onWindowClosed = { [weak self] closed in
            self?.controllers.removeAll { $0 === closed }
        }
        vc.onOpenAdditionalURLs = { [weak self] more in
            self?.openURLs(more, quickLook: false)
        }
        if let parent = parentWindow, !quickLook, let newWin = vc.window {
            parent.addTabbedWindow(newWin, ordered: .above)
            newWin.makeKeyAndOrderFront(nil)
        } else {
            if let top = controllers.last?.window, !quickLook {
                let cascaded = top.cascadeTopLeft(from: NSPoint(x: top.frame.origin.x + 24, y: top.frame.maxY - 24))
                vc.window?.setFrameTopLeftPoint(cascaded)
            }
            vc.showWindow(nil)
        }
        controllers.append(vc)
        return vc
    }

    private func openURLs(_ urls: [URL], quickLook: Bool) {
        for url in urls {
            // Focus existing window/tab if same PDF is already open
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
            // Prefer opening additional PDFs as native macOS tabs in the active document window
            let hostWindow = quickLook ? nil : (NSApp.keyWindow ?? controllers.last?.window)
            let vc = makeWindow(quickLook: quickLook, tabbedWith: hostWindow)
            vc.openPDF(url: url)
        }
    }

    private func setupMenus() {
        let mainMenu = NSMenu()

        // 1. App menu
        let appItem = NSMenuItem()
        let appMenu = NSMenu()
        appMenu.addItem(withTitle: "Acerca de Nova", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Ocultar Nova", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h")
        let hideOthers = NSMenuItem(title: "Ocultar otros", action: #selector(NSApplication.hideOtherApplications(_:)), keyEquivalent: "h")
        hideOthers.keyEquivalentModifierMask = [.command, .option]
        appMenu.addItem(hideOthers)
        appMenu.addItem(withTitle: "Mostrar todo", action: #selector(NSApplication.unhideAllApplications(_:)), keyEquivalent: "")
        appMenu.addItem(.separator())
        appMenu.addItem(withTitle: "Salir de Nova", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q")
        appItem.submenu = appMenu
        mainMenu.addItem(appItem)

        // 2. File menu (Archivo)
        let fileItem = NSMenuItem()
        let fileMenu = NSMenu(title: "Archivo")
        fileMenu.addItem(withTitle: "Nueva ventana", action: #selector(newWindowAction), keyEquivalent: "n")
        fileMenu.addItem(withTitle: "Nueva pestaña", action: #selector(newTabAction), keyEquivalent: "t")
        fileMenu.addItem(withTitle: "Abrir PDF…", action: #selector(ViewerWindowController.openDocumentDialog), keyEquivalent: "o")
        fileMenu.addItem(.separator())
        let revealItem = NSMenuItem(title: "Mostrar en Finder", action: #selector(ViewerWindowController.revealInFinder), keyEquivalent: "r")
        revealItem.keyEquivalentModifierMask = [.command, .shift]
        fileMenu.addItem(revealItem)
        let exportItem = NSMenuItem(title: "Exportar página como PNG…", action: #selector(ViewerWindowController.exportPageAsPNG), keyEquivalent: "e")
        exportItem.keyEquivalentModifierMask = [.command, .shift]
        fileMenu.addItem(exportItem)
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Imprimir…", action: #selector(ViewerWindowController.printDocument), keyEquivalent: "p")
        fileMenu.addItem(.separator())
        fileMenu.addItem(withTitle: "Cerrar ventana", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w")
        fileItem.submenu = fileMenu
        mainMenu.addItem(fileItem)

        // 3. Edit menu (Edición)
        let editItem = NSMenuItem()
        let editMenu = NSMenu(title: "Edición")
        editMenu.addItem(withTitle: "Copiar", action: #selector(NSText.copy(_:)), keyEquivalent: "c")
        editMenu.addItem(withTitle: "Seleccionar todo", action: #selector(NSResponder.selectAll(_:)), keyEquivalent: "a")
        editMenu.addItem(.separator())
        editMenu.addItem(withTitle: "Buscar…", action: #selector(ViewerWindowController.openSearchBar), keyEquivalent: "f")
        editMenu.addItem(withTitle: "Buscar siguiente", action: #selector(ViewerWindowController.searchNext), keyEquivalent: "g")
        let findPrev = NSMenuItem(title: "Buscar anterior", action: #selector(ViewerWindowController.searchPrevious), keyEquivalent: "g")
        findPrev.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(findPrev)
        editItem.submenu = editMenu
        mainMenu.addItem(editItem)

        // 4. View menu (Visualización)
        let viewItem = NSMenuItem()
        let viewMenu = NSMenu(title: "Visualización")

        let sidebarItem = NSMenuItem(title: "Mostrar/ocultar barra lateral", action: #selector(ViewerWindowController.toggleSidebar), keyEquivalent: "s")
        sidebarItem.keyEquivalentModifierMask = [.command, .option]
        viewMenu.addItem(sidebarItem)

        let thumbsTab = NSMenuItem(title: "Miniaturas", action: #selector(ViewerWindowController.showThumbnailsSidebar), keyEquivalent: "1")
        thumbsTab.keyEquivalentModifierMask = [.command, .option]
        viewMenu.addItem(thumbsTab)

        let outlineTab = NSMenuItem(title: "Índice (TOC)", action: #selector(ViewerWindowController.showOutlineSidebar), keyEquivalent: "2")
        outlineTab.keyEquivalentModifierMask = [.command, .option]
        viewMenu.addItem(outlineTab)

        let searchTab = NSMenuItem(title: "Resultados de búsqueda", action: #selector(ViewerWindowController.showSearchSidebar), keyEquivalent: "3")
        searchTab.keyEquivalentModifierMask = [.command, .option]
        viewMenu.addItem(searchTab)

        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Una página", action: #selector(ViewerWindowController.setSinglePageMode), keyEquivalent: "1")
        viewMenu.addItem(withTitle: "Dos páginas (vista libro)", action: #selector(ViewerWindowController.setTwoPageSpreadMode), keyEquivalent: "2")

        viewMenu.addItem(.separator())
        let appearanceRoot = NSMenuItem(title: "Apariencia de lectura", action: nil, keyEquivalent: "")
        let appearanceSub = NSMenu(title: "Apariencia de lectura")
        appearanceSub.addItem(withTitle: "Original", action: #selector(ViewerWindowController.setAppearanceOriginal), keyEquivalent: "")
        appearanceSub.addItem(withTitle: "Sepia", action: #selector(ViewerWindowController.setAppearanceSepia), keyEquivalent: "")
        appearanceSub.addItem(withTitle: "Oscuro inteligente", action: #selector(ViewerWindowController.setAppearanceSmartDark), keyEquivalent: "")
        appearanceRoot.submenu = appearanceSub
        viewMenu.addItem(appearanceRoot)

        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Acercar", action: #selector(ViewerWindowController.zoomIn), keyEquivalent: "+")
        viewMenu.addItem(withTitle: "Alejar", action: #selector(ViewerWindowController.zoomOut), keyEquivalent: "-")
        viewMenu.addItem(withTitle: "Ajustar a la ventana", action: #selector(ViewerWindowController.zoomResetFit), keyEquivalent: "0")
        viewMenu.addItem(withTitle: "Ajustar al ancho", action: #selector(ViewerWindowController.zoomFitWidth), keyEquivalent: "9")
        let actualSize = NSMenuItem(title: "Tamaño real (100%)", action: #selector(ViewerWindowController.zoomActualSize), keyEquivalent: "0")
        actualSize.keyEquivalentModifierMask = [.command, .option]
        viewMenu.addItem(actualSize)

        viewMenu.addItem(.separator())
        viewMenu.addItem(withTitle: "Rotar a la izquierda", action: #selector(ViewerWindowController.rotateLeft), keyEquivalent: "l")
        viewMenu.addItem(withTitle: "Rotar a la derecha", action: #selector(ViewerWindowController.rotateRight), keyEquivalent: "r")

        viewMenu.addItem(.separator())
        let fullScreen = NSMenuItem(title: "Pantalla completa", action: #selector(NSWindow.toggleFullScreen(_:)), keyEquivalent: "f")
        fullScreen.keyEquivalentModifierMask = [.command, .control]
        viewMenu.addItem(fullScreen)
        viewItem.submenu = viewMenu
        mainMenu.addItem(viewItem)

        // 5. Go menu (Ir)
        let goItem = NSMenuItem()
        let goMenu = NSMenu(title: "Ir")
        goMenu.addItem(withTitle: "Atrás", action: #selector(ViewerWindowController.historyBack), keyEquivalent: "[")
        goMenu.addItem(withTitle: "Adelante", action: #selector(ViewerWindowController.historyForward), keyEquivalent: "]")
        goMenu.addItem(.separator())
        let prevPg = NSMenuItem(title: "Página anterior", action: #selector(ViewerWindowController.prevPage), keyEquivalent: "[")
        prevPg.keyEquivalentModifierMask = [.command, .option]
        goMenu.addItem(prevPg)
        let nextPg = NSMenuItem(title: "Página siguiente", action: #selector(ViewerWindowController.nextPage), keyEquivalent: "]")
        nextPg.keyEquivalentModifierMask = [.command, .option]
        goMenu.addItem(nextPg)
        let goToPage = NSMenuItem(title: "Ir a página…", action: #selector(ViewerWindowController.focusPageField), keyEquivalent: "g")
        goToPage.keyEquivalentModifierMask = [.command, .option]
        goMenu.addItem(goToPage)
        goItem.submenu = goMenu
        mainMenu.addItem(goItem)

        // 6. Window menu (Ventana)
        let winItem = NSMenuItem()
        let winMenu = NSMenu(title: "Ventana")
        winMenu.addItem(withTitle: "Minimizar", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m")
        winMenu.addItem(withTitle: "Zoom", action: #selector(NSWindow.performZoom(_:)), keyEquivalent: "")
        winMenu.addItem(.separator())
        winMenu.addItem(withTitle: "Mostrar barra de pestañas", action: #selector(NSWindow.toggleTabBar(_:)), keyEquivalent: "")
        winMenu.addItem(withTitle: "Combinar todas las ventanas", action: #selector(NSWindow.mergeAllWindows(_:)), keyEquivalent: "")
        winMenu.addItem(withTitle: "Mover pestaña a ventana nueva", action: #selector(NSWindow.moveTabToNewWindow(_:)), keyEquivalent: "")
        winMenu.addItem(withTitle: "Pestaña anterior", action: #selector(NSWindow.selectPreviousTab(_:)), keyEquivalent: "")
        winMenu.addItem(withTitle: "Pestaña siguiente", action: #selector(NSWindow.selectNextTab(_:)), keyEquivalent: "")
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
