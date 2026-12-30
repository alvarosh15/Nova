import AppKit
import Foundation

// MARK: - Live Document Search Bar (⌘F, ⌘G, ⇧⌘G, Esc)

final class SearchBarView: NSVisualEffectView, NSSearchFieldDelegate {
    var onQueryChanged: ((String) -> Void)?
    var onNextMatch: (() -> Void)?
    var onPreviousMatch: (() -> Void)?
    var onClose: (() -> Void)?
    var onOpenSidebarResults: (() -> Void)?

    let searchField = NSSearchField()
    private let countLabel = NSTextField(labelWithString: "")
    private let prevButton = NSButton(title: "◀", target: nil, action: nil)
    private let nextButton = NSButton(title: "▶", target: nil, action: nil)
    private let resultsButton = NSButton(title: "Lista", target: nil, action: nil)
    private let closeButton = NSButton(title: "✕", target: nil, action: nil)
    private let bottomLine = NSView()

    override init(frame frameRect: NSRect) {
        super.init(frame: frameRect)
        material = .headerView
        blendingMode = .withinWindow
        setupUI()
    }

    required init?(coder: NSCoder) { fatalError() }

    private func setupUI() {
        searchField.translatesAutoresizingMaskIntoConstraints = false
        searchField.placeholderString = "Buscar en el documento…"
        searchField.delegate = self
        searchField.sendsSearchStringImmediately = false
        searchField.sendsWholeSearchString = false
        searchField.controlSize = .regular

        countLabel.translatesAutoresizingMaskIntoConstraints = false
        countLabel.font = .monospacedDigitSystemFont(ofSize: 12, weight: .medium)
        countLabel.textColor = .secondaryLabelColor
        countLabel.alignment = .right
        countLabel.setContentHuggingPriority(.required, for: .horizontal)

        prevButton.translatesAutoresizingMaskIntoConstraints = false
        prevButton.bezelStyle = .rounded
        prevButton.controlSize = .small
        prevButton.toolTip = "Coincidencia anterior (⇧⌘G)"
        prevButton.target = self
        prevButton.action = #selector(prevTapped)
        prevButton.isEnabled = false

        nextButton.translatesAutoresizingMaskIntoConstraints = false
        nextButton.bezelStyle = .rounded
        nextButton.controlSize = .small
        nextButton.toolTip = "Coincidencia siguiente (⌘G)"
        nextButton.target = self
        nextButton.action = #selector(nextTapped)
        nextButton.isEnabled = false

        resultsButton.translatesAutoresizingMaskIntoConstraints = false
        resultsButton.bezelStyle = .rounded
        resultsButton.controlSize = .small
        resultsButton.toolTip = "Ver todas las coincidencias en la barra lateral"
        resultsButton.target = self
        resultsButton.action = #selector(resultsTapped)
        resultsButton.isEnabled = false

        closeButton.translatesAutoresizingMaskIntoConstraints = false
        closeButton.bezelStyle = .rounded
        closeButton.controlSize = .small
        closeButton.toolTip = "Cerrar búsqueda (Esc)"
        closeButton.target = self
        closeButton.action = #selector(closeTapped)

        bottomLine.translatesAutoresizingMaskIntoConstraints = false
        bottomLine.wantsLayer = true
        bottomLine.layer?.backgroundColor = NSColor(calibratedWhite: 0.24, alpha: 1.0).cgColor

        for v in [searchField, countLabel, prevButton, nextButton, resultsButton, closeButton, bottomLine] {
            addSubview(v)
        }

        NSLayoutConstraint.activate([
            searchField.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 12),
            searchField.centerYAnchor.constraint(equalTo: centerYAnchor),
            searchField.widthAnchor.constraint(greaterThanOrEqualToConstant: 240),
            searchField.widthAnchor.constraint(lessThanOrEqualToConstant: 360),

            countLabel.leadingAnchor.constraint(equalTo: searchField.trailingAnchor, constant: 10),
            countLabel.centerYAnchor.constraint(equalTo: centerYAnchor),
            countLabel.widthAnchor.constraint(greaterThanOrEqualToConstant: 78),

            prevButton.leadingAnchor.constraint(equalTo: countLabel.trailingAnchor, constant: 8),
            prevButton.centerYAnchor.constraint(equalTo: centerYAnchor),

            nextButton.leadingAnchor.constraint(equalTo: prevButton.trailingAnchor, constant: 4),
            nextButton.centerYAnchor.constraint(equalTo: centerYAnchor),

            resultsButton.leadingAnchor.constraint(equalTo: nextButton.trailingAnchor, constant: 8),
            resultsButton.centerYAnchor.constraint(equalTo: centerYAnchor),

            closeButton.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -12),
            closeButton.centerYAnchor.constraint(equalTo: centerYAnchor),
            resultsButton.trailingAnchor.constraint(lessThanOrEqualTo: closeButton.leadingAnchor, constant: -10),

            bottomLine.leadingAnchor.constraint(equalTo: leadingAnchor),
            bottomLine.trailingAnchor.constraint(equalTo: trailingAnchor),
            bottomLine.bottomAnchor.constraint(equalTo: bottomAnchor),
            bottomLine.heightAnchor.constraint(equalToConstant: 1),
        ])
    }

    func focusField() {
        window?.makeFirstResponder(searchField)
        searchField.selectText(nil)
    }

    func setQueryText(_ text: String) {
        searchField.stringValue = text
    }

    func updateStatus(activeIndex: Int?, totalMatches: Int, isSearching: Bool) {
        let trimmed = searchField.stringValue.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty {
            countLabel.stringValue = ""
            countLabel.textColor = .secondaryLabelColor
            prevButton.isEnabled = false
            nextButton.isEnabled = false
            resultsButton.isEnabled = false
        } else if isSearching {
            countLabel.stringValue = "Buscando…"
            countLabel.textColor = .secondaryLabelColor
            prevButton.isEnabled = false
            nextButton.isEnabled = false
            resultsButton.isEnabled = false
        } else if totalMatches == 0 {
            countLabel.stringValue = "0 / 0"
            countLabel.textColor = NSColor.systemOrange
            prevButton.isEnabled = false
            nextButton.isEnabled = false
            resultsButton.isEnabled = false
        } else {
            let idx = activeIndex ?? 1
            countLabel.stringValue = "\(idx) / \(totalMatches)"
            countLabel.textColor = .labelColor
            prevButton.isEnabled = true
            nextButton.isEnabled = true
            resultsButton.isEnabled = true
        }
    }

    @objc private func prevTapped() { onPreviousMatch?() }
    @objc private func nextTapped() { onNextMatch?() }
    @objc private func resultsTapped() { onOpenSidebarResults?() }
    @objc private func closeTapped() { onClose?() }

    func controlTextDidChange(_ obj: Notification) {
        onQueryChanged?(searchField.stringValue)
    }

    func control(_ control: NSControl, textView: NSTextView, doCommandBy commandSelector: Selector) -> Bool {
        if commandSelector == #selector(NSResponder.cancelOperation(_:)) {
            onClose?()
            return true
        }
        if commandSelector == #selector(NSResponder.insertNewline(_:)) {
            if NSApp.currentEvent?.modifierFlags.contains(.shift) == true {
                onPreviousMatch?()
            } else {
                onNextMatch?()
            }
            return true
        }
        return false
    }
}
