import UIKit
import GujaratiHWCore

/// Custom keyboard extension entry point. Recognition runs entirely on-device (Core ML); the keyboard
/// does not request Open Access and never touches the network.
final class KeyboardViewController: UIInputViewController {
    private var keyboardView: HandwritingKeyboardView!
    private var session: HandwritingSession!
    private var heightConstraint: NSLayoutConstraint?

    override func viewDidLoad() {
        super.viewDidLoad()
        MemoryStats.logFootprint("keyboard viewDidLoad")
        let bundle = Bundle(for: KeyboardViewController.self)
        let t0 = Date()
        // Model + word list load in the background (shared across controller instances in this process).
        let recognizer = DeferredRecognizer.shared(bundle: bundle)
        let suggester = DeferredSuggester.shared(bundle: bundle)
        session = HandwritingSession(recognizer: recognizer, suggester: suggester)
        session.sink = self

        keyboardView = HandwritingKeyboardView(session: session)
        keyboardView.translatesAutoresizingMaskIntoConstraints = false
        view.addSubview(keyboardView)
        NSLayoutConstraint.activate([
            keyboardView.leadingAnchor.constraint(equalTo: view.leadingAnchor),
            keyboardView.trailingAnchor.constraint(equalTo: view.trailingAnchor),
            keyboardView.topAnchor.constraint(equalTo: view.topAnchor),
            keyboardView.bottomAnchor.constraint(equalTo: view.bottomAnchor),
        ])
        let h = view.heightAnchor.constraint(equalToConstant: 300)
        h.priority = UILayoutPriority(999)
        h.isActive = true
        heightConstraint = h

        recognizer.whenLoaded { [weak self] r in
            MemoryStats.log.notice("[perf] keyboard: \(r.name, privacy: .public) ready \(Date().timeIntervalSince(t0) * 1000, format: .fixed(precision: 1), privacy: .public) ms after viewDidLoad")
            MemoryStats.logFootprint("keyboard model loaded")
            if r.isMock { self?.keyboardView.candidateBar.emptyText = "Demo recognizer – no model bundled" }
        }
        keyboardView.onRender = { [weak self] in
            guard let self, self.session.hasInk, !self.session.candidates.isEmpty else { return }
            let top = self.session.candidates.prefix(8).map(\.text).joined(separator: " ")
            let ms = self.session.lastRecognitionMs ?? -1
            MemoryStats.log.notice("[perf] keyboard recognition \(ms, format: .fixed(precision: 1), privacy: .public) ms → \(top, privacy: .public)")
            MemoryStats.logFootprint("keyboard after recognition")
        }
        keyboardView.globeButton.addTarget(self, action: #selector(handleInputModeList(from:with:)), for: .allTouchEvents)
    }

    override func viewWillAppear(_ animated: Bool) {
        super.viewWillAppear(animated)
        session.settings = HandwritingSettings.load()
        session.clear()
    }

    override func viewWillLayoutSubviews() {
        super.viewWillLayoutSubviews()
        keyboardView.showsGlobe = needsInputModeSwitchKey
        // Shorter in landscape.
        let landscape = view.bounds.width > view.bounds.height * 1.6 && traitCollection.verticalSizeClass == .compact
        heightConstraint?.constant = landscape ? 220 : 300
    }

    override func textDidChange(_ textInput: UITextInput?) {
        super.textDidChange(textInput)
        session?.refreshCompletions()
    }
}

extension KeyboardViewController: TextSink {
    func insertText(_ text: String) { textDocumentProxy.insertText(text) }
    func deleteBackward() { textDocumentProxy.deleteBackward() }
    var documentContextBeforeInput: String? { textDocumentProxy.documentContextBeforeInput }
}
