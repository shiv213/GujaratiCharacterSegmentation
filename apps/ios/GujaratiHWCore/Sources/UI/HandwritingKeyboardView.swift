import UIKit

/// Full keyboard UI (candidate bar + drawing pad + keys), shared by the keyboard extension and the
/// app's "Try it" playground. Layout follows the iPhone Chinese handwriting keyboard:
///
///   ┌──────────── candidates ────────────┐
///   │                          │  ⌫     │
///   │        drawing pad       │  clear │
///   │                          │  ↵     │
///   ├─ 123 ─┬─ 🌐 ─┬──── space ────┬────┤
public final class HandwritingKeyboardView: UIView {
    public let session: HandwritingSession
    public let candidateBar = CandidateBarView()
    public let pad = HandwritingPadView()
    public let globeButton = KeyButton(kind: .function)

    /// Show the next-keyboard key (keyboard extension: `needsInputModeSwitchKey`).
    public var showsGlobe: Bool = true { didSet { globeButton.isHidden = !showsGlobe } }

    private let padContainer = UIView()
    private let digitsPanel = UIStackView()
    private let modeButton = KeyButton(kind: .function)
    private let deleteButton = KeyButton(kind: .function)
    private let clearButton = KeyButton(kind: .function)
    private let returnButton = KeyButton(kind: .function)
    private let spaceButton = KeyButton(kind: .character)
    private let haptic = UIImpactFeedbackGenerator(style: .light)
    private var deleteTimer: Timer?
    private var showingDigits = false

    public init(session: HandwritingSession) {
        self.session = session
        super.init(frame: .zero)
        build()
        bind()
        render()
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    // MARK: Build

    private func build() {
        backgroundColor = .clear

        candidateBar.emptyText = (session.recognizer as? DeferredRecognizer)?.isLoaded == false ? ""
            : session.recognizer.isMock
            ? NSLocalizedString("Demo recognizer – no model bundled", comment: "")
            : ""

        padContainer.backgroundColor = KeyButton.Kind.character.background
        padContainer.layer.cornerRadius = 8
        padContainer.layer.cornerCurve = .continuous
        pad.translatesAutoresizingMaskIntoConstraints = false
        padContainer.addSubview(pad)
        buildDigitsPanel()
        digitsPanel.translatesAutoresizingMaskIntoConstraints = false
        digitsPanel.isHidden = true
        padContainer.addSubview(digitsPanel)

        func symbol(_ b: KeyButton, _ name: String, _ label: String) {
            b.setImage(UIImage(systemName: name, withConfiguration: UIImage.SymbolConfiguration(pointSize: 18, weight: .regular)), for: .normal)
            b.accessibilityLabel = label
        }
        symbol(deleteButton, "delete.left", NSLocalizedString("Delete", comment: ""))
        symbol(clearButton, "xmark.circle", NSLocalizedString("Clear drawing", comment: ""))
        symbol(returnButton, "return", NSLocalizedString("Return", comment: ""))
        symbol(globeButton, "globe", NSLocalizedString("Next keyboard", comment: ""))
        modeButton.setTitle("123", for: .normal)
        modeButton.accessibilityLabel = NSLocalizedString("Numbers and symbols", comment: "")
        spaceButton.setTitle("space", for: .normal)
        spaceButton.accessibilityLabel = NSLocalizedString("Space", comment: "")
        spaceButton.accessibilityHint = NSLocalizedString("Inserts the top candidate if a character is drawn", comment: "")

        let right = UIStackView(arrangedSubviews: [deleteButton, clearButton, returnButton])
        right.axis = .vertical
        right.spacing = 8
        right.distribution = .fillEqually

        let middle = UIStackView(arrangedSubviews: [padContainer, right])
        middle.axis = .horizontal
        middle.spacing = 6
        right.widthAnchor.constraint(equalToConstant: 60).isActive = true

        let bottom = UIStackView(arrangedSubviews: [modeButton, globeButton, spaceButton])
        bottom.axis = .horizontal
        bottom.spacing = 6
        modeButton.widthAnchor.constraint(equalToConstant: 60).isActive = true
        globeButton.widthAnchor.constraint(equalToConstant: 48).isActive = true
        bottom.heightAnchor.constraint(equalToConstant: 42).isActive = true

        let keys = UIStackView(arrangedSubviews: [middle, bottom])
        keys.axis = .vertical
        keys.spacing = 8
        keys.isLayoutMarginsRelativeArrangement = true
        keys.directionalLayoutMargins = NSDirectionalEdgeInsets(top: 6, leading: 4, bottom: 4, trailing: 4)

        let root = UIStackView(arrangedSubviews: [candidateBar, keys])
        root.axis = .vertical
        root.translatesAutoresizingMaskIntoConstraints = false
        addSubview(root)
        candidateBar.heightAnchor.constraint(equalToConstant: 46).isActive = true

        NSLayoutConstraint.activate([
            root.leadingAnchor.constraint(equalTo: leadingAnchor),
            root.trailingAnchor.constraint(equalTo: trailingAnchor),
            root.topAnchor.constraint(equalTo: topAnchor),
            root.bottomAnchor.constraint(equalTo: bottomAnchor),
            pad.leadingAnchor.constraint(equalTo: padContainer.leadingAnchor),
            pad.trailingAnchor.constraint(equalTo: padContainer.trailingAnchor),
            pad.topAnchor.constraint(equalTo: padContainer.topAnchor),
            pad.bottomAnchor.constraint(equalTo: padContainer.bottomAnchor),
            digitsPanel.leadingAnchor.constraint(equalTo: padContainer.leadingAnchor, constant: 4),
            digitsPanel.trailingAnchor.constraint(equalTo: padContainer.trailingAnchor, constant: -4),
            digitsPanel.topAnchor.constraint(equalTo: padContainer.topAnchor, constant: 4),
            digitsPanel.bottomAnchor.constraint(equalTo: padContainer.bottomAnchor, constant: -4),
        ])
    }

    static let digitRows: [[String]] = [
        ["૧", "૨", "૩", "૪", "૫", "૬", "૭", "૮", "૯", "૦"],
        ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0"],
        [".", ",", "?", "!", "-", "'", "\"", "(", ")", "₹"],
        ["/", ":", ";", "@", "&", "%", "+", "=", "ૐ", "।"],
    ]

    private func buildDigitsPanel() {
        digitsPanel.axis = .vertical
        digitsPanel.spacing = 6
        digitsPanel.distribution = .fillEqually
        for row in Self.digitRows {
            let h = UIStackView()
            h.axis = .horizontal
            h.spacing = 4
            h.distribution = .fillEqually
            for s in row {
                let b = KeyButton(kind: .function)
                b.setTitle(s, for: .normal)
                b.titleLabel?.font = .systemFont(ofSize: 20)
                b.accessibilityLabel = s
                b.addAction(UIAction { [weak self] _ in
                    self?.tick()
                    self?.session.insertLiteral(s)
                }, for: .touchUpInside)
                h.addArrangedSubview(b)
            }
            digitsPanel.addArrangedSubview(h)
        }
    }

    // MARK: Behaviour

    private func bind() {
        pad.strokeWillBegin = { [weak self] in
            guard let self else { return false }
            return self.session.strokeWillBegin()
        }
        pad.strokeDidEnd = { [weak self] stroke in self?.session.addStroke(stroke) }
        candidateBar.onSelect = { [weak self] c in
            self?.tick()
            self?.session.commit(c)
        }
        session.onChange = { [weak self] in self?.render() }
        session.onCommit = { [weak self] _ in self?.tick() }

        modeButton.addAction(UIAction { [weak self] _ in self?.toggleDigits() }, for: .touchUpInside)
        clearButton.addAction(UIAction { [weak self] _ in self?.tick(); self?.session.clear() }, for: .touchUpInside)
        returnButton.addAction(UIAction { [weak self] _ in self?.tick(); self?.session.returnKey() }, for: .touchUpInside)
        spaceButton.addAction(UIAction { [weak self] _ in self?.tick(); self?.session.spaceKey() }, for: .touchUpInside)

        deleteButton.addAction(UIAction { [weak self] _ in self?.deleteDown() }, for: .touchDown)
        for e: UIControl.Event in [.touchUpInside, .touchUpOutside, .touchCancel, .touchDragExit] {
            deleteButton.addAction(UIAction { [weak self] _ in self?.deleteUp() }, for: e)
        }
    }

    private func deleteDown() {
        tick()
        session.deleteKey()
        deleteTimer?.invalidate()
        deleteTimer = Timer.scheduledTimer(withTimeInterval: 0.45, repeats: false) { [weak self] _ in
            self?.deleteTimer = Timer.scheduledTimer(withTimeInterval: 0.09, repeats: true) { [weak self] _ in
                self?.session.deleteKey()
            }
        }
    }

    private func deleteUp() {
        deleteTimer?.invalidate()
        deleteTimer = nil
    }

    private func toggleDigits() {
        tick()
        session.commitTopIfInked()
        showingDigits.toggle()
        digitsPanel.isHidden = !showingDigits
        pad.isHidden = showingDigits
        modeButton.setTitle(showingDigits ? "ક" : "123", for: .normal)
        modeButton.accessibilityLabel = showingDigits
            ? NSLocalizedString("Handwriting", comment: "")
            : NSLocalizedString("Numbers and symbols", comment: "")
    }

    private func tick() {
        guard session.settings.hapticsEnabled else { return }
        haptic.impactOccurred()
    }

    /// Feeds pre-recorded strokes (pad coordinates) as if drawn – used for demos/screenshots.
    public func replay(_ strokes: [Stroke]) {
        for s in strokes {
            pad.appendDisplayedStroke(s.points.map(\.cgPoint))
            session.addStroke(s)
        }
    }

    /// Extra observer, called after every UI refresh (playground uses it for the raster preview).
    public var onRender: (() -> Void)?

    private func render() {
        defer { onRender?() }
        // Keep the displayed ink in sync with the session (commit/clear/undo via delete).
        if !session.hasInk {
            if pad.finishedStrokeCount > 0 { pad.clear() }
        } else {
            while pad.finishedStrokeCount > session.strokes.count { pad.removeLastStroke() }
        }
        candidateBar.setCandidates(session.candidates)
        clearButton.isEnabled = session.hasInk
    }
}

/// A keyboard-style key with system-like light/dark colours.
public final class KeyButton: UIButton {
    public enum Kind {
        case character, function
        var background: UIColor {
            switch self {
            case .character:
                return UIColor { $0.userInterfaceStyle == .dark ? UIColor(white: 0.42, alpha: 1) : .white }
            case .function:
                return UIColor { $0.userInterfaceStyle == .dark ? UIColor(white: 0.27, alpha: 1) : UIColor(red: 0.67, green: 0.69, blue: 0.73, alpha: 1) }
            }
        }
    }

    public let kind: Kind

    public init(kind: Kind) {
        self.kind = kind
        super.init(frame: .zero)
        backgroundColor = kind.background
        layer.cornerRadius = 6
        layer.cornerCurve = .continuous
        layer.shadowColor = UIColor.black.cgColor
        layer.shadowOpacity = 0.3
        layer.shadowRadius = 0
        layer.shadowOffset = CGSize(width: 0, height: 1)
        setTitleColor(.label, for: .normal)
        setTitleColor(.secondaryLabel, for: .disabled)
        tintColor = .label
        titleLabel?.font = .systemFont(ofSize: 16)
        accessibilityTraits = .keyboardKey
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    public override var isHighlighted: Bool {
        didSet { alpha = isHighlighted ? 0.6 : 1 }
    }

    public override var isEnabled: Bool {
        didSet { alpha = isEnabled ? 1 : 0.5 }
    }
}
