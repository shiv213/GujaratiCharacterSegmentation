import UIKit

/// Horizontally scrolling row of ranked candidates. The first character candidate is emphasised
/// (it is what auto-commit / space will insert).
public final class CandidateBarView: UIView {
    public var onSelect: ((Candidate) -> Void)?
    public var emptyText: String = "" { didSet { emptyLabel.text = emptyText } }

    private let scroll = UIScrollView()
    private let stack = UIStackView()
    private let emptyLabel = UILabel()
    private let separator = UIView()

    public static var candidateFont: UIFont {
        // System font falls back to Gujarati Sangam MN; scale with Dynamic Type but cap for the keyboard.
        UIFontMetrics(forTextStyle: .title2).scaledFont(for: .systemFont(ofSize: 24), maximumPointSize: 32)
    }

    public override init(frame: CGRect) {
        super.init(frame: frame)
        scroll.showsHorizontalScrollIndicator = false
        scroll.alwaysBounceHorizontal = true
        scroll.translatesAutoresizingMaskIntoConstraints = false
        stack.axis = .horizontal
        stack.spacing = 2
        stack.alignment = .fill
        stack.translatesAutoresizingMaskIntoConstraints = false
        emptyLabel.textColor = .secondaryLabel
        emptyLabel.font = .systemFont(ofSize: 13)
        emptyLabel.translatesAutoresizingMaskIntoConstraints = false
        emptyLabel.isAccessibilityElement = false
        separator.backgroundColor = .separator
        separator.translatesAutoresizingMaskIntoConstraints = false
        addSubview(scroll)
        addSubview(emptyLabel)
        addSubview(separator)
        scroll.addSubview(stack)
        NSLayoutConstraint.activate([
            scroll.leadingAnchor.constraint(equalTo: leadingAnchor),
            scroll.trailingAnchor.constraint(equalTo: trailingAnchor),
            scroll.topAnchor.constraint(equalTo: topAnchor),
            scroll.bottomAnchor.constraint(equalTo: bottomAnchor),
            stack.leadingAnchor.constraint(equalTo: scroll.contentLayoutGuide.leadingAnchor, constant: 4),
            stack.trailingAnchor.constraint(equalTo: scroll.contentLayoutGuide.trailingAnchor, constant: -4),
            stack.topAnchor.constraint(equalTo: scroll.contentLayoutGuide.topAnchor),
            stack.bottomAnchor.constraint(equalTo: scroll.contentLayoutGuide.bottomAnchor),
            stack.heightAnchor.constraint(equalTo: scroll.frameLayoutGuide.heightAnchor),
            emptyLabel.centerXAnchor.constraint(equalTo: centerXAnchor),
            emptyLabel.centerYAnchor.constraint(equalTo: centerYAnchor),
            separator.leadingAnchor.constraint(equalTo: leadingAnchor),
            separator.trailingAnchor.constraint(equalTo: trailingAnchor),
            separator.bottomAnchor.constraint(equalTo: bottomAnchor),
            separator.heightAnchor.constraint(equalToConstant: 0.5),
        ])
        accessibilityLabel = NSLocalizedString("Candidates", comment: "")
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    public func setCandidates(_ candidates: [Candidate]) {
        stack.arrangedSubviews.forEach { $0.removeFromSuperview() }
        emptyLabel.isHidden = !candidates.isEmpty
        let firstChar = candidates.firstIndex { $0.kind == .character }
        for (i, c) in candidates.enumerated() {
            let b = UIButton(type: .system)
            var cfg = UIButton.Configuration.plain()
            cfg.contentInsets = NSDirectionalEdgeInsets(top: 0, leading: 12, bottom: 0, trailing: 12)
            var attr = AttributedString(c.text)
            attr.font = c.kind == .completion ? .systemFont(ofSize: 20) : Self.candidateFont
            attr.foregroundColor = i == firstChar ? UIColor.tintColor : UIColor.label
            cfg.attributedTitle = attr
            if i == firstChar {
                cfg.background.backgroundColor = UIColor.tintColor.withAlphaComponent(0.12)
                cfg.background.cornerRadius = 8
            }
            b.configuration = cfg
            b.widthAnchor.constraint(greaterThanOrEqualToConstant: 48).isActive = true
            b.accessibilityLabel = c.text
            b.accessibilityHint = c.kind == .completion
                ? NSLocalizedString("Completes the word", comment: "")
                : NSLocalizedString("Inserts this character", comment: "")
            b.accessibilityTraits = .keyboardKey
            b.addAction(UIAction { [weak self] _ in self?.onSelect?(c) }, for: .touchUpInside)
            stack.addArrangedSubview(b)
        }
        scroll.setContentOffset(.zero, animated: false)
    }
}
