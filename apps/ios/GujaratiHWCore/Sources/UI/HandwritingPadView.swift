import UIKit

/// The drawing surface. Captures raw (coalesced) touch samples for the recognizer and renders a
/// quadratic-smoothed version for display.
public final class HandwritingPadView: UIView {
    /// Called on touch-down, before the stroke is started. Return true to clear existing ink first
    /// (used for auto-commit).
    public var strokeWillBegin: (() -> Bool)?
    /// Called on touch-up with the raw stroke.
    public var strokeDidEnd: ((Stroke) -> Void)?

    public var inkColor: UIColor = .label { didSet { setNeedsDisplay() } }
    public var inkWidth: CGFloat = 6
    public var placeholder: String = "અહીં લખો" { didSet { placeholderLabel.text = placeholder } }

    private var finished: [[CGPoint]] = []
    private var current: [CGPoint] = []
    private var currentRaw: [StrokePoint] = []
    private var charStart: TimeInterval?
    private weak var activeTouch: UITouch?
    private let placeholderLabel = UILabel()

    public override init(frame: CGRect) {
        super.init(frame: frame)
        isMultipleTouchEnabled = false
        isOpaque = false
        contentMode = .redraw
        backgroundColor = .clear
        isAccessibilityElement = true
        accessibilityLabel = NSLocalizedString("Handwriting area", comment: "")
        accessibilityHint = NSLocalizedString("Draw one Gujarati character with your finger", comment: "")
        accessibilityTraits = .allowsDirectInteraction

        placeholderLabel.text = placeholder
        placeholderLabel.textColor = .tertiaryLabel
        placeholderLabel.font = .systemFont(ofSize: 22, weight: .regular)
        placeholderLabel.translatesAutoresizingMaskIntoConstraints = false
        placeholderLabel.isAccessibilityElement = false
        addSubview(placeholderLabel)
        NSLayoutConstraint.activate([
            placeholderLabel.centerXAnchor.constraint(equalTo: centerXAnchor),
            placeholderLabel.centerYAnchor.constraint(equalTo: centerYAnchor),
        ])
    }

    required init?(coder: NSCoder) { fatalError("init(coder:) has not been implemented") }

    public var isEmpty: Bool { finished.isEmpty && current.isEmpty }
    public var finishedStrokeCount: Int { finished.count }

    public func clear() {
        finished = []
        current = []
        currentRaw = []
        charStart = nil
        placeholderLabel.isHidden = false
        setNeedsDisplay()
    }

    func appendDisplayedStroke(_ pts: [CGPoint]) {
        guard !pts.isEmpty else { return }
        finished.append(pts)
        placeholderLabel.isHidden = true
        setNeedsDisplay()
    }

    /// Removes the last finished stroke from the display (the session owns the canonical strokes).
    public func removeLastStroke() {
        guard !finished.isEmpty else { return }
        finished.removeLast()
        if finished.isEmpty { clear() } else { setNeedsDisplay() }
    }

    // MARK: Touches

    public override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard activeTouch == nil, let t = touches.first else { return }
        if strokeWillBegin?() == true { clear() }
        activeTouch = t
        let now = t.timestamp
        if charStart == nil { charStart = now }
        current = []
        currentRaw = []
        append(t.location(in: self), time: now)
        placeholderLabel.isHidden = true
        setNeedsDisplay()
    }

    public override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let t = activeTouch, touches.contains(t) else { return }
        let samples = event?.coalescedTouches(for: t) ?? [t]
        for s in samples { append(s.location(in: self), time: s.timestamp) }
        setNeedsDisplay()
    }

    public override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let t = activeTouch, touches.contains(t) else { return }
        let samples = event?.coalescedTouches(for: t) ?? [t]
        for s in samples { append(s.location(in: self), time: s.timestamp) }
        finishStroke()
    }

    public override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        guard let t = activeTouch, touches.contains(t) else { return }
        finishStroke()
    }

    private func append(_ p: CGPoint, time: TimeInterval) {
        if let last = current.last, hypot(last.x - p.x, last.y - p.y) < 0.5 { return }
        current.append(p)
        currentRaw.append(StrokePoint(p, t: time - (charStart ?? time)))
    }

    private func finishStroke() {
        activeTouch = nil
        guard !currentRaw.isEmpty else { return }
        finished.append(current)
        let stroke = Stroke(points: currentRaw)
        current = []
        currentRaw = []
        setNeedsDisplay()
        strokeDidEnd?(stroke)
    }

    // MARK: Drawing

    public override func draw(_ rect: CGRect) {
        guard let ctx = UIGraphicsGetCurrentContext() else { return }
        drawGuides(in: ctx)
        let path = UIBezierPath()
        path.lineWidth = inkWidth
        path.lineCapStyle = .round
        path.lineJoinStyle = .round
        for s in finished { Self.addSmoothed(s, to: path) }
        Self.addSmoothed(current, to: path)
        inkColor.setStroke()
        path.stroke()
        // single taps (dots)
        inkColor.setFill()
        for s in finished + [current] where s.count == 1 {
            let p = s[0]
            UIBezierPath(ovalIn: CGRect(x: p.x - inkWidth / 2, y: p.y - inkWidth / 2,
                                        width: inkWidth, height: inkWidth)).fill()
        }
    }

    private func drawGuides(in ctx: CGContext) {
        ctx.saveGState()
        ctx.setStrokeColor(UIColor.separator.withAlphaComponent(0.35).cgColor)
        ctx.setLineWidth(1)
        ctx.setLineDash(phase: 0, lengths: [4, 6])
        ctx.move(to: CGPoint(x: bounds.midX, y: 12)); ctx.addLine(to: CGPoint(x: bounds.midX, y: bounds.maxY - 12))
        ctx.move(to: CGPoint(x: 12, y: bounds.midY)); ctx.addLine(to: CGPoint(x: bounds.maxX - 12, y: bounds.midY))
        ctx.strokePath()
        ctx.restoreGState()
    }

    /// Quadratic smoothing through segment midpoints (display only).
    static func addSmoothed(_ pts: [CGPoint], to path: UIBezierPath) {
        guard pts.count > 1 else { return }
        path.move(to: pts[0])
        if pts.count == 2 { path.addLine(to: pts[1]); return }
        for i in 1..<(pts.count - 1) {
            let mid = CGPoint(x: (pts[i].x + pts[i + 1].x) / 2, y: (pts[i].y + pts[i + 1].y) / 2)
            path.addQuadCurve(to: mid, controlPoint: pts[i])
        }
        path.addLine(to: pts[pts.count - 1])
    }
}
