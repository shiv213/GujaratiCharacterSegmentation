import Foundation

/// Re-ranks raw recognizer output using cheap linguistic priors:
///  1. After a digit in the text, digit candidates are boosted (Gujarati ૦–૯ and ASCII).
///  2. The visual "confusable partner" of the top result is always shown right after it, whether or not
///     the model put it in the top-k: ર/૨, પ/૫, ચ/ય, ૭/છ… plus vowel-sign siblings (કિ/કી, કુ/કૂ, …).
public struct CandidatePostProcessor {
    /// Symmetric letter/digit confusions.
    public static let confusablePairs: [(String, String)] = [
        ("ર", "૨"), ("પ", "૫"), ("ચ", "ય"), ("૭", "છ"), ("૦", "ં"),
        ("ઇ", "ઈ"), ("ઉ", "ઊ"), ("ઓ", "ઔ"), ("એ", "ઐ"), ("મ", "ભ"), ("બ", "ળ"),
    ]
    /// Vowel-sign siblings (short/long) – applied to the last scalar of a label.
    public static let matraSiblings: [(Unicode.Scalar, Unicode.Scalar)] = [
        ("\u{0ABF}", "\u{0AC0}"),  // િ / ી
        ("\u{0AC1}", "\u{0AC2}"),  // ુ / ૂ
        ("\u{0AC7}", "\u{0AC8}"),  // ે / ૈ
        ("\u{0ACB}", "\u{0ACC}"),  // ો / ૌ
    ]

    public var digitBoost: Float = 6
    private let valid: Set<String>?
    private let partnerMap: [String: String]

    public init(validLabels: [String]? = nil) {
        valid = validLabels.map(Set.init)
        var m: [String: String] = [:]
        for (a, b) in Self.confusablePairs where m[a] == nil && m[b] == nil {
            m[a] = b; m[b] = a
        }
        partnerMap = m
    }

    public static func isDigit(_ s: Unicode.Scalar) -> Bool {
        (0x0AE6...0x0AEF).contains(s.value) || (0x30...0x39).contains(s.value)
    }

    public static func isDigitLabel(_ s: String) -> Bool {
        !s.isEmpty && s.unicodeScalars.allSatisfy(isDigit)
    }

    /// The confusable partner of `label`, if any and if the recognizer knows it.
    public func partner(of label: String) -> String? {
        var p = partnerMap[label]
        if p == nil, let last = label.unicodeScalars.last {
            for (a, b) in Self.matraSiblings where last == a || last == b {
                var v = String.UnicodeScalarView(label.unicodeScalars.dropLast())
                v.append(last == a ? b : a)
                p = String(v)
            }
        }
        guard let p, p != label else { return nil }
        if let valid, !valid.contains(p) { return nil }
        return p
    }

    public func process(_ raw: [Candidate], contextBefore: String, limit: Int) -> [Candidate] {
        var c = raw.filter { $0.kind == .character }
        guard !c.isEmpty else { return raw }

        // 1. digit context
        let afterDigit = contextBefore.unicodeScalars.last.map(Self.isDigit) ?? false
        if afterDigit {
            for i in c.indices where Self.isDigitLabel(c[i].text) { c[i].score *= digitBoost }
            // A letter whose partner is a digit (ર→૨) should yield the digit after a digit.
            if let top = c.first, !Self.isDigitLabel(top.text), let p = partner(of: top.text),
               Self.isDigitLabel(p), !c.contains(where: { $0.text == p }) {
                c.append(Candidate(text: p, score: top.score * 0.5 * digitBoost))
            }
            c.sort { $0.score > $1.score }
        }

        // 2. confusable partner right after the top result
        if let p = partner(of: c[0].text) {
            if let idx = c.firstIndex(where: { $0.text == p }) {
                if idx != 1 { let moved = c.remove(at: idx); c.insert(moved, at: 1) }
            } else {
                c.insert(Candidate(text: p, score: 0), at: min(1, c.count))
            }
        }
        return Array(c.prefix(limit))
    }
}
