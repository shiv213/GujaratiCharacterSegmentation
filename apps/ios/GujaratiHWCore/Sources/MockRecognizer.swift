import Foundation

/// Fallback used when `GujaratiHW.mlmodelc` is not bundled. It is NOT a real recognizer: it runs the real
/// rasterizer, extracts a 4×4 ink-density grid and scores labels with fixed pseudo-random weights so the
/// candidates are deterministic and change with the drawing. Good enough to exercise the UI end to end.
public final class MockRecognizer: Recognizer {
    public var name: String { "Mock (no model bundled)" }
    public var isMock: Bool { true }

    public let labels: [String]
    private let rasterizer = Rasterizer.contract
    private let weights: [[Float]]  // labels × 17 features

    public static let defaultLabels: [String] = [
        "અ", "આ", "ઇ", "ઈ", "ઉ", "ઊ", "ઋ", "એ", "ઐ", "ઓ", "ઔ", "અં", "અઃ",
        "ક", "ખ", "ગ", "ઘ", "ઙ", "ચ", "છ", "જ", "ઝ", "ઞ", "ટ", "ઠ", "ડ", "ઢ", "ણ",
        "ત", "થ", "દ", "ધ", "ન", "પ", "ફ", "બ", "ભ", "મ", "ય", "ર", "લ", "વ",
        "શ", "ષ", "સ", "હ", "ળ", "ક્ષ", "જ્ઞ", "શ્ર", "ત્ર",
        "૦", "૧", "૨", "૩", "૪", "૫", "૬", "૭", "૮", "૯",
        "ા", "િ", "ી", "ુ", "ૂ", "ે", "ૈ", "ો", "ૌ", "ં", "્",
    ]

    public init(labels: [String] = MockRecognizer.defaultLabels) {
        self.labels = labels
        var rng = SplitMix64(seed: 0x6775_6a61_7261_7469)
        weights = labels.map { _ in (0..<17).map { _ in Float(rng.nextUnit() * 2 - 1) } }
    }

    public func recognize(_ strokes: [Stroke], topK: Int) throws -> [Candidate] {
        guard strokes.pointCount > 0 else { return [] }
        let r = rasterizer.rasterize(strokes)
        let n = rasterizer.size, cell = n / 4
        var feats = [Float](repeating: 0, count: 17)
        for y in 0..<n { for x in 0..<n { feats[(y / cell) * 4 + x / cell] += r[y * n + x] } }
        let total = max(feats.reduce(0, +), 1)
        for i in 0..<16 { feats[i] = feats[i] / total * 16 - 1 }
        feats[16] = Float(strokes.count) - 2
        let logits = weights.map { w in zip(w, feats).reduce(0) { $0 + $1.0 * $1.1 } * 3 }
        return TopK.candidates(logits: logits, labels: labels, k: topK)
    }
}

struct SplitMix64 {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
    mutating func nextUnit() -> Double { Double(next() >> 11) / Double(1 << 53) }
}
