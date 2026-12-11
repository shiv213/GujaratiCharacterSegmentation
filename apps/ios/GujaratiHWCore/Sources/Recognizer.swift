import Foundation

/// A ranked recognition result.
public struct Candidate: Equatable, Hashable, Sendable {
    public enum Kind: Sendable { case character, completion }
    public var text: String
    public var score: Float
    public var kind: Kind

    public init(text: String, score: Float, kind: Kind = .character) {
        self.text = text
        self.score = score
        self.kind = kind
    }
}

/// On-device single-character recognizer. Implementations must be safe to call from a background queue
/// (calls are serialized by `HandwritingSession`).
public protocol Recognizer: AnyObject {
    /// Human-readable name, e.g. "Core ML (418 classes)" or "Mock".
    var name: String { get }
    var isMock: Bool { get }
    /// All labels the recognizer can output (from labels.json).
    var labels: [String] { get }
    func recognize(_ strokes: [Stroke], topK: Int) throws -> [Candidate]
}

/// Numerically stable softmax + top-k selection (shared by all recognizers, unit-tested).
public enum TopK {
    public static func softmax(_ logits: [Float]) -> [Float] {
        guard let m = logits.max(), m.isFinite else {
            return logits.isEmpty ? [] : [Float](repeating: 1 / Float(logits.count), count: logits.count)
        }
        var exps = logits.map { expf($0 - m) }
        let sum = exps.reduce(0, +)
        if sum > 0 { for i in exps.indices { exps[i] /= sum } }
        return exps
    }

    /// Indices of the `k` largest values, descending; ties broken by lower index (stable).
    public static func indices(_ values: [Float], k: Int) -> [Int] {
        guard k > 0, !values.isEmpty else { return [] }
        return values.indices
            .sorted { values[$0] != values[$1] ? values[$0] > values[$1] : $0 < $1 }
            .prefix(k)
            .map { $0 }
    }

    /// Softmax over `logits`, then top-k labelled candidates. Extra logits without a label are ignored.
    public static func candidates(logits: [Float], labels: [String], k: Int) -> [Candidate] {
        let probs = softmax(logits)
        let n = min(probs.count, labels.count)
        let usable = Array(probs.prefix(n))
        var seen = Set<String>()
        var out: [Candidate] = []
        for i in indices(usable, k: n) where out.count < k {
            let label = labels[i]
            if label.isEmpty || seen.contains(label) { continue }
            seen.insert(label)
            out.append(Candidate(text: label, score: usable[i]))
        }
        return out
    }
}

public enum RecognizerFactory {
    /// Returns the Core ML recognizer if the compiled model + labels are present in `bundle`,
    /// otherwise the mock recognizer (so the app/keyboard still runs without model artifacts).
    public static func makeDefault(bundle: Bundle = .main) -> Recognizer {
        do {
            if let r = try CoreMLRecognizer(bundle: bundle) { return r }
        } catch {
            NSLog("[GujaratiHW] Core ML model failed to load: \(error). Falling back to mock recognizer.")
        }
        return MockRecognizer()
    }
}
