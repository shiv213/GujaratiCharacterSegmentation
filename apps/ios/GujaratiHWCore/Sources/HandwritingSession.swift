import Foundation

/// Where committed text goes: the keyboard's `textDocumentProxy` or the playground's text view.
public protocol TextSink: AnyObject {
    func insertText(_ text: String)
    func deleteBackward()
    var documentContextBeforeInput: String? { get }
}

/// User-tunable behaviour, shared between the app and the keyboard through an App Group when available
/// (keyboards only see the group container with Full Access; otherwise they use the defaults below).
public struct HandwritingSettings: Equatable {
    public var autoCommitEnabled: Bool = true
    /// Pause (seconds) after the last stroke after which starting a new stroke commits the top candidate.
    public var autoCommitDelay: Double = 0.9
    public var hapticsEnabled: Bool = true
    public var candidateCount: Int = 8

    public static let appGroup = "group.com.example.gujaratihw"

    public init() {}

    static var store: UserDefaults { UserDefaults(suiteName: appGroup) ?? .standard }

    public static func load() -> HandwritingSettings {
        var s = HandwritingSettings()
        let d = store
        if d.object(forKey: "autoCommitEnabled") != nil { s.autoCommitEnabled = d.bool(forKey: "autoCommitEnabled") }
        if d.object(forKey: "autoCommitDelay") != nil { s.autoCommitDelay = min(3, max(0.3, d.double(forKey: "autoCommitDelay"))) }
        if d.object(forKey: "hapticsEnabled") != nil { s.hapticsEnabled = d.bool(forKey: "hapticsEnabled") }
        return s
    }

    public func save() {
        let d = Self.store
        d.set(autoCommitEnabled, forKey: "autoCommitEnabled")
        d.set(autoCommitDelay, forKey: "autoCommitDelay")
        d.set(hapticsEnabled, forKey: "hapticsEnabled")
    }
}

/// UI-independent state machine for one handwriting input area:
/// strokes → debounced background recognition → candidates → commit (tap / auto-commit / space).
/// All public methods must be called on the main thread; `onChange` is delivered on the main thread.
public final class HandwritingSession {
    public private(set) var strokes: [Stroke] = []
    public private(set) var candidates: [Candidate] = []
    public private(set) var lastStrokeEnd: Date?
    /// Wall time of the last background recognition (rasterize + predict + top-k).
    public private(set) var lastRecognitionMs: Double?
    public var settings: HandwritingSettings
    public let recognizer: Recognizer
    public let suggester: Suggester
    /// Extra boost for digit candidates after a digit (see CandidatePostProcessor).
    public var digitBoost: Float = 6
    /// Max number of word completions appended after the character candidates.
    public var completionCount = 4
    public weak var sink: TextSink?

    /// Called whenever `strokes` or `candidates` change.
    public var onChange: (() -> Void)?
    /// Called after text was committed (for haptics).
    public var onCommit: ((String) -> Void)?

    private let queue = DispatchQueue(label: "gujaratihw.recognizer", qos: .userInitiated)
    private var generation = 0
    private var pendingWork: DispatchWorkItem?
    public var debounce: TimeInterval = 0.06
    /// For tests: run recognition synchronously.
    public var synchronous = false

    public init(recognizer: Recognizer, suggester: Suggester = StubSuggester(),
                settings: HandwritingSettings = .load()) {
        self.recognizer = recognizer
        self.suggester = suggester
        self.settings = settings
    }

    public var hasInk: Bool { !strokes.isEmpty }
    public var topCandidate: Candidate? { candidates.first(where: { $0.kind == .character }) }

    // MARK: Strokes

    /// Call when the pen touches down. Returns true if this auto-committed the previous character
    /// (the pad should then clear its ink before drawing the new stroke).
    @discardableResult
    public func strokeWillBegin(at now: Date = Date()) -> Bool {
        guard settings.autoCommitEnabled, hasInk, let end = lastStrokeEnd,
              now.timeIntervalSince(end) >= settings.autoCommitDelay else { return false }
        if topCandidate == nil { recognizeNow() }
        if let top = topCandidate {
            commit(top)
            return true
        }
        return false
    }

    public func addStroke(_ stroke: Stroke, at now: Date = Date()) {
        guard !stroke.points.isEmpty else { return }
        strokes.append(stroke)
        lastStrokeEnd = now
        scheduleRecognition()
        onChange?()
    }

    public func undoStroke() {
        guard !strokes.isEmpty else { return }
        strokes.removeLast()
        if strokes.isEmpty { clear() } else { scheduleRecognition(); onChange?() }
    }

    /// Clears the ink and shows word completions (if any) for the current context.
    public func clear() {
        generation += 1
        pendingWork?.cancel()
        strokes = []
        lastStrokeEnd = nil
        candidates = completions()
        onChange?()
    }

    // MARK: Commit

    public func commit(_ candidate: Candidate) {
        let text: String
        switch candidate.kind {
        case .character: text = candidate.text
        case .completion:
            text = WordContext.completionSuffix(word: candidate.text,
                                                context: sink?.documentContextBeforeInput ?? "") + " "
        }
        sink?.insertText(text)
        onCommit?(text)
        clear()
    }

    /// Commits the top candidate if there is ink. Returns true if something was committed.
    @discardableResult
    public func commitTopIfInked() -> Bool {
        guard hasInk else { return false }
        if topCandidate == nil { recognizeNow() }
        guard let top = topCandidate else { clear(); return false }
        commit(top)
        return true
    }

    // MARK: Keys

    public func deleteKey() {
        if hasInk { undoStroke() } else { sink?.deleteBackward(); refreshCompletions() }
    }

    public func spaceKey() {
        if !commitTopIfInked() { sink?.insertText(" ") ; refreshCompletions() }
    }

    public func returnKey() {
        if !commitTopIfInked() { sink?.insertText("\n"); refreshCompletions() }
    }

    public func insertLiteral(_ s: String) {
        commitTopIfInked()
        sink?.insertText(s)
        onCommit?(s)
        refreshCompletions()
    }

    public func refreshCompletions() {
        guard !hasInk else { return }
        candidates = completions()
        onChange?()
    }

    // MARK: Recognition

    private func completions() -> [Candidate] {
        suggester.suggestions(forContext: sink?.documentContextBeforeInput ?? "", limit: settings.candidateCount)
    }

    /// Recognition + post-processing + completions of (current word + top candidate). Thread-safe given
    /// thread-safe recognizer/suggester; `context` must be captured on the main thread.
    static func rank(strokes: [Stroke], context: String, recognizer: Recognizer, suggester: Suggester,
                     digitBoost: Float, k: Int, completions: Int) throws -> [Candidate] {
        let raw = try recognizer.recognize(strokes, topK: max(k, 10))
        // Built per call (cheap) so labels of a lazily-loaded recognizer are picked up.
        var post = CandidatePostProcessor(validLabels: recognizer.labels)
        post.digitBoost = digitBoost
        var out = post.process(raw, contextBefore: context, limit: k)
        if completions > 0, let top = out.first {
            let seen = Set(out.map(\.text))
            let words = suggester.suggestions(forContext: context + top.text, limit: completions)
            out += words.filter { !seen.contains($0.text) }
        }
        return out
    }

    private func recognizeNow() {
        candidates = (try? Self.rank(strokes: strokes, context: sink?.documentContextBeforeInput ?? "",
                                     recognizer: recognizer, suggester: suggester, digitBoost: digitBoost,
                                     k: settings.candidateCount, completions: completionCount)) ?? []
    }

    private func scheduleRecognition() {
        generation += 1
        let gen = generation
        if synchronous { recognizeNow(); return }
        let snapshot = strokes
        let k = settings.candidateCount
        let nComp = completionCount
        let recognizer = self.recognizer, suggester = self.suggester, boost = self.digitBoost
        let context = sink?.documentContextBeforeInput ?? ""
        pendingWork?.cancel()
        let work = DispatchWorkItem { [weak self] in
            let result: [Candidate]
            let t0 = Date()
            do {
                result = try Self.rank(strokes: snapshot, context: context, recognizer: recognizer,
                                       suggester: suggester, digitBoost: boost, k: k, completions: nComp)
            } catch {
                NSLog("[GujaratiHW] recognition failed: \(error)")
                result = []
            }
            let ms = Date().timeIntervalSince(t0) * 1000
            DispatchQueue.main.async {
                guard let self, self.generation == gen else { return }
                self.lastRecognitionMs = ms
                self.candidates = result
                self.onChange?()
            }
        }
        pendingWork = work
        queue.asyncAfter(deadline: .now() + debounce, execute: work)
    }
}
