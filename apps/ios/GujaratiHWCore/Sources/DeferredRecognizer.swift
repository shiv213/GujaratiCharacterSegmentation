import Foundation

/// Loads the real recognizer on a background queue so the keyboard appears immediately.
/// `recognize` (called on the session's background queue) waits for the load to finish.
/// One instance per process is shared (`shared(bundle:)`): iOS sometimes creates several
/// `UIInputViewController`s in the same extension process, and the model should be loaded only once.
public final class DeferredRecognizer: Recognizer {
    private let group = DispatchGroup()
    private var inner: Recognizer?
    private let lock = NSLock()

    private static var instances: [String: DeferredRecognizer] = [:]
    private static let instancesLock = NSLock()

    public static func shared(bundle: Bundle) -> DeferredRecognizer {
        instancesLock.lock(); defer { instancesLock.unlock() }
        if let r = instances[bundle.bundlePath] { return r }
        let r = DeferredRecognizer { RecognizerFactory.makeDefault(bundle: bundle) }
        instances[bundle.bundlePath] = r
        return r
    }

    public init(load: @escaping () -> Recognizer) {
        group.enter()
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            let r = load()
            lock.lock(); inner = r; lock.unlock()
            group.leave()
        }
    }

    private var loaded: Recognizer? { lock.lock(); defer { lock.unlock() }; return inner }

    public var isLoaded: Bool { loaded != nil }
    public var name: String { loaded?.name ?? "Loading…" }
    public var isMock: Bool { loaded?.isMock ?? false }
    public var labels: [String] { loaded?.labels ?? [] }

    /// Blocks until loaded; then calls `body` on the main queue.
    public func whenLoaded(_ body: @escaping (Recognizer) -> Void) {
        group.notify(queue: .main) { [weak self] in
            if let r = self?.loaded { body(r) }
        }
    }

    public func recognize(_ strokes: [Stroke], topK: Int) throws -> [Candidate] {
        group.wait()
        return try loaded?.recognize(strokes, topK: topK) ?? []
    }
}

/// Background-loaded suggester; returns no suggestions until the word list is indexed (never blocks).
public final class DeferredSuggester: Suggester {
    private var inner: Suggester?
    private let lock = NSLock()

    private static var instances: [String: DeferredSuggester] = [:]
    private static let instancesLock = NSLock()

    public static func shared(bundle: Bundle) -> DeferredSuggester {
        instancesLock.lock(); defer { instancesLock.unlock() }
        if let s = instances[bundle.bundlePath] { return s }
        let s = DeferredSuggester { () -> Suggester in
            if let f = FrequencyListSuggester(bundle: bundle) { return f }
            return StubSuggester()
        }
        instances[bundle.bundlePath] = s
        return s
    }

    public init(load: @escaping () -> Suggester) {
        DispatchQueue.global(qos: .utility).async { [self] in
            let s = load()
            lock.lock(); inner = s; lock.unlock()
        }
    }

    public func suggestions(forContext contextBefore: String, limit: Int) -> [Candidate] {
        lock.lock(); let s = inner; lock.unlock()
        return s?.suggestions(forContext: contextBefore, limit: limit) ?? []
    }
}
