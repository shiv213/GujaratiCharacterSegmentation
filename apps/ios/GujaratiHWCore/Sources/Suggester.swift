import Foundation

/// Word-completion hook for the candidate bar. Given the text before the cursor, return completions for
/// the word being typed (or next-word predictions after a space). `Candidate.text` is the FULL word; the
/// session inserts only the missing suffix (plus a trailing space).
public protocol Suggester: AnyObject {
    func suggestions(forContext contextBefore: String, limit: Int) -> [Candidate]
}

public enum WordContext {
    static func isGujarati(_ s: Unicode.Scalar) -> Bool {
        (0x0A80...0x0AFF).contains(s.value) && !(0x0AE6...0x0AEF).contains(s.value)  // excl. digits
    }

    /// The trailing run of Gujarati letters/signs (U+0A80–U+0AFF minus digits) before the cursor.
    public static func currentWord(in context: String) -> String {
        var scalars: [Unicode.Scalar] = []
        for s in context.unicodeScalars.reversed() {
            if isGujarati(s) { scalars.append(s) } else { break }
        }
        return String(String.UnicodeScalarView(scalars.reversed()))
    }

    /// The last complete Gujarati word when the context ends with a single space after it, e.g. "… છે " → "છે".
    public static func previousWord(in context: String) -> String? {
        guard context.unicodeScalars.last == " " else { return nil }
        let w = currentWord(in: String(String.UnicodeScalarView(context.unicodeScalars.dropLast())))
        return w.isEmpty ? nil : w
    }

    /// Text to insert to turn the current word into `word`.
    public static func completionSuffix(word: String, context: String) -> String {
        let prefix = currentWord(in: context).unicodeScalars
        let w = word.unicodeScalars
        guard w.starts(with: prefix) else { return word }
        return String(String.UnicodeScalarView(w.dropFirst(prefix.count)))
    }
}

/// Default: no completions.
public final class StubSuggester: Suggester {
    public init() {}
    public func suggestions(forContext contextBefore: String, limit: Int) -> [Candidate] { [] }
}

/// A read-only, memory-mapped UTF-8 TSV whose lines are sorted bytewise by their key (the first column,
/// or the first two columns for bigrams). Only a UInt32 line-offset index lives in dirty memory
/// (~4 bytes/line); the text itself is file-backed pages the OS can evict.
final class SortedTSV {
    let data: Data
    private(set) var starts: [UInt32] = []

    init(data: Data) {
        self.data = data
        data.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
            let b = buf.bindMemory(to: UInt8.self)
            var s = 0
            var out: [UInt32] = []
            out.reserveCapacity(b.count / 20)
            for i in 0..<b.count where b[i] == 0x0A {
                if i > s { out.append(UInt32(s)) }
                s = i + 1
            }
            if s < b.count { out.append(UInt32(s)) }
            starts = out
        }
        // Defensive: fall back to sorting the index if the file is not bytewise sorted.
        if !isSorted() { starts.sort { compareLines($0, $1) } }
    }

    convenience init?(url: URL) {
        guard let d = try? Data(contentsOf: url, options: .alwaysMapped) else { return nil }
        self.init(data: d)
    }

    convenience init(text: String) {
        let lines = text.split(whereSeparator: \.isNewline).map(String.init)
        let sorted = lines.sorted { Array($0.utf8).lexicographicallyPrecedes(Array($1.utf8)) }
        self.init(data: Data((sorted.joined(separator: "\n") + "\n").utf8))
    }

    var count: Int { starts.count }

    private func lineRange(_ idx: Int, _ b: UnsafeBufferPointer<UInt8>) -> Range<Int> {
        let s = Int(starts[idx])
        var e = s
        while e < b.count, b[e] != 0x0A { e += 1 }
        return s..<e
    }

    private func isSorted() -> Bool {
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let b = raw.bindMemory(to: UInt8.self)
            guard starts.count > 1 else { return true }
            for i in 1..<starts.count {
                let a = b[lineRange(i - 1, b)], c = b[lineRange(i, b)]
                if c.lexicographicallyPrecedes(a) { return false }
            }
            return true
        }
    }

    private func compareLines(_ x: UInt32, _ y: UInt32) -> Bool {
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let b = raw.bindMemory(to: UInt8.self)
            func line(_ s: UInt32) -> Slice<UnsafeBufferPointer<UInt8>> {
                var e = Int(s); while e < b.count, b[e] != 0x0A { e += 1 }
                return b[Int(s)..<e]
            }
            return line(x).lexicographicallyPrecedes(line(y))
        }
    }

    /// Calls `body` with the columns of every line starting with `prefix` (bytewise), in file order.
    /// Return false from `body` to stop.
    func forEachLine(withPrefix prefix: [UInt8], _ body: ([Substring]) -> Bool) {
        data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let b = raw.bindMemory(to: UInt8.self)
            // lower bound: first line >= prefix
            var lo = 0, hi = starts.count
            while lo < hi {
                let mid = (lo + hi) / 2
                if b[lineRange(mid, b)].lexicographicallyPrecedes(prefix) { lo = mid + 1 } else { hi = mid }
            }
            var i = lo
            while i < starts.count {
                let r = lineRange(i, b)
                guard b[r].starts(with: prefix) else { break }
                let s = String(decoding: UnsafeBufferPointer(rebasing: b[r]), as: UTF8.self)
                if !body(s.split(separator: "\t", omittingEmptySubsequences: false)) { break }
                i += 1
            }
        }
    }
}

/// Prefix completion + next-word prediction backed by the bundled word lists:
///  - `gu_words.tsv`   `word<TAB>count`, sorted bytewise by word (trimmed top-N of data/wordlist/gu_freq.tsv)
///  - `gu_bigrams.tsv` `w1<TAB>w2<TAB>count`, sorted bytewise (trimmed data/wordlist/gu_bigrams.tsv)
/// `scripts/embed_model.sh` produces both at build time. Files are memory-mapped.
public final class FrequencyListSuggester: Suggester {
    private let words: SortedTSV
    private let bigrams: SortedTSV?
    /// Cap on how many prefix matches are scanned for very short prefixes (keeps latency bounded).
    public var maxScan = 20_000

    public var count: Int { words.count }
    public var bigramCount: Int { bigrams?.count ?? 0 }

    init(words: SortedTSV, bigrams: SortedTSV?) {
        self.words = words
        self.bigrams = bigrams
    }

    /// From in-memory TSV text (tests). Lines need not be sorted.
    public convenience init(tsv: String, bigramTSV: String? = nil) {
        self.init(words: SortedTSV(text: tsv), bigrams: bigramTSV.map { SortedTSV(text: $0) })
    }

    public convenience init?(bundle: Bundle = .main) {
        guard let url = bundle.url(forResource: "gu_words", withExtension: "tsv"),
              let w = SortedTSV(url: url) else { return nil }
        let b = bundle.url(forResource: "gu_bigrams", withExtension: "tsv").flatMap { SortedTSV(url: $0) }
        self.init(words: w, bigrams: b)
    }

    public func suggestions(forContext contextBefore: String, limit: Int) -> [Candidate] {
        guard limit > 0 else { return [] }
        let prefix = WordContext.currentWord(in: contextBefore)
        if prefix.isEmpty {
            guard let prev = WordContext.previousWord(in: contextBefore) else { return [] }
            return nextWords(after: prev, limit: limit)
        }
        return completions(of: prefix, limit: limit)
    }

    func completions(of prefix: String, limit: Int) -> [Candidate] {
        let p = Array(prefix.utf8)
        var best: [(String, Int)] = []
        var scanned = 0
        words.forEachLine(withPrefix: p) { cols in
            scanned += 1
            guard cols.count >= 2, cols[0].utf8.count > p.count else { return scanned < maxScan }
            let c = Int(cols[1]) ?? 0
            Self.insertTop(&best, (String(cols[0]), c), limit: limit)
            return scanned < maxScan
        }
        let total = Float(max(best.first?.1 ?? 1, 1))
        return best.map { Candidate(text: $0.0, score: Float($0.1) / total, kind: .completion) }
    }

    func nextWords(after word: String, limit: Int) -> [Candidate] {
        guard let bigrams else { return [] }
        var best: [(String, Int)] = []
        bigrams.forEachLine(withPrefix: Array((word + "\t").utf8)) { cols in
            if cols.count >= 3 { Self.insertTop(&best, (String(cols[1]), Int(cols[2]) ?? 0), limit: limit) }
            return true
        }
        let total = Float(max(best.first?.1 ?? 1, 1))
        return best.map { Candidate(text: $0.0, score: Float($0.1) / total, kind: .completion) }
    }

    private static func insertTop(_ best: inout [(String, Int)], _ e: (String, Int), limit: Int) {
        if best.count == limit, let last = best.last, last.1 >= e.1 { return }
        let i = best.firstIndex { $0.1 < e.1 } ?? best.count
        best.insert(e, at: i)
        if best.count > limit { best.removeLast() }
    }

    /// Back-compat helper.
    public static func completionSuffix(word: String, context: String) -> String {
        WordContext.completionSuffix(word: word, context: context)
    }
}
