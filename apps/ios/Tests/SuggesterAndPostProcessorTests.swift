import XCTest
@testable import GujaratiHWCore

final class PostProcessorTests: XCTestCase {
    private func cands(_ s: [(String, Float)]) -> [Candidate] { s.map { Candidate(text: $0.0, score: $0.1) } }
    let pp = CandidatePostProcessor(validLabels: ["ર", "૨", "પ", "૫", "ચ", "ય", "ક", "કિ", "કી", "કુ", "કૂ", "ટ", "૩", "૧"])

    func testPartnerInsertedWhenMissing() {
        let out = pp.process(cands([("ર", 0.8), ("ટ", 0.1), ("૩", 0.05)]), contextBefore: "", limit: 8)
        XCTAssertEqual(out.map(\.text), ["ર", "૨", "ટ", "૩"])
    }

    func testPartnerMovedToSecond() {
        let out = pp.process(cands([("પ", 0.8), ("ટ", 0.1), ("૫", 0.05)]), contextBefore: "", limit: 8)
        XCTAssertEqual(out.map(\.text), ["પ", "૫", "ટ"])
    }

    func testMatraSiblings() {
        XCTAssertEqual(pp.partner(of: "કિ"), "કી")
        XCTAssertEqual(pp.partner(of: "કી"), "કિ")
        XCTAssertEqual(pp.partner(of: "કૂ"), "કુ")
        XCTAssertNil(pp.partner(of: "ખિ"), "partner must be a valid label")
        let out = pp.process(cands([("કિ", 0.9), ("ક", 0.05)]), contextBefore: "", limit: 8)
        XCTAssertEqual(out.map(\.text), ["કિ", "કી", "ક"])
    }

    func testDigitPreferredAfterDigit() {
        let raw = cands([("ર", 0.6), ("૨", 0.3), ("ટ", 0.1)])
        XCTAssertEqual(pp.process(raw, contextBefore: "abc ", limit: 8).first?.text, "ર")
        let afterDigit = pp.process(raw, contextBefore: "૧", limit: 8)
        XCTAssertEqual(afterDigit.map(\.text).prefix(2), ["૨", "ર"])
        // digit partner injected even if the model did not propose it
        let only = pp.process(cands([("પ", 0.9), ("ટ", 0.1)]), contextBefore: "12", limit: 8)
        XCTAssertEqual(only.first?.text, "૫")
    }

    func testLimitRespected() {
        let out = pp.process(cands([("ર", 0.5), ("ક", 0.2), ("ટ", 0.1)]), contextBefore: "", limit: 2)
        XCTAssertEqual(out.map(\.text), ["ર", "૨"])
    }
}

final class SuggesterTests: XCTestCase {
    func testSortedTSVBinarySearch() {
        let tsv = SortedTSV(text: "ખ\t1\nકલમ\t100\nક\t5\nકમલ\t50\nકિતાબ\t3\nઘર\t10")
        var got: [String] = []
        tsv.forEachLine(withPrefix: Array("ક".utf8)) { got.append(String($0[0])); return true }
        XCTAssertEqual(Set(got), ["ક", "કલમ", "કમલ", "કિતાબ"])
        got = []
        tsv.forEachLine(withPrefix: Array("ગ".utf8)) { got.append(String($0[0])); return true }
        XCTAssertEqual(got, [])
    }

    func testCompletionsRankedByFrequency() {
        let s = FrequencyListSuggester(tsv: "કમલ\t50\nકલમ\t100\nક\t500\nકિતાબ\t3\nઘર\t10")
        XCTAssertEqual(s.suggestions(forContext: "હું ક", limit: 5).map(\.text), ["કલમ", "કમલ", "કિતાબ"])
        XCTAssertEqual(s.suggestions(forContext: "હું ક", limit: 1).map(\.text), ["કલમ"])
        XCTAssertEqual(s.suggestions(forContext: "abc", limit: 5), [])
    }

    func testNextWordFromBigrams() {
        let s = FrequencyListSuggester(tsv: "છે\t9\nકે\t5\nઅને\t4", bigramTSV: "છે\tકે\t120\nછે\tઅને\t70\nઆવે\tછે\t60")
        XCTAssertEqual(s.suggestions(forContext: "આ છે ", limit: 3).map(\.text), ["કે", "અને"])
        XCTAssertEqual(s.suggestions(forContext: "આ છે  ", limit: 3), [], "only directly after one space")
    }

    func testCompletionSuffixAndTrailingSpace() {
        XCTAssertEqual(WordContext.completionSuffix(word: "કિતાબ", context: "x ક"), "િતાબ")
        XCTAssertEqual(WordContext.previousWord(in: "હું છું "), "છું")
        XCTAssertNil(WordContext.previousWord(in: "૧૨ "), "digits are not words")
    }

    /// Real word list (data/wordlist/gu_freq.tsv), trimmed the same way the build does.
    func testRealWordListLatencyAndQuality() throws {
        guard let text = try? String(contentsOf: Repo.wordlist, encoding: .utf8) else {
            throw XCTSkip("data/wordlist/gu_freq.tsv not present")
        }
        let top = text.split(separator: "\n", maxSplits: 40_000).prefix(40_000).joined(separator: "\n")
        let bigramText = (try? String(contentsOf: Repo.bigrams, encoding: .utf8))
            .map { $0.split(separator: "\n", maxSplits: 40_000).prefix(40_000).joined(separator: "\n") }
        let s = FrequencyListSuggester(tsv: top, bigramTSV: bigramText)
        XCTAssertEqual(s.count, 40_000)
        let t0 = Date()
        var res: [Candidate] = []
        for _ in 0..<50 { res = s.suggestions(forContext: "ક", limit: 4) }
        let ms = Date().timeIntervalSince(t0) * 1000 / 50
        print("[suggest] 'ક' → \(res.map(\.text)) avg \(String(format: "%.2f", ms)) ms")
        XCTAssertEqual(res.count, 4)
        XCTAssertTrue(res.allSatisfy { $0.text.hasPrefix("ક") || $0.text.unicodeScalars.first == "ક" })
        let next = s.suggestions(forContext: "આવે છે ", limit: 3)
        print("[suggest] next after 'છે' → \(next.map(\.text))")
        XCTAssertFalse(next.isEmpty)
        XCTAssertLessThan(ms, 20)
    }
}
