import XCTest
@testable import GujaratiHWCore

private final class FakeRecognizer: Recognizer {
    var name: String { "fake" }
    var isMock: Bool { true }
    var labels: [String] { ["ક", "ખ", "ગ", "ઘ", "અ"] }
    func recognize(_ strokes: [Stroke], topK: Int) throws -> [Candidate] {
        guard !strokes.isEmpty else { return [] }
        // Top candidate depends on stroke count so we can tell results apart.
        let labels = ["ક", "ખ", "ગ", "ઘ"]
        return [Candidate(text: labels[(strokes.count - 1) % 4], score: 0.9), Candidate(text: "અ", score: 0.1)]
    }
}

private final class Sink: TextSink {
    var text = ""
    func insertText(_ s: String) { text += s }
    func deleteBackward() { if !text.isEmpty { var u = text.unicodeScalars; u.removeLast(); text = String(u) } }
    var documentContextBeforeInput: String? { text }
}

final class SessionTests: XCTestCase {
    private var sink: Sink!
    private var session: HandwritingSession!
    private let dot = Stroke(points: [StrokePoint(x: 1, y: 1)])

    override func setUp() {
        sink = Sink()
        var s = HandwritingSettings()
        s.autoCommitDelay = 0.9
        session = HandwritingSession(recognizer: FakeRecognizer(), suggester: StubSuggester(), settings: s)
        session.synchronous = true
        session.sink = sink
    }

    func testTapCandidateCommitsAndClears() {
        session.addStroke(dot)
        XCTAssertEqual(session.candidates.first?.text, "ક")
        session.commit(session.candidates[1])
        XCTAssertEqual(sink.text, "અ")
        XCTAssertFalse(session.hasInk)
    }

    func testAutoCommitAfterPause() {
        let t0 = Date()
        session.addStroke(dot, at: t0)
        XCTAssertFalse(session.strokeWillBegin(at: t0.addingTimeInterval(0.5)), "no commit before the pause")
        session.addStroke(dot, at: t0.addingTimeInterval(0.6))
        XCTAssertTrue(session.strokeWillBegin(at: t0.addingTimeInterval(1.6)))
        XCTAssertEqual(sink.text, "ખ")  // 2 strokes → second label
        XCTAssertFalse(session.hasInk)
    }

    func testAutoCommitCanBeDisabled() {
        session.settings.autoCommitEnabled = false
        let t0 = Date()
        session.addStroke(dot, at: t0)
        XCTAssertFalse(session.strokeWillBegin(at: t0.addingTimeInterval(5)))
        XCTAssertEqual(sink.text, "")
    }

    func testDeleteUndoesStrokeThenDeletesText() {
        sink.text = "ગ"
        session.addStroke(dot)
        session.addStroke(dot)
        session.deleteKey()
        XCTAssertEqual(session.strokes.count, 1)
        XCTAssertEqual(session.candidates.first?.text, "ક")
        session.deleteKey()
        XCTAssertFalse(session.hasInk)
        XCTAssertEqual(sink.text, "ગ")
        session.deleteKey()
        XCTAssertEqual(sink.text, "")
    }

    func testSpaceCommitsTopWhenInkedElseSpace() {
        session.addStroke(dot)
        session.spaceKey()
        XCTAssertEqual(sink.text, "ક")
        session.spaceKey()
        XCTAssertEqual(sink.text, "ક ")
    }

    func testCompletionInsertsSuffix() {
        let sug = FrequencyListSuggester(tsv: "કમલ\t50\nકલમ\t100\nઘર\t10\n")
        let s = HandwritingSession(recognizer: FakeRecognizer(), suggester: sug, settings: HandwritingSettings())
        s.synchronous = true
        s.sink = sink
        sink.text = "હું ક"
        s.refreshCompletions()
        XCTAssertEqual(s.candidates.map(\.text), ["કલમ", "કમલ"])
        XCTAssertEqual(s.candidates.first?.kind, .completion)
        s.commit(s.candidates[0])
        XCTAssertEqual(sink.text, "હું કલમ ")
    }

    func testCurrentWordUsesScalars() {
        XCTAssertEqual(WordContext.currentWord(in: "abc કિ"), "કિ")
        XCTAssertEqual(WordContext.currentWord(in: "abc "), "")
        // "ક" is a scalar-prefix of "કિતાબ" even though not a grapheme prefix.
        let sug = FrequencyListSuggester(tsv: "કિતાબ\t3")
        XCTAssertEqual(sug.suggestions(forContext: "ક", limit: 5).map(\.text), ["કિતાબ"])
        XCTAssertEqual(FrequencyListSuggester.completionSuffix(word: "કિતાબ", context: "ક"), "િતાબ")
    }

    func testStrokeCodableRoundTrip() throws {
        let s = [Stroke(points: [StrokePoint(x: 1.234, y: 5.678, t: 0.0123)])]
        let data = try JSONEncoder().encode(s)
        XCTAssertEqual(String(data: data, encoding: .utf8), "[[[1.23,5.68,0.012]]]")
        let back = try JSONDecoder().decode([Stroke].self, from: data)
        XCTAssertEqual(back[0].points[0].x, 1.23, accuracy: 1e-9)
    }
}
