import XCTest
@testable import GujaratiHWCore

final class TopKTests: XCTestCase {
    func testSoftmaxSumsToOneAndIsStable() {
        let p = TopK.softmax([1000, 1001, 1002])
        XCTAssertEqual(p.reduce(0, +), 1, accuracy: 1e-5)
        XCTAssertTrue(p.allSatisfy { $0.isFinite })
        XCTAssertGreaterThan(p[2], p[1])
        XCTAssertEqual(p[2], 0.6652, accuracy: 1e-3)
    }

    func testSoftmaxNegativeAndEmpty() {
        XCTAssertEqual(TopK.softmax([]), [])
        let p = TopK.softmax([-1e4, 0])
        XCTAssertEqual(p[1], 1, accuracy: 1e-6)
        XCTAssertEqual(p[0], 0, accuracy: 1e-6)
    }

    func testIndicesOrderingAndTies() {
        XCTAssertEqual(TopK.indices([0.1, 0.5, 0.3, 0.5], k: 3), [1, 3, 2])
        XCTAssertEqual(TopK.indices([1, 2], k: 5), [1, 0])
        XCTAssertEqual(TopK.indices([1, 2], k: 0), [])
    }

    func testCandidatesUseLabelsAndProbabilities() {
        let c = TopK.candidates(logits: [0, 3, 1, 2], labels: ["ક", "ખ", "ગ", "ઘ"], k: 2)
        XCTAssertEqual(c.map(\.text), ["ખ", "ઘ"])
        XCTAssertGreaterThan(c[0].score, c[1].score)
        XCTAssertEqual(c[0].kind, .character)
        let all = TopK.candidates(logits: [0, 3, 1, 2], labels: ["ક", "ખ", "ગ", "ઘ"], k: 10)
        XCTAssertEqual(all.map(\.score).reduce(0, +), 1, accuracy: 1e-5)
    }

    func testCandidatesIgnoreUnlabelledLogitsAndDuplicates() {
        let c = TopK.candidates(logits: [5, 1, 9], labels: ["અ", "અ"], k: 5)
        XCTAssertEqual(c.map(\.text), ["અ"])
    }

    func testMockRecognizerIsDeterministicAndInputDependent() throws {
        let m = MockRecognizer()
        let a = [Stroke(points: [StrokePoint(x: 0, y: 0), StrokePoint(x: 10, y: 10)])]
        let b = [Stroke(points: [StrokePoint(x: 0, y: 10), StrokePoint(x: 5, y: 0), StrokePoint(x: 10, y: 10)])]
        let ra = try m.recognize(a, topK: 8), ra2 = try m.recognize(a, topK: 8)
        XCTAssertEqual(ra.count, 8)
        XCTAssertEqual(ra, ra2)
        XCTAssertNotEqual(ra.map(\.text), try m.recognize(b, topK: 8).map(\.text))
        XCTAssertEqual(try m.recognize([], topK: 8), [])
    }

    func testFactoryFallsBackToMockWithoutModel() {
        // The test bundle never contains the model.
        let r = RecognizerFactory.makeDefault(bundle: Bundle(for: TopKTests.self))
        XCTAssertTrue(r.isMock)
    }
}
