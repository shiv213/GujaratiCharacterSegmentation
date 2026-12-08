import XCTest
@testable import GujaratiHWCore

final class RasterizerTests: XCTestCase {
    let r = Rasterizer.contract

    private func px(_ img: [Float], _ x: Int, _ y: Int) -> Float { img[y * 64 + x] }
    private func stroke(_ pts: [(Double, Double)]) -> Stroke { Stroke(points: pts.map { StrokePoint(x: $0.0, y: $0.1) }) }

    func testEmptyIsBlank() {
        let img = r.rasterize([])
        XCTAssertEqual(img.count, 4096)
        XCTAssertEqual(img.reduce(0, +), 0)
    }

    func testSinglePointIsCenteredDot() {
        let img = r.rasterize([stroke([(123, 456)])])
        // s < 1e-6 → s = 1; w = h = 0 → point maps to (32, 32): a 3-px dot centred on the pixel corner.
        XCTAssertGreaterThan(px(img, 31, 31), 0.9)
        XCTAssertGreaterThan(px(img, 32, 32), 0.9)
        XCTAssertEqual(px(img, 28, 32), 0)
        XCTAssertEqual(img.reduce(0, +), Float.pi * 1.5 * 1.5, accuracy: 0.6)
    }

    func testHorizontalLineGeometry() {
        // w=10, h=0 → scale 5.2, x ∈ [6, 58], y = 32, width 3 → rows 31,32 full, 30 & 33 half.
        let img = r.rasterize([stroke([(0, 0), (10, 0)])])
        XCTAssertGreaterThan(px(img, 32, 31), 0.95)
        XCTAssertGreaterThan(px(img, 32, 32), 0.95)
        XCTAssertEqual(px(img, 32, 30), 0.5, accuracy: 0.1)
        XCTAssertEqual(px(img, 32, 33), 0.5, accuracy: 0.1)
        XCTAssertEqual(px(img, 32, 29), 0)
        XCTAssertEqual(px(img, 32, 34), 0)
        // ends: x=6 with round cap reaching 4.5
        XCTAssertGreaterThan(px(img, 6, 31), 0.5)
        XCTAssertEqual(px(img, 3, 31), 0)
        XCTAssertEqual(px(img, 60, 31), 0)
        XCTAssertEqual(img.reduce(0, +), 52 * 3 + Float.pi * 2.25, accuracy: 2)
    }

    func testYAxisPointsDown() {
        // Two dots: the one with smaller y must be in the upper half.
        let img = r.rasterize([stroke([(0, 0)]), stroke([(0, 10)])])
        let top = (0..<32).reduce(Float(0)) { s, y in s + (0..<64).reduce(Float(0)) { $0 + px(img, $1, y) } }
        let bottom = (32..<64).reduce(Float(0)) { s, y in s + (0..<64).reduce(Float(0)) { $0 + px(img, $1, y) } }
        XCTAssertEqual(top, bottom, accuracy: 0.5)
        XCTAssertGreaterThan(px(img, 32, 6), 0.9)   // first dot at y = 6
        XCTAssertGreaterThan(px(img, 32, 57), 0.9)  // second at y = 58
    }

    func testScaleAndTranslationInvariance() {
        let a = [stroke([(0, 0), (30, 40), (60, 10)]), stroke([(10, 50), (50, 50)])]
        let b = a.map { Stroke(points: $0.points.map { StrokePoint(x: $0.x * 3.7 + 1000, y: $0.y * 3.7 - 42) }) }
        let ia = r.rasterize(a), ib = r.rasterize(b)
        let maxDiff = zip(ia, ib).map { abs($0 - $1) }.max() ?? 0
        XCTAssertLessThan(maxDiff, 0.02)
    }

    func testTallShapeIsCenteredAndFits52Box() {
        // Vertical line: h=10, w=0 → y ∈ [6, 58] at x = 32.
        let img = r.rasterize([stroke([(5, 0), (5, 10)])])
        XCTAssertGreaterThan(px(img, 31, 32), 0.95)
        XCTAssertGreaterThan(px(img, 32, 32), 0.95)
        XCTAssertEqual(px(img, 31, 3), 0)
        XCTAssertGreaterThan(px(img, 31, 6), 0.5)
        XCTAssertEqual(px(img, 20, 32), 0)
    }

    func testValuesInUnitRange() {
        let img = r.rasterize([stroke([(0, 0), (3, 7), (9, 2), (4, 4)]), stroke([(1, 9)])])
        XCTAssertTrue(img.allSatisfy { $0 >= 0 && $0 <= 1 })
        XCTAssertEqual(img.max(), 1)
    }

    /// Golden comparison against `ml/gujhw/raster.py` output (the reference claims ports agree to ~1e-4).
    func testMatchesGoldenFixtures() throws {
        guard let cases = try RasterFixture.loadAll() else {
            throw XCTSkip("shared/raster_fixtures.json not found – golden raster comparison skipped")
        }
        let withRaster = cases.filter { $0.raster != nil }
        guard !withRaster.isEmpty else { throw XCTSkip("fixture has no raster data") }
        var worst = (name: "", diff: Float(0))
        for c in withRaster {
            let expected = c.raster!
            XCTAssertEqual(expected.count, 4096, "\(c.name): expected 64×64")
            guard expected.count == 4096 else { continue }
            let got = r.rasterize(c.strokes)
            // Contract tolerance (shared/raster_fixtures.json "tolerance"): 1e-3.
            let maxDiff = zip(got, expected).map { abs($0 - $1) }.max() ?? 0
            if maxDiff > worst.diff { worst = (c.name, maxDiff) }
            XCTAssertLessThanOrEqual(maxDiff, 1e-3, "\(c.name): max abs pixel diff \(maxDiff)")
        }
        print("[raster fixtures] \(withRaster.count) cases, worst max-abs-diff \(worst.diff) (\(worst.name))")
    }
}
