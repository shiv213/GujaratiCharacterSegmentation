import Foundation
@testable import GujaratiHWCore

/// Locations in the repo (tests run in the simulator, which can read the host filesystem).
enum Repo {
    static let root: URL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()  // Tests
        .deletingLastPathComponent()  // ios
        .deletingLastPathComponent()  // apps
        .deletingLastPathComponent()  // repo root
    static var rasterFixtures: URL {
        // Override for ad-hoc checks: `TEST_RUNNER_GUJHW_RASTER_FIXTURES=/path xcodebuild test …`
        if let p = ProcessInfo.processInfo.environment["GUJHW_RASTER_FIXTURES"] { return URL(fileURLWithPath: p) }
        return root.appendingPathComponent("shared/raster_fixtures.json")
    }
    static let modelDir = root.appendingPathComponent("model")
    static let parityFixture = root.appendingPathComponent("apps/ios/Tests/Resources/coreml_parity.json")
    static let wordlist = root.appendingPathComponent("data/wordlist/gu_freq.tsv")
    static let bigrams = root.appendingPathComponent("data/wordlist/gu_bigrams.tsv")
}

/// One golden case from `shared/raster_fixtures.json`. The parser is tolerant of a few layouts since the
/// fixture is produced by `ml/` independently:
///   top level: `[case]` or `{"cases"|"fixtures"|"samples": [case], ...}`
///   case.strokes: `[[[x,y],...],...]` | `[[{"x":..,"y":..}],...]` | `[{"points": ...}]`
///   case.raster | image | pixels | expected: flat 4096 floats or 64×64 nested; values in [0,1] or [0,255]
///   case.label (optional): expected class for the model check
struct RasterFixture {
    var name: String
    var strokes: [Stroke]
    var raster: [Float]?
    var label: String?

    static func loadAll(from url: URL = Repo.rasterFixtures) throws -> [RasterFixture]? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let obj = try JSONSerialization.jsonObject(with: Data(contentsOf: url))
        let cases: [Any]
        if let a = obj as? [Any] { cases = a }
        else if let d = obj as? [String: Any],
                let a = (d["cases"] ?? d["fixtures"] ?? d["samples"] ?? d["items"]) as? [Any] { cases = a }
        else { throw NSError(domain: "fixture", code: 1, userInfo: [NSLocalizedDescriptionKey: "unrecognised fixture layout"]) }
        return cases.enumerated().compactMap { i, c in
            guard let d = c as? [String: Any], let s = d["strokes"] as? [Any] else { return nil }
            let strokes = s.compactMap(parseStroke)
            var raster: [Float]?
            if let b64 = d["expected_f32_b64"] as? String, let data = Data(base64Encoded: b64) {
                // 4096 little-endian float32, row-major
                raster = data.withUnsafeBytes { raw in
                    (0..<(data.count / 4)).map { Float(bitPattern: UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: $0 * 4, as: UInt32.self))) }
                }
            } else {
                let raw = d["raster"] ?? d["image"] ?? d["pixels"] ?? d["expected"] ?? d["expected_raster"]
                raster = raw.flatMap(flatten)
            }
            if let r = raster, (r.max() ?? 0) > 1.5 { raster = r.map { $0 / 255 } }
            let name = (d["name"] as? String) ?? (d["id"].map { "\($0)" }) ?? "case\(i)"
            return RasterFixture(name: name, strokes: strokes, raster: raster, label: d["label"] as? String)
        }
    }

    private static func parseStroke(_ any: Any) -> Stroke? {
        var pts: [Any]
        if let d = any as? [String: Any], let p = d["points"] as? [Any] { pts = p }
        else if let p = any as? [Any] { pts = p }
        else { return nil }
        // Also accept {"x":[...],"y":[...]} column layout.
        if pts.isEmpty, let d = any as? [String: Any], let xs = d["x"] as? [Double], let ys = d["y"] as? [Double] {
            pts = zip(xs, ys).map { [$0, $1] }
        }
        let out: [StrokePoint] = pts.compactMap { p in
            if let a = p as? [Double], a.count >= 2 { return StrokePoint(x: a[0], y: a[1]) }
            if let a = p as? [NSNumber], a.count >= 2 { return StrokePoint(x: a[0].doubleValue, y: a[1].doubleValue) }
            if let d = p as? [String: Any], let x = (d["x"] as? NSNumber)?.doubleValue, let y = (d["y"] as? NSNumber)?.doubleValue {
                return StrokePoint(x: x, y: y)
            }
            return nil
        }
        return Stroke(points: out)
    }

    private static func flatten(_ any: Any) -> [Float]? {
        if let n = any as? NSNumber { return [n.floatValue] }
        if let a = any as? [Any] {
            var out: [Float] = []
            for e in a { guard let f = flatten(e) else { return nil }; out += f }
            return out
        }
        return nil
    }
}
