import Foundation
import CoreGraphics

/// Converts strokes into the model's input image, exactly as specified in
/// `shared/MODEL_CONTRACT.md` (v1). Reference implementation: `ml/gujhw/raster.py`.
///
///  1. bbox over all points; `s = max(w, h)` (or 1 if degenerate)
///  2. scale = 52 / s, centred in a 64×64 canvas
///  3. anti-aliased polylines, round caps/joins, width 3.0 px; single-point stroke = dot of diameter 3
///  4. 0.0 = background, 1.0 = ink, row-major, row 0 = top.
public struct Rasterizer: Sendable {
    public let size: Int
    public let box: Double
    public let lineWidth: Double

    public static let contract = Rasterizer(size: 64, box: 52, lineWidth: 3.0)

    public init(size: Int = 64, box: Double = 52, lineWidth: Double = 3.0) {
        self.size = size
        self.box = box
        self.lineWidth = lineWidth
    }

    /// Maps strokes into raster pixel space (x right, y down, origin top-left of the canvas).
    public func normalizedStrokes(_ strokes: [Stroke]) -> [[CGPoint]] {
        guard let bb = strokes.boundingBox else { return [] }
        let minX = Double(bb.minX), minY = Double(bb.minY)
        let w = Double(bb.width), h = Double(bb.height)
        var s = max(w, h)
        if s < 1e-6 { s = 1 }
        let scale = box / s
        let n = Double(size)
        let offX = (n - w * scale) / 2
        let offY = (n - h * scale) / 2
        return strokes.map { stroke in
            stroke.points.map { p in
                CGPoint(x: (p.x - minX) * scale + offX, y: (p.y - minY) * scale + offY)
            }
        }
    }

    /// Returns `size*size` float32 values in [0, 1], row-major, row 0 = top.
    ///
    /// Anti-aliasing is analytic, exactly like `ml/gujhw/raster.py`: for each pixel centre
    /// `(i+0.5, j+0.5)`, `d` = distance to the nearest segment of any stroke (a single point is a
    /// degenerate segment), and `value = clamp(r + 0.5 - d, 0, 1)` with `r = lineWidth/2`.
    /// This equals a round-capped/joined polyline of width 3 with a 1-px coverage ramp. (Core Graphics'
    /// coverage AA was not used because it cannot reproduce the reference to ~1e-4.)
    public func rasterize(_ strokes: [Stroke]) -> [Float] {
        let n = size
        let paths = normalizedStrokes(strokes)
        guard !paths.isEmpty else { return [Float](repeating: 0, count: n * n) }
        let r = lineWidth / 2
        let reach = r + 0.5
        var dmin2 = [Double](repeating: .infinity, count: n * n)

        dmin2.withUnsafeMutableBufferPointer { D in
            for pts in paths where !pts.isEmpty {
                let segCount = max(pts.count - 1, 1)
                for k in 0..<segCount {
                    let a = pts[k]
                    let b = pts.count == 1 ? a : pts[k + 1]
                    let x0 = Double(a.x), y0 = Double(a.y), x1 = Double(b.x), y1 = Double(b.y)
                    let xmin = max(Int((min(x0, x1) - reach - 0.5).rounded(.down)), 0)
                    let xmax = min(Int((max(x0, x1) + reach + 0.5).rounded(.up)), n - 1)
                    let ymin = max(Int((min(y0, y1) - reach - 0.5).rounded(.down)), 0)
                    let ymax = min(Int((max(y0, y1) + reach + 0.5).rounded(.up)), n - 1)
                    if xmin > xmax || ymin > ymax { continue }
                    let dx = x1 - x0, dy = y1 - y0
                    let l2 = dx * dx + dy * dy
                    for j in ymin...ymax {
                        let cy = Double(j) + 0.5
                        for i in xmin...xmax {
                            let cx = Double(i) + 0.5
                            let d2: Double
                            if l2 < 1e-12 {
                                d2 = (cx - x0) * (cx - x0) + (cy - y0) * (cy - y0)
                            } else {
                                let t = min(max(((cx - x0) * dx + (cy - y0) * dy) / l2, 0), 1)
                                let ex = cx - (x0 + t * dx), ey = cy - (y0 + t * dy)
                                d2 = ex * ex + ey * ey
                            }
                            if d2 < D[j * n + i] { D[j * n + i] = d2 }
                        }
                    }
                }
            }
        }
        return dmin2.map { Float(min(max(r + 0.5 - $0.squareRoot(), 0), 1)) }
    }

    /// Debug helper: render a raster as a grayscale CGImage (white ink on black).
    public func image(from raster: [Float]) -> CGImage? {
        let n = size
        var bytes = raster.map { UInt8(max(0, min(255, ($0 * 255).rounded()))) }
        return bytes.withUnsafeMutableBytes { buf -> CGImage? in
            guard let ctx = CGContext(data: buf.baseAddress, width: n, height: n, bitsPerComponent: 8,
                                      bytesPerRow: n, space: CGColorSpaceCreateDeviceGray(),
                                      bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return nil }
            return ctx.makeImage()
        }
    }
}
