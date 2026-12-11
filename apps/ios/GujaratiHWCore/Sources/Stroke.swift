import Foundation
import CoreGraphics

/// One sampled touch point. Coordinates are in the drawing view's points (x right, y down).
/// `t` is seconds since the start of the current character (used only for sample export).
public struct StrokePoint: Codable, Equatable, Sendable {
    public var x: Double
    public var y: Double
    public var t: Double

    public init(x: Double, y: Double, t: Double = 0) {
        self.x = x
        self.y = y
        self.t = t
    }

    public init(_ p: CGPoint, t: Double = 0) {
        self.init(x: Double(p.x), y: Double(p.y), t: t)
    }

    public var cgPoint: CGPoint { CGPoint(x: x, y: y) }

    // Encoded compactly as [x, y, t] to keep sample files small.
    public init(from decoder: Decoder) throws {
        var c = try decoder.unkeyedContainer()
        x = try c.decode(Double.self)
        y = try c.decode(Double.self)
        t = c.isAtEnd ? 0 : try c.decode(Double.self)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.unkeyedContainer()
        try c.encode((x * 100).rounded() / 100)
        try c.encode((y * 100).rounded() / 100)
        try c.encode((t * 1000).rounded() / 1000)
    }
}

/// A single pen-down → pen-up trace. Raw (unsmoothed) points – these are what the recognizer sees.
public struct Stroke: Codable, Equatable, Sendable {
    public var points: [StrokePoint]

    public init(points: [StrokePoint] = []) {
        self.points = points
    }

    public init(from decoder: Decoder) throws {
        points = try decoder.singleValueContainer().decode([StrokePoint].self)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.singleValueContainer()
        try c.encode(points)
    }
}

public extension Array where Element == Stroke {
    /// Bounding box over all points of all strokes, or nil if there are no points.
    var boundingBox: CGRect? {
        var minX = Double.infinity, minY = Double.infinity
        var maxX = -Double.infinity, maxY = -Double.infinity
        var any = false
        for s in self {
            for p in s.points {
                any = true
                minX = Swift.min(minX, p.x); maxX = Swift.max(maxX, p.x)
                minY = Swift.min(minY, p.y); maxY = Swift.max(maxY, p.y)
            }
        }
        guard any else { return nil }
        return CGRect(x: minX, y: minY, width: maxX - minX, height: maxY - minY)
    }

    var pointCount: Int { reduce(0) { $0 + $1.points.count } }
}
