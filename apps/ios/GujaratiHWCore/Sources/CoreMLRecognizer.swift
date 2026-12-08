import Foundation
import CoreML

public enum RecognizerError: Error, CustomStringConvertible {
    case labelsMissing
    case badLabels(String)
    case missingOutput(String)
    case unsupportedOutputType

    public var description: String {
        switch self {
        case .labelsMissing: return "labels.json not found next to the model"
        case .badLabels(let m): return "labels.json invalid: \(m)"
        case .missingOutput(let n): return "model has no output named \(n)"
        case .unsupportedOutputType: return "unsupported output multiarray type"
        }
    }
}

/// Runs `GujaratiHW.mlmodelc` (compiled from `model/GujaratiHW.mlpackage`) per MODEL_CONTRACT v1:
/// input `image` [1,1,64,64] float32, output `logits` [1,N] → softmax → top-k with `labels.json`.
public final class CoreMLRecognizer: Recognizer {
    public static let modelName = "GujaratiHW"
    public static let inputName = "image"
    public static let outputName = "logits"

    public let labels: [String]
    public let meta: [String: Any]
    private let model: MLModel
    private let inputName: String
    private let outputName: String
    private let rasterizer: Rasterizer
    private let input: MLMultiArray
    private let lock = NSLock()

    public var name: String { "Core ML (\(labels.count) classes)" }
    public var isMock: Bool { false }

    /// Loads from a bundle. Returns nil if the compiled model is not bundled.
    public convenience init?(bundle: Bundle, computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        guard let modelURL = bundle.url(forResource: Self.modelName, withExtension: "mlmodelc") else { return nil }
        guard let labelsURL = bundle.url(forResource: "labels", withExtension: "json") else {
            throw RecognizerError.labelsMissing
        }
        let metaURL = bundle.url(forResource: "meta", withExtension: "json")
        try self.init(compiledModelURL: modelURL, labelsURL: labelsURL, metaURL: metaURL, computeUnits: computeUnits)
    }

    public init(compiledModelURL: URL, labelsURL: URL, metaURL: URL? = nil,
                computeUnits: MLComputeUnits = .cpuAndNeuralEngine) throws {
        let config = MLModelConfiguration()
        config.computeUnits = computeUnits
        model = try MLModel(contentsOf: compiledModelURL, configuration: config)
        labels = try Self.loadLabels(labelsURL)

        if let metaURL, let data = try? Data(contentsOf: metaURL),
           let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            meta = obj
        } else {
            meta = [:]
        }
        let size = (meta["input_size"] as? Int) ?? 64
        let box = (meta["box"] as? Double) ?? 52
        let lw = (meta["line_width"] as? Double) ?? 3.0
        rasterizer = Rasterizer(size: size, box: box, lineWidth: lw)

        let inputs = model.modelDescription.inputDescriptionsByName
        inputName = inputs[Self.inputName] != nil ? Self.inputName : (inputs.keys.sorted().first ?? Self.inputName)
        let outputs = model.modelDescription.outputDescriptionsByName
        if outputs[Self.outputName] != nil {
            outputName = Self.outputName
        } else if let first = outputs.first(where: { $0.value.type == .multiArray })?.key {
            outputName = first
        } else {
            throw RecognizerError.missingOutput(Self.outputName)
        }
        input = try MLMultiArray(shape: [1, 1, NSNumber(value: size), NSNumber(value: size)], dataType: .float32)
    }

    static func loadLabels(_ url: URL) throws -> [String] {
        let data = try Data(contentsOf: url)
        let obj = try JSONSerialization.jsonObject(with: data)
        if let arr = obj as? [String] { return arr }
        if let dict = obj as? [String: Any], let arr = dict["labels"] as? [String] { return arr }
        throw RecognizerError.badLabels("expected a JSON array of strings")
    }

    /// Raw logits for an already-rasterized image (exposed for tests / fixtures).
    public func logits(raster: [Float]) throws -> [Float] {
        lock.lock(); defer { lock.unlock() }  // `input` buffer is reused
        precondition(raster.count == input.count, "raster size mismatch")
        let ptr = input.dataPointer.bindMemory(to: Float.self, capacity: input.count)
        raster.withUnsafeBufferPointer { src in
            ptr.update(from: src.baseAddress!, count: src.count)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: [inputName: MLFeatureValue(multiArray: input)])
        let out = try model.prediction(from: provider)
        guard let arr = out.featureValue(for: outputName)?.multiArrayValue else {
            throw RecognizerError.missingOutput(outputName)
        }
        return try Self.floats(arr)
    }

    static func floats(_ arr: MLMultiArray) throws -> [Float] {
        let n = arr.count
        switch arr.dataType {
        case .float32:
            let p = arr.dataPointer.bindMemory(to: Float.self, capacity: n)
            return Array(UnsafeBufferPointer(start: p, count: n))
        case .double:
            let p = arr.dataPointer.bindMemory(to: Double.self, capacity: n)
            return UnsafeBufferPointer(start: p, count: n).map { Float($0) }
        #if !targetEnvironment(macCatalyst)
        case .float16:
            let p = arr.dataPointer.bindMemory(to: Float16.self, capacity: n)
            return UnsafeBufferPointer(start: p, count: n).map { Float($0) }
        #endif
        default:
            return (0..<n).map { arr[$0].floatValue }
        }
    }

    public func recognize(_ strokes: [Stroke], topK: Int) throws -> [Candidate] {
        guard strokes.pointCount > 0 else { return [] }
        let raster = rasterizer.rasterize(strokes)
        let l = try logits(raster: raster)
        return TopK.candidates(logits: l, labels: labels, k: topK)
    }
}
