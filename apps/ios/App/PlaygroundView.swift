import SwiftUI
import UIKit
import GujaratiHWCore

/// Holds the playground text and acts as the keyboard's text sink.
final class PlaygroundModel: ObservableObject, TextSink {
    @Published var text: String = ""
    @Published var preview: UIImage?
    @Published var latencyMs: Double?

    func insertText(_ s: String) { text += s }
    func deleteBackward() {
        // Delete one Unicode scalar, like the system does for Indic text (vowel sign, virama, …).
        guard !text.isEmpty else { return }
        var scalars = text.unicodeScalars
        scalars.removeLast()
        text = String(scalars)
    }
    var documentContextBeforeInput: String? { text }
}

struct PlaygroundView: View {
    @StateObject private var model = PlaygroundModel()
    @State private var showPreview = true

    var body: some View {
        VStack(spacing: 0) {
            ScrollView {
                Text(model.text.isEmpty ? " " : model.text)
                    .font(.system(size: 30))
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding()
                    .textSelection(.enabled)
                    .accessibilityLabel(model.text.isEmpty ? Text("Empty text") : Text(model.text))
            }
            .frame(maxHeight: .infinity)
            .background(Color(.secondarySystemBackground))
            .overlay(alignment: .bottomTrailing) {
                if showPreview, let img = model.preview {
                    VStack(alignment: .trailing, spacing: 2) {
                        Image(uiImage: img)
                            .interpolation(.none)
                            .resizable()
                            .frame(width: 64, height: 64)
                            .border(Color.secondary.opacity(0.5))
                            .accessibilityLabel("Model input preview")
                        if let ms = model.latencyMs {
                            Text(String(format: "%.1f ms", ms)).font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
                        }
                    }
                    .padding(8)
                }
            }

            HStack {
                Text(AppRecognizer.shared.name).font(.caption).foregroundStyle(.secondary)
                Spacer()
                Toggle("Input preview", isOn: $showPreview).toggleStyle(.button).font(.caption)
                Button("Clear text", role: .destructive) { model.text = "" }.font(.caption)
            }
            .padding(.horizontal)
            .padding(.vertical, 6)

            KeyboardRepresentable(model: model)
                .frame(height: 300)
                .background(Color(.systemGray5).opacity(0.6))
        }
        .navigationTitle("Try it")
        .navigationBarTitleDisplayMode(.inline)
    }
}

struct KeyboardRepresentable: UIViewRepresentable {
    let model: PlaygroundModel

    func makeUIView(context: Context) -> HandwritingKeyboardView {
        let session = HandwritingSession(recognizer: AppRecognizer.shared, suggester: AppRecognizer.suggester)
        session.sink = model
        let v = HandwritingKeyboardView(session: session)
        v.showsGlobe = false
        v.onRender = { [weak model, weak session] in
            guard let model, let session else { return }
            updatePreview(model: model, session: session)
        }
        if ProcessInfo.processInfo.arguments.contains("-demoInk") {
            // A rough "ક"-like shape, for screenshots.
            model.text = "નમસ્તે "
            let pts: [[(Double, Double)]] = [
                [(60, 60), (150, 60)],
                [(105, 60), (105, 170)],
                [(105, 110), (80, 95), (65, 115), (80, 135), (105, 115), (130, 95), (148, 115), (132, 135), (105, 115)],
            ]
            let strokes = pts.map { Stroke(points: $0.map { StrokePoint(x: $0.0 + 40, y: $0.1 - 20) }) }
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.5) { v.replay(strokes) }
        }
        return v
    }

    func updateUIView(_ uiView: HandwritingKeyboardView, context: Context) {
        uiView.session.settings = HandwritingSettings.load()
    }

    private func updatePreview(model: PlaygroundModel, session: HandwritingSession) {
        guard session.hasInk else { model.preview = nil; model.latencyMs = nil; return }
        let strokes = session.strokes
        let raster = Rasterizer.contract.rasterize(strokes)
        if let cg = Rasterizer.contract.image(from: raster) { model.preview = UIImage(cgImage: cg) }
        model.latencyMs = session.lastRecognitionMs
    }
}
