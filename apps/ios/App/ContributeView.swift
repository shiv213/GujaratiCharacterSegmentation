import SwiftUI
import UIKit
import GujaratiHWCore

// MARK: Charset

struct CharClass: Decodable, Hashable {
    let label: String
    let group: String
    let tier: Int
    let codepoints: [String]
}

enum Charset {
    static let all: [CharClass] = {
        struct File: Decodable { let classes: [CharClass] }
        guard let url = Bundle.main.url(forResource: "charset", withExtension: "json"),
              let data = try? Data(contentsOf: url),
              let f = try? JSONDecoder().decode(File.self, from: data) else { return [] }
        return f.classes
    }()
}

// MARK: Sample storage (local only – nothing is uploaded)

/// One recorded handwriting sample. File format (`gujaratihw.sample.v1`):
/// `{"schema":..,"id":..,"label":"ક","codepoints":["U+0A95"],"strokes":[[[x,y,t],...],...],
///   "canvas":{"width":..,"height":..},"created":"ISO8601","device":"iPhone","os":"26.0"}`
/// Points are view points (x right, y down); `t` = seconds since first touch of the sample.
struct Sample: Codable {
    var schema = "gujaratihw.sample.v1"
    var id = UUID().uuidString
    var label: String
    var codepoints: [String]
    var strokes: [Stroke]
    var canvas: [String: Double]
    var created = ISO8601DateFormatter().string(from: Date())
    var device = UIDevice.current.model
    var os = UIDevice.current.systemVersion
}

final class SampleStore: ObservableObject {
    @Published private(set) var count = 0
    let dir: URL

    init() {
        dir = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
            .appendingPathComponent("samples", isDirectory: true)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        refresh()
    }

    private var files: [URL] {
        ((try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? [])
            .filter { $0.pathExtension == "json" }
    }

    func refresh() { count = files.count }

    func save(_ s: Sample) throws {
        let enc = JSONEncoder()
        enc.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        try enc.encode(s).write(to: dir.appendingPathComponent("\(s.id).json"), options: .atomic)
        refresh()
    }

    /// Bundles all samples into one JSON array file for the share sheet.
    func exportFile() throws -> URL {
        let parts = try files.sorted { $0.lastPathComponent < $1.lastPathComponent }.map { try Data(contentsOf: $0) }
        var out = Data("[\n".utf8)
        for (i, p) in parts.enumerated() {
            if i > 0 { out.append(Data(",\n".utf8)) }
            out.append(p)
        }
        out.append(Data("\n]\n".utf8))
        let stamp = ISO8601DateFormatter().string(from: Date()).replacingOccurrences(of: ":", with: "-")
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("gujaratihw-samples-\(stamp).json")
        try out.write(to: url, options: .atomic)
        return url
    }

    func deleteAll() {
        files.forEach { try? FileManager.default.removeItem(at: $0) }
        refresh()
    }
}

// MARK: View

struct ContributeView: View {
    @AppStorage("contributeOptIn") private var optIn = false
    @AppStorage("contributeIncludeTier2") private var includeTier2 = false
    @AppStorage("contributeIndex") private var index = 0
    @StateObject private var store = SampleStore()
    @State private var strokes: [Stroke] = []
    @State private var canvasSize: CGSize = .zero
    @State private var padToken = UUID()
    @State private var exportURL: URL?
    @State private var confirmDelete = false
    @State private var error: String?

    private var prompts: [CharClass] { Charset.all.filter { $0.tier == 1 || includeTier2 } }
    private var current: CharClass? { prompts.isEmpty ? nil : prompts[index % prompts.count] }

    var body: some View {
        Group {
            if optIn { recorder } else { consent }
        }
        .navigationTitle("Contribute samples")
        .navigationBarTitleDisplayMode(.inline)
        .sheet(item: Binding(get: { exportURL.map(ShareItem.init) }, set: { exportURL = $0?.url })) { item in
            ShareSheet(items: [item.url])
        }
        .alert("Error", isPresented: Binding(get: { error != nil }, set: { if !$0 { error = nil } })) {
            Button("OK") {}
        } message: { Text(error ?? "") }
    }

    private var consent: some View {
        List {
            Section {
                Text("Help improve recognition by writing prompted characters. Samples (your stroke coordinates and timing, the prompted label, device model and iOS version) are saved **only on this device**. Nothing is uploaded — you decide whether to export and share the file.")
                Toggle("I want to record samples", isOn: $optIn)
            }
        }
    }

    private var recorder: some View {
        VStack(spacing: 12) {
            if let c = current {
                VStack(spacing: 2) {
                    Text(c.label).font(.system(size: 64)).accessibilityLabel("Write \(c.label)")
                    Text("\(c.group) · \(c.codepoints.joined(separator: " "))")
                        .font(.caption).foregroundStyle(.secondary)
                }
            } else {
                Text("charset.json not bundled").foregroundStyle(.red)
            }

            PadRepresentable(strokes: $strokes, size: $canvasSize)
                .id(padToken)
                .background(RoundedRectangle(cornerRadius: 12).fill(Color(.secondarySystemBackground)))
                .aspectRatio(1, contentMode: .fit)
                .padding(.horizontal)

            HStack(spacing: 12) {
                Button("Skip") { next() }.buttonStyle(.bordered)
                Button("Clear") { resetPad() }.buttonStyle(.bordered).disabled(strokes.isEmpty)
                Button("Save") { save() }.buttonStyle(.borderedProminent).disabled(strokes.isEmpty || current == nil)
            }

            Text("\(store.count) samples saved on this device").font(.footnote).foregroundStyle(.secondary)

            HStack {
                Toggle("Include combinations", isOn: $includeTier2).toggleStyle(.button).font(.footnote)
                Button("Export…") {
                    do { exportURL = try store.exportFile() } catch { self.error = error.localizedDescription }
                }
                .font(.footnote).disabled(store.count == 0)
                Button("Delete all", role: .destructive) { confirmDelete = true }
                    .font(.footnote).disabled(store.count == 0)
            }
            Spacer(minLength: 0)
        }
        .padding(.top)
        .confirmationDialog("Delete all \(store.count) samples?", isPresented: $confirmDelete, titleVisibility: .visible) {
            Button("Delete", role: .destructive) { store.deleteAll() }
        }
    }

    private func resetPad() {
        strokes = []
        padToken = UUID()
    }

    private func next() {
        index = (index + 1) % max(prompts.count, 1)
        resetPad()
    }

    private func save() {
        guard let c = current else { return }
        let s = Sample(label: c.label, codepoints: c.codepoints, strokes: strokes,
                       canvas: ["width": Double(canvasSize.width), "height": Double(canvasSize.height)])
        do {
            try store.save(s)
            UINotificationFeedbackGenerator().notificationOccurred(.success)
            next()
        } catch {
            self.error = error.localizedDescription
        }
    }
}

private struct ShareItem: Identifiable {
    let url: URL
    var id: URL { url }
}

struct ShareSheet: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ vc: UIActivityViewController, context: Context) {}
}

/// Bare drawing pad (no auto-commit) that reports raw strokes.
struct PadRepresentable: UIViewRepresentable {
    @Binding var strokes: [Stroke]
    @Binding var size: CGSize

    func makeUIView(context: Context) -> HandwritingPadView {
        let pad = HandwritingPadView()
        pad.placeholder = ""
        pad.strokeDidEnd = { s in
            strokes.append(s)
            size = pad.bounds.size
        }
        return pad
    }

    func updateUIView(_ uiView: HandwritingPadView, context: Context) {}
}
