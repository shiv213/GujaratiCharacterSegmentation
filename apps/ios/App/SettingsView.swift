import SwiftUI
import GujaratiHWCore

struct SettingsView: View {
    @State private var settings = HandwritingSettings.load()

    var body: some View {
        Form {
            Section {
                Toggle("Auto-commit after a pause", isOn: $settings.autoCommitEnabled)
                VStack(alignment: .leading) {
                    Text("Pause: \(settings.autoCommitDelay, specifier: "%.1f") s")
                    Slider(value: $settings.autoCommitDelay, in: 0.4...2.0, step: 0.1)
                        .accessibilityLabel("Auto-commit pause")
                        .accessibilityValue("\(settings.autoCommitDelay, specifier: "%.1f") seconds")
                }
                .disabled(!settings.autoCommitEnabled)
            } footer: {
                Text("When you start a new character after this pause without picking a candidate, the best guess is inserted.")
            }
            Section {
                Toggle("Haptic feedback", isOn: $settings.hapticsEnabled)
            }
            Section("Recognizer") {
                LabeledContent("Engine", value: AppRecognizer.shared.name)
                if AppRecognizer.shared.isMock {
                    Text("No model is bundled; candidates are placeholders. See apps/ios/README.md → Updating the model.")
                        .font(.footnote).foregroundStyle(.secondary)
                }
            }
            Section {
                Text("The keyboard reads these settings from a shared App Group, which iOS only allows with Full Access. Without it, the keyboard uses the defaults (auto-commit on, 0.9 s).")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
        .navigationTitle("Settings")
        .onChange(of: settings) { _, new in new.save() }
    }
}
