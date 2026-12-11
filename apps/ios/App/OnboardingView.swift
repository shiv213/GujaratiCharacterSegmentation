import SwiftUI

struct OnboardingView: View {
    @Environment(\.openURL) private var openURL

    var body: some View {
        List {
            Section {
                VStack(alignment: .leading, spacing: 8) {
                    Text("ગુજરાતી હસ્તલેખન")
                        .font(.largeTitle.bold())
                    Text("Write Gujarati characters with your finger, anywhere you type. Recognition runs entirely on your device.")
                        .foregroundStyle(.secondary)
                }
                .padding(.vertical, 8)
                .accessibilityElement(children: .combine)
            }

            Section("Enable the keyboard") {
                step(1, "Open **Settings → General → Keyboard → Keyboards**.")
                step(2, "Tap **Add New Keyboard…** and choose **Gujarati Handwriting** under Third-Party Keyboards.")
                step(3, "In any text field, tap and hold 🌐 (or the emoji key) and pick **Gujarati Handwriting**.")
                step(4, "Full Access is **not** needed — the keyboard never uses the network.")
                Button {
                    if let url = URL(string: UIApplication.openSettingsURLString) { openURL(url) }
                } label: {
                    Label("Open Settings", systemImage: "gear")
                }
            }

            Section("Test the keyboard") {
                NavigationLink("Open a text field") { KeyboardTestView() }
            }

            Section("How to write") {
                tip("hand.draw", "Draw one character at a time on the large pad.")
                tip("text.bubble", "Candidates appear at the top — tap one to insert it. The highlighted one is the best guess.")
                tip("timer", "Pause briefly and start the next character: the best guess is inserted automatically (configurable in Settings).")
                tip("space", "Space inserts the best guess when something is drawn; otherwise a space.")
                tip("delete.left", "Delete removes the last stroke while drawing, otherwise the previous character.")
                tip("textformat.123", "123 switches to Gujarati/Latin digits and punctuation.")
            }
        }
        .navigationTitle("Setup")
    }

    private func step(_ n: Int, _ text: LocalizedStringKey) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text("\(n)").font(.headline).foregroundStyle(.tint)
                .frame(width: 22)
                .accessibilityHidden(true)
            Text(text)
        }
        .accessibilityElement(children: .combine)
    }

    private func tip(_ icon: String, _ text: LocalizedStringKey) -> some View {
        Label { Text(text) } icon: { Image(systemName: icon).foregroundStyle(.tint) }
    }
}
