import SwiftUI
import GujaratiHWCore

@main
struct GujaratiHWApp: App {
    var body: some Scene {
        WindowGroup {
            if ProcessInfo.processInfo.arguments.contains("-keyboardTest") {
                KeyboardTestView()
            } else {
                RootView()
            }
        }
    }
}

struct RootView: View {
    @State private var tab = ProcessInfo.processInfo.arguments.contains("-tryit") ? 1 : 0

    var body: some View {
        TabView(selection: $tab) {
            NavigationStack { OnboardingView() }
                .tabItem { Label("Setup", systemImage: "keyboard") }
                .tag(0)
            NavigationStack { PlaygroundView() }
                .tabItem { Label("Try it", systemImage: "hand.draw") }
                .tag(1)
            NavigationStack { ContributeView() }
                .tabItem { Label("Contribute", systemImage: "square.and.pencil") }
                .tag(2)
            NavigationStack { SettingsView() }
                .tabItem { Label("Settings", systemImage: "gearshape") }
                .tag(3)
        }
    }
}

/// Shared, lazily-created recognizer for the app process.
enum AppRecognizer {
    static let shared: Recognizer = RecognizerFactory.makeDefault(bundle: .main)
    static let suggester: Suggester = FrequencyListSuggester(bundle: .main) ?? StubSuggester()
}

/// Plain text field for trying the real keyboard extension (also used by the UI test).
struct KeyboardTestView: View {
    @State private var text = ""
    @FocusState private var focused: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Keyboard test").font(.headline)
            TextField("Tap here, then switch to Gujarati Handwriting with 🌐", text: $text, axis: .vertical)
                .font(.system(size: 28))
                .lineLimit(3...6)
                .textFieldStyle(.roundedBorder)
                .focused($focused)
                .accessibilityIdentifier("kbTestField")
            Spacer()
        }
        .padding()
        .onAppear { focused = true }
    }
}
