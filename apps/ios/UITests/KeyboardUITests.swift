import XCTest

/// End-to-end test of the real keyboard extension in the simulator.
///
/// Prerequisite (done by scripts/ui_test_keyboard.sh): the keyboard must be enabled in the simulator,
///   xcrun simctl spawn <udid> defaults write .GlobalPreferences AppleKeyboards \
///       -array "en_US@sw=QWERTY;hw=Automatic" "com.example.gujaratihw.keyboard"
/// Multi-point strokes are synthesized with XCTest's (private) XCPointerEventPath API since public
/// XCUICoordinate drags are single straight segments.
final class KeyboardUITests: XCTestCase {
    static let repo = URL(fileURLWithPath: #filePath).deletingLastPathComponent()
        .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()

    func testDrawCharacterWithRealKeyboard() throws {
        let app = XCUIApplication()
        app.launchArguments = ["-keyboardTest"]
        app.launch()

        let field = app.textViews["kbTestField"].exists ? app.textViews["kbTestField"] : app.textFields["kbTestField"]
        XCTAssertTrue(field.waitForExistence(timeout: 10))
        field.tap()

        // First-run "slide to type" sheet
        let cont = app.buttons["Continue"]
        if cont.waitForExistence(timeout: 3) { cont.tap() }

        let pad = app.descendants(matching: .any)["Handwriting area"]
        var tries = 0
        while !pad.waitForExistence(timeout: 2) && tries < 4 {
            // Switch keyboards with the system globe key.
            let globe = app.buttons["Next keyboard"]
            guard globe.exists else { break }
            globe.tap()
            tries += 1
        }
        guard pad.exists else {
            attach(name: "no-keyboard")
            throw XCTSkip("Gujarati Handwriting keyboard not enabled in this simulator (see scripts/ui_test_keyboard.sh)")
        }

        // Strokes for "ક" (held-out font) from the parity fixture.
        let strokes = try Self.fixtureStrokes(label: "ક")
        try draw(strokes, in: pad.frame)

        let top = app.keys["ક"]
        XCTAssertTrue(top.waitForExistence(timeout: 5), "top candidate ક not shown")
        sleep(1)
        let shot = XCUIScreen.main.screenshot()
        attach(name: "keyboard-candidates", shot)
        try? shot.pngRepresentation.write(to: Self.repo.appendingPathComponent("apps/ios/docs/keyboard-simulator.png"))

        top.tap()
        let value = (field.value as? String) ?? ""
        XCTAssertTrue(value.hasPrefix("ક"), "text field should contain ક, got \(value)")

        // Second character after the first one: ર → candidates should include its partner ૨.
        try draw(try Self.fixtureStrokes(label: "ર"), in: pad.frame)
        XCTAssertTrue(app.keys["ર"].waitForExistence(timeout: 5))
        XCTAssertTrue(app.keys["૨"].exists, "confusable partner ૨ should be shown")
        sleep(1)
        let shot2 = XCUIScreen.main.screenshot()
        attach(name: "keyboard-candidates-2", shot2)
        try? shot2.pngRepresentation.write(to: Self.repo.appendingPathComponent("apps/ios/docs/keyboard-simulator-2.png"))
    }

    // MARK: helpers

    private func attach(name: String, _ shot: XCUIScreenshot = XCUIScreen.main.screenshot()) {
        let a = XCTAttachment(screenshot: shot)
        a.name = name
        a.lifetime = .keepAlways
        add(a)
    }

    static func fixtureStrokes(label: String) throws -> [[CGPoint]] {
        let url = repo.appendingPathComponent("apps/ios/Tests/Resources/coreml_parity.json")
        let obj = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        let cases = obj["cases"] as! [[String: Any]]
        let c = cases.first { ($0["label"] as? String) == label && ($0["name"] as? String)?.contains("clean") == true }!
        return (c["strokes"] as! [[[Double]]]).map { $0.map { CGPoint(x: $0[0], y: $0[1]) } }
    }

    /// Fits strokes into 70% of `frame` and synthesizes them as real multi-point touches.
    func draw(_ strokes: [[CGPoint]], in frame: CGRect) throws {
        let all = strokes.flatMap { $0 }
        let minX = all.map(\.x).min()!, maxX = all.map(\.x).max()!
        let minY = all.map(\.y).min()!, maxY = all.map(\.y).max()!
        let s = min(frame.width, frame.height) * 0.7 / max(maxX - minX, maxY - minY, 1)
        let ox = frame.midX - (maxX - minX) * s / 2, oy = frame.midY - (maxY - minY) * s / 2
        func map(_ p: CGPoint) -> CGPoint { CGPoint(x: ox + (p.x - minX) * s, y: oy + (p.y - minY) * s) }

        let record = try EventSynth.makeRecord(name: "draw")
        var t = 0.0
        for st in strokes {
            let path = try EventSynth.makePath(touchAt: map(st[0]), offset: t)
            for p in st.dropFirst() {
                t += 0.012
                EventSynth.move(path, to: map(p), offset: t)
            }
            t += 0.03
            EventSynth.lift(path, offset: t)
            EventSynth.add(record, path)
            t += 0.12  // pen-up gap, well below the 0.9 s auto-commit pause
        }
        try EventSynth.synthesize(record)
    }
}

/// Thin runtime bridge to XCTest's private event synthesis classes (UI tests only; never shipped).
enum EventSynth {
    struct Unavailable: Error {}

    static func makePath(touchAt p: CGPoint, offset: Double) throws -> NSObject {
        guard let cls = NSClassFromString("XCPointerEventPath") as? NSObject.Type else { throw Unavailable() }
        let sel = NSSelectorFromString("initForTouchAtPoint:offset:")
        let obj = cls.perform(NSSelectorFromString("alloc")).takeUnretainedValue()
        typealias F = @convention(c) (AnyObject, Selector, CGPoint, Double) -> NSObject
        let f = unsafeBitCast(obj.method(for: sel), to: F.self)
        return f(obj, sel, p, offset)
    }

    static func move(_ path: NSObject, to p: CGPoint, offset: Double) {
        let sel = NSSelectorFromString("moveToPoint:atOffset:")
        typealias F = @convention(c) (AnyObject, Selector, CGPoint, Double) -> Void
        unsafeBitCast(path.method(for: sel), to: F.self)(path, sel, p, offset)
    }

    static func lift(_ path: NSObject, offset: Double) {
        let sel = NSSelectorFromString("liftUpAtOffset:")
        typealias F = @convention(c) (AnyObject, Selector, Double) -> Void
        unsafeBitCast(path.method(for: sel), to: F.self)(path, sel, offset)
    }

    static func makeRecord(name: String) throws -> NSObject {
        guard let cls = NSClassFromString("XCSynthesizedEventRecord") as? NSObject.Type else { throw Unavailable() }
        let sel = NSSelectorFromString("initWithName:interfaceOrientation:")
        let obj = cls.perform(NSSelectorFromString("alloc")).takeUnretainedValue()
        typealias F = @convention(c) (AnyObject, Selector, NSString, Int) -> NSObject
        return unsafeBitCast(obj.method(for: sel), to: F.self)(obj, sel, name as NSString, 1)  // portrait
    }

    static func add(_ record: NSObject, _ path: NSObject) {
        let sel = NSSelectorFromString("addPointerEventPath:")
        typealias F = @convention(c) (AnyObject, Selector, AnyObject) -> Void
        unsafeBitCast(record.method(for: sel), to: F.self)(record, sel, path)
    }

    static func synthesize(_ record: NSObject) throws {
        let sel = NSSelectorFromString("synthesizeWithError:")
        typealias F = @convention(c) (AnyObject, Selector, UnsafeMutablePointer<NSError?>?) -> Bool
        var err: NSError?
        let ok = unsafeBitCast(record.method(for: sel), to: F.self)(record, sel, &err)
        if !ok { throw err ?? Unavailable() }
    }
}
