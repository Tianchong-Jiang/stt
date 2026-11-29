// stt-screen-ocr: print the text of the frontmost app's frontmost window (or of an image file) using macOS Vision.
//
// Usage:  stt-screen-ocr --front [--print-window]   |   stt-screen-ocr <image-file>
// Build:  swiftc -O stt_screen_ocr.swift -o ~/.local/bin/stt-screen-ocr
//
// The window screenshot needs Screen Recording permission for the responsible app (Hammerspoon when started
// through hs.task). Vision itself needs no permission. Exit codes: 2 usage, 3 no window, 4 capture failed
// (usually missing permission), 5 unreadable image.
import AppKit
import Vision

func frontWindowID() -> CGWindowID? {
    guard let pid = NSWorkspace.shared.frontmostApplication?.processIdentifier,
          let infos = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as? [[String: Any]]
    else { return nil }
    for info in infos {  // front-to-back order; skip menus, tooltips and other small windows
        if (info[kCGWindowOwnerPID as String] as? Int32) == pid, (info[kCGWindowLayer as String] as? Int) == 0,
           let bounds = info[kCGWindowBounds as String] as? [String: CGFloat],
           (bounds["Width"] ?? 0) > 200, (bounds["Height"] ?? 0) > 150 {
            return info[kCGWindowNumber as String] as? CGWindowID
        }
    }
    return nil
}

let args = Array(CommandLine.arguments.dropFirst())
var path: String
var temporary = false
if args.first == "--front" {
    guard let windowID = frontWindowID() else { exit(3) }
    if args.contains("--print-window") { print("window \(windowID)"); exit(0) }
    path = NSTemporaryDirectory() + "stt_screen_\(getpid()).png"
    temporary = true
    let capture = Process()
    capture.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    capture.arguments = ["-x", "-o", "-l", String(windowID), path]  // -x: no sound, -o: no window shadow
    try capture.run()
    capture.waitUntilExit()
    if capture.terminationStatus != 0 { exit(4) }
} else {
    guard let file = args.first else { exit(2) }
    path = file
}
let image = NSImage(contentsOfFile: path)?.cgImage(forProposedRect: nil, context: nil, hints: nil)
if temporary { try? FileManager.default.removeItem(atPath: path) }
guard let image else { exit(5) }

let request = VNRecognizeTextRequest()
request.recognitionLevel = .accurate        // .fast is ~10x quicker but cannot read Chinese
request.usesLanguageCorrection = false      // keep identifiers literal
request.recognitionLanguages = ["zh-Hans", "en-US"]
try VNImageRequestHandler(cgImage: image).perform([request])
for observation in request.results ?? [] {
    if let candidate = observation.topCandidates(1).first { print(candidate.string) }
}
