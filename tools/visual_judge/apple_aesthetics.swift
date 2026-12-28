// Copyright (c) Bob contributors. Licensed under the MIT License.
// Layer 1 Apple Vision aesthetics scorer using VNCalculateImageAestheticsScoresRequest.

import Dispatch
import Foundation
import Vision

struct AestheticsResult: Encodable {
    let overall_score: Double
    let aesthetic_10: Double
    let is_utility: Bool
    let elapsed_ms: Double
}

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data("error: \(message)\n".utf8))
    exit(1)
}

func main() {
    let args = CommandLine.arguments
    guard args.count == 2, args[1] != "-h", args[1] != "--help" else {
        fail("usage: apple-aesthetics <image_path>")
    }

    let path = args[1]
    guard FileManager.default.fileExists(atPath: path) else {
        fail("file not found: \(path)")
    }

    guard #available(macOS 15.0, *) else {
        fail("VNCalculateImageAestheticsScoresRequest requires macOS 15.0+")
    }

    let start = DispatchTime.now().uptimeNanoseconds
    let url = URL(fileURLWithPath: path)
    let request = VNCalculateImageAestheticsScoresRequest()
    let handler = VNImageRequestHandler(url: url, options: [:])

    do {
        try handler.perform([request])
    } catch {
        fail("vision request failed: \(error.localizedDescription)")
    }

    guard let obs = request.results?.first else {
        fail("no aesthetics observation returned")
    }

    let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000.0
    let overall = Double(obs.overallScore)
    let aesthetic10 = min(10.0, max(0.0, (overall + 1.0) * 5.0))
    let payload = AestheticsResult(
        overall_score: (overall * 10000.0).rounded() / 10000.0,
        aesthetic_10: (aesthetic10 * 100.0).rounded() / 100.0,
        is_utility: obs.isUtility,
        elapsed_ms: (elapsedMs * 100.0).rounded() / 100.0
    )

    let encoder = JSONEncoder()
    encoder.outputFormatting = [.sortedKeys]
    do {
        let data = try encoder.encode(payload)
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    } catch {
        fail("json encoding failed: \(error.localizedDescription)")
    }
}

main()
