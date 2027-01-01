import Foundation
import ScoreRT
import XCTest

/// Runs on the simulator against the tiny random-weight model in the repository.
final class ScoreRTTests: XCTestCase {
    private var model: String {
        var url = URL(fileURLWithPath: #filePath) // bindings/ios/Tests/ScoreRTTests/ScoreRTTests.swift
        for _ in 0..<5 { url.deleteLastPathComponent() }
        return url.appendingPathComponent("tests/fixtures/tiny-gemma-q4.scorert").path
    }

    func testClassifies() throws {
        let engine = try ScoreRT(modelPath: model, options: #"{"threads": 2}"#)
        let response = engine.run(#"{"op": "classify", "messages": ["a: hello", "b: the cat on the mat"]}"#)
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(response.utf8)) as? [String: Any])
        XCTAssertEqual(object["ok"] as? Bool, true, response)
        XCTAssertEqual(object["answer"] as? String, #"{"level": "top", "kind": "a"}"#, response)
    }

    func testReportsAMissingModel() {
        XCTAssertThrowsError(try ScoreRT(modelPath: "/nonexistent")) { error in
            XCTAssertTrue(error is ScoreRT.LoadError)
        }
    }
}
