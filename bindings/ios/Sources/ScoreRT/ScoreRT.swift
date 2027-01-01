import CScoreRT
import Foundation

/// One loaded model. Requests and responses are JSON (see scorert's README). Calls block, so make them
/// off the main thread; calls from several threads run one at a time.
public final class ScoreRT: @unchecked Sendable {
    public struct LoadError: LocalizedError {
        public let message: String
        public var errorDescription: String? { message }
    }

    private let engine: OpaquePointer
    private let lock = NSLock()

    /// Loads the model at `modelPath`; `options` is e.g. `{"threads": 4}`.
    public init(modelPath: String, options: String = "{}") throws {
        var error: UnsafeMutablePointer<CChar>?
        guard let engine = scorert_open(modelPath, options, &error) else {
            defer { scorert_string_free(error) }
            throw LoadError(message: Self.message(in: error.map { String(cString: $0) }))
        }
        self.engine = engine
    }

    /// The `error` field of the JSON that the C API reports.
    private static func message(in json: String?) -> String {
        guard let data = json?.data(using: .utf8),
              let object = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let message = object["error"] as? String
        else { return json ?? "cannot load the model" }
        return message
    }

    public func run(_ request: String) -> String {
        lock.lock()
        defer { lock.unlock() }
        guard let response = scorert_run(engine, request) else { return #"{"ok":false,"error":"no response"}"# }
        defer { scorert_string_free(response) }
        return String(cString: response)
    }

    deinit {
        scorert_close(engine)
    }
}
