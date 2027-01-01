// swift-tools-version:5.9
// Run build-xcframework.sh first: it makes ScoreRT.xcframework (the CScoreRT module).
import PackageDescription

let package = Package(
    name: "ScoreRT",
    platforms: [.iOS(.v15)],
    products: [.library(name: "ScoreRT", targets: ["ScoreRT"])],
    targets: [
        .binaryTarget(name: "CScoreRT", path: "ScoreRT.xcframework"),
        .target(name: "ScoreRT", dependencies: ["CScoreRT"], linkerSettings: [.linkedLibrary("iconv")]),
        .testTarget(name: "ScoreRTTests", dependencies: ["ScoreRT"]),
    ]
)
