// Local one-request helper. No database access, library edits or pin changes.
import AVFoundation
import Foundation
import Photos

private typealias Payload = [String: Any]
private struct Request: Decodable {
    let v: Int
    let action: String
    let ids: [String]?
    let photoId: String?
    let signature: [String]?
    let version: String?
    let destination: URL?
    let download: Bool?
    let limit: Int64?
}

private enum Failure: String, Error {
    case request = "Invalid Photos helper request"
    case access = "Allow Photos access on this Mac and retry"
    case library = "System Photo Library unavailable in this session"
    case stale = "Photos movie unavailable or changed. Refresh the report."
    case original = "Photos could not supply the original video"
    case edit = "Photos could not render this edit"
    case space = "Insufficient temporary storage for this movie"
    case timeout = "Photos operation timed out"
}

// This helper runs the request on a worker while the main queue services
// PhotoKit callbacks. A one-shot reply can arrive even before wait().
private final class Reply<T>: @unchecked Sendable {
    private let semaphore = DispatchSemaphore(value: 0)
    private var value: T?
    func send(_ result: T) {
        value = result
        semaphore.signal()
    }
    func wait(_ seconds: TimeInterval) throws -> T {
        guard semaphore.wait(timeout: .now() + seconds) == .success,
              let result = value else { throw Failure.timeout }
        return result
    }
}

private func permitted(_ status: PHAuthorizationStatus) -> Bool {
    status == .authorized || status == .limited
}

private func checkPermission(prompt: Bool) throws {
    var status = PHPhotoLibrary.authorizationStatus(for: .readWrite)
    if prompt && status == .notDetermined {
        let answer = Reply<PHAuthorizationStatus>()
        PHPhotoLibrary.requestAuthorization(for: .readWrite) {
            answer.send($0)
        }
        status = try answer.wait(120)
    }
    guard permitted(status) else { throw Failure.access }
    guard PHPhotoLibrary.shared().unavailabilityReason == nil else {
        throw Failure.library
    }
}

private func videos(_ ids: [String]?) -> PHFetchResult<PHAsset> {
    let options = PHFetchOptions()
    options.includeHiddenAssets = false
    if let ids = ids {
        return PHAsset.fetchAssets(withLocalIdentifiers: ids, options: options)
    }
    return PHAsset.fetchAssets(with: .video, options: options)
}

private func original(_ asset: PHAsset) -> PHAssetResource? {
    PHAssetResource.assetResources(for: asset).first { $0.type == .video }
}

private func signature(_ asset: PHAsset) -> [String] {
    // Local identifiers are scoped to this Mac's System Photo Library.
    let revision = asset.modificationDate?.timeIntervalSince1970 ?? 0
    return [asset.localIdentifier, String(revision), String(asset.duration),
            String(asset.hasAdjustments), String(asset.pixelWidth),
            String(asset.pixelHeight)]
}

private func checked(_ request: Request) throws -> PHAsset {
    guard let id = request.photoId,
          let asset = videos([id]).firstObject, !asset.isHidden,
          asset.mediaType == .video, signature(asset) == request.signature
    else { throw Failure.stale }
    return asset
}

private func options(_ network: Bool,
                     version: PHVideoRequestOptionsVersion) -> PHVideoRequestOptions {
    let opts = PHVideoRequestOptions()
    opts.version = version
    opts.deliveryMode = .highQualityFormat
    opts.isNetworkAccessAllowed = network
    return opts
}

// Only ask whether a local AV asset is available. Do not call requestData,
// create previews, start an export or pass library URLs to the caller here.
private func availability(_ asset: PHAsset,
                          _ version: PHVideoRequestOptionsVersion) -> (Bool, Int?) {
    let answer = Reply<(Bool, Int?)>()
    let manager = PHImageManager.default()
    let token = manager.requestAVAsset(
        forVideo: asset, options: options(false, version: version)
    ) { video, _, info in
        let remote = info?[PHImageResultIsInCloudKey] as? Bool ?? false
        let ready = video != nil && !remote && info?[PHImageErrorKey] == nil
        var bytes: Int?
        if ready, let url = (video as? AVURLAsset)?.url, url.isFileURL {
            bytes = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize
        }
        answer.send((ready, bytes))
    }
    if let result = try? answer.wait(10) { return result }
    manager.cancelImageRequest(token)
    return (false, nil)
}

private func entry(_ asset: PHAsset) -> Payload {
    let edited = asset.hasAdjustments
    let (originalReady, size) = availability(asset, .original)
    let (currentReady, currentSize) = edited
        ? availability(asset, .current) : (originalReady, size)
    var row: Payload = [
        "photoId": asset.localIdentifier,
        "signature": signature(asset),
        "edited": edited,
        "name": original(asset)?.originalFilename ?? "Photos video",
        "width": asset.pixelWidth, "height": asset.pixelHeight,
        "duration": asset.duration,
        "status": originalReady && currentReady ? "local" : "online",
        "currentLocal": currentReady,
        "originalLocal": originalReady
    ]
    let iso = ISO8601DateFormatter()
    row["created"] = asset.creationDate.map { iso.string(from: $0) }
    row["modified"] = asset.modificationDate.map { iso.string(from: $0) }
    // A local original's size is not a transfer estimate for a remote edit.
    row["size"] = currentSize
    row["currentSize"] = currentSize
    row["originalSize"] = size
    if let size = size, let resource = original(asset) {
        row["originalSignature"] = [
            asset.localIdentifier, resource.originalFilename,
            resource.uniformTypeIdentifier, String(size)
        ]
    }
    return row
}

private func writeOriginal(_ asset: PHAsset, to url: URL,
                           network: Bool, limit: Int64) throws {
    guard let resource = original(asset) else { throw Failure.original }
    let opts = PHAssetResourceRequestOptions()
    opts.isNetworkAccessAllowed = network
    let manager = PHAssetResourceManager.default()
    let answer = Reply<Bool>()
    guard FileManager.default.createFile(
        atPath: url.path, contents: nil, attributes: [.posixPermissions: 0o600]
    ) else { throw Failure.space }
    let file = try FileHandle(forWritingTo: url)
    defer { try? file.close() }
    // Resource manager delivers chunks serially. Stop the request on write
    // failure without continuing to download an oversized resource.
    var remaining = limit
    var failure: Failure?
    let token = manager.requestData(
        for: resource, options: opts,
        dataReceivedHandler: { data in
            guard failure == nil else { return }
            remaining -= Int64(data.count)
            do {
                if remaining < 0 { throw Failure.space }
                try file.write(contentsOf: data)
            } catch {
                failure = .space
                answer.send(false)
            }
        },
        completionHandler: { error in
            if failure == nil { answer.send(error == nil) }
        })
    do {
        guard try answer.wait(900) else { throw failure ?? Failure.original }
    } catch {
        manager.cancelDataRequest(token)
        throw error
    }
}

private func writeEdit(_ asset: PHAsset, to url: URL,
                       network: Bool, limit: Int64) throws {
    let answer = Reply<AVAssetExportSession?>()
    let manager = PHImageManager.default()
    let token = manager.requestExportSession(
        forVideo: asset, options: options(network, version: .current),
        exportPreset: AVAssetExportPresetHighestQuality
    ) { session, _ in answer.send(session) }
    let result: AVAssetExportSession?
    do {
        result = try answer.wait(300)
    } catch {
        manager.cancelImageRequest(token)
        throw error
    }
    guard let session = result, session.supportedFileTypes.contains(.mov)
    else { throw Failure.edit }
    session.outputURL = url
    session.outputFileType = .mov
    session.fileLengthLimit = limit
    let done = Reply<Bool>()
    session.exportAsynchronously { done.send(session.status == .completed) }
    do {
        guard try done.wait(900) else { throw Failure.edit }
    } catch {
        session.cancelExport()
        throw error
    }
}

private func execute(_ request: Request) throws -> Payload {
    guard request.v == 1 else { throw Failure.request }
    if request.action == "status" {
        let status = PHPhotoLibrary.authorizationStatus(for: .readWrite)
        return ["authorized": permitted(status),
                "needsPrompt": status == .notDetermined]
    }
    try checkPermission(prompt: ["discover", "authorize"].contains(request.action))
    switch request.action {
    case "authorize":
        return ["authorized": true]
    case "discover", "authorized":
        let scan = request.action == "discover"
        if !scan && request.ids == nil { throw Failure.request }
        var rows = [Payload]()
        videos(scan ? nil : request.ids).enumerateObjects { asset, _, _ in
            if !asset.isHidden && asset.mediaType == .video {
                autoreleasepool {
                    if scan { rows.append(entry(asset)) }
                    else {
                        rows.append(["photoId": asset.localIdentifier,
                                     "signature": signature(asset)])
                    }
                }
            }
        }
        try checkPermission(prompt: false)
        return ["rows": rows]
    case "export":
        guard let url = request.destination, url.isFileURL,
              let limit = request.limit, limit > 0,
              !FileManager.default.fileExists(atPath: url.path),
              let version = request.version,
              ["current", "original"].contains(version)
        else { throw Failure.request }
        let asset = try checked(request)
        if version == "current" && asset.hasAdjustments {
            try writeEdit(asset, to: url, network: request.download == true,
                          limit: limit)
        } else {
            try writeOriginal(asset, to: url, network: request.download == true,
                              limit: limit)
        }
        try checkPermission(prompt: false)
        _ = try checked(request)
        return ["exported": true]
    default:
        throw Failure.request
    }
}

DispatchQueue.global(qos: .userInitiated).async {
    var result: Payload
    do {
        let data = FileHandle.standardInput.readDataToEndOfFile()
        result = try execute(JSONDecoder().decode(Request.self, from: data))
    } catch {
        result = ["error": (error as? Failure ?? .request).rawValue]
    }
    result["v"] = 1
    if let data = try? JSONSerialization.data(withJSONObject: result) {
        FileHandle.standardOutput.write(data)
        exit(0)
    }
    exit(1)
}
dispatchMain()
