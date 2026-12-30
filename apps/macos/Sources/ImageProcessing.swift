import AppKit
import CoreGraphics
import CoreImage
import Foundation

// MARK: - PPM P6 Loader (RGB24 -> CGImage)

func loadPPMImage(at url: URL) -> NSImage? {
    guard let data = try? Data(contentsOf: url) else { return nil }
    let count = data.count
    var i = 0

    return data.withUnsafeBytes { rawBuf -> NSImage? in
        guard let base = rawBuf.bindMemory(to: UInt8.self).baseAddress else { return nil }

        func skipWSAndComments() {
            while i < count {
                let b = base[i]
                if b == 0x23 { // '#'
                    while i < count && base[i] != 0x0A { i += 1 }
                } else if b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D {
                    i += 1
                } else {
                    break
                }
            }
        }

        func nextToken() -> String? {
            skipWSAndComments()
            let start = i
            while i < count {
                let b = base[i]
                if b == 0x20 || b == 0x09 || b == 0x0A || b == 0x0D || b == 0x23 { break }
                i += 1
            }
            guard i > start else { return nil }
            let slice = UnsafeBufferPointer(start: base.advanced(by: start), count: i - start)
            return String(bytes: slice, encoding: .ascii)
        }

        guard nextToken() == "P6",
              let wStr = nextToken(), let width = Int(wStr), width > 0,
              let hStr = nextToken(), let height = Int(hStr), height > 0,
              let maxStr = nextToken(), maxStr == "255" else {
            return nil
        }
        if i < count && (base[i] == 0x0A || base[i] == 0x20 || base[i] == 0x09 || base[i] == 0x0D) {
            i += 1
        }
        let expected = width * height * 3
        guard i + expected <= count else { return nil }

        let rgbData = data.subdata(in: i..<(i + expected))
        guard let provider = CGDataProvider(data: rgbData as CFData),
              let cgImage = CGImage(
                width: width,
                height: height,
                bitsPerComponent: 8,
                bitsPerPixel: 24,
                bytesPerRow: width * 3,
                space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
                provider: provider,
                decode: nil,
                shouldInterpolate: true,
                intent: .defaultIntent
              ) else {
            return nil
        }
        return NSImage(cgImage: cgImage, size: NSSize(width: width, height: height))
    }
}

// MARK: - Rotation

func rotateImage(_ image: NSImage, degrees: Int) -> NSImage {
    let norm = ((degrees % 360) + 360) % 360
    guard norm != 0, let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        return image
    }
    let srcW = cg.width
    let srcH = cg.height
    let dstW = (norm == 90 || norm == 270) ? srcH : srcW
    let dstH = (norm == 90 || norm == 270) ? srcW : srcH

    guard let ctx = CGContext(
        data: nil,
        width: dstW,
        height: dstH,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: CGColorSpaceCreateDeviceRGB(),
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    ) else { return image }

    ctx.translateBy(x: CGFloat(dstW) / 2, y: CGFloat(dstH) / 2)
    // CoreGraphics rotates counter-clockwise for positive radians; clockwise = negative.
    ctx.rotate(by: -CGFloat(norm) * .pi / 180.0)
    ctx.draw(cg, in: CGRect(x: -CGFloat(srcW) / 2, y: -CGFloat(srcH) / 2, width: CGFloat(srcW), height: CGFloat(srcH)))

    guard let outCG = ctx.makeImage() else { return image }
    return NSImage(cgImage: outCG, size: NSSize(width: dstW, height: dstH))
}

// MARK: - Reading Appearance Filters (CoreImage)

private final class AppearanceFilterEngine {
    static let shared = AppearanceFilterEngine()
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false])

    func process(_ image: NSImage, mode: ReadingAppearance) -> NSImage {
        guard mode != .original,
              let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
            return image
        }

        let input = CIImage(cgImage: cg)
        let output: CIImage?

        switch mode {
        case .original:
            return image
        case .sepia:
            // Warm paper tint preserving crisp dark ink contrast
            guard let matrix = CIFilter(name: "CIColorMatrix") else { return image }
            matrix.setValue(input, forKey: kCIInputImageKey)
            matrix.setValue(CIVector(x: 0.96, y: 0.02, z: 0.00, w: 0), forKey: "inputRVector")
            matrix.setValue(CIVector(x: 0.01, y: 0.92, z: 0.01, w: 0), forKey: "inputGVector")
            matrix.setValue(CIVector(x: 0.00, y: 0.02, z: 0.82, w: 0), forKey: "inputBVector")
            matrix.setValue(CIVector(x: 0, y: 0, z: 0, w: 1), forKey: "inputAVector")
            matrix.setValue(CIVector(x: 0.015, y: 0.01, z: 0.0, w: 0), forKey: "inputBiasVector")
            output = matrix.outputImage
        case .smartDark:
            // Luminance inversion + 180° hue rotation preserves image hues while turning white paper dark
            guard let invert = CIFilter(name: "CIColorInvert") else { return image }
            invert.setValue(input, forKey: kCIInputImageKey)
            guard let inverted = invert.outputImage,
                  let hue = CIFilter(name: "CIHueAdjust") else { return image }
            hue.setValue(inverted, forKey: kCIInputImageKey)
            hue.setValue(NSNumber(value: Double.pi), forKey: kCIInputAngleKey)
            // Lift pure black slightly to comfortable charcoal (#1B1C20) for long reading sessions
            if let lifted = hue.outputImage, let lift = CIFilter(name: "CIColorMatrix") {
                lift.setValue(lifted, forKey: kCIInputImageKey)
                lift.setValue(CIVector(x: 0.86, y: 0, z: 0, w: 0), forKey: "inputRVector")
                lift.setValue(CIVector(x: 0, y: 0.86, z: 0, w: 0), forKey: "inputGVector")
                lift.setValue(CIVector(x: 0, y: 0, z: 0.87, w: 0), forKey: "inputBVector")
                lift.setValue(CIVector(x: 0, y: 0, z: 0, w: 1), forKey: "inputAVector")
                lift.setValue(CIVector(x: 0.105, y: 0.11, z: 0.125, w: 0), forKey: "inputBiasVector")
                output = lift.outputImage
            } else {
                output = hue.outputImage
            }
        }

        guard let finalCI = output,
              let outCG = ciContext.createCGImage(finalCI, from: input.extent) else {
            return image
        }
        return NSImage(cgImage: outCG, size: NSSize(width: cg.width, height: cg.height))
    }
}

func applyReadingAppearance(_ image: NSImage, mode: ReadingAppearance) -> NSImage {
    AppearanceFilterEngine.shared.process(image, mode: mode)
}
