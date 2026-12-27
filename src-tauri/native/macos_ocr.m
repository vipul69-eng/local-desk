#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <Vision/Vision.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static char *run_vision_ocr_on_cgimage(CGImageRef cgImage) {
    if (!cgImage) {
        return NULL;
    }

    @autoreleasepool {
        VNRecognizeTextRequest *request = [[VNRecognizeTextRequest alloc] init];
        request.recognitionLevel = VNRequestTextRecognitionLevelAccurate;
        request.usesLanguageCorrection = YES;
        if (@available(macOS 13.0, *)) {
            request.automaticallyDetectsLanguage = YES;
        }

        VNImageRequestHandler *handler =
            [[VNImageRequestHandler alloc] initWithCGImage:cgImage options:@{}];
        NSError *error = nil;
        BOOL ok = [handler performRequests:@[request] error:&error];
        if (!ok || error) {
            return NULL;
        }

        NSMutableArray *items = [NSMutableArray arrayWithCapacity:request.results.count];
        for (VNRecognizedTextObservation *obs in request.results) {
            VNRecognizedText *top = [[obs topCandidates:1] firstObject];
            if (!top || top.string.length == 0) {
                continue;
            }
            // Convert Vision's bottom-left normalized origin to top-left [0..1]
            CGRect b = obs.boundingBox;
            double x = fmax(0.0, fmin(1.0, b.origin.x));
            double y = fmax(0.0, fmin(1.0, 1.0 - (b.origin.y + b.size.height)));
            double w = fmax(0.0, fmin(1.0, b.size.width));
            double h = fmax(0.0, fmin(1.0, b.size.height));

            [items addObject:@{
                @"text": top.string,
                @"x": @(x),
                @"y": @(y),
                @"w": @(w),
                @"h": @(h),
            }];
        }

        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:items options:0 error:nil];
        if (!jsonData) {
            return NULL;
        }
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        if (!jsonStr) {
            return NULL;
        }
        return strdup([jsonStr UTF8String]);
    }
}

static CGImageRef render_pdf_page_to_cgimage(
    const uint8_t *pdf_bytes,
    size_t len,
    size_t page_index_zero_based,
    double target_dpi,
    double max_dim
) {
    if (!pdf_bytes || len == 0) {
        return NULL;
    }

    CGDataProviderRef provider = CGDataProviderCreateWithData(NULL, pdf_bytes, len, NULL);
    if (!provider) {
        return NULL;
    }
    CGPDFDocumentRef pdf = CGPDFDocumentCreateWithProvider(provider);
    CGDataProviderRelease(provider);
    if (!pdf) {
        return NULL;
    }

    size_t pageCount = CGPDFDocumentGetNumberOfPages(pdf);
    if (page_index_zero_based >= pageCount) {
        CGPDFDocumentRelease(pdf);
        return NULL;
    }

    // CoreGraphics PDF pages are 1-based
    CGPDFPageRef page = CGPDFDocumentGetPage(pdf, page_index_zero_based + 1);
    if (!page) {
        CGPDFDocumentRelease(pdf);
        return NULL;
    }

    CGRect box = CGPDFPageGetBoxRect(page, kCGPDFCropBox);
    if (CGRectIsEmpty(box)) {
        box = CGPDFPageGetBoxRect(page, kCGPDFMediaBox);
    }

    int rot = CGPDFPageGetRotationAngle(page) % 360;
    if (rot < 0) rot += 360;
    CGFloat srcW = (rot == 90 || rot == 270) ? box.size.height : box.size.width;
    CGFloat srcH = (rot == 90 || rot == 270) ? box.size.width : box.size.height;
    if (srcW <= 0.0 || srcH <= 0.0) {
        CGPDFDocumentRelease(pdf);
        return NULL;
    }

    double scale = target_dpi / 72.0;
    double longest = fmax(srcW, srcH) * scale;
    if (longest > max_dim) {
        scale = max_dim / fmax(srcW, srcH);
    }

    size_t width = (size_t)fmax(1.0, round(srcW * scale));
    size_t height = (size_t)fmax(1.0, round(srcH * scale));

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        NULL,
        width,
        height,
        8,
        width * 4,
        cs,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big
    );
    CGColorSpaceRelease(cs);
    if (!ctx) {
        CGPDFDocumentRelease(pdf);
        return NULL;
    }

    // Fill white background so transparent PDFs do not render black
    CGContextSetRGBFillColor(ctx, 1.0, 1.0, 1.0, 1.0);
    CGContextFillRect(ctx, CGRectMake(0, 0, (CGFloat)width, (CGFloat)height));
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);

    CGRect targetRect = CGRectMake(0, 0, (CGFloat)width, (CGFloat)height);
    CGAffineTransform transform =
        CGPDFPageGetDrawingTransform(page, kCGPDFCropBox, targetRect, 0, true);
    CGContextConcatCTM(ctx, transform);
    CGContextDrawPDFPage(ctx, page);

    CGImageRef image = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    CGPDFDocumentRelease(pdf);
    return image;
}

char *macos_ocr_image_bytes(const uint8_t *bytes, size_t len) {
    if (!bytes || len == 0) {
        return NULL;
    }
    @autoreleasepool {
        CFDataRef cfData = CFDataCreateWithBytesNoCopy(
            kCFAllocatorDefault, bytes, (CFIndex)len, kCFAllocatorNull
        );
        if (!cfData) {
            return NULL;
        }
        CGImageSourceRef source = CGImageSourceCreateWithData(cfData, NULL);
        CFRelease(cfData);
        if (!source) {
            return NULL;
        }
        CGImageRef cgImage = CGImageSourceCreateImageAtIndex(source, 0, NULL);
        CFRelease(source);
        if (!cgImage) {
            return NULL;
        }
        char *result = run_vision_ocr_on_cgimage(cgImage);
        CGImageRelease(cgImage);
        return result;
    }
}

size_t macos_pdf_page_count(const uint8_t *pdf_bytes, size_t len) {
    if (!pdf_bytes || len == 0) {
        return 0;
    }
    CGDataProviderRef provider = CGDataProviderCreateWithData(NULL, pdf_bytes, len, NULL);
    if (!provider) {
        return 0;
    }
    CGPDFDocumentRef pdf = CGPDFDocumentCreateWithProvider(provider);
    CGDataProviderRelease(provider);
    if (!pdf) {
        return 0;
    }
    size_t count = CGPDFDocumentGetNumberOfPages(pdf);
    CGPDFDocumentRelease(pdf);
    return count;
}

char *macos_ocr_pdf_page(const uint8_t *pdf_bytes, size_t len, size_t page_index) {
    @autoreleasepool {
        CGImageRef img = render_pdf_page_to_cgimage(pdf_bytes, len, page_index, 200.0, 2200.0);
        if (!img) {
            return NULL;
        }
        char *result = run_vision_ocr_on_cgimage(img);
        CGImageRelease(img);
        return result;
    }
}

uint8_t *macos_render_pdf_page_jpeg(
    const uint8_t *pdf_bytes,
    size_t len,
    size_t page_index,
    double max_dim,
    size_t *out_len
) {
    if (out_len) *out_len = 0;
    @autoreleasepool {
        CGImageRef img = render_pdf_page_to_cgimage(pdf_bytes, len, page_index, 150.0, max_dim);
        if (!img) {
            return NULL;
        }
        NSMutableData *jpegData = [NSMutableData data];
        CGImageDestinationRef dest = CGImageDestinationCreateWithData(
            (__bridge CFMutableDataRef)jpegData,
            CFSTR("public.jpeg"),
            1,
            NULL
        );
        if (!dest) {
            CGImageRelease(img);
            return NULL;
        }
        NSDictionary *props = @{
            (__bridge NSString *)kCGImageDestinationLossyCompressionQuality: @(0.85)
        };
        CGImageDestinationAddImage(dest, img, (__bridge CFDictionaryRef)props);
        BOOL finalized = CGImageDestinationFinalize(dest);
        CFRelease(dest);
        CGImageRelease(img);

        if (!finalized || jpegData.length == 0) {
            return NULL;
        }
        uint8_t *buf = (uint8_t *)malloc(jpegData.length);
        if (!buf) {
            return NULL;
        }
        memcpy(buf, jpegData.bytes, jpegData.length);
        if (out_len) *out_len = jpegData.length;
        return buf;
    }
}

void macos_ocr_free_string(char *ptr) {
    if (ptr) free(ptr);
}

void macos_ocr_free_bytes(uint8_t *ptr) {
    if (ptr) free(ptr);
}
