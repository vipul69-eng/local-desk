#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreImage/CoreImage.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char *dup_nsstring(NSString *str) {
    if (!str || str.length == 0) return NULL;
    const char *utf8 = [str UTF8String];
    return utf8 ? strdup(utf8) : NULL;
}

static BOOL is_system_chrome_owner(NSString *ownerName) {
    if (!ownerName || ownerName.length == 0) return YES;
    return [ownerName isEqualToString:@"Window Server"] ||
           [ownerName isEqualToString:@"Dock"] ||
           [ownerName isEqualToString:@"Control Center"] ||
           [ownerName isEqualToString:@"Notification Center"] ||
           [ownerName isEqualToString:@"Wallpaper"] ||
           [ownerName isEqualToString:@"SystemUIServer"] ||
           [ownerName isEqualToString:@"Spotlight"];
}

// Fallback single-frame SCStream delegate for macOS 12.3–13.x (SCScreenshotManager is macOS 14.0+)
API_AVAILABLE(macos(12.3))
@interface LocalDeskSingleFrameCapturer : NSObject <SCStreamOutput>
@property (nonatomic, strong) dispatch_semaphore_t semaphore;
@property (nonatomic, assign) CGImageRef capturedImage;
@property (nonatomic, assign) BOOL finished;
@end

API_AVAILABLE(macos(12.3))
@implementation LocalDeskSingleFrameCapturer

- (instancetype)init {
    self = [super init];
    if (self) {
        _semaphore = dispatch_semaphore_create(0);
        _capturedImage = NULL;
        _finished = NO;
    }
    return self;
}

- (void)dealloc {
    if (_capturedImage) {
        CGImageRelease(_capturedImage);
        _capturedImage = NULL;
    }
}

- (void)stream:(SCStream *)stream
    didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
                   ofType:(SCStreamOutputType)type {
    (void)stream;
    if (type != SCStreamOutputTypeScreen || !sampleBuffer || !CMSampleBufferIsValid(sampleBuffer)) {
        return;
    }
    CVImageBufferRef pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!pixelBuffer) {
        return;
    }

    @synchronized(self) {
        if (self.finished) {
            return;
        }
        CIImage *ciImage = [CIImage imageWithCVImageBuffer:pixelBuffer];
        if (!ciImage) {
            return;
        }
        CIContext *ciContext = [CIContext contextWithOptions:nil];
        CGImageRef cg = [ciContext createCGImage:ciImage fromRect:ciImage.extent];
        if (!cg) {
            return;
        }
        self.capturedImage = cg;
        self.finished = YES;
        dispatch_semaphore_signal(self.semaphore);
    }
}

@end

// Resolves the target display, frontmost non-Local-Desk app name, and active window/tab title.
static void resolve_target_display_and_front_window(
    CGDirectDisplayID cursorDisplayID,
    CGDirectDisplayID *outTargetDisplayID,
    NSString **outAppName,
    NSString **outWindowTitle,
    uint32_t *outMatchedWindowID
) {
    pid_t selfPid = getpid();
    CGDirectDisplayID chosenDisplay = cursorDisplayID;
    NSString *resolvedApp = nil;
    NSString *resolvedTitle = nil;
    uint32_t resolvedWinID = 0;

    NSRunningApplication *workspaceFront = [[NSWorkspace sharedWorkspace] frontmostApplication];
    pid_t activeExternalPid =
        (workspaceFront && workspaceFront.processIdentifier != selfPid)
            ? workspaceFront.processIdentifier
            : 0;

    CGRect cursorDisplayBounds = CGDisplayBounds(cursorDisplayID);

    CFArrayRef winList = CGWindowListCopyWindowInfo(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
        kCGNullWindowID
    );

    NSString *onCursorApp = nil;
    NSString *onCursorTitle = nil;
    uint32_t onCursorWinID = 0;

    NSString *anyDisplayApp = nil;
    NSString *anyDisplayTitle = nil;
    uint32_t anyDisplayWinID = 0;
    CGRect anyDisplayWinRect = CGRectZero;

    if (winList) {
        NSArray *windows = CFBridgingRelease(winList);
        for (NSDictionary *entry in windows) {
            pid_t ownerPid = [entry[(__bridge NSString *)kCGWindowOwnerPID] intValue];
            if (ownerPid <= 0 || ownerPid == selfPid) {
                continue;
            }

            int layer = [entry[(__bridge NSString *)kCGWindowLayer] intValue];
            if (layer != 0) {
                continue;
            }

            double alpha = entry[(__bridge NSString *)kCGWindowAlpha]
                ? [entry[(__bridge NSString *)kCGWindowAlpha] doubleValue]
                : 1.0;
            if (alpha <= 0.01) {
                continue;
            }

            CGRect winRect = CGRectZero;
            CFDictionaryRef boundsDict =
                (__bridge CFDictionaryRef)entry[(__bridge NSString *)kCGWindowBounds];
            if (boundsDict) {
                CGRectMakeWithDictionaryRepresentation(boundsDict, &winRect);
            }
            if (winRect.size.width < 40.0 || winRect.size.height < 40.0) {
                continue;
            }

            NSString *ownerName = nil;
            NSRunningApplication *runningApp =
                [NSRunningApplication runningApplicationWithProcessIdentifier:ownerPid];
            if (runningApp && runningApp.localizedName.length > 0) {
                ownerName = runningApp.localizedName;
            } else {
                ownerName = entry[(__bridge NSString *)kCGWindowOwnerName];
            }
            if (is_system_chrome_owner(ownerName)) {
                continue;
            }

            NSString *winTitle = entry[(__bridge NSString *)kCGWindowName];
            uint32_t winID = [entry[(__bridge NSString *)kCGWindowNumber] unsignedIntValue];

            // The focused app's topmost window, but only when it is on the display Quick Bar and
            // the accessibility reader use (the cursor's), so screenshot and controls match.
            BOOL onCursorDisplay = CGRectIsEmpty(cursorDisplayBounds) ||
                                   CGRectIntersectsRect(cursorDisplayBounds, winRect);
            if (activeExternalPid > 0 && ownerPid == activeExternalPid && onCursorDisplay) {
                resolvedApp = ownerName;
                resolvedTitle = winTitle;
                resolvedWinID = winID;

                CGPoint winCenter = CGPointMake(CGRectGetMidX(winRect), CGRectGetMidY(winRect));
                CGDirectDisplayID winDisplay = 0;
                uint32_t count = 0;
                if (CGGetDisplaysWithPoint(winCenter, 1, &winDisplay, &count) == kCGErrorSuccess &&
                    count > 0) {
                    chosenDisplay = winDisplay;
                }
                break;
            }

            if (!anyDisplayApp) {
                anyDisplayApp = ownerName;
                anyDisplayTitle = winTitle;
                anyDisplayWinID = winID;
                anyDisplayWinRect = winRect;
            }

            if (!onCursorApp &&
                !CGRectIsEmpty(cursorDisplayBounds) &&
                CGRectIntersectsRect(cursorDisplayBounds, winRect)) {
                onCursorApp = ownerName;
                onCursorTitle = winTitle;
                onCursorWinID = winID;
            }
        }
    }

    if (!resolvedApp) {
        if (onCursorApp) {
            resolvedApp = onCursorApp;
            resolvedTitle = onCursorTitle;
            resolvedWinID = onCursorWinID;
            chosenDisplay = cursorDisplayID;
        } else if (anyDisplayApp && CGRectIsEmpty(cursorDisplayBounds)) {
            resolvedApp = anyDisplayApp;
            resolvedTitle = anyDisplayTitle;
            resolvedWinID = anyDisplayWinID;

            CGPoint winCenter =
                CGPointMake(CGRectGetMidX(anyDisplayWinRect), CGRectGetMidY(anyDisplayWinRect));
            CGDirectDisplayID winDisplay = 0;
            uint32_t count = 0;
            if (CGGetDisplaysWithPoint(winCenter, 1, &winDisplay, &count) == kCGErrorSuccess &&
                count > 0) {
                chosenDisplay = winDisplay;
            }
        } else if (activeExternalPid > 0 && workspaceFront.localizedName.length > 0 &&
                   CGRectIsEmpty(cursorDisplayBounds)) {
            resolvedApp = workspaceFront.localizedName;
        } else {
            resolvedApp = @"Desktop";
        }
    }

    if (outTargetDisplayID) *outTargetDisplayID = chosenDisplay;
    if (outAppName) *outAppName = resolvedApp ?: @"Desktop";
    if (outWindowTitle) *outWindowTitle = resolvedTitle;
    if (outMatchedWindowID) *outMatchedWindowID = resolvedWinID;
}

static CGImageRef downscale_cgimage_if_needed(CGImageRef src, uint32_t max_dim) {
    if (!src) return NULL;
    size_t srcW = CGImageGetWidth(src);
    size_t srcH = CGImageGetHeight(src);
    if (srcW == 0 || srcH == 0) return NULL;

    double limit = (max_dim > 64) ? (double)max_dim : 1280.0;
    double longest = fmax((double)srcW, (double)srcH);
    if (longest <= limit) {
        return CGImageRetain(src);
    }

    double scale = limit / longest;
    size_t dstW = (size_t)fmax(1.0, round((double)srcW * scale));
    size_t dstH = (size_t)fmax(1.0, round((double)srcH * scale));

    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(
        NULL,
        dstW,
        dstH,
        8,
        dstW * 4,
        cs,
        kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big
    );
    CGColorSpaceRelease(cs);
    if (!ctx) {
        return CGImageRetain(src);
    }

    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, (CGFloat)dstW, (CGFloat)dstH), src);
    CGImageRef scaled = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    return scaled ? scaled : CGImageRetain(src);
}

static uint8_t *encode_cgimage_to_jpeg_malloc(
    CGImageRef image,
    double quality,
    size_t *out_len
) {
    if (out_len) *out_len = 0;
    if (!image) return NULL;

    NSMutableData *jpegData = [NSMutableData data];
    CGImageDestinationRef dest = CGImageDestinationCreateWithData(
        (__bridge CFMutableDataRef)jpegData,
        CFSTR("public.jpeg"),
        1,
        NULL
    );
    if (!dest) {
        return NULL;
    }

    double clampedQuality = fmax(0.3, fmin(0.95, quality));
    NSDictionary *props = @{
        (__bridge NSString *)kCGImageDestinationLossyCompressionQuality: @(clampedQuality)
    };
    CGImageDestinationAddImage(dest, image, (__bridge CFDictionaryRef)props);
    BOOL finalized = CGImageDestinationFinalize(dest);
    CFRelease(dest);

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

void macos_check_screen_permissions(
    bool prompt_if_needed,
    bool *out_screen_recording,
    bool *out_accessibility
) {
    @autoreleasepool {
        bool screen_ok = CGPreflightScreenCaptureAccess();
        if (!screen_ok && prompt_if_needed) {
            screen_ok = CGRequestScreenCaptureAccess();
        }

        bool ax_ok = AXIsProcessTrusted();
        if (!ax_ok && prompt_if_needed) {
            NSDictionary *opts = @{(__bridge id)kAXTrustedCheckOptionPrompt: @YES};
            ax_ok = AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)opts);
        }

        if (out_screen_recording) *out_screen_recording = screen_ok;
        if (out_accessibility) *out_accessibility = ax_ok;
    }
}

bool macos_open_permission_settings(const char *kind_utf8) {
    @autoreleasepool {
        NSString *kind = kind_utf8 ? [NSString stringWithUTF8String:kind_utf8] : @"screen";
        NSString *urlStr =
            @"x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture";
        if ([[kind lowercaseString] containsString:@"access"]) {
            urlStr =
                @"x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility";
        }

        NSURL *url = [NSURL URLWithString:urlStr];
        if (!url) return false;

        __block BOOL opened = NO;
        if ([NSThread isMainThread]) {
            opened = [[NSWorkspace sharedWorkspace] openURL:url];
        } else {
            dispatch_sync(dispatch_get_main_queue(), ^{
                opened = [[NSWorkspace sharedWorkspace] openURL:url];
            });
        }
        return opened ? true : false;
    }
}

uint8_t *macos_capture_screen_jpeg(
    double logical_center_x,
    double logical_center_y,
    uint32_t max_dim,
    uint32_t ocr_max_dim,
    double jpeg_quality,
    size_t *out_jpeg_len,
    uint8_t **out_ocr_jpeg,
    size_t *out_ocr_jpeg_len,
    uint32_t *out_width,
    uint32_t *out_height,
    double *out_mon_x,
    double *out_mon_y,
    double *out_mon_w,
    double *out_mon_h,
    double *out_mon_scale,
    char **out_frontmost_app,
    char **out_window_title,
    char **out_error
) {
    if (out_jpeg_len) *out_jpeg_len = 0;
    if (out_ocr_jpeg) *out_ocr_jpeg = NULL;
    if (out_ocr_jpeg_len) *out_ocr_jpeg_len = 0;
    if (out_width) *out_width = 0;
    if (out_height) *out_height = 0;
    if (out_frontmost_app) *out_frontmost_app = NULL;
    if (out_window_title) *out_window_title = NULL;
    if (out_error) *out_error = NULL;

    @autoreleasepool {
        if (!CGPreflightScreenCaptureAccess()) {
            if (out_error) {
                *out_error = strdup(
                    "Screen Recording permission is required. Enable Local Desk in System Settings > Privacy & Security > Screen Recording."
                );
            }
            return NULL;
        }

        if (@available(macOS 12.3, *)) {
            CGDirectDisplayID cursorDisplayID = CGMainDisplayID();
            uint32_t matchCount = 0;
            CGDirectDisplayID matchedDisplay = 0;
            CGPoint probe = CGPointMake(logical_center_x, logical_center_y);
            if (CGGetDisplaysWithPoint(probe, 1, &matchedDisplay, &matchCount) == kCGErrorSuccess &&
                matchCount > 0) {
                cursorDisplayID = matchedDisplay;
            }

            CGDirectDisplayID targetDisplayID = cursorDisplayID;
            NSString *frontAppName = nil;
            NSString *frontWindowTitle = nil;
            uint32_t matchedWindowID = 0;

            resolve_target_display_and_front_window(
                cursorDisplayID,
                &targetDisplayID,
                &frontAppName,
                &frontWindowTitle,
                &matchedWindowID
            );

            __block SCShareableContent *shareable = nil;
            __block NSError *shareErr = nil;
            dispatch_semaphore_t shareSem = dispatch_semaphore_create(0);

            [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                                       onScreenWindowsOnly:YES
                                                         completionHandler:^(
                                                             SCShareableContent * _Nullable content,
                                                             NSError * _Nullable error
                                                         ) {
                shareable = content;
                shareErr = error;
                dispatch_semaphore_signal(shareSem);
            }];

            long shareWait = dispatch_semaphore_wait(
                shareSem,
                dispatch_time(DISPATCH_TIME_NOW, (int64_t)(5 * NSEC_PER_SEC))
            );
            if (shareWait != 0 || !shareable) {
                if (out_error) {
                    NSString *reason = shareErr.localizedDescription
                        ?: @"Timed out querying ScreenCaptureKit display content.";
                    *out_error = dup_nsstring(reason);
                }
                return NULL;
            }

            // Backfill or refresh active window title from ScreenCaptureKit's live SCWindow list
            if ((!frontWindowTitle || frontWindowTitle.length == 0) && matchedWindowID != 0) {
                for (SCWindow *w in shareable.windows) {
                    if (w.windowID == matchedWindowID && w.title.length > 0) {
                        frontWindowTitle = w.title;
                        break;
                    }
                }
            }

            if (out_frontmost_app) {
                *out_frontmost_app = dup_nsstring(frontAppName ?: @"Desktop");
            }
            if (out_window_title && frontWindowTitle.length > 0) {
                *out_window_title = dup_nsstring(frontWindowTitle);
            }

            SCDisplay *scDisplay = nil;
            for (SCDisplay *d in shareable.displays) {
                if (d.displayID == targetDisplayID) {
                    scDisplay = d;
                    break;
                }
            }
            if (!scDisplay && shareable.displays.count > 0) {
                scDisplay = shareable.displays.firstObject;
            }
            if (!scDisplay) {
                if (out_error) {
                    *out_error = strdup("No active display available for ScreenCaptureKit.");
                }
                return NULL;
            }

            CGRect actualBounds = CGDisplayBounds(scDisplay.displayID);
            size_t pixelW = CGDisplayPixelsWide(scDisplay.displayID);
            size_t pixelH = CGDisplayPixelsHigh(scDisplay.displayID);
            double logicalW = actualBounds.size.width > 1.0 ? actualBounds.size.width : (double)scDisplay.width;
            double logicalH = actualBounds.size.height > 1.0 ? actualBounds.size.height : (double)scDisplay.height;
            double nativeW = (pixelW > 0) ? (double)pixelW : fmax(1.0, logicalW * 2.0);
            double nativeH = (pixelH > 0) ? (double)pixelH : fmax(1.0, logicalH * 2.0);
            double displayScale = (logicalW > 0.0) ? (nativeW / logicalW) : 2.0;

            if (out_mon_x) *out_mon_x = actualBounds.origin.x;
            if (out_mon_y) *out_mon_y = actualBounds.origin.y;
            if (out_mon_w) *out_mon_w = fmax(1.0, logicalW);
            if (out_mon_h) *out_mon_h = fmax(1.0, logicalH);
            if (out_mon_scale) *out_mon_scale = (displayScale > 0.25) ? displayScale : 1.0;

            // Exclude all windows owned by our own Local Desk process (`main`, `quick-bar`, etc.)
            pid_t selfPid = getpid();
            NSMutableArray<SCRunningApplication *> *selfApps = [NSMutableArray array];
            for (SCRunningApplication *app in shareable.applications) {
                if (app.processID == selfPid) {
                    [selfApps addObject:app];
                }
            }

            SCContentFilter *filter = nil;
            if (selfApps.count > 0) {
                filter = [[SCContentFilter alloc] initWithDisplay:scDisplay
                                            excludingApplications:selfApps
                                                 exceptingWindows:@[]];
            } else {
                NSMutableArray<SCWindow *> *selfWindows = [NSMutableArray array];
                for (SCWindow *w in shareable.windows) {
                    if (w.owningApplication && w.owningApplication.processID == selfPid) {
                        [selfWindows addObject:w];
                    }
                }
                filter = [[SCContentFilter alloc] initWithDisplay:scDisplay
                                                 excludingWindows:selfWindows];
            }

            uint32_t llmLimit = (max_dim > 64) ? max_dim : 1280;
            uint32_t requestedCaptureMax = (ocr_max_dim > llmLimit) ? ocr_max_dim : llmLimit;
            double longestNative = fmax(nativeW, nativeH);
            double captureScale = (longestNative > (double)requestedCaptureMax)
                ? ((double)requestedCaptureMax / longestNative)
                : 1.0;

            size_t captureW = (size_t)fmax(1.0, round(nativeW * captureScale));
            size_t captureH = (size_t)fmax(1.0, round(nativeH * captureScale));

            SCStreamConfiguration *config = [[SCStreamConfiguration alloc] init];
            config.width = captureW;
            config.height = captureH;
            config.showsCursor = NO;
            config.scalesToFit = YES;
            config.pixelFormat = kCVPixelFormatType_32BGRA;

            CGImageRef rawImage = NULL;

            if (@available(macOS 14.0, *)) {
                NSObject *lockObj = [[NSObject alloc] init];
                __block BOOL timedOut = NO;
                __block CGImageRef shotImg = NULL;
                __block NSError *shotErr = nil;
                dispatch_semaphore_t shotSem = dispatch_semaphore_create(0);

                [SCScreenshotManager captureImageWithFilter:filter
                                              configuration:config
                                          completionHandler:^(
                                              CGImageRef _Nullable sampleImage,
                                              NSError * _Nullable error
                                          ) {
                    @synchronized(lockObj) {
                        if (!timedOut) {
                            if (sampleImage) {
                                shotImg = CGImageRetain(sampleImage);
                            }
                            shotErr = error;
                        }
                    }
                    dispatch_semaphore_signal(shotSem);
                }];

                long shotWait = dispatch_semaphore_wait(
                    shotSem,
                    dispatch_time(DISPATCH_TIME_NOW, (int64_t)(5 * NSEC_PER_SEC))
                );
                @synchronized(lockObj) {
                    if (shotWait != 0) {
                        timedOut = YES;
                    }
                }

                if (shotWait != 0 || !shotImg) {
                    if (shotImg) CGImageRelease(shotImg);
                    if (out_error) {
                        NSString *reason = shotErr.localizedDescription
                            ?: @"ScreenCaptureKit failed to capture active display.";
                        *out_error = dup_nsstring(reason);
                    }
                    return NULL;
                }
                rawImage = shotImg;
            } else {
                LocalDeskSingleFrameCapturer *capturer =
                    [[LocalDeskSingleFrameCapturer alloc] init];
                SCStream *stream = [[SCStream alloc] initWithFilter:filter
                                                      configuration:config
                                                           delegate:nil];
                dispatch_queue_t sampleQueue = dispatch_queue_create(
                    "com.localaidesk.screencapture",
                    DISPATCH_QUEUE_SERIAL
                );
                NSError *addErr = nil;
                BOOL added = [stream addStreamOutput:capturer
                                                type:SCStreamOutputTypeScreen
                                  sampleHandlerQueue:sampleQueue
                                               error:&addErr];
                if (!added || addErr) {
                    if (out_error) {
                        *out_error = dup_nsstring(
                            addErr.localizedDescription ?: @"Failed configuring SCStream output."
                        );
                    }
                    return NULL;
                }

                dispatch_semaphore_t startSem = dispatch_semaphore_create(0);
                __block NSError *startErr = nil;
                [stream startCaptureWithCompletionHandler:^(NSError * _Nullable error) {
                    startErr = error;
                    dispatch_semaphore_signal(startSem);
                }];
                dispatch_semaphore_wait(
                    startSem,
                    dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3 * NSEC_PER_SEC))
                );

                if (!startErr) {
                    dispatch_semaphore_wait(
                        capturer.semaphore,
                        dispatch_time(DISPATCH_TIME_NOW, (int64_t)(3 * NSEC_PER_SEC))
                    );
                }

                dispatch_semaphore_t stopSem = dispatch_semaphore_create(0);
                [stream stopCaptureWithCompletionHandler:^(NSError * _Nullable error) {
                    (void)error;
                    dispatch_semaphore_signal(stopSem);
                }];
                dispatch_semaphore_wait(
                    stopSem,
                    dispatch_time(DISPATCH_TIME_NOW, (int64_t)(2 * NSEC_PER_SEC))
                );

                @synchronized(capturer) {
                    capturer.finished = YES;
                    if (capturer.capturedImage) {
                        rawImage = CGImageRetain(capturer.capturedImage);
                    }
                }

                if (!rawImage) {
                    if (out_error) {
                        NSString *reason = startErr.localizedDescription
                            ?: @"Failed capturing display frame via SCStream.";
                        *out_error = dup_nsstring(reason);
                    }
                    return NULL;
                }
            }

            // 1. Encode high-resolution (~2200px) JPEG specifically for crisp Vision OCR
            if (out_ocr_jpeg && ocr_max_dim > 0) {
                CGImageRef ocrImg = downscale_cgimage_if_needed(rawImage, ocr_max_dim);
                if (ocrImg) {
                    size_t ocrLen = 0;
                    uint8_t *ocrBuf = encode_cgimage_to_jpeg_malloc(ocrImg, 0.88, &ocrLen);
                    CGImageRelease(ocrImg);
                    if (ocrBuf && ocrLen > 0) {
                        *out_ocr_jpeg = ocrBuf;
                        if (out_ocr_jpeg_len) *out_ocr_jpeg_len = ocrLen;
                    }
                }
            }

            // 2. Downscale to compact 1280px JPEG for Gemma 4 E2B multimodal input
            CGImageRef finalImage = downscale_cgimage_if_needed(rawImage, llmLimit);
            CGImageRelease(rawImage);
            if (!finalImage) {
                if (out_ocr_jpeg && *out_ocr_jpeg) {
                    free(*out_ocr_jpeg);
                    *out_ocr_jpeg = NULL;
                    if (out_ocr_jpeg_len) *out_ocr_jpeg_len = 0;
                }
                if (out_error) {
                    *out_error = strdup("Failed scaling captured display image.");
                }
                return NULL;
            }

            size_t finalW = CGImageGetWidth(finalImage);
            size_t finalH = CGImageGetHeight(finalImage);
            size_t llmLen = 0;
            uint8_t *buf = encode_cgimage_to_jpeg_malloc(finalImage, jpeg_quality, &llmLen);
            CGImageRelease(finalImage);

            if (!buf || llmLen == 0) {
                if (buf) free(buf);
                if (out_ocr_jpeg && *out_ocr_jpeg) {
                    free(*out_ocr_jpeg);
                    *out_ocr_jpeg = NULL;
                    if (out_ocr_jpeg_len) *out_ocr_jpeg_len = 0;
                }
                if (out_error) {
                    *out_error = strdup("Failed encoding captured screen JPEG.");
                }
                return NULL;
            }

            if (out_jpeg_len) *out_jpeg_len = llmLen;
            if (out_width) *out_width = (uint32_t)finalW;
            if (out_height) *out_height = (uint32_t)finalH;
            return buf;
        } else {
            if (out_error) {
                *out_error = strdup("ScreenCaptureKit requires macOS 12.3 or newer.");
            }
            return NULL;
        }
    }
}

void macos_screen_free_bytes(uint8_t *ptr) {
    if (ptr) free(ptr);
}

void macos_screen_free_string(char *ptr) {
    if (ptr) free(ptr);
}
