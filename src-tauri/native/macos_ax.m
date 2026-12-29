#import <AppKit/AppKit.h>
#import <ApplicationServices/ApplicationServices.h>
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAX_AX_QUEUE_CAP 3200
#define MAX_AX_VISITED_NODES 1800
#define MAX_AX_DEPTH 28
#define MAX_AX_CHILDREN_PER_NODE 120

typedef struct {
    AXUIElementRef elem;
    int depth;
    CGRect clip;
    bool in_tab_group;
} AxQueueNode;

static inline double safe_json_num(double v) {
    return isfinite(v) ? v : 0.0;
}

static NSDictionary *rect_to_dict(CGRect r) {
    return @{
        @"x": @(safe_json_num(r.origin.x)),
        @"y": @(safe_json_num(r.origin.y)),
        @"width": @(safe_json_num(r.size.width)),
        @"height": @(safe_json_num(r.size.height)),
    };
}

static NSString *clean_short_text(NSString *raw, NSUInteger maxLen) {
    if (!raw || raw.length == 0) return @"";
    NSCharacterSet *ws = [NSCharacterSet whitespaceAndNewlineCharacterSet];
    NSArray<NSString *> *parts = [raw componentsSeparatedByCharactersInSet:ws];
    NSMutableArray<NSString *> *nonEmpty = [NSMutableArray arrayWithCapacity:parts.count];
    for (NSString *p in parts) {
        if (p.length > 0) {
            [nonEmpty addObject:p];
        }
    }
    NSString *joined = [nonEmpty componentsJoinedByString:@" "];
    if (joined.length <= maxLen) {
        return joined;
    }
    return [[joined substringToIndex:maxLen] stringByAppendingString:@"…"];
}

static NSString *copy_ax_string(AXUIElementRef elem, CFStringRef attr) {
    if (!elem || !attr) return nil;
    CFTypeRef val = NULL;
    if (AXUIElementCopyAttributeValue(elem, attr, &val) != kAXErrorSuccess || !val) {
        return nil;
    }

    CFTypeID tid = CFGetTypeID(val);
    if (tid == CFStringGetTypeID()) {
        return (NSString *)CFBridgingRelease(val);
    }
    if (tid == CFAttributedStringGetTypeID()) {
        CFStringRef str = CFAttributedStringGetString((CFAttributedStringRef)val);
        NSString *copied = str ? [NSString stringWithString:(__bridge NSString *)str] : nil;
        CFRelease(val);
        return copied;
    }
    if (tid == CFNumberGetTypeID()) {
        NSNumber *num = (NSNumber *)CFBridgingRelease(val);
        return [num stringValue];
    }
    if (tid == CFURLGetTypeID()) {
        NSURL *url = (NSURL *)CFBridgingRelease(val);
        return [url absoluteString];
    }
    CFRelease(val);
    return nil;
}

static bool get_ax_bool(AXUIElementRef elem, CFStringRef attr, bool defaultVal) {
    if (!elem || !attr) return defaultVal;
    CFTypeRef val = NULL;
    if (AXUIElementCopyAttributeValue(elem, attr, &val) != kAXErrorSuccess || !val) {
        return defaultVal;
    }
    bool result = defaultVal;
    CFTypeID tid = CFGetTypeID(val);
    if (tid == CFBooleanGetTypeID()) {
        result = CFBooleanGetValue((CFBooleanRef)val);
    } else if (tid == CFNumberGetTypeID()) {
        int num = 0;
        if (CFNumberGetValue((CFNumberRef)val, kCFNumberIntType, &num)) {
            result = (num != 0);
        }
    }
    CFRelease(val);
    return result;
}

static int get_ax_int_opt(AXUIElementRef elem, CFStringRef attr, int fallback) {
    if (!elem || !attr) return fallback;
    CFTypeRef val = NULL;
    if (AXUIElementCopyAttributeValue(elem, attr, &val) != kAXErrorSuccess || !val) {
        return fallback;
    }
    int out = fallback;
    CFTypeID tid = CFGetTypeID(val);
    if (tid == CFNumberGetTypeID()) {
        CFNumberGetValue((CFNumberRef)val, kCFNumberIntType, &out);
    } else if (tid == CFBooleanGetTypeID()) {
        out = CFBooleanGetValue((CFBooleanRef)val) ? 1 : 0;
    }
    CFRelease(val);
    return out;
}

static bool get_ax_rect(AXUIElementRef elem, CGRect *outRect) {
    if (!elem || !outRect) return false;
    CFTypeRef posVal = NULL;
    CFTypeRef sizeVal = NULL;

    AXError posErr = AXUIElementCopyAttributeValue(elem, kAXPositionAttribute, &posVal);
    AXError sizeErr = AXUIElementCopyAttributeValue(elem, kAXSizeAttribute, &sizeVal);

    bool ok = false;
    CGPoint pt = CGPointZero;
    CGSize sz = CGSizeZero;

    if (posErr == kAXErrorSuccess && posVal && CFGetTypeID(posVal) == AXValueGetTypeID() &&
        sizeErr == kAXErrorSuccess && sizeVal && CFGetTypeID(sizeVal) == AXValueGetTypeID()) {
        if (AXValueGetValue((AXValueRef)posVal, kAXValueCGPointType, &pt) &&
            AXValueGetValue((AXValueRef)sizeVal, kAXValueCGSizeType, &sz)) {
            if (isfinite(pt.x) && isfinite(pt.y) && isfinite(sz.width) && isfinite(sz.height)) {
                *outRect = CGRectMake(pt.x, pt.y, sz.width, sz.height);
                ok = true;
            }
        }
    }

    if (posVal) CFRelease(posVal);
    if (sizeVal) CFRelease(sizeVal);
    return ok;
}

static bool has_ax_press_action(AXUIElementRef elem) {
    if (!elem) return false;
    CFArrayRef actionsRef = NULL;
    if (AXUIElementCopyActionNames(elem, &actionsRef) != kAXErrorSuccess || !actionsRef) {
        return false;
    }
    NSArray *actions = CFBridgingRelease(actionsRef);
    for (id item in actions) {
        if ([item isKindOfClass:[NSString class]]) {
            NSString *act = (NSString *)item;
            if ([act isEqualToString:@"AXPress"] ||
                [act isEqualToString:@"AXConfirm"] ||
                [act isEqualToString:@"AXOpen"] ||
                [act isEqualToString:@"AXPick"]) {
                return true;
            }
        }
    }
    return false;
}

static NSArray *copy_ax_children_prefer_visible(AXUIElementRef elem, NSString *role) {
    if (!elem) return nil;
    CFTypeRef val = NULL;

    // For large tables/outlines/lists (e.g. Finder with thousands of files), prefer visible rows
    if ([role isEqualToString:@"AXTable"] ||
        [role isEqualToString:@"AXOutline"] ||
        [role isEqualToString:@"AXList"]) {
        if (AXUIElementCopyAttributeValue(elem, CFSTR("AXVisibleRows"), &val) == kAXErrorSuccess &&
            val && CFGetTypeID(val) == CFArrayGetTypeID()) {
            NSArray *arr = CFBridgingRelease(val);
            if (arr.count > 0) return arr;
        } else if (val) {
            CFRelease(val);
            val = NULL;
        }
    }

    if (AXUIElementCopyAttributeValue(elem, CFSTR("AXVisibleChildren"), &val) == kAXErrorSuccess &&
        val && CFGetTypeID(val) == CFArrayGetTypeID()) {
        NSArray *arr = CFBridgingRelease(val);
        if (arr.count > 0) return arr;
    } else if (val) {
        CFRelease(val);
        val = NULL;
    }

    if (AXUIElementCopyAttributeValue(elem, kAXChildrenAttribute, &val) == kAXErrorSuccess &&
        val && CFGetTypeID(val) == CFArrayGetTypeID()) {
        return CFBridgingRelease(val);
    }
    if (val) CFRelease(val);
    return nil;
}

// Extracts short text from immediate children / 1-level grandchildren (for SwiftUI rows & buttons)
static NSString *collect_descendant_text_label(AXUIElementRef elem) {
    CFTypeRef childrenRef = NULL;
    if (AXUIElementCopyAttributeValue(elem, kAXChildrenAttribute, &childrenRef) != kAXErrorSuccess ||
        !childrenRef || CFGetTypeID(childrenRef) != CFArrayGetTypeID()) {
        if (childrenRef) CFRelease(childrenRef);
        return @"";
    }

    NSArray *children = CFBridgingRelease(childrenRef);
    NSMutableArray<NSString *> *snippets = [NSMutableArray array];
    NSUInteger totalLen = 0;
    NSUInteger limit = MIN((NSUInteger)6, children.count);

    for (NSUInteger i = 0; i < limit && totalLen < 68; i++) {
        AXUIElementRef child = (__bridge AXUIElementRef)children[i];
        NSString *cRole = copy_ax_string(child, kAXRoleAttribute) ?: @"";

        NSString *piece = clean_short_text(copy_ax_string(child, kAXTitleAttribute), 60);
        if (piece.length == 0) {
            piece = clean_short_text(copy_ax_string(child, kAXDescriptionAttribute), 60);
        }
        if (piece.length == 0 && [cRole isEqualToString:@"AXStaticText"]) {
            piece = clean_short_text(copy_ax_string(child, kAXValueAttribute), 60);
        }

        if (piece.length > 0 && ![snippets containsObject:piece]) {
            [snippets addObject:piece];
            totalLen += piece.length;
            continue;
        }

        // Check 1 grandchild level for SwiftUI AXOutlineRow -> AXCell/AXGroup -> AXStaticText
        CFTypeRef grandRef = NULL;
        if (AXUIElementCopyAttributeValue(child, kAXChildrenAttribute, &grandRef) == kAXErrorSuccess &&
            grandRef && CFGetTypeID(grandRef) == CFArrayGetTypeID()) {
            NSArray *grandChildren = CFBridgingRelease(grandRef);
            NSUInteger gLimit = MIN((NSUInteger)4, grandChildren.count);
            for (NSUInteger g = 0; g < gLimit && totalLen < 68; g++) {
                AXUIElementRef gc = (__bridge AXUIElementRef)grandChildren[g];
                NSString *gcRole = copy_ax_string(gc, kAXRoleAttribute) ?: @"";
                NSString *gPiece = clean_short_text(copy_ax_string(gc, kAXTitleAttribute), 60);
                if (gPiece.length == 0) {
                    gPiece = clean_short_text(copy_ax_string(gc, kAXDescriptionAttribute), 60);
                }
                if (gPiece.length == 0 && [gcRole isEqualToString:@"AXStaticText"]) {
                    gPiece = clean_short_text(copy_ax_string(gc, kAXValueAttribute), 60);
                }
                if (gPiece.length > 0 && ![snippets containsObject:gPiece]) {
                    [snippets addObject:gPiece];
                    totalLen += gPiece.length;
                }
            }
        } else if (grandRef) {
            CFRelease(grandRef);
        }
    }

    return [snippets componentsJoinedByString:@" · "];
}

static NSString *normalize_macos_role(
    AXUIElementRef elem,
    NSString *axRole,
    NSString *axSubrole,
    bool inTabGroup,
    CGSize size,
    bool *outIsSecure,
    bool *outIsAtomicLeaf
) {
    if (outIsSecure) *outIsSecure = false;
    if (outIsAtomicLeaf) *outIsAtomicLeaf = false;
    if (!axRole || axRole.length == 0) return nil;

    if ([axSubrole isEqualToString:@"AXSecureTextField"]) {
        if (outIsSecure) *outIsSecure = true;
        if (outIsAtomicLeaf) *outIsAtomicLeaf = true;
        return @"password_input";
    }

    if ([axRole isEqualToString:@"AXButton"] ||
        [axRole isEqualToString:@"AXMenuButton"] ||
        [axRole isEqualToString:@"AXDisclosureTriangle"]) {
        if (outIsAtomicLeaf) *outIsAtomicLeaf = true;
        if ([axSubrole isEqualToString:@"AXTabButton"]) {
            return @"tab";
        }
        return @"button";
    }

    if ([axRole isEqualToString:@"AXLink"]) {
        if (outIsAtomicLeaf) *outIsAtomicLeaf = true;
        return @"link";
    }

    if ([axRole isEqualToString:@"AXMenuItem"] ||
        [axRole isEqualToString:@"AXMenuBarItem"]) {
        if (outIsAtomicLeaf) *outIsAtomicLeaf = true;
        return @"menu_item";
    }

    if ([axRole isEqualToString:@"AXTab"]) {
        if (outIsAtomicLeaf) *outIsAtomicLeaf = true;
        return @"tab";
    }

    if ([axRole isEqualToString:@"AXRadioButton"]) {
        if (outIsAtomicLeaf) *outIsAtomicLeaf = true;
        if (inTabGroup || [axSubrole isEqualToString:@"AXTabButton"]) {
            return @"tab";
        }
        return @"radio";
    }

    if ([axRole isEqualToString:@"AXCheckBox"]) {
        if (outIsAtomicLeaf) *outIsAtomicLeaf = true;
        return @"checkbox";
    }

    if ([axRole isEqualToString:@"AXPopUpButton"] ||
        [axRole isEqualToString:@"AXComboBox"]) {
        if (outIsAtomicLeaf) *outIsAtomicLeaf = [axRole isEqualToString:@"AXPopUpButton"];
        return @"dropdown";
    }

    if ([axRole isEqualToString:@"AXTextField"] ||
        [axRole isEqualToString:@"AXTextArea"] ||
        [axRole isEqualToString:@"AXSearchField"] ||
        [axRole isEqualToString:@"AXSlider"] ||
        [axRole isEqualToString:@"AXIncrementor"]) {
        if (outIsAtomicLeaf) *outIsAtomicLeaf = true;
        return @"input";
    }

    if ([axRole isEqualToString:@"AXRow"] ||
        [axRole isEqualToString:@"AXOutlineRow"]) {
        return @"list_row";
    }

    // Catch compact custom SwiftUI/Electron controls (e.g. clickable AXCell or icon AXGroup)
    if (([axRole isEqualToString:@"AXCell"] || [axRole isEqualToString:@"AXGenericElement"]) &&
        size.width >= 12.0 && size.width <= 420.0 &&
        size.height >= 12.0 && size.height <= 84.0 &&
        has_ax_press_action(elem)) {
        return @"button";
    }

    return nil;
}

static NSString *extract_element_label(
    AXUIElementRef elem,
    NSString *normRole,
    NSString *axSubrole,
    bool isSecure
) {
    NSString *title = clean_short_text(copy_ax_string(elem, kAXTitleAttribute), 76);
    NSString *desc = clean_short_text(copy_ax_string(elem, kAXDescriptionAttribute), 76);
    NSString *placeholder =
        clean_short_text(copy_ax_string(elem, CFSTR("AXPlaceholderValue")), 64);

    NSString *base = title.length > 0 ? title : desc;
    if (base.length == 0 && placeholder.length > 0) {
        base = placeholder;
    }

    if (isSecure) {
        return base.length > 0 ? base : @"Password";
    }

    if ([normRole isEqualToString:@"input"] || [normRole isEqualToString:@"dropdown"]) {
        NSString *val = clean_short_text(copy_ax_string(elem, kAXValueAttribute), 48);
        if (base.length > 0 && val.length > 0 && ![base isEqualToString:val]) {
            return clean_short_text([NSString stringWithFormat:@"%@ (%@)", base, val], 80);
        }
        if (base.length > 0) return base;
        if (val.length > 0) return val;
        return [normRole isEqualToString:@"dropdown"] ? @"Dropdown" : @"Text field";
    }

    if ([normRole isEqualToString:@"checkbox"] || [normRole isEqualToString:@"radio"]) {
        if (base.length == 0) {
            base = collect_descendant_text_label(elem);
        }
        int state = get_ax_int_opt(elem, kAXValueAttribute, -1);
        if (base.length > 0 && state == 1) {
            return clean_short_text([NSString stringWithFormat:@"%@ [checked]", base], 80);
        }
        return base;
    }

    if (base.length == 0) {
        NSString *val = clean_short_text(copy_ax_string(elem, kAXValueAttribute), 64);
        if (val.length > 0 && val.length <= 64) {
            base = val;
        }
    }

    if (base.length == 0) {
        base = clean_short_text(collect_descendant_text_label(elem), 76);
    }

    if (base.length == 0) {
        base = clean_short_text(copy_ax_string(elem, kAXHelpAttribute), 64);
    }

    if (base.length == 0) {
        if ([axSubrole isEqualToString:@"AXCloseButton"]) return @"Close Window";
        if ([axSubrole isEqualToString:@"AXMinimizeButton"]) return @"Minimize Window";
        if ([axSubrole isEqualToString:@"AXFullScreenButton"] ||
            [axSubrole isEqualToString:@"AXZoomButton"]) {
            return @"Full Screen / Zoom";
        }
    }

    return base ?: @"";
}

static void enqueue_ax_node(
    AxQueueNode *queue,
    size_t *tail,
    CFMutableSetRef visited,
    AXUIElementRef elem,
    int depth,
    CGRect clip,
    bool inTabGroup
) {
    if (!elem || !queue || !tail || !visited) return;
    if (*tail >= MAX_AX_QUEUE_CAP || depth > MAX_AX_DEPTH) return;
    if (CGRectIsNull(clip) || CGRectIsEmpty(clip) || clip.size.width < 6.0 || clip.size.height < 6.0) {
        return;
    }
    if (CFSetContainsValue(visited, elem)) return;

    CFSetAddValue(visited, elem);
    queue[*tail].elem = (AXUIElementRef)CFRetain(elem);
    queue[*tail].depth = depth;
    queue[*tail].clip = clip;
    queue[*tail].in_tab_group = inTabGroup;
    (*tail)++;
}

char *macos_ax_inspect_active_ui(
    double mon_x,
    double mon_y,
    double mon_w,
    double mon_h
) {
    @autoreleasepool {
        CGRect monitorRect = CGRectMake(mon_x, mon_y, fmax(1.0, mon_w), fmax(1.0, mon_h));

        // Snap monitorRect to exact Quartz display bounds if a display matches the center point
        CGPoint centerProbe = CGPointMake(mon_x + mon_w * 0.5, mon_y + mon_h * 0.5);
        CGDirectDisplayID matchedDisplay = 0;
        uint32_t matchCount = 0;
        if (CGGetDisplaysWithPoint(centerProbe, 1, &matchedDisplay, &matchCount) == kCGErrorSuccess &&
            matchCount > 0) {
            CGRect cgBounds = CGDisplayBounds(matchedDisplay);
            if (!CGRectIsEmpty(cgBounds)) {
                monitorRect = cgBounds;
            }
        }

        pid_t selfPid = getpid();
        pid_t targetPid = 0;
        NSString *appName = nil;
        NSString *bundleId = nil;
        NSString *windowTitle = nil;
        CGRect targetWinRect = CGRectZero;
        bool hasWinRect = false;

        // 1. Discover frontmost visible non-Local-Desk window on the active monitor via Z-order
        CFArrayRef winListRef = CGWindowListCopyWindowInfo(
            kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
            kCGNullWindowID
        );

        pid_t fallbackPid = 0;
        NSString *fallbackName = nil;
        NSString *fallbackTitle = nil;
        CGRect fallbackRect = CGRectZero;

        if (winListRef) {
            NSArray *winList = CFBridgingRelease(winListRef);
            for (NSDictionary *entry in winList) {
                pid_t ownerPid = [entry[(__bridge NSString *)kCGWindowOwnerPID] intValue];
                if (ownerPid <= 0 || ownerPid == selfPid) continue;

                int layer = [entry[(__bridge NSString *)kCGWindowLayer] intValue];
                if (layer != 0) continue;

                double alpha = entry[(__bridge NSString *)kCGWindowAlpha]
                    ? [entry[(__bridge NSString *)kCGWindowAlpha] doubleValue]
                    : 1.0;
                if (alpha <= 0.01) continue;

                CGRect wRect = CGRectZero;
                CFDictionaryRef boundsDict =
                    (__bridge CFDictionaryRef)entry[(__bridge NSString *)kCGWindowBounds];
                if (boundsDict) {
                    CGRectMakeWithDictionaryRepresentation(boundsDict, &wRect);
                }
                if (wRect.size.width < 40.0 || wRect.size.height < 40.0) continue;

                NSString *ownerName = entry[(__bridge NSString *)kCGWindowOwnerName] ?: @"";
                if ([ownerName isEqualToString:@"Window Server"] ||
                    [ownerName isEqualToString:@"Dock"] ||
                    [ownerName isEqualToString:@"Wallpaper"] ||
                    [ownerName isEqualToString:@"Control Center"] ||
                    [ownerName isEqualToString:@"Notification Center"]) {
                    continue;
                }

                NSString *wTitle = entry[(__bridge NSString *)kCGWindowName];

                if (fallbackPid == 0) {
                    fallbackPid = ownerPid;
                    fallbackName = ownerName;
                    fallbackTitle = wTitle;
                    fallbackRect = wRect;
                }

                CGRect inter = CGRectIntersection(monitorRect, wRect);
                if (!CGRectIsNull(inter) && !CGRectIsEmpty(inter) &&
                    inter.size.width >= 32.0 && inter.size.height >= 32.0) {
                    targetPid = ownerPid;
                    appName = ownerName;
                    windowTitle = wTitle;
                    targetWinRect = wRect;
                    hasWinRect = true;
                    break;
                }
            }
        }

        if (targetPid == 0) {
            NSRunningApplication *front = [[NSWorkspace sharedWorkspace] frontmostApplication];
            if (front && front.processIdentifier != selfPid) {
                targetPid = front.processIdentifier;
                appName = front.localizedName;
                bundleId = front.bundleIdentifier;
            } else if (fallbackPid != 0) {
                targetPid = fallbackPid;
                appName = fallbackName;
                windowTitle = fallbackTitle;
                targetWinRect = fallbackRect;
                hasWinRect = !CGRectIsEmpty(fallbackRect);
            }
        }

        if (targetPid > 0) {
            NSRunningApplication *running =
                [NSRunningApplication runningApplicationWithProcessIdentifier:targetPid];
            if (running) {
                if (running.localizedName.length > 0) appName = running.localizedName;
                if (running.bundleIdentifier.length > 0) bundleId = running.bundleIdentifier;
            }
        }

        bool axTrusted = AXIsProcessTrusted();
        NSMutableArray *rawElements = [NSMutableArray array];

        if (axTrusted && targetPid > 0) {
            AXUIElementRef appElem = AXUIElementCreateApplication(targetPid);
            if (appElem) {
                AXUIElementSetMessagingTimeout(appElem, 0.8f);
                // Wake up lazy Chromium / Electron / WebKit accessibility trees
                AXUIElementSetAttributeValue(
                    appElem,
                    CFSTR("AXManualAccessibility"),
                    kCFBooleanTrue
                );

                AxQueueNode *queue = (AxQueueNode *)calloc(MAX_AX_QUEUE_CAP, sizeof(AxQueueNode));
                CFMutableSetRef visited =
                    CFSetCreateMutable(kCFAllocatorDefault, 0, &kCFTypeSetCallBacks);

                if (queue && visited) {
                    size_t tail = 0;
                    AXUIElementRef chosenWindow = NULL;

                    // Pick the active window of targetPid on monitorRect
                    CFTypeRef focusedWinRef = NULL;
                    if (AXUIElementCopyAttributeValue(
                            appElem,
                            kAXFocusedWindowAttribute,
                            &focusedWinRef
                        ) == kAXErrorSuccess && focusedWinRef) {
                        CGRect fwRect = CGRectZero;
                        if (get_ax_rect((AXUIElementRef)focusedWinRef, &fwRect)) {
                            CGRect inter = CGRectIntersection(monitorRect, fwRect);
                            if (!CGRectIsNull(inter) && !CGRectIsEmpty(inter)) {
                                chosenWindow = (AXUIElementRef)CFRetain(focusedWinRef);
                                targetWinRect = fwRect;
                                hasWinRect = true;
                            }
                        }
                        CFRelease(focusedWinRef);
                    }

                    if (!chosenWindow) {
                        CFTypeRef winsRef = NULL;
                        if (AXUIElementCopyAttributeValue(
                                appElem,
                                kAXWindowsAttribute,
                                &winsRef
                            ) == kAXErrorSuccess &&
                            winsRef && CFGetTypeID(winsRef) == CFArrayGetTypeID()) {
                            NSArray *wins = CFBridgingRelease(winsRef);
                            for (id wObj in wins) {
                                AXUIElementRef wElem = (__bridge AXUIElementRef)wObj;
                                if (get_ax_bool(wElem, kAXMinimizedAttribute, false)) continue;
                                CGRect wRect = CGRectZero;
                                if (!get_ax_rect(wElem, &wRect)) continue;
                                CGRect inter = CGRectIntersection(monitorRect, wRect);
                                if (!CGRectIsNull(inter) && !CGRectIsEmpty(inter) &&
                                    inter.size.width >= 40.0 && inter.size.height >= 40.0) {
                                    chosenWindow = (AXUIElementRef)CFRetain(wElem);
                                    targetWinRect = wRect;
                                    hasWinRect = true;
                                    break;
                                }
                            }
                        } else if (winsRef) {
                            CFRelease(winsRef);
                        }
                    }

                    if (chosenWindow) {
                        NSString *axWinTitle =
                            clean_short_text(copy_ax_string(chosenWindow, kAXTitleAttribute), 96);
                        if (axWinTitle.length > 0) {
                            windowTitle = axWinTitle;
                        }
                        CGRect winClip = monitorRect;
                        if (hasWinRect) {
                            CGRect inter = CGRectIntersection(monitorRect, targetWinRect);
                            if (!CGRectIsNull(inter) && !CGRectIsEmpty(inter)) {
                                winClip = inter;
                            }
                        }
                        enqueue_ax_node(queue, &tail, visited, chosenWindow, 0, winClip, false);
                        CFRelease(chosenWindow);
                    }

                    // Also enqueue the target app's menu bar (top-level items & any open menus)
                    CFTypeRef menuBarRef = NULL;
                    if (AXUIElementCopyAttributeValue(
                            appElem,
                            kAXMenuBarAttribute,
                            &menuBarRef
                        ) == kAXErrorSuccess && menuBarRef) {
                        enqueue_ax_node(
                            queue,
                            &tail,
                            visited,
                            (AXUIElementRef)menuBarRef,
                            0,
                            monitorRect,
                            false
                        );
                        CFRelease(menuBarRef);
                    }

                    size_t visitedCount = 0;
                    for (size_t head = 0;
                         head < tail && visitedCount < MAX_AX_VISITED_NODES;
                         head++) {
                        AxQueueNode cur = queue[head];
                        visitedCount++;

                        if (get_ax_bool(cur.elem, CFSTR("AXHidden"), false)) {
                            continue;
                        }

                        NSString *role = copy_ax_string(cur.elem, kAXRoleAttribute) ?: @"";
                        NSString *subrole =
                            copy_ax_string(cur.elem, kAXSubroleAttribute) ?: @"";

                        CGRect elemRect = CGRectZero;
                        bool hasRect = get_ax_rect(cur.elem, &elemRect);

                        CGRect nextClip = cur.clip;
                        if (hasRect &&
                            ([role isEqualToString:@"AXScrollArea"] ||
                             [role isEqualToString:@"AXWebArea"] ||
                             [role isEqualToString:@"AXClipView"])) {
                            CGRect tightened = CGRectIntersection(cur.clip, elemRect);
                            if (CGRectIsNull(tightened) || CGRectIsEmpty(tightened)) {
                                continue;
                            }
                            nextClip = tightened;
                        }

                        bool isSecure = false;
                        bool isAtomicLeaf = false;
                        NSString *normRole = normalize_macos_role(
                            cur.elem,
                            role,
                            subrole,
                            cur.in_tab_group,
                            hasRect ? elemRect.size : CGSizeZero,
                            &isSecure,
                            &isAtomicLeaf
                        );

                        if (normRole && hasRect) {
                            bool enabled = get_ax_bool(cur.elem, kAXEnabledAttribute, true);
                            CGRect visibleRect = CGRectIntersection(cur.clip, elemRect);

                            if (enabled &&
                                !CGRectIsNull(visibleRect) &&
                                !CGRectIsEmpty(visibleRect) &&
                                visibleRect.size.width >= 6.0 &&
                                visibleRect.size.height >= 6.0) {
                                NSString *label = extract_element_label(
                                    cur.elem,
                                    normRole,
                                    subrole,
                                    isSecure
                                );
                                bool focused =
                                    get_ax_bool(cur.elem, kAXFocusedAttribute, false);

                                [rawElements addObject:@{
                                    @"role": normRole,
                                    @"label": label ?: @"",
                                    @"x": @(safe_json_num(visibleRect.origin.x)),
                                    @"y": @(safe_json_num(visibleRect.origin.y)),
                                    @"width": @(safe_json_num(visibleRect.size.width)),
                                    @"height": @(safe_json_num(visibleRect.size.height)),
                                    @"depth": @(cur.depth),
                                    @"focused": @(focused),
                                    @"isSecure": @(isSecure),
                                }];
                            }
                        }

                        if (isAtomicLeaf || cur.depth >= MAX_AX_DEPTH) {
                            continue;
                        }

                        bool childInTabGroup =
                            cur.in_tab_group || [role isEqualToString:@"AXTabGroup"];

                        NSArray *children = copy_ax_children_prefer_visible(cur.elem, role);
                        if (children && children.count > 0) {
                            NSUInteger cap =
                                MIN((NSUInteger)MAX_AX_CHILDREN_PER_NODE, children.count);
                            for (NSUInteger i = 0; i < cap; i++) {
                                AXUIElementRef child = (__bridge AXUIElementRef)children[i];
                                enqueue_ax_node(
                                    queue,
                                    &tail,
                                    visited,
                                    child,
                                    cur.depth + 1,
                                    nextClip,
                                    childInTabGroup
                                );
                            }
                        }
                    }

                    for (size_t i = 0; i < tail; i++) {
                        if (queue[i].elem) {
                            CFRelease(queue[i].elem);
                        }
                    }
                }

                if (queue) free(queue);
                if (visited) CFRelease(visited);
                CFRelease(appElem);
            }
        }

        NSMutableDictionary *appDict = [NSMutableDictionary dictionary];
        appDict[@"name"] = appName.length > 0 ? appName : @"Desktop";
        appDict[@"pid"] = @((uint32_t)(targetPid > 0 ? targetPid : 0));
        if (bundleId.length > 0) appDict[@"bundleId"] = bundleId;
        if (windowTitle.length > 0) appDict[@"windowTitle"] = windowTitle;
        if (hasWinRect && !CGRectIsEmpty(targetWinRect)) {
            appDict[@"windowBounds"] = rect_to_dict(targetWinRect);
        }

        NSDictionary *payload = @{
            @"accessibilityTrusted": @(axTrusted),
            @"monitor": rect_to_dict(monitorRect),
            @"app": appDict,
            @"elements": rawElements,
        };

        NSData *jsonData = [NSJSONSerialization dataWithJSONObject:payload options:0 error:nil];
        if (!jsonData) return NULL;
        NSString *jsonStr = [[NSString alloc] initWithData:jsonData encoding:NSUTF8StringEncoding];
        if (!jsonStr) return NULL;
        return strdup([jsonStr UTF8String]);
    }
}

void macos_ax_free_string(char *ptr) {
    if (ptr) free(ptr);
}

// ---------------------------------------------------------------------------
// Element activation ("click it").
//
// Presses the control at a screen rectangle that an earlier inspection reported. Coordinates are
// the same global top-left points the inspector returns. The caller is responsible for only
// invoking this on the user's explicit request.
//
// Return codes:
//    1  pressed through the Accessibility API (no mouse movement)
//    2  clicked with a synthetic left mouse click
//    3  press was sent but the app did not confirm in time (usually a dialog opened) — do not retry
//    0  could not press or click
//   -1  Accessibility permission is missing (the system prompt has been requested)
//   -2  a Local Desk window is covering the spot
//   -3  bad arguments / the spot is not on any display
//   -4  the control exists but is disabled
//   -5  another app's window is covering the spot
// ---------------------------------------------------------------------------

#define LOCAL_DESK_OVERLAY_MIN_LAYER 1000

static NSString *preferred_press_action(AXUIElementRef elem) {
    if (!elem) return nil;
    CFArrayRef actionsRef = NULL;
    if (AXUIElementCopyActionNames(elem, &actionsRef) != kAXErrorSuccess || !actionsRef) {
        return nil;
    }
    NSArray *actions = CFBridgingRelease(actionsRef);
    // AXConfirm is deliberately excluded: on a text field it means "submit", not "click".
    for (NSString *wanted in @[@"AXPress", @"AXPick", @"AXOpen"]) {
        for (id item in actions) {
            if ([item isKindOfClass:[NSString class]] && [(NSString *)item isEqualToString:wanted]) {
                return wanted;
            }
        }
    }
    return nil;
}

/// A pressable ancestor only counts if it is about the size of what the user was shown, so a
/// label inside a button resolves to the button but never to a whole toolbar or window.
static bool press_candidate_is_plausible(CGRect candidate, CGRect target, CGPoint center) {
    if (candidate.size.width < 1.0 || candidate.size.height < 1.0) return false;
    if (!CGRectContainsPoint(CGRectInset(candidate, -2.0, -2.0), center)) return false;
    double maxW = fmax(target.size.width * 6.0, 320.0);
    double maxH = fmax(target.size.height * 6.0, 120.0);
    return candidate.size.width <= maxW && candidate.size.height <= maxH;
}

/// Who owns the frontmost window at `pt`? 0 = the target app (or nothing in the way),
/// -2 = Local Desk itself, -5 = some other app.
static int click_point_obstruction(CGPoint pt, pid_t targetPid) {
    CFArrayRef listRef = CGWindowListCopyWindowInfo(
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements,
        kCGNullWindowID
    );
    if (!listRef) return 0;
    NSArray *list = CFBridgingRelease(listRef);
    pid_t selfPid = getpid();

    for (NSDictionary *entry in list) {
        double alpha = entry[(__bridge NSString *)kCGWindowAlpha]
            ? [entry[(__bridge NSString *)kCGWindowAlpha] doubleValue]
            : 1.0;
        if (alpha <= 0.01) continue;

        CGRect wRect = CGRectZero;
        CFDictionaryRef boundsDict =
            (__bridge CFDictionaryRef)entry[(__bridge NSString *)kCGWindowBounds];
        if (!boundsDict || !CGRectMakeWithDictionaryRepresentation(boundsDict, &wRect)) continue;
        if (!CGRectContainsPoint(wRect, pt)) continue;

        pid_t ownerPid = [entry[(__bridge NSString *)kCGWindowOwnerPID] intValue];
        int layer = [entry[(__bridge NSString *)kCGWindowLayer] intValue];

        if (ownerPid == targetPid) return 0;
        if (ownerPid == selfPid) {
            // The highlight overlay sits at screen-saver level and ignores the mouse.
            if (layer >= LOCAL_DESK_OVERLAY_MIN_LAYER) continue;
            return -2;
        }
        // System chrome (menu bar, Dock, cursor layers) lives on non-zero layers; ignore it.
        if (layer == 0) return -5;
    }
    return 0;
}

static void bring_target_app_forward(pid_t pid, AXUIElementRef appElem, AXUIElementRef hitElem) {
    NSRunningApplication *running =
        [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
    if (running) {
        [running activateWithOptions:0];
    }
    if (appElem) {
        AXUIElementSetAttributeValue(appElem, kAXFrontmostAttribute, kCFBooleanTrue);
    }
    if (hitElem) {
        CFTypeRef winVal = NULL;
        if (AXUIElementCopyAttributeValue(hitElem, kAXWindowAttribute, &winVal) == kAXErrorSuccess &&
            winVal) {
            if (CFGetTypeID(winVal) == AXUIElementGetTypeID()) {
                AXUIElementPerformAction((AXUIElementRef)winVal, kAXRaiseAction);
            }
            CFRelease(winVal);
        }
    }
}

static bool post_left_click(CGPoint pt) {
    CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
    CGEventRef move = CGEventCreateMouseEvent(source, kCGEventMouseMoved, pt, kCGMouseButtonLeft);
    CGEventRef down = CGEventCreateMouseEvent(source, kCGEventLeftMouseDown, pt, kCGMouseButtonLeft);
    CGEventRef up = CGEventCreateMouseEvent(source, kCGEventLeftMouseUp, pt, kCGMouseButtonLeft);

    bool ok = (move != NULL && down != NULL && up != NULL);
    if (ok) {
        CGEventSetIntegerValueField(down, kCGMouseEventClickState, 1);
        CGEventSetIntegerValueField(up, kCGMouseEventClickState, 1);
        CGEventPost(kCGHIDEventTap, move);
        usleep(60 * 1000);
        CGEventPost(kCGHIDEventTap, down);
        usleep(45 * 1000);
        CGEventPost(kCGHIDEventTap, up);
    }

    if (move) CFRelease(move);
    if (down) CFRelease(down);
    if (up) CFRelease(up);
    if (source) CFRelease(source);
    return ok;
}

int macos_ax_activate_element(int pid, double x, double y, double w, double h) {
    @autoreleasepool {
        if (pid <= 0 || (pid_t)pid == getpid()) return -3;
        if (!isfinite(x) || !isfinite(y) || !isfinite(w) || !isfinite(h)) return -3;
        if (w < 1.0 || h < 1.0) return -3;

        if (!AXIsProcessTrusted()) {
            NSDictionary *opts = @{(__bridge NSString *)kAXTrustedCheckOptionPrompt: @YES};
            AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)opts);
            return -1;
        }

        CGRect target = CGRectMake(x, y, w, h);
        CGPoint center = CGPointMake(CGRectGetMidX(target), CGRectGetMidY(target));

        CGDirectDisplayID display = 0;
        uint32_t displayCount = 0;
        if (CGGetDisplaysWithPoint(center, 1, &display, &displayCount) != kCGErrorSuccess ||
            displayCount == 0) {
            return -3;
        }

        AXUIElementRef appElem = AXUIElementCreateApplication((pid_t)pid);
        if (!appElem) return 0;
        AXUIElementSetMessagingTimeout(appElem, 1.5f);

        int result = 0;
        bool needsMouseClick = true;

        // 1. Preferred: press the control through Accessibility. Works without moving the pointer
        //    and even when another window overlaps the control.
        AXUIElementRef hit = NULL;
        AXError hitErr =
            AXUIElementCopyElementAtPosition(appElem, (float)center.x, (float)center.y, &hit);
        if (hitErr != kAXErrorSuccess) {
            hit = NULL;
        }

        if (hit) {
            AXUIElementRef cur = (AXUIElementRef)CFRetain(hit);
            for (int depth = 0; depth < 6 && cur; depth++) {
                CGRect curRect = CGRectZero;
                bool hasRect = get_ax_rect(cur, &curRect);
                if (hasRect && !press_candidate_is_plausible(curRect, target, center)) {
                    break; // Ancestors only get bigger from here.
                }

                NSString *action = hasRect ? preferred_press_action(cur) : nil;
                if (action) {
                    if (!get_ax_bool(cur, kAXEnabledAttribute, true)) {
                        result = -4;
                        needsMouseClick = false;
                        break;
                    }
                    AXUIElementSetMessagingTimeout(cur, 1.5f);
                    AXError pressErr =
                        AXUIElementPerformAction(cur, (__bridge CFStringRef)action);
                    if (pressErr == kAXErrorSuccess) {
                        result = 1;
                        needsMouseClick = false;
                    } else if (pressErr == kAXErrorCannotComplete) {
                        // The app is busy handling the press (typically a dialog or menu opened).
                        // Clicking again could trigger the action twice.
                        result = 3;
                        needsMouseClick = false;
                    }
                    break;
                }

                CFTypeRef parentVal = NULL;
                AXError parentErr =
                    AXUIElementCopyAttributeValue(cur, kAXParentAttribute, &parentVal);
                CFRelease(cur);
                cur = NULL;
                if (parentErr == kAXErrorSuccess && parentVal) {
                    if (CFGetTypeID(parentVal) == AXUIElementGetTypeID()) {
                        cur = (AXUIElementRef)parentVal;
                    } else {
                        CFRelease(parentVal);
                    }
                }
            }
            if (cur) CFRelease(cur);
        }

        // 2. Fallback: a real left click at the centre of the rectangle. Needed for text fields,
        //    list rows and apps that expose little or nothing through Accessibility.
        if (needsMouseClick) {
            bring_target_app_forward((pid_t)pid, appElem, hit);
            usleep(180 * 1000);

            int obstruction = click_point_obstruction(center, (pid_t)pid);
            if (obstruction != 0) {
                result = obstruction;
            } else {
                result = post_left_click(center) ? 2 : 0;
            }
        }

        if (hit) CFRelease(hit);
        CFRelease(appElem);
        return result;
    }
}

// ---------------------------------------------------------------------------
// Keyboard, scrolling, other mouse clicks and switching apps, for the assistant's screen tools.
//
// These act on whatever the target app has focused, so each one first makes sure the target app
// really is in front (or, for the mouse, that nothing else covers the spot). The caller decides
// whether the action is allowed at all.
//
// Return codes:
//    1  done
//    0  failed
//   -1  Accessibility permission is missing (the system prompt has been requested)
//   -2  a Local Desk window is covering the spot
//   -3  bad arguments
//   -5  another app's window is covering the spot
//   -6  the target app could not be brought to the front, so nothing was sent
//   -7  the focused field is a password field; nothing was typed
//   -8  (open application only) several applications match the name
// ---------------------------------------------------------------------------

#define LD_MOD_COMMAND 1
#define LD_MOD_SHIFT 2
#define LD_MOD_OPTION 4
#define LD_MOD_CONTROL 8

static bool ensure_ax_trusted_or_prompt(void) {
    if (AXIsProcessTrusted()) return true;
    NSDictionary *opts = @{(__bridge NSString *)kAXTrustedCheckOptionPrompt: @YES};
    AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)opts);
    return false;
}

/// The process that currently receives keyboard input, or 0 if it cannot be determined.
static pid_t keyboard_focus_pid(void) {
    pid_t pid = 0;
    AXUIElementRef systemWide = AXUIElementCreateSystemWide();
    if (systemWide) {
        CFTypeRef appVal = NULL;
        if (AXUIElementCopyAttributeValue(systemWide, kAXFocusedApplicationAttribute, &appVal) ==
                kAXErrorSuccess &&
            appVal) {
            if (CFGetTypeID(appVal) == AXUIElementGetTypeID()) {
                AXUIElementGetPid((AXUIElementRef)appVal, &pid);
            }
            CFRelease(appVal);
        }
        CFRelease(systemWide);
    }
    if (pid == 0) {
        NSRunningApplication *front = [[NSWorkspace sharedWorkspace] frontmostApplication];
        if (front) pid = front.processIdentifier;
    }
    return pid;
}

/// Brings `pid` to the front and waits until it has keyboard focus. Keys are posted to whichever
/// app is in front, so nothing may be sent before this returns true.
static bool make_target_frontmost(pid_t pid, AXUIElementRef appElem) {
    if (keyboard_focus_pid() == pid) return true;
    bring_target_app_forward(pid, appElem, NULL);
    for (int waited = 0; waited < 900; waited += 45) {
        usleep(45 * 1000);
        if (keyboard_focus_pid() == pid) {
            usleep(60 * 1000); // let the app finish becoming active
            return true;
        }
    }
    return false;
}

static bool focused_element_is_secure(AXUIElementRef appElem) {
    CFTypeRef focusedVal = NULL;
    if (AXUIElementCopyAttributeValue(appElem, kAXFocusedUIElementAttribute, &focusedVal) !=
            kAXErrorSuccess ||
        !focusedVal) {
        return false;
    }
    bool secure = false;
    if (CFGetTypeID(focusedVal) == AXUIElementGetTypeID()) {
        AXUIElementRef focused = (AXUIElementRef)focusedVal;
        NSString *role = copy_ax_string(focused, kAXRoleAttribute);
        NSString *subrole = copy_ax_string(focused, kAXSubroleAttribute);
        secure = [role isEqualToString:@"AXSecureTextField"] ||
                 [subrole isEqualToString:@"AXSecureTextField"];
    }
    CFRelease(focusedVal);
    return secure;
}

/// Types `utf8_text` into whatever the target app has focused, one character at a time, as if
/// from the keyboard. Stops at once if another app comes to the front while typing.
int macos_ax_type_text(int pid, const char *utf8_text) {
    @autoreleasepool {
        if (pid <= 0 || (pid_t)pid == getpid() || !utf8_text) return -3;
        NSString *text = [NSString stringWithUTF8String:utf8_text];
        if (!text || text.length == 0 || text.length > 4000) return -3;
        if (!ensure_ax_trusted_or_prompt()) return -1;

        AXUIElementRef appElem = AXUIElementCreateApplication((pid_t)pid);
        if (!appElem) return 0;
        AXUIElementSetMessagingTimeout(appElem, 1.5f);

        if (!make_target_frontmost((pid_t)pid, appElem)) {
            CFRelease(appElem);
            return -6;
        }
        if (focused_element_is_secure(appElem)) {
            CFRelease(appElem);
            return -7;
        }
        CFRelease(appElem);

        CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
        int result = 1;
        NSUInteger length = text.length;
        NSUInteger index = 0;
        NSUInteger typed = 0;

        while (index < length) {
            NSRange range = [text rangeOfComposedCharacterSequenceAtIndex:index];
            if (range.length == 0) break;
            UniChar buffer[24];
            NSUInteger count = MIN(range.length, (NSUInteger)24);
            [text getCharacters:buffer range:NSMakeRange(range.location, count)];

            // The user may click into another app while this runs; never type there.
            if (typed % 20 == 0 && keyboard_focus_pid() != (pid_t)pid) {
                result = 0;
                break;
            }

            CGEventRef down = CGEventCreateKeyboardEvent(source, 0, true);
            CGEventRef up = CGEventCreateKeyboardEvent(source, 0, false);
            if (!down || !up) {
                if (down) CFRelease(down);
                if (up) CFRelease(up);
                result = 0;
                break;
            }
            // No modifiers: a key the user happens to be holding must not turn this into a shortcut.
            CGEventSetFlags(down, 0);
            CGEventSetFlags(up, 0);
            CGEventKeyboardSetUnicodeString(down, (UniCharCount)count, buffer);
            CGEventKeyboardSetUnicodeString(up, (UniCharCount)count, buffer);
            CGEventPost(kCGHIDEventTap, down);
            usleep(3 * 1000);
            CGEventPost(kCGHIDEventTap, up);
            usleep(6 * 1000);
            CFRelease(down);
            CFRelease(up);

            index = NSMaxRange(range);
            typed += 1;
        }

        if (source) CFRelease(source);
        return result;
    }
}

/// Presses one key (a macOS virtual key code), optionally with modifiers, `repeat` times.
int macos_ax_press_key(int pid, int keycode, int modifiers, int repeat) {
    @autoreleasepool {
        if (pid <= 0 || (pid_t)pid == getpid()) return -3;
        if (keycode < 0 || keycode > 127 || repeat < 1 || repeat > 30) return -3;
        if (!ensure_ax_trusted_or_prompt()) return -1;

        AXUIElementRef appElem = AXUIElementCreateApplication((pid_t)pid);
        if (!appElem) return 0;
        AXUIElementSetMessagingTimeout(appElem, 1.5f);
        bool front = make_target_frontmost((pid_t)pid, appElem);
        if (!front) {
            CFRelease(appElem);
            return -6;
        }
        // In a password field only keys that move on or dismiss are allowed (Tab, Return,
        // Escape, arrows). Letters, digits, Delete and shortcuts such as paste are refused, so
        // a password can be neither entered nor altered one key at a time.
        bool leaves_text_alone = keycode == 48 || keycode == 36 || keycode == 53 ||
                                 (keycode >= 123 && keycode <= 126);
        bool secure = !leaves_text_alone && focused_element_is_secure(appElem);
        CFRelease(appElem);
        if (secure) return -7;

        CGEventFlags flags = 0;
        if (modifiers & LD_MOD_COMMAND) flags |= kCGEventFlagMaskCommand;
        if (modifiers & LD_MOD_SHIFT) flags |= kCGEventFlagMaskShift;
        if (modifiers & LD_MOD_OPTION) flags |= kCGEventFlagMaskAlternate;
        if (modifiers & LD_MOD_CONTROL) flags |= kCGEventFlagMaskControl;

        CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
        int result = 1;
        for (int i = 0; i < repeat; i++) {
            if (keyboard_focus_pid() != (pid_t)pid) {
                result = 0;
                break;
            }
            CGEventRef down = CGEventCreateKeyboardEvent(source, (CGKeyCode)keycode, true);
            CGEventRef up = CGEventCreateKeyboardEvent(source, (CGKeyCode)keycode, false);
            if (!down || !up) {
                if (down) CFRelease(down);
                if (up) CFRelease(up);
                result = 0;
                break;
            }
            CGEventSetFlags(down, flags);
            CGEventSetFlags(up, flags);
            CGEventPost(kCGHIDEventTap, down);
            usleep(18 * 1000);
            CGEventPost(kCGHIDEventTap, up);
            usleep(40 * 1000);
            CFRelease(down);
            CFRelease(up);
        }
        if (source) CFRelease(source);
        return result;
    }
}

static bool copy_app_window_rect(AXUIElementRef appElem, CGRect *outRect) {
    for (int attempt = 0; attempt < 2; attempt++) {
        CFStringRef attr = attempt == 0 ? kAXFocusedWindowAttribute : kAXMainWindowAttribute;
        CFTypeRef winVal = NULL;
        if (AXUIElementCopyAttributeValue(appElem, attr, &winVal) != kAXErrorSuccess || !winVal) {
            continue;
        }
        bool ok = false;
        if (CFGetTypeID(winVal) == AXUIElementGetTypeID()) {
            ok = get_ax_rect((AXUIElementRef)winVal, outRect);
        }
        CFRelease(winVal);
        if (ok && outRect->size.width > 20.0 && outRect->size.height > 20.0) return true;
    }
    return false;
}

/// Scrolls the target app's window. `pages_down` / `pages_right` are fractions of the window's
/// height / width (negative for up / left). With `has_point` the pointer is placed at (x, y)
/// first; otherwise somewhere in the window that nothing else covers.
int macos_ax_scroll(
    int pid,
    double x,
    double y,
    int has_point,
    double pages_down,
    double pages_right
) {
    @autoreleasepool {
        if (pid <= 0 || (pid_t)pid == getpid()) return -3;
        if (!isfinite(pages_down) || !isfinite(pages_right)) return -3;
        if (has_point && (!isfinite(x) || !isfinite(y))) return -3;
        if (fabs(pages_down) < 0.01 && fabs(pages_right) < 0.01) return -3;
        if (!ensure_ax_trusted_or_prompt()) return -1;

        AXUIElementRef appElem = AXUIElementCreateApplication((pid_t)pid);
        if (!appElem) return 0;
        AXUIElementSetMessagingTimeout(appElem, 1.5f);
        CGRect windowRect = CGRectZero;
        bool hasWindow = copy_app_window_rect(appElem, &windowRect);
        CFRelease(appElem);

        CGPoint point = CGPointZero;
        int obstruction = 0;
        if (has_point) {
            point = CGPointMake(x, y);
            obstruction = click_point_obstruction(point, (pid_t)pid);
        } else {
            if (!hasWindow) return 0;
            // Try a few spots: the Local Desk bar often floats over the middle of the window.
            const double fx[] = {0.5, 0.5, 0.5, 0.3, 0.7};
            const double fy[] = {0.55, 0.75, 0.35, 0.6, 0.6};
            obstruction = -5;
            for (int i = 0; i < 5; i++) {
                CGPoint candidate = CGPointMake(
                    windowRect.origin.x + windowRect.size.width * fx[i],
                    windowRect.origin.y + windowRect.size.height * fy[i]
                );
                int blocked = click_point_obstruction(candidate, (pid_t)pid);
                if (blocked == 0) {
                    point = candidate;
                    obstruction = 0;
                    break;
                }
                obstruction = blocked;
            }
        }
        if (obstruction != 0) return obstruction;

        uint32_t displayCount = 0;
        CGDirectDisplayID display = 0;
        if (CGGetDisplaysWithPoint(point, 1, &display, &displayCount) != kCGErrorSuccess ||
            displayCount == 0) {
            return -3;
        }

        double pageHeight = hasWindow ? windowRect.size.height * 0.8 : 600.0;
        double pageWidth = hasWindow ? windowRect.size.width * 0.8 : 800.0;
        double remainingDown = fmax(-12.0, fmin(12.0, pages_down)) * pageHeight;
        double remainingRight = fmax(-12.0, fmin(12.0, pages_right)) * pageWidth;

        CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
        CGEventRef move =
            CGEventCreateMouseEvent(source, kCGEventMouseMoved, point, kCGMouseButtonLeft);
        if (move) {
            CGEventPost(kCGHIDEventTap, move);
            CFRelease(move);
        }
        usleep(50 * 1000);

        int result = 1;
        const double step = 90.0;
        int guard = 0;
        while ((fabs(remainingDown) >= 1.0 || fabs(remainingRight) >= 1.0) && guard++ < 400) {
            double down = fmax(-step, fmin(step, remainingDown));
            double right = fmax(-step, fmin(step, remainingRight));
            remainingDown -= down;
            remainingRight -= right;
            // Wheel values are "content moves this way": negative shows what is further down/right.
            CGEventRef scroll = CGEventCreateScrollWheelEvent(
                source, kCGScrollEventUnitPixel, 2, (int32_t)lround(-down), (int32_t)lround(-right)
            );
            if (!scroll) {
                result = 0;
                break;
            }
            CGEventSetLocation(scroll, point);
            CGEventPost(kCGHIDEventTap, scroll);
            CFRelease(scroll);
            usleep(7 * 1000);
        }
        if (source) CFRelease(source);
        return result;
    }
}

static bool post_mouse_click(CGPoint pt, bool rightButton, int clickCount) {
    CGEventSourceRef source = CGEventSourceCreate(kCGEventSourceStateHIDSystemState);
    CGMouseButton button = rightButton ? kCGMouseButtonRight : kCGMouseButtonLeft;
    CGEventType downType = rightButton ? kCGEventRightMouseDown : kCGEventLeftMouseDown;
    CGEventType upType = rightButton ? kCGEventRightMouseUp : kCGEventLeftMouseUp;

    CGEventRef move = CGEventCreateMouseEvent(source, kCGEventMouseMoved, pt, button);
    bool ok = move != NULL;
    if (move) {
        CGEventPost(kCGHIDEventTap, move);
        CFRelease(move);
        usleep(60 * 1000);
    }

    for (int n = 1; ok && n <= clickCount; n++) {
        CGEventRef down = CGEventCreateMouseEvent(source, downType, pt, button);
        CGEventRef up = CGEventCreateMouseEvent(source, upType, pt, button);
        if (!down || !up) {
            ok = false;
        } else {
            CGEventSetIntegerValueField(down, kCGMouseEventClickState, n);
            CGEventSetIntegerValueField(up, kCGMouseEventClickState, n);
            CGEventPost(kCGHIDEventTap, down);
            usleep(40 * 1000);
            CGEventPost(kCGHIDEventTap, up);
            usleep(70 * 1000);
        }
        if (down) CFRelease(down);
        if (up) CFRelease(up);
    }
    if (source) CFRelease(source);
    return ok;
}

/// A double click or a right click at the centre of a rectangle. These have no Accessibility
/// equivalent, so they always use the pointer. Returns 2 when the click was sent.
int macos_ax_mouse_click(
    int pid,
    double x,
    double y,
    double w,
    double h,
    int right_button,
    int click_count
) {
    @autoreleasepool {
        if (pid <= 0 || (pid_t)pid == getpid()) return -3;
        if (!isfinite(x) || !isfinite(y) || !isfinite(w) || !isfinite(h)) return -3;
        if (w < 1.0 || h < 1.0 || click_count < 1 || click_count > 2) return -3;
        if (!ensure_ax_trusted_or_prompt()) return -1;

        CGPoint center = CGPointMake(x + w / 2.0, y + h / 2.0);
        uint32_t displayCount = 0;
        CGDirectDisplayID display = 0;
        if (CGGetDisplaysWithPoint(center, 1, &display, &displayCount) != kCGErrorSuccess ||
            displayCount == 0) {
            return -3;
        }

        AXUIElementRef appElem = AXUIElementCreateApplication((pid_t)pid);
        if (!appElem) return 0;
        AXUIElementSetMessagingTimeout(appElem, 1.5f);
        AXUIElementRef hit = NULL;
        if (AXUIElementCopyElementAtPosition(appElem, (float)center.x, (float)center.y, &hit) !=
            kAXErrorSuccess) {
            hit = NULL;
        }
        bring_target_app_forward((pid_t)pid, appElem, hit);
        if (hit) CFRelease(hit);
        CFRelease(appElem);
        usleep(180 * 1000);

        int obstruction = click_point_obstruction(center, (pid_t)pid);
        if (obstruction != 0) return obstruction;
        return post_mouse_click(center, right_button != 0, click_count) ? 2 : 0;
    }
}

static char *copy_c_string(NSString *value) {
    const char *utf8 = value ? [value UTF8String] : NULL;
    return utf8 ? strdup(utf8) : NULL;
}

static NSString *app_display_name(NSURL *url) {
    NSString *file = [[url lastPathComponent] stringByDeletingPathExtension];
    return file ?: @"";
}

/// Opens an installed application by name, or switches to it if it is already running. Only
/// application bundles in the standard application folders are considered; a path is never
/// accepted. On success `*out_name` is the application's name and `*out_pid` its process id.
/// On -8, `*out_name` lists the names that matched. Free `*out_name` with macos_ax_free_string.
int macos_open_application(const char *name_utf8, char **out_name, int *out_pid) {
    @autoreleasepool {
        if (out_name) *out_name = NULL;
        if (out_pid) *out_pid = 0;
        if (!name_utf8) return -3;

        NSString *wanted = [[NSString stringWithUTF8String:name_utf8]
            stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        if ([[wanted lowercaseString] hasSuffix:@".app"]) {
            wanted = [wanted substringToIndex:wanted.length - 4];
        }
        if (!wanted || wanted.length == 0 || wanted.length > 80) return -3;
        if ([wanted rangeOfString:@"/"].location != NSNotFound ||
            [wanted rangeOfString:@":"].location != NSNotFound ||
            [wanted hasPrefix:@"."]) {
            return -3;
        }

        pid_t selfPid = getpid();
        NSRunningApplication *runningExact = nil;
        NSMutableArray<NSRunningApplication *> *runningPartial = [NSMutableArray array];
        for (NSRunningApplication *app in [[NSWorkspace sharedWorkspace] runningApplications]) {
            if (app.processIdentifier == selfPid) continue;
            if (app.activationPolicy != NSApplicationActivationPolicyRegular) continue;
            NSString *name = app.localizedName;
            if (name.length == 0) continue;
            if ([name caseInsensitiveCompare:wanted] == NSOrderedSame) {
                runningExact = app;
                break;
            }
            if ([name rangeOfString:wanted options:NSCaseInsensitiveSearch].location != NSNotFound) {
                [runningPartial addObject:app];
            }
        }

        NSArray<NSString *> *folders = @[
            @"/Applications",
            @"/System/Applications",
            @"/System/Applications/Utilities",
            @"/Applications/Utilities",
            [NSHomeDirectory() stringByAppendingPathComponent:@"Applications"],
        ];
        NSURL *installedExact = nil;
        NSMutableArray<NSURL *> *installedPartial = [NSMutableArray array];
        if (!runningExact) {
            NSFileManager *fm = [NSFileManager defaultManager];
            for (NSString *folder in folders) {
                NSArray<NSString *> *entries = [fm contentsOfDirectoryAtPath:folder error:nil];
                for (NSString *entry in entries) {
                    if (![[entry pathExtension] isEqualToString:@"app"]) continue;
                    NSURL *url = [NSURL fileURLWithPath:[folder stringByAppendingPathComponent:entry]];
                    NSString *name = app_display_name(url);
                    if ([name caseInsensitiveCompare:wanted] == NSOrderedSame) {
                        installedExact = url;
                        break;
                    }
                    if ([name rangeOfString:wanted options:NSCaseInsensitiveSearch].location !=
                        NSNotFound) {
                        [installedPartial addObject:url];
                    }
                }
                if (installedExact) break;
            }
        }

        NSRunningApplication *toActivate = runningExact;
        NSURL *toLaunch = installedExact;
        if (!toActivate && !toLaunch) {
            // No exact name. Accept a partial match only if it points at one application.
            NSMutableOrderedSet<NSString *> *names = [NSMutableOrderedSet orderedSet];
            for (NSRunningApplication *app in runningPartial) [names addObject:app.localizedName];
            for (NSURL *url in installedPartial) [names addObject:app_display_name(url)];
            if (names.count == 0) return 0;
            if (names.count > 1) {
                NSArray<NSString *> *shown =
                    [[names array] subarrayWithRange:NSMakeRange(0, MIN(names.count, (NSUInteger)6))];
                if (out_name) *out_name = copy_c_string([shown componentsJoinedByString:@", "]);
                return -8;
            }
            if (runningPartial.count > 0) {
                toActivate = runningPartial.firstObject;
            } else {
                toLaunch = installedPartial.firstObject;
            }
        }

        if (toActivate) {
            [toActivate unhide];
            [toActivate activateWithOptions:0];
            if (out_name) *out_name = copy_c_string(toActivate.localizedName);
            if (out_pid) *out_pid = (int)toActivate.processIdentifier;
            return 1;
        }

        __block NSRunningApplication *launched = nil;
        if (@available(macOS 10.15, *)) {
            dispatch_semaphore_t done = dispatch_semaphore_create(0);
            NSWorkspaceOpenConfiguration *config = [NSWorkspaceOpenConfiguration configuration];
            config.activates = YES;
            [[NSWorkspace sharedWorkspace]
                openApplicationAtURL:toLaunch
                       configuration:config
                   completionHandler:^(NSRunningApplication *app, NSError *error) {
                       if (app && !error) launched = app;
                       dispatch_semaphore_signal(done);
                   }];
            dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 8 * NSEC_PER_SEC));
        }
        if (!launched) return 0;

        if (out_name) *out_name = copy_c_string(app_display_name(toLaunch));
        if (out_pid) *out_pid = (int)launched.processIdentifier;
        return 1;
    }
}
