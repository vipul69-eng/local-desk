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
    // Inside web content, or inside a row that was already searched for a file: AXURL is not
    // read here. In web pages an image's URL is only where the picture came from, and skipping
    // the read keeps large trees cheap to inspect.
    bool skip_file_urls;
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

// ---------------------------------------------------------------------------
// Files and folders.
//
// Finder windows, the desktop and open/save panels show items that carry their location in
// AXURL. Those are listed as "file" or "folder" under the name the user sees, whatever role the
// app gave them (Finder's icon view uses AXImage, which is otherwise not a control). How Finder
// exposes items differs between views and macOS versions, so every attribute may be missing.
// ---------------------------------------------------------------------------

/// An attribute whose value is a list of elements (children, selected rows and the like), or
/// nil when the element does not have it.
static NSArray *copy_ax_array(AXUIElementRef elem, CFStringRef attr) {
    if (!elem || !attr) return nil;
    CFTypeRef val = NULL;
    if (AXUIElementCopyAttributeValue(elem, attr, &val) != kAXErrorSuccess || !val) {
        return nil;
    }
    if (CFGetTypeID(val) != CFArrayGetTypeID()) {
        CFRelease(val);
        return nil;
    }
    return CFBridgingRelease(val);
}

static NSArray *copy_ax_child_list(AXUIElementRef elem) {
    return copy_ax_array(elem, kAXChildrenAttribute);
}

/// AXURL may arrive as a URL or as a string. Only local file locations count; web links and
/// other schemes are not files the user can open from here.
static NSURL *file_url_from_ax_value(CFTypeRef val) {
    if (!val) return nil;
    NSURL *url = nil;
    CFTypeID tid = CFGetTypeID(val);
    if (tid == CFURLGetTypeID()) {
        url = (__bridge NSURL *)val;
    } else if (tid == CFStringGetTypeID()) {
        NSString *text = (__bridge NSString *)val;
        if (text.length > 0 && text.length < 4096) {
            url = [NSURL URLWithString:text];
        }
    }
    if (!url || !url.isFileURL) return nil;
    if (url.isFileReferenceURL) {
        url = url.filePathURL;
    }
    if (url.path.length == 0) return nil;
    return url;
}

static NSURL *copy_ax_file_url(AXUIElementRef elem) {
    if (!elem) return nil;
    CFTypeRef val = NULL;
    if (AXUIElementCopyAttributeValue(elem, kAXURLAttribute, &val) != kAXErrorSuccess || !val) {
        return nil;
    }
    NSURL *url = file_url_from_ax_value(val);
    CFRelease(val);
    return url;
}

static bool role_is_row(NSString *role) {
    return [role isEqualToString:@"AXRow"] || [role isEqualToString:@"AXOutlineRow"];
}

/// The roles file items show up as. AXURL is read only for these, to keep each node cheap.
static bool role_may_be_file_item(NSString *role) {
    return role_is_row(role) ||
           [role isEqualToString:@"AXCell"] ||
           [role isEqualToString:@"AXImage"] ||
           [role isEqualToString:@"AXGroup"];
}

/// A file item is about icon-sized; a group that fills the window is the view itself.
/// Rows span the window's width, so only their height is checked.
static bool element_is_item_sized(NSString *role, CGSize size) {
    if (role_is_row(role)) return size.height <= 240.0;
    return (size.width <= 640.0 && size.height <= 640.0) || size.height <= 120.0;
}

/// The parts a file item is drawn with: its icon and its name.
static bool role_is_item_part(NSString *role) {
    return [role isEqualToString:@"AXImage"] ||
           [role isEqualToString:@"AXStaticText"] ||
           [role isEqualToString:@"AXTextField"];
}

/// A group or cell that carries a folder's URL may be the view showing that folder (in a small
/// window it is item-sized too) rather than one item in it. It counts as a container when it
/// has more than a few children, a child that is not an icon or a name (a button, a scroll or
/// text area, another group: a preview pane or a document view that exposes its document's
/// URL), or a child with a file URL of its own; its children are then listed instead, so no
/// control is hidden behind one "file" entry. An item's icon carrying the same URL only means
/// the icon is listed instead.
static bool element_holds_file_items(AXUIElementRef elem) {
    if (!elem) return false;
    CFIndex count = 0;
    if (AXUIElementGetAttributeValueCount(elem, kAXChildrenAttribute, &count) != kAXErrorSuccess) {
        return false;
    }
    if (count > 3) return true;
    if (count <= 0) return false;
    for (id child in copy_ax_child_list(elem)) {
        AXUIElementRef childElem = (__bridge AXUIElementRef)child;
        NSString *childRole = copy_ax_string(childElem, kAXRoleAttribute) ?: @"";
        if (!role_is_item_part(childRole)) return true;
        if (copy_ax_file_url(childElem)) return true;
    }
    return false;
}

/// Looks at one cell (or a part of one) of a row: remembers the first name shown (a name
/// field's value or a static text) and, if asked, a file URL. Password fields are never read.
static void note_row_part(AXUIElementRef elem, bool wantURL, NSString **name, NSURL **url) {
    if (!elem || !name || !url) return;
    if (wantURL && !*url) {
        *url = copy_ax_file_url(elem);
    }
    if (*name) return;
    NSString *role = copy_ax_string(elem, kAXRoleAttribute) ?: @"";
    bool isStatic = [role isEqualToString:@"AXStaticText"];
    bool isField = [role isEqualToString:@"AXTextField"];
    if (!isStatic && !isField) return;
    if (isField) {
        NSString *subrole = copy_ax_string(elem, kAXSubroleAttribute) ?: @"";
        if ([subrole isEqualToString:@"AXSecureTextField"]) return;
    }
    NSString *text = clean_short_text(copy_ax_string(elem, kAXValueAttribute), 76);
    if (text.length > 0) {
        *name = text;
    }
}

/// What a table or outline row stands for: the first name shown in it (in Finder's list view,
/// the Name column's field) and, when asked, a file URL carried by the row or by the cell that
/// shows that name. Only the first few cells are read, and the search stops after the cell
/// where the name was found, so long lists stay cheap to inspect.
static void scan_row_item(AXUIElementRef row, bool wantURL, NSString **outName, NSURL **outURL) {
    NSString *name = nil;
    NSURL *url = (wantURL && row) ? copy_ax_file_url(row) : nil;
    NSArray *children = copy_ax_child_list(row);
    NSUInteger limit = MIN((NSUInteger)4, children.count);
    for (NSUInteger i = 0; i < limit && !name; i++) {
        AXUIElementRef child = (__bridge AXUIElementRef)children[i];
        note_row_part(child, wantURL, &name, &url);
        if (name && (!wantURL || url)) break;
        NSArray *grandChildren = copy_ax_child_list(child);
        NSUInteger gLimit = MIN((NSUInteger)4, grandChildren.count);
        for (NSUInteger g = 0; g < gLimit && (!name || (wantURL && !url)); g++) {
            note_row_part((__bridge AXUIElementRef)grandChildren[g], wantURL, &name, &url);
        }
    }
    if (outName) *outName = name;
    if (outURL) *outURL = url;
}

/// The name the user sees for a file item, and whether it is a folder. Folders are directories
/// that are not packages; packages (apps, .rtfd documents and the like) are listed as files.
///
/// This runs for every item on screen during a passive look, so it avoids the file system:
/// reading an item's details in Desktop, Documents or Downloads can make macOS ask the user
/// whether Local Desk may access that folder, and a slow or network volume would stall the
/// inspection. The URL's shape answers most cases (a folder's URL ends in "/", and a plain
/// folder has no extension); only folder URLs with an extension, which may be packages, are
/// looked up. The name comes from what the app shows, then from the URL.
static NSString *describe_file_item(
    NSURL *url,
    NSString *shownName,
    AXUIElementRef elem,
    bool *outIsFolder
) {
    bool isFolder = false;
    NSString *localized = nil;
    if (url.hasDirectoryPath) {
        if (url.pathExtension.length == 0) {
            isFolder = true;
        } else {
            NSDictionary *values = [url resourceValuesForKeys:@[
                NSURLIsDirectoryKey,
                NSURLIsPackageKey,
                NSURLLocalizedNameKey,
            ] error:nil];
            if (values) {
                isFolder = [values[NSURLIsDirectoryKey] boolValue] &&
                           ![values[NSURLIsPackageKey] boolValue];
                id value = values[NSURLLocalizedNameKey];
                if ([value isKindOfClass:[NSString class]]) localized = (NSString *)value;
            }
            // Not looked up (removed, or on a volume that is gone): a folder URL with an
            // extension is more likely a package, which is listed as a file.
        }
    }
    if (outIsFolder) *outIsFolder = isFolder;

    NSString *name = clean_short_text(shownName, 76);
    if (name.length == 0 && elem) {
        name = clean_short_text(copy_ax_string(elem, kAXTitleAttribute), 76);
    }
    if (name.length == 0 && elem) {
        name = clean_short_text(copy_ax_string(elem, kAXFilenameAttribute), 76);
    }
    if (name.length == 0) {
        // The localized name follows Finder's "hide extension" setting, so it matches the screen.
        name = clean_short_text(localized, 76);
    }
    if (name.length == 0) {
        name = clean_short_text(url.lastPathComponent, 76);
    }
    return name;
}

/// Puts a row's item name first, so "report.pdf · Today at 10:22 · 245 KB" keeps the name when
/// the label is shortened, and reads the way the row looks.
static NSString *label_with_name_first(NSString *name, NSString *label) {
    if (name.length == 0) return label ?: @"";
    if (label.length == 0) return name;
    NSRange lead = [label rangeOfString:name options:(NSCaseInsensitiveSearch | NSAnchoredSearch)];
    if (lead.location != NSNotFound) return label;
    NSMutableArray<NSString *> *parts = [NSMutableArray arrayWithObject:name];
    for (NSString *piece in [label componentsSeparatedByString:@" · "]) {
        if (piece.length > 0 && [piece caseInsensitiveCompare:name] != NSOrderedSame) {
            [parts addObject:piece];
        }
    }
    return clean_short_text([parts componentsJoinedByString:@" · "], 80);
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
    bool inTabGroup,
    bool skipFileURLs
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
    queue[*tail].skip_file_urls = skipFileURLs;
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
                        enqueue_ax_node(
                            queue, &tail, visited, chosenWindow, 0, winClip, false, false
                        );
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
                            false,
                            // Menus hold commands, not files.
                            true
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
                        NSString *normRole = nil;
                        NSString *fileLabel = nil;
                        NSString *rowName = nil;
                        bool childSkipFileURLs =
                            cur.skip_file_urls || [role isEqualToString:@"AXWebArea"];

                        // Files and folders first: an item with a file URL is listed under the
                        // name the user sees, as one entry (its icon and name field are not
                        // listed separately). Rows are searched through their first cells,
                        // and also give their item name for the label of ordinary rows.
                        if (hasRect && role_may_be_file_item(role)) {
                            CGRect shown = CGRectIntersection(cur.clip, elemRect);
                            bool visible = !CGRectIsNull(shown) && !CGRectIsEmpty(shown) &&
                                           shown.size.width >= 6.0 && shown.size.height >= 6.0;
                            bool wantURL = visible && !cur.skip_file_urls &&
                                           element_is_item_sized(role, elemRect.size);
                            NSURL *fileURL = nil;
                            if (visible && role_is_row(role)) {
                                scan_row_item(cur.elem, wantURL, &rowName, &fileURL);
                                if (wantURL && !fileURL && elemRect.size.height <= 80.0) {
                                    // A one-line row stands for one thing, and its first cells
                                    // were just searched; do not read its cells again.
                                    childSkipFileURLs = true;
                                }
                            } else if (wantURL) {
                                fileURL = copy_ax_file_url(cur.elem);
                                if (fileURL && element_holds_file_items(cur.elem)) {
                                    fileURL = nil;
                                }
                            }
                            if (fileURL) {
                                bool isFolder = false;
                                fileLabel = describe_file_item(fileURL, rowName, cur.elem, &isFolder);
                                normRole = isFolder ? @"folder" : @"file";
                                isAtomicLeaf = true;
                            }
                        }

                        if (!normRole) {
                            normRole = normalize_macos_role(
                                cur.elem,
                                role,
                                subrole,
                                cur.in_tab_group,
                                hasRect ? elemRect.size : CGSizeZero,
                                &isSecure,
                                &isAtomicLeaf
                            );
                        }

                        if (normRole && hasRect) {
                            bool enabled = get_ax_bool(cur.elem, kAXEnabledAttribute, true);
                            CGRect visibleRect = CGRectIntersection(cur.clip, elemRect);

                            if (enabled &&
                                !CGRectIsNull(visibleRect) &&
                                !CGRectIsEmpty(visibleRect) &&
                                visibleRect.size.width >= 6.0 &&
                                visibleRect.size.height >= 6.0) {
                                NSString *label = fileLabel;
                                if (!label) {
                                    label = extract_element_label(
                                        cur.elem,
                                        normRole,
                                        subrole,
                                        isSecure
                                    );
                                    if ([normRole isEqualToString:@"list_row"]) {
                                        label = label_with_name_first(rowName, label);
                                    }
                                }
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
                                    childInTabGroup,
                                    childSkipFileURLs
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
