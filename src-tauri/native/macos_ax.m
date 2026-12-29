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

/// Elements that hold many items (lists, scroll areas, windows) are never one item, even if
/// they carry the URL of the folder they show.
static bool role_is_item_container(NSString *role) {
    static NSSet<NSString *> *containers = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        containers = [NSSet setWithArray:@[
            @"AXApplication", @"AXWindow", @"AXSheet", @"AXDrawer", @"AXScrollArea",
            @"AXOutline", @"AXTable", @"AXList", @"AXBrowser", @"AXSplitGroup",
            @"AXWebArea", @"AXTabGroup", @"AXToolbar", @"AXMenuBar",
        ]];
    });
    return [containers containsObject:role];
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

/// True when opening `url` would run code or install something: applications and other
/// packages, installers, disk images, scripts and executable files. A plain folder is never
/// risky. Aliases and symbolic links are judged by what they point to. Anything that cannot be
/// looked up counts as risky, except a folder URL without an extension.
static bool file_url_is_risky(NSURL *url, int depth) {
    if (!url || depth > 3) return true;
    static NSSet<NSString *> *riskyExtensions = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        riskyExtensions = [NSSet setWithArray:@[
            @"pkg", @"mpkg", @"dmg", @"app", @"command", @"sh", @"zsh", @"bash", @"csh",
            @"ksh", @"tool", @"workflow", @"action", @"terminal", @"scpt", @"scptd",
            @"applescript", @"jar", @"py", @"mobileconfig", @"prefpane", @"fileloc",
        ]];
    });
    NSString *ext = [[url pathExtension] lowercaseString] ?: @"";

    NSDictionary *values = [url resourceValuesForKeys:@[
        NSURLIsDirectoryKey,
        NSURLIsPackageKey,
        NSURLIsApplicationKey,
        NSURLIsExecutableKey,
        NSURLIsAliasFileKey,
        NSURLIsSymbolicLinkKey,
    ] error:nil];
    if (!values) {
        return !(url.hasDirectoryPath && ext.length == 0);
    }

    bool isSymlink = [values[NSURLIsSymbolicLinkKey] boolValue];
    bool isAlias = [values[NSURLIsAliasFileKey] boolValue];
    if (isSymlink || isAlias) {
        NSURL *destination = nil;
        if (isSymlink) {
            destination = [url URLByResolvingSymlinksInPath];
        } else {
            destination = [NSURL
                URLByResolvingAliasFileAtURL:url
                                     options:(NSURLBookmarkResolutionWithoutUI |
                                              NSURLBookmarkResolutionWithoutMounting)
                                       error:nil];
        }
        if (!destination || [destination isEqual:url]) return true;
        return file_url_is_risky(destination, depth + 1);
    }

    bool isDirectory = [values[NSURLIsDirectoryKey] boolValue];
    bool isPackage = [values[NSURLIsPackageKey] boolValue];
    bool isApplication = [values[NSURLIsApplicationKey] boolValue];
    if (isDirectory && !isPackage && !isApplication) return false;
    if (isApplication || isPackage) return true;
    if ([riskyExtensions containsObject:ext]) return true;
    return !isDirectory && [values[NSURLIsExecutableKey] boolValue];
}

/// Finder is where apps, installers and scripts are opened from. When the file behind a spot
/// in Finder cannot be found, it is treated as if it could be one of those.
static bool pid_is_finder(pid_t pid) {
    NSRunningApplication *app = [NSRunningApplication runningApplicationWithProcessIdentifier:pid];
    return [app.bundleIdentifier isEqualToString:@"com.apple.finder"];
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

static NSURL *find_hit_file_url(AXUIElementRef hit, AXUIElementRef *outItem);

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
                if ([action isEqualToString:@"AXOpen"]) {
                    // On a file item AXOpen opens it. Apps, installers and scripts are opened
                    // only through macos_ax_open_element, which needs the user's yes; a click
                    // on one here is a plain click (it selects the item). The item's URL may
                    // sit on the row, a cell or the icon rather than on the element with the
                    // action, so those are searched too. A Finder item whose file cannot be
                    // found is not opened this way either.
                    NSURL *fileURL = copy_ax_file_url(cur);
                    if (!fileURL) {
                        NSString *curRole = copy_ax_string(cur, kAXRoleAttribute) ?: @"";
                        if (role_is_row(curRole)) scan_row_item(cur, true, NULL, &fileURL);
                    }
                    if (!fileURL) fileURL = find_hit_file_url(hit, NULL);
                    bool risky = fileURL ? file_url_is_risky(fileURL, 0)
                                         : pid_is_finder((pid_t)pid);
                    if (risky) {
                        break;
                    }
                }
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
// Opening a file or folder on screen (macos_ax_open_element) has its own codes; see there.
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

// ---------------------------------------------------------------------------
// Opening an item ("open report.pdf", "open the Projects folder").
//
// A single click only selects a file, so opening uses the item's own AXOpen action when it has
// one, and otherwise a double click at the centre of the rectangle. Before anything is opened,
// the file the spot stands for is checked: applications, installers, disk images, scripts and
// other executables are refused unless the caller passes allow_risky (the user confirmed).
// Unless the user confirmed, a spot that cannot be inspected at all is not opened, and in
// Finder a spot whose file cannot be found is refused like a risky one. In other apps that do
// not expose AXURL nothing more is refused here; the caller's own checks apply.
//
// Opening one item of a multi-item selection opens every selected item (a double click on a
// selected item in Finder does), so the selection is first narrowed to the item. If the app
// does not allow that, the other selected items are checked too, and a single click selects
// only the item before the double click.
//
// Return codes:
//    3  opened with the AXOpen action (or the app is still handling it; do not retry)
//    2  a double click was sent
//    0  could not open (including: the spot no longer shows the item that was checked)
//   -1  Accessibility permission is missing (the system prompt has been requested)
//   -2  a Local Desk window is covering the spot
//   -3  bad arguments / the spot is not on any display
//   -5  another app's window is covering the spot
//   -6  the target app could not be brought to the front, so nothing was clicked
//   -9  not opened: the item is an app, installer, disk image, script or other executable,
//       or a Finder item whose file could not be checked, or another selected item that would
//       open with it is one of those
// ---------------------------------------------------------------------------

static bool element_has_action(AXUIElementRef elem, NSString *wanted) {
    if (!elem || !wanted) return false;
    CFArrayRef actionsRef = NULL;
    if (AXUIElementCopyActionNames(elem, &actionsRef) != kAXErrorSuccess || !actionsRef) {
        return false;
    }
    NSArray *actions = CFBridgingRelease(actionsRef);
    for (id item in actions) {
        if ([item isKindOfClass:[NSString class]] && [(NSString *)item isEqualToString:wanted]) {
            return true;
        }
    }
    return false;
}

/// The file or folder the element at the hit point stands for, walking up at most four
/// parents. Rows are also searched through their cells, because Finder's list view may keep
/// the item's URL with the name cell, not with the date or size column that was hit. The walk
/// stops at lists, scroll areas and windows, which hold many items. `*outItem` is the element
/// the URL belongs to (or the row); release it with CFRelease.
static NSURL *find_hit_file_url(AXUIElementRef hit, AXUIElementRef *outItem) {
    if (outItem) *outItem = NULL;
    if (!hit) return nil;

    NSURL *found = nil;
    AXUIElementRef cur = (AXUIElementRef)CFRetain(hit);
    for (int level = 0; level <= 4 && cur; level++) {
        // A busy app must not stall the open for the system's long default timeout.
        AXUIElementSetMessagingTimeout(cur, 1.5f);
        NSString *role = copy_ax_string(cur, kAXRoleAttribute) ?: @"";
        if (role_is_item_container(role)) break;

        CGRect rect = CGRectZero;
        if (get_ax_rect(cur, &rect) && !element_is_item_sized(role, rect.size)) {
            break; // Ancestors only get bigger from here.
        }
        found = copy_ax_file_url(cur);
        if (found) {
            // A group whose children carry their own URLs may be the view of a folder rather
            // than one item. Its URL still goes through the safety check, but the group is not
            // treated as the item to open.
            bool isItem = role_is_row(role) || !element_holds_file_items(cur);
            if (outItem && isItem) *outItem = (AXUIElementRef)CFRetain(cur);
            break;
        }
        if (role_is_row(role)) {
            scan_row_item(cur, true, NULL, &found);
            if (found) {
                if (outItem) *outItem = (AXUIElementRef)CFRetain(cur);
                break;
            }
        }

        CFTypeRef parentVal = NULL;
        AXError parentErr = AXUIElementCopyAttributeValue(cur, kAXParentAttribute, &parentVal);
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
    return found;
}

static AXUIElementRef copy_ax_parent(AXUIElementRef elem) {
    if (!elem) return NULL;
    CFTypeRef val = NULL;
    if (AXUIElementCopyAttributeValue(elem, kAXParentAttribute, &val) != kAXErrorSuccess || !val) {
        return NULL;
    }
    if (CFGetTypeID(val) != AXUIElementGetTypeID()) {
        CFRelease(val);
        return NULL;
    }
    return (AXUIElementRef)val;
}

static bool elements_include(NSArray *elements, AXUIElementRef elem) {
    if (!elem) return false;
    for (id candidate in elements) {
        CFTypeRef ref = (__bridge CFTypeRef)candidate;
        if (CFGetTypeID(ref) == AXUIElementGetTypeID() && CFEqual(ref, elem)) return true;
    }
    return false;
}

/// The selection the item at the spot is part of. Walks up from `elem` (at most five parents,
/// never past the window) to the list, outline or icon view whose selection lists the element
/// on the way: selected rows for lists and outlines, selected children for icon views. Only a
/// selection that holds the item matters, because a click on an item that is not selected
/// selects just that item. On true, `*outContainer` and `*outMember` are retained (release
/// them with CFRelease) and `*outAttr` names the attribute that holds the selection.
static bool copy_item_selection(
    AXUIElementRef elem,
    AXUIElementRef *outContainer,
    AXUIElementRef *outMember,
    CFStringRef *outAttr
) {
    *outContainer = NULL;
    *outMember = NULL;
    *outAttr = NULL;
    if (!elem) return false;
    AXUIElementRef member = (AXUIElementRef)CFRetain(elem);
    for (int level = 0; level < 5; level++) {
        AXUIElementRef parent = copy_ax_parent(member);
        if (!parent) break;
        AXUIElementSetMessagingTimeout(parent, 1.5f);
        NSString *parentRole = copy_ax_string(parent, kAXRoleAttribute) ?: @"";
        if ([parentRole isEqualToString:@"AXWindow"] ||
            [parentRole isEqualToString:@"AXSheet"] ||
            [parentRole isEqualToString:@"AXApplication"]) {
            CFRelease(parent);
            break;
        }
        NSString *memberRole = copy_ax_string(member, kAXRoleAttribute) ?: @"";
        CFStringRef attr =
            role_is_row(memberRole) ? kAXSelectedRowsAttribute : kAXSelectedChildrenAttribute;
        if (elements_include(copy_ax_array(parent, attr), member)) {
            *outContainer = parent;
            *outMember = member;
            *outAttr = attr;
            return true;
        }
        CFRelease(member);
        member = parent;
    }
    CFRelease(member);
    return false;
}

/// True when nothing but the item is selected, so opening it opens only it.
static bool selection_is_only(AXUIElementRef container, CFStringRef attr, AXUIElementRef member) {
    NSArray *selected = copy_ax_array(container, attr);
    if (!selected) return false;
    return selected.count == 0 || (selected.count == 1 && elements_include(selected, member));
}

/// Makes the item the only selected one, as a click on it would, and checks that the app did.
/// Apps that do not allow the selection to be set this way leave it as it was.
static bool narrow_selection_to(AXUIElementRef container, CFStringRef attr, AXUIElementRef member) {
    NSArray *only = @[(__bridge id)member];
    AXUIElementSetAttributeValue(container, attr, (__bridge CFTypeRef)only);
    return selection_is_only(container, attr, member);
}

/// The file a selected element stands for: a row's URL is searched through its cells, and an
/// icon-view item's URL may sit on its icon or name.
static NSURL *selected_item_file_url(AXUIElementRef elem) {
    AXUIElementSetMessagingTimeout(elem, 1.5f);
    NSString *role = copy_ax_string(elem, kAXRoleAttribute) ?: @"";
    NSURL *url = nil;
    if (role_is_row(role)) {
        scan_row_item(elem, true, NULL, &url);
        return url;
    }
    url = copy_ax_file_url(elem);
    if (url) return url;
    NSArray *children = copy_ax_child_list(elem);
    NSUInteger limit = MIN((NSUInteger)3, children.count);
    for (NSUInteger i = 0; i < limit && !url; i++) {
        url = copy_ax_file_url((__bridge AXUIElementRef)children[i]);
    }
    return url;
}

/// For a selection that could not be narrowed to the item: true when another selected item
/// would run something if opened along with it, or, when `unknownIsRisky` (Finder), cannot be
/// checked. Very large selections are not checked one by one and count as risky.
static bool selection_has_risky_item(NSArray *selected, bool unknownIsRisky) {
    if (selected.count > 24) return true;
    for (id obj in selected) {
        CFTypeRef ref = (__bridge CFTypeRef)obj;
        if (CFGetTypeID(ref) != AXUIElementGetTypeID()) {
            if (unknownIsRisky) return true;
            continue;
        }
        NSURL *url = selected_item_file_url((AXUIElementRef)ref);
        if (url ? file_url_is_risky(url, 0) : unknownIsRisky) return true;
    }
    return false;
}

/// Right before the pointer is used: nothing may cover the spot, and the spot must still show
/// what was checked. A list can change while the app comes to the front (a download lands in
/// Downloads, a sync reorders it), and the click would then open an item that was never
/// checked. Returns 1 when the click may go ahead, otherwise the code to return.
static int spot_ready_for_click(
    AXUIElementRef appElem,
    pid_t pid,
    CGPoint center,
    NSURL *checkedURL,
    int allow_risky
) {
    int obstruction = click_point_obstruction(center, pid);
    if (obstruction != 0) return obstruction;

    AXUIElementRef again = NULL;
    if (AXUIElementCopyElementAtPosition(appElem, (float)center.x, (float)center.y, &again) !=
        kAXErrorSuccess) {
        again = NULL;
    }
    if (again) {
        pid_t againPid = 0;
        if (AXUIElementGetPid(again, &againPid) != kAXErrorSuccess || againPid != pid) {
            CFRelease(again);
            again = NULL;
        }
    }
    if (!again && allow_risky == 0) return 0;
    NSURL *nowURL = again ? find_hit_file_url(again, NULL) : nil;
    if (again) CFRelease(again);

    if (checkedURL) {
        return (nowURL && [nowURL.path isEqualToString:checkedURL.path]) ? 1 : 0;
    }
    // No file was found at first. A risky file found now is not what was checked, nor what the
    // user confirmed, even with allow_risky.
    return (!nowURL || !file_url_is_risky(nowURL, 0)) ? 1 : 0;
}

int macos_ax_open_element(int pid, double x, double y, double w, double h, int allow_risky) {
    @autoreleasepool {
        if (pid <= 0 || (pid_t)pid == getpid()) return -3;
        if (!isfinite(x) || !isfinite(y) || !isfinite(w) || !isfinite(h)) return -3;
        if (w < 1.0 || h < 1.0) return -3;
        if (!ensure_ax_trusted_or_prompt()) return -1;

        CGRect target = CGRectMake(x, y, w, h);
        CGPoint center = CGPointMake(CGRectGetMidX(target), CGRectGetMidY(target));
        uint32_t displayCount = 0;
        CGDirectDisplayID display = 0;
        if (CGGetDisplaysWithPoint(center, 1, &display, &displayCount) != kCGErrorSuccess ||
            displayCount == 0) {
            return -3;
        }

        AXUIElementRef appElem = AXUIElementCreateApplication((pid_t)pid);
        if (!appElem) return 0;
        AXUIElementSetMessagingTimeout(appElem, 1.5f);

        // What is at the spot, in the target app only. An element owned by another process
        // (for example a sandboxed app's open panel, drawn by a system service) is not trusted.
        AXUIElementRef hit = NULL;
        if (AXUIElementCopyElementAtPosition(appElem, (float)center.x, (float)center.y, &hit) !=
            kAXErrorSuccess) {
            hit = NULL;
        }
        if (hit) {
            pid_t hitPid = 0;
            if (AXUIElementGetPid(hit, &hitPid) != kAXErrorSuccess || hitPid != (pid_t)pid) {
                CFRelease(hit);
                hit = NULL;
            }
        }

        // A spot that cannot be inspected is not opened without the user's yes: whatever is
        // there could not be checked.
        if (!hit && allow_risky == 0) {
            CFRelease(appElem);
            return 0;
        }

        bool unknownIsRisky = pid_is_finder((pid_t)pid);
        AXUIElementRef item = NULL;
        NSURL *itemURL = hit ? find_hit_file_url(hit, &item) : nil;
        if (allow_risky == 0 && (itemURL ? file_url_is_risky(itemURL, 0) : unknownIsRisky)) {
            if (item) CFRelease(item);
            if (hit) CFRelease(hit);
            CFRelease(appElem);
            return -9;
        }

        // Opening one item of a multi-item selection opens them all. The selection is narrowed
        // to the item first. If the app does not allow that, the other selected items are
        // checked too, AXOpen is not used (it may act on the whole selection), and a single
        // click selects only the item before the double click.
        AXUIElementRef selContainer = NULL;
        AXUIElementRef selMember = NULL;
        CFStringRef selAttr = NULL;
        bool selectFirst = false;
        if (copy_item_selection(item ? item : hit, &selContainer, &selMember, &selAttr) &&
            !selection_is_only(selContainer, selAttr, selMember) &&
            !narrow_selection_to(selContainer, selAttr, selMember)) {
            if (allow_risky == 0) {
                NSArray *selected = copy_ax_array(selContainer, selAttr);
                bool risky = selected ? selection_has_risky_item(selected, unknownIsRisky)
                                      : unknownIsRisky;
                if (risky) {
                    CFRelease(selContainer);
                    CFRelease(selMember);
                    if (item) CFRelease(item);
                    if (hit) CFRelease(hit);
                    CFRelease(appElem);
                    return -9;
                }
            }
            selectFirst = true;
        }

        // 1. Preferred: the item's own Open action. Needs no pointer, so a window in front
        //    (including the Local Desk bar) does not get in the way.
        int result = 0;
        bool opened = false;
        AXUIElementRef candidates[2] = {item, hit};
        for (int i = 0; i < 2 && !opened && !selectFirst; i++) {
            AXUIElementRef candidate = candidates[i];
            if (!candidate) continue;
            if (i == 1 && item && CFEqual(item, hit)) continue;
            if (!element_has_action(candidate, @"AXOpen")) continue;
            AXUIElementSetMessagingTimeout(candidate, 1.5f);
            AXError openErr = AXUIElementPerformAction(candidate, CFSTR("AXOpen"));
            if (openErr == kAXErrorSuccess || openErr == kAXErrorCannotComplete) {
                // CannotComplete means the app is busy handling it (an app is starting, say).
                // A double click now could open the item twice.
                result = 3;
                opened = true;
            }
        }

        // 2. Fallback: a double click at the centre, the way a person opens an item. The app
        //    must really be in front, nothing may cover the spot, and the spot must still show
        //    the item that was checked.
        if (!opened) {
            bring_target_app_forward((pid_t)pid, appElem, hit);
            usleep(180 * 1000);
            if (!make_target_frontmost((pid_t)pid, appElem)) {
                result = -6;
            } else {
                int ready =
                    spot_ready_for_click(appElem, (pid_t)pid, center, itemURL, allow_risky);
                if (ready == 1 && selectFirst) {
                    // A single click leaves only this item selected. The pause lets the app
                    // finish that click, so the double click is not read as part of it, and
                    // the selection is checked again before anything is opened.
                    if (!post_mouse_click(center, false, 1)) {
                        ready = 0;
                    } else {
                        NSTimeInterval pause =
                            fmin(fmax([NSEvent doubleClickInterval], 0.2), 2.0) + 0.1;
                        [NSThread sleepForTimeInterval:pause];
                        if (!selection_is_only(selContainer, selAttr, selMember)) {
                            ready = 0;
                        } else {
                            ready = spot_ready_for_click(
                                appElem, (pid_t)pid, center, itemURL, allow_risky
                            );
                        }
                    }
                }
                if (ready == 1) {
                    result = post_mouse_click(center, false, 2) ? 2 : 0;
                } else {
                    result = ready;
                }
            }
        }

        if (selContainer) CFRelease(selContainer);
        if (selMember) CFRelease(selMember);
        if (item) CFRelease(item);
        if (hit) CFRelease(hit);
        CFRelease(appElem);
        return result;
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

/// The words of a name for matching: case and accents folded, split at anything that is not a
/// letter or digit ("Visual Studio Code" -> visual, studio, code).
static NSArray<NSString *> *name_words(NSString *text) {
    if (text.length == 0) return @[];
    NSString *folded = [text
        stringByFoldingWithOptions:(NSCaseInsensitiveSearch | NSDiacriticInsensitiveSearch)
                            locale:nil];
    NSCharacterSet *separators = [[NSCharacterSet alphanumericCharacterSet] invertedSet];
    NSMutableArray<NSString *> *words = [NSMutableArray array];
    for (NSString *part in [folded componentsSeparatedByCharactersInSet:separators]) {
        if (part.length > 0) [words addObject:part];
    }
    return words;
}

/// A word of the request matches a word of the app's name when it is the same word, or the same
/// with or without a plural "s" ("note" finds Notes, "messages" Messages): speech-to-text often
/// drops or adds that "s". Short words are not folded this way.
static bool name_word_matches(NSString *wantedWord, NSString *nameWord) {
    if ([wantedWord isEqualToString:nameWord]) return true;
    if (wantedWord.length < 3 || nameWord.length < 3) return false;
    return [[wantedWord stringByAppendingString:@"s"] isEqualToString:nameWord] ||
           [wantedWord isEqualToString:[nameWord stringByAppendingString:@"s"]];
}

/// A partial match must contain every word of the request as a whole word, in any order, so
/// "code" finds "Visual Studio Code" but "text" no longer finds "TextEdit".
static bool app_name_has_words(NSString *name, NSArray<NSString *> *wanted) {
    if (wanted.count == 0 || name.length == 0) return false;
    NSArray<NSString *> *have = name_words(name);
    for (NSString *word in wanted) {
        bool found = false;
        for (NSString *candidate in have) {
            if (name_word_matches(word, candidate)) {
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return true;
}

/// An exact match: the same name ignoring case, or the same words run together, so "text edit"
/// finds TextEdit and "face time" FaceTime. `wantedJoined` is the request's words run together.
static bool app_name_is_exact(NSString *name, NSString *wanted, NSString *wantedJoined) {
    if (name.length == 0) return false;
    if ([name caseInsensitiveCompare:wanted] == NSOrderedSame) return true;
    if (wantedJoined.length == 0) return false;
    return [[name_words(name) componentsJoinedByString:@""] isEqualToString:wantedJoined];
}

/// "Desktop", "my Downloads", "the Documents folder" name folders, not apps. They may still
/// open an app with exactly that name, but never one whose name only contains the word
/// ("Desktop" must not open GitHub Desktop).
static bool request_names_standard_folder(NSArray<NSString *> *words) {
    static NSSet<NSString *> *folders = nil;
    static NSSet<NSString *> *filler = nil;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        folders = [NSSet setWithArray:@[
            @"desktop", @"downloads", @"download", @"documents", @"document", @"home",
            @"pictures", @"picture", @"movies", @"movie", @"music", @"applications",
            @"library", @"public", @"trash",
        ]];
        filler = [NSSet setWithArray:@[@"the", @"my", @"folder"]];
    });
    NSString *core = nil;
    for (NSString *word in words) {
        if ([filler containsObject:word]) continue;
        if (core) return false;
        core = word;
    }
    return core != nil && [folders containsObject:core];
}

/// Opens an installed application by name, or switches to it if it is already running. Only
/// application bundles in the standard application folders are considered; a path is never
/// accepted. On success `*out_name` is the application's name, `*out_pid` its process id and
/// `*out_partial` 1 when the name was not an exact match (the caller says so to the user).
/// On -8, `*out_name` lists the names that matched. Free `*out_name` with macos_ax_free_string.
int macos_open_application(const char *name_utf8, char **out_name, int *out_pid, int *out_partial) {
    @autoreleasepool {
        if (out_name) *out_name = NULL;
        if (out_pid) *out_pid = 0;
        if (out_partial) *out_partial = 0;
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

        // Partial matches are by whole words, and never for a standard folder's name.
        NSArray<NSString *> *wantedWords = name_words(wanted);
        NSString *wantedJoined = [wantedWords componentsJoinedByString:@""];
        bool allowPartial = wantedWords.count > 0 && !request_names_standard_folder(wantedWords);

        pid_t selfPid = getpid();
        NSRunningApplication *runningExact = nil;
        NSMutableArray<NSRunningApplication *> *runningPartial = [NSMutableArray array];
        for (NSRunningApplication *app in [[NSWorkspace sharedWorkspace] runningApplications]) {
            if (app.processIdentifier == selfPid) continue;
            if (app.activationPolicy != NSApplicationActivationPolicyRegular) continue;
            NSString *name = app.localizedName;
            if (name.length == 0) continue;
            if (app_name_is_exact(name, wanted, wantedJoined)) {
                runningExact = app;
                break;
            }
            if (allowPartial && app_name_has_words(name, wantedWords)) {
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
                    if (app_name_is_exact(name, wanted, wantedJoined)) {
                        installedExact = url;
                        break;
                    }
                    if (allowPartial && app_name_has_words(name, wantedWords)) {
                        [installedPartial addObject:url];
                    }
                }
                if (installedExact) break;
            }
        }

        NSRunningApplication *toActivate = runningExact;
        NSURL *toLaunch = installedExact;
        bool partial = false;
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
            partial = true;
        }

        if (toActivate) {
            [toActivate unhide];
            [toActivate activateWithOptions:0];
            if (out_name) *out_name = copy_c_string(toActivate.localizedName);
            if (out_pid) *out_pid = (int)toActivate.processIdentifier;
            if (out_partial) *out_partial = partial ? 1 : 0;
            return 1;
        }
        if (!toLaunch) return 0;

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
        if (out_partial) *out_partial = partial ? 1 : 0;
        return 1;
    }
}
