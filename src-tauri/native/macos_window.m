#import <AppKit/AppKit.h>

static void run_on_main_sync(dispatch_block_t block) {
    if ([NSThread isMainThread]) {
        block();
    } else {
        dispatch_sync(dispatch_get_main_queue(), block);
    }
}

void macos_configure_floating_window(void *ns_window_ptr) {
    if (!ns_window_ptr) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        NSWindow *win = (__bridge NSWindow *)ns_window_ptr;
        win.level = NSFloatingWindowLevel;
        win.collectionBehavior =
            NSWindowCollectionBehaviorCanJoinAllSpaces |
            NSWindowCollectionBehaviorStationary;
        win.hidesOnDeactivate = NO;
        win.opaque = NO;
        win.backgroundColor = [NSColor clearColor];
        [win setHasShadow:NO];
    });
}

void macos_show_floating_window(void *ns_window_ptr) {
    if (!ns_window_ptr) return;
    dispatch_async(dispatch_get_main_queue(), ^{
        NSWindow *win = (__bridge NSWindow *)ns_window_ptr;
        win.level = NSFloatingWindowLevel;
        [win orderFrontRegardless];
        [win makeKeyAndOrderFront:nil];
        // Activate without NSApplicationActivateAllWindows so macOS stays on the current Space
        [[NSRunningApplication currentApplication]
            activateWithOptions:NSApplicationActivateIgnoringOtherApps];
    });
}

void macos_configure_overlay_window(void *ns_window_ptr) {
    if (!ns_window_ptr) return;
    run_on_main_sync(^{
        NSWindow *win = (__bridge NSWindow *)ns_window_ptr;
        win.level = NSScreenSaverWindowLevel;
        win.collectionBehavior =
            NSWindowCollectionBehaviorCanJoinAllSpaces |
            NSWindowCollectionBehaviorFullScreenAuxiliary |
            NSWindowCollectionBehaviorStationary |
            NSWindowCollectionBehaviorIgnoresCycle;
        win.hidesOnDeactivate = NO;
        win.ignoresMouseEvents = YES;
        win.opaque = NO;
        win.backgroundColor = [NSColor clearColor];
        [win setHasShadow:NO];
        // Exclude the annotation overlay from OS window captures at the compositor level
        win.sharingType = NSWindowSharingNone;
    });
}

void macos_show_overlay_window(
    void *ns_window_ptr,
    double logical_x,
    double logical_y,
    double logical_w,
    double logical_h
) {
    if (!ns_window_ptr) return;
    run_on_main_sync(^{
        NSWindow *win = (__bridge NSWindow *)ns_window_ptr;
        win.ignoresMouseEvents = YES;
        win.level = NSScreenSaverWindowLevel;
        win.collectionBehavior =
            NSWindowCollectionBehaviorCanJoinAllSpaces |
            NSWindowCollectionBehaviorFullScreenAuxiliary |
            NSWindowCollectionBehaviorStationary |
            NSWindowCollectionBehaviorIgnoresCycle;

        // Convert Quartz top-left logical coordinates to AppKit bottom-left coordinates
        NSScreen *primaryScreen = [[NSScreen screens] firstObject];
        CGFloat primaryHeight = primaryScreen ? primaryScreen.frame.size.height : logical_h;
        CGFloat appkitX = (CGFloat)logical_x;
        CGFloat appkitY = primaryHeight - ((CGFloat)logical_y + (CGFloat)logical_h);
        NSRect targetFrame = NSMakeRect(
            appkitX,
            appkitY,
            fmax(1.0, (CGFloat)logical_w),
            fmax(1.0, (CGFloat)logical_h)
        );

        [win setFrame:targetFrame display:YES];
        // Show above target window / full-screen Space WITHOUT activating Local Desk
        [win orderFrontRegardless];
    });
}

void macos_hide_overlay_window(void *ns_window_ptr) {
    if (!ns_window_ptr) return;
    run_on_main_sync(^{
        NSWindow *win = (__bridge NSWindow *)ns_window_ptr;
        [win orderOut:nil];
    });
}
