#import <AppKit/AppKit.h>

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
