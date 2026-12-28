use base64::Engine as _;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Monitor};

const MAX_CAPTURE_DIM: u32 = 1280;
const CAPTURE_JPEG_QUALITY: f64 = 0.82;

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct MonitorLogicalBounds {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
    pub scale_factor: f64,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ScreenPermissions {
    pub screen_recording: bool,
    pub accessibility: bool,
    pub platform: String,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ScreenCapturePayload {
    pub image_data_url: String,
    pub image_width: u32,
    pub image_height: u32,
    pub monitor: MonitorLogicalBounds,
    pub frontmost_app: String,
    pub ocr_text: Option<String>,
    pub captured_at_ms: i64,
}

#[derive(Clone, Debug)]
struct ResolvedMonitor {
    phys_x: i32,
    phys_y: i32,
    phys_width: u32,
    phys_height: u32,
    logical: MonitorLogicalBounds,
}

struct RawScreenCapture {
    jpeg_bytes: Vec<u8>,
    width: u32,
    height: u32,
    frontmost_app: String,
}

/// Uses the same active-monitor cursor lookup as `quick-bar` in `lib.rs`.
pub fn find_active_monitor(app: &AppHandle) -> Option<Monitor> {
    let cursor = app.cursor_position().ok();
    let monitors = app.available_monitors().unwrap_or_default();

    cursor
        .and_then(|pos| {
            monitors.iter().find(|m| {
                let mp = m.position();
                let ms = m.size();
                let x = pos.x;
                let y = pos.y;
                x >= mp.x as f64
                    && x < (mp.x + ms.width as i32) as f64
                    && y >= mp.y as f64
                    && y < (mp.y + ms.height as i32) as f64
            })
        })
        .cloned()
        .or_else(|| app.primary_monitor().ok().flatten())
        .or_else(|| monitors.into_iter().next())
}

#[derive(Clone, Debug)]
pub(crate) struct ResolvedMonitor {
    pub phys_x: i32,
    pub phys_y: i32,
    pub phys_width: u32,
    pub phys_height: u32,
    pub logical: MonitorLogicalBounds,
}

pub(crate) struct RawScreenCapture {
    pub jpeg_bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub frontmost_app: String,
}

fn resolve_active_monitor_bounds(app: &AppHandle) -> Result<ResolvedMonitor, String> {
    let mon = find_active_monitor(app)
        .ok_or_else(|| "Could not detect an active display monitor.".to_string())?;

    let mp = mon.position();
    let ms = mon.size();
    let raw_scale = mon.scale_factor();
    let scale = if raw_scale.is_finite() && raw_scale > 0.0 {
        raw_scale
    } else {
        1.0
    };

    let logical = MonitorLogicalBounds {
        x: (mp.x as f64) / scale,
        y: (mp.y as f64) / scale,
        width: (ms.width as f64) / scale,
        height: (ms.height as f64) / scale,
        scale_factor: scale,
    };

    Ok(ResolvedMonitor {
        phys_x: mp.x,
        phys_y: mp.y,
        phys_width: ms.width.max(1),
        phys_height: ms.height.max(1),
        logical,
    })
}

pub(crate) fn capture_monitor_raw(target: &ResolvedMonitor) -> Result<RawScreenCapture, String> {
    platform_capture_monitor(target)
}

// ---------------- TAURI COMMANDS ----------------

#[tauri::command]
pub async fn check_screen_permissions(prompt: Option<bool>) -> Result<ScreenPermissions, String> {
    let prompt_if_needed = prompt.unwrap_or(false);
    tokio::task::spawn_blocking(move || platform_check_permissions(prompt_if_needed))
        .await
        .map_err(|e| format!("Permission check task failed: {e}"))
}

#[tauri::command]
pub async fn open_screen_permission_settings(permission: Option<String>) -> Result<(), String> {
    tokio::task::spawn_blocking(move || platform_open_permission_settings(permission.as_deref()))
        .await
        .map_err(|e| format!("Failed opening permission settings: {e}"))?
}

#[tauri::command]
pub async fn capture_active_screen(
    app: AppHandle,
    include_ocr: Option<bool>,
) -> Result<ScreenCapturePayload, String> {
    let target = resolve_active_monitor_bounds(&app)?;
    let should_run_ocr = include_ocr.unwrap_or(true);

    let target_for_capture = target.clone();
    let (raw, ocr_text) = tokio::task::spawn_blocking(move || -> Result<(RawScreenCapture, Option<String>), String> {
        let captured = platform_capture_monitor(&target_for_capture)?;
        let extracted_ocr = if should_run_ocr {
            crate::ocr::ocr_image_bytes_to_markdown(&captured.jpeg_bytes)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
        } else {
            None
        };
        Ok((captured, extracted_ocr))
    })
    .await
    .map_err(|e| format!("Screen capture worker failed: {e}"))??;

    let b64 = base64::engine::general_purpose::STANDARD.encode(&raw.jpeg_bytes);
    let image_data_url = format!("data:image/jpeg;base64,{b64}");

    Ok(ScreenCapturePayload {
        image_data_url,
        image_width: raw.width,
        image_height: raw.height,
        monitor: target.logical,
        frontmost_app: raw.frontmost_app,
        ocr_text,
        captured_at_ms: Utc::now().timestamp_millis(),
    })
}

// ---------------- PLATFORM BACKEND: macOS ----------------

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::{
        RawScreenCapture, ResolvedMonitor, ScreenPermissions, CAPTURE_JPEG_QUALITY, MAX_CAPTURE_DIM,
    };
    use std::ffi::{CStr, CString};
    use std::os::raw::c_char;

    extern "C" {
        fn macos_check_screen_permissions(
            prompt_if_needed: bool,
            out_screen_recording: *mut bool,
            out_accessibility: *mut bool,
        );
        fn macos_open_permission_settings(kind_utf8: *const c_char) -> bool;
        fn macos_capture_screen_jpeg(
            logical_center_x: f64,
            logical_center_y: f64,
            max_dim: u32,
            jpeg_quality: f64,
            out_jpeg_len: *mut usize,
            out_width: *mut u32,
            out_height: *mut u32,
            out_frontmost_app: *mut *mut c_char,
            out_error: *mut *mut c_char,
        ) -> *mut u8;
        fn macos_screen_free_bytes(ptr: *mut u8);
        fn macos_screen_free_string(ptr: *mut c_char);
    }

    unsafe fn take_c_string(ptr: *mut c_char) -> Option<String> {
        if ptr.is_null() {
            return None;
        }
        let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        macos_screen_free_string(ptr);
        Some(s)
    }

    pub fn check_permissions(prompt_if_needed: bool) -> ScreenPermissions {
        let mut screen_ok = false;
        let mut ax_ok = false;
        unsafe {
            macos_check_screen_permissions(prompt_if_needed, &mut screen_ok, &mut ax_ok);
        }
        ScreenPermissions {
            screen_recording: screen_ok,
            accessibility: ax_ok,
            platform: "macos".into(),
        }
    }

    pub fn open_settings(kind: Option<&str>) -> Result<(), String> {
        let c_kind = CString::new(kind.unwrap_or("screen_recording"))
            .unwrap_or_else(|_| CString::new("screen_recording").unwrap());
        let ok = unsafe { macos_open_permission_settings(c_kind.as_ptr()) };
        if ok {
            Ok(())
        } else {
            Err("Could not open macOS System Settings.".into())
        }
    }

    pub fn capture_monitor(target: &ResolvedMonitor) -> Result<RawScreenCapture, String> {
        let center_x = target.logical.x + target.logical.width * 0.5;
        let center_y = target.logical.y + target.logical.height * 0.5;

        let mut jpeg_len: usize = 0;
        let mut width: u32 = 0;
        let mut height: u32 = 0;
        let mut app_ptr: *mut c_char = std::ptr::null_mut();
        let mut err_ptr: *mut c_char = std::ptr::null_mut();

        let buf_ptr = unsafe {
            macos_capture_screen_jpeg(
                center_x,
                center_y,
                MAX_CAPTURE_DIM,
                CAPTURE_JPEG_QUALITY,
                &mut jpeg_len,
                &mut width,
                &mut height,
                &mut app_ptr,
                &mut err_ptr,
            )
        };

        let frontmost_app = unsafe { take_c_string(app_ptr) }
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| "Desktop".into());
        let err_msg = unsafe { take_c_string(err_ptr) };

        if buf_ptr.is_null() || jpeg_len == 0 {
            if !buf_ptr.is_null() {
                unsafe { macos_screen_free_bytes(buf_ptr) };
            }
            return Err(err_msg.unwrap_or_else(|| "Failed capturing active macOS screen.".into()));
        }

        let jpeg_bytes = unsafe {
            let slice = std::slice::from_raw_parts(buf_ptr, jpeg_len);
            let copied = slice.to_vec();
            macos_screen_free_bytes(buf_ptr);
            copied
        };

        Ok(RawScreenCapture {
            jpeg_bytes,
            width,
            height,
            frontmost_app,
        })
    }
}

#[cfg(target_os = "macos")]
fn platform_check_permissions(prompt_if_needed: bool) -> ScreenPermissions {
    macos_impl::check_permissions(prompt_if_needed)
}

#[cfg(target_os = "macos")]
fn platform_open_permission_settings(kind: Option<&str>) -> Result<(), String> {
    macos_impl::open_settings(kind)
}

#[cfg(target_os = "macos")]
fn platform_capture_monitor(target: &ResolvedMonitor) -> Result<RawScreenCapture, String> {
    macos_impl::capture_monitor(target)
}

// ---------------- PLATFORM BACKEND: Windows ----------------

#[cfg(target_os = "windows")]
mod win_impl {
    use super::{RawScreenCapture, ResolvedMonitor, ScreenPermissions, MAX_CAPTURE_DIM};
    use std::ffi::c_void;
    use std::path::Path;
    use std::time::Duration;
    use windows::core::{BOOL, PWSTR};
    use windows::Graphics::Imaging::{BitmapDecoder, BitmapEncoder};
    use windows::Storage::Streams::{DataReader, DataWriter, InMemoryRandomAccessStream};
    use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, RECT};
    use windows::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleDC, CreateDIBSection, DeleteDC, DeleteObject, GetDC, ReleaseDC,
        SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, DIB_RGB_COLORS, HGDIOBJ, SRCCOPY,
    };
    use windows::Win32::System::Threading::{
        GetCurrentProcessId, OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_FORMAT,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetForegroundWindow, GetWindowDisplayAffinity, GetWindowLongW, GetWindowRect,
        GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindowVisible,
        SetWindowDisplayAffinity, GWL_EXSTYLE, WDA_EXCLUDEFROMCAPTURE, WINDOW_DISPLAY_AFFINITY,
        WS_EX_TOOLWINDOW,
    };

    struct WindowScanContext {
        self_pid: u32,
        mon_left: i32,
        mon_top: i32,
        mon_right: i32,
        mon_bottom: i32,
        own_visible_hwnds: Vec<HWND>,
        front_on_monitor: Option<String>,
        front_any_monitor: Option<String>,
    }

    struct AffinityRestoreGuard {
        restores: Vec<(HWND, u32)>,
    }

    impl Drop for AffinityRestoreGuard {
        fn drop(&mut self) {
            for &(hwnd, orig) in &self.restores {
                unsafe {
                    let _ = SetWindowDisplayAffinity(hwnd, WINDOW_DISPLAY_AFFINITY(orig));
                }
            }
        }
    }

    pub fn check_permissions(_prompt_if_needed: bool) -> ScreenPermissions {
        ScreenPermissions {
            screen_recording: true,
            accessibility: true,
            platform: "windows".into(),
        }
    }

    pub fn open_settings(_kind: Option<&str>) -> Result<(), String> {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", "ms-settings:privacy"])
            .spawn();
        Ok(())
    }

    fn process_display_name(pid: u32, hwnd: HWND) -> Option<String> {
        unsafe {
            if let Ok(handle) = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, false, pid) {
                let mut buf = [0u16; 512];
                let mut len = buf.len() as u32;
                let ok = QueryFullProcessImageNameW(
                    handle,
                    PROCESS_NAME_FORMAT(0),
                    PWSTR(buf.as_mut_ptr()),
                    &mut len,
                )
                .is_ok();
                let _ = CloseHandle(handle);

                if ok && len > 0 {
                    let full_path = String::from_utf16_lossy(&buf[..len as usize]);
                    if let Some(stem) = Path::new(&full_path).file_stem().and_then(|s| s.to_str()) {
                        let lower = stem.to_ascii_lowercase();
                        if lower != "applicationframehost" {
                            let mut chars = stem.chars();
                            let formatted = match chars.next() {
                                Some(first) => {
                                    first.to_uppercase().collect::<String>() + chars.as_str()
                                }
                                None => stem.to_string(),
                            };
                            return Some(formatted);
                        }
                    }
                }
            }

            let title_len = GetWindowTextLengthW(hwnd);
            if title_len > 0 {
                let mut title_buf = vec![0u16; (title_len as usize) + 1];
                let copied = GetWindowTextW(hwnd, &mut title_buf);
                if copied > 0 {
                    let title = String::from_utf16_lossy(&title_buf[..copied as usize])
                        .trim()
                        .to_string();
                    if !title.is_empty() && title != "Program Manager" {
                        return Some(title);
                    }
                }
            }
        }
        None
    }

    unsafe extern "system" fn enum_windows_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = &mut *(lparam.0 as *mut WindowScanContext);
        if !IsWindowVisible(hwnd).as_bool() {
            return BOOL::from(true);
        }

        let mut pid: u32 = 0;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        if pid == 0 {
            return BOOL::from(true);
        }

        if pid == ctx.self_pid {
            ctx.own_visible_hwnds.push(hwnd);
            return BOOL::from(true);
        }

        if IsIconic(hwnd).as_bool() {
            return BOOL::from(true);
        }

        let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
        if (ex_style & WS_EX_TOOLWINDOW.0) != 0 || GetWindowTextLengthW(hwnd) <= 0 {
            return BOOL::from(true);
        }

        let mut rect = RECT::default();
        if GetWindowRect(hwnd, &mut rect).is_err() {
            return BOOL::from(true);
        }
        let w = rect.right - rect.left;
        let h = rect.bottom - rect.top;
        if w < 40 || h < 40 {
            return BOOL::from(true);
        }

        let mut title_probe = [0u16; 64];
        let tlen = GetWindowTextW(hwnd, &mut title_probe);
        if tlen > 0 {
            let t = String::from_utf16_lossy(&title_probe[..tlen as usize]);
            if t == "Program Manager" || t == "Windows Input Experience" {
                return BOOL::from(true);
            }
        }

        if ctx.front_on_monitor.is_none() || ctx.front_any_monitor.is_none() {
            if let Some(app_name) = process_display_name(pid, hwnd) {
                if ctx.front_any_monitor.is_none() {
                    ctx.front_any_monitor = Some(app_name.clone());
                }
                let intersects = rect.left < ctx.mon_right
                    && rect.right > ctx.mon_left
                    && rect.top < ctx.mon_bottom
                    && rect.bottom > ctx.mon_top;
                if intersects && ctx.front_on_monitor.is_none() {
                    ctx.front_on_monitor = Some(app_name);
                }
            }
        }

        BOOL::from(true)
    }

    pub fn capture_monitor(target: &ResolvedMonitor) -> Result<RawScreenCapture, String> {
        let self_pid = unsafe { GetCurrentProcessId() };
        let src_w = target.phys_width.max(1);
        let src_h = target.phys_height.max(1);

        let mut scan = WindowScanContext {
            self_pid,
            mon_left: target.phys_x,
            mon_top: target.phys_y,
            mon_right: target.phys_x + (src_w as i32),
            mon_bottom: target.phys_y + (src_h as i32),
            own_visible_hwnds: Vec::new(),
            front_on_monitor: None,
            front_any_monitor: None,
        };

        unsafe {
            let _ = EnumWindows(
                Some(enum_windows_proc),
                LPARAM(&mut scan as *mut WindowScanContext as isize),
            );
        }

        let frontmost_app = scan
            .front_on_monitor
            .or_else(|| {
                unsafe {
                    let fg = GetForegroundWindow();
                    if !fg.is_invalid() {
                        let mut fg_pid = 0u32;
                        GetWindowThreadProcessId(fg, Some(&mut fg_pid));
                        if fg_pid != 0 && fg_pid != self_pid {
                            return process_display_name(fg_pid, fg);
                        }
                    }
                }
                None
            })
            .or(scan.front_any_monitor)
            .unwrap_or_else(|| "Desktop".into());

        // Exclude our own visible windows (`main`, `quick-bar`) from DWM screen capture
        let mut affinity_guard = AffinityRestoreGuard {
            restores: Vec::new(),
        };
        for hwnd in &scan.own_visible_hwnds {
            unsafe {
                let mut orig: u32 = 0;
                let _ = GetWindowDisplayAffinity(*hwnd, &mut orig);
                if orig != WDA_EXCLUDEFROMCAPTURE.0
                    && SetWindowDisplayAffinity(*hwnd, WDA_EXCLUDEFROMCAPTURE).is_ok()
                {
                    affinity_guard.restores.push((*hwnd, orig));
                }
            }
        }
        if !affinity_guard.restores.is_empty() {
            std::thread::sleep(Duration::from_millis(35));
        }

        let raw_bgra = unsafe {
            let screen_dc = GetDC(None);
            if screen_dc.is_invalid() {
                return Err("Could not acquire Windows desktop device context.".into());
            }

            let mem_dc = CreateCompatibleDC(Some(screen_dc));
            if mem_dc.is_invalid() {
                let _ = ReleaseDC(None, screen_dc);
                return Err("Could not create compatible GDI device context.".into());
            }

            let bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: src_w as i32,
                    biHeight: -(src_h as i32), // Top-down BGRA layout
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB.0,
                    ..Default::default()
                },
                ..Default::default()
            };

            let mut bits_ptr: *mut c_void = std::ptr::null_mut();
            let dib = match CreateDIBSection(
                Some(mem_dc),
                &bmi,
                DIB_RGB_COLORS,
                &mut bits_ptr,
                None,
                0,
            ) {
                Ok(b) if !b.is_invalid() && !bits_ptr.is_null() => b,
                _ => {
                    let _ = DeleteDC(mem_dc);
                    let _ = ReleaseDC(None, screen_dc);
                    return Err("Failed allocating DIB buffer for screen capture.".into());
                }
            };

            let old_obj = SelectObject(mem_dc, HGDIOBJ::from(dib));
            let blt_res = BitBlt(
                mem_dc,
                0,
                0,
                src_w as i32,
                src_h as i32,
                Some(screen_dc),
                target.phys_x,
                target.phys_y,
                SRCCOPY,
            );

            let byte_len = (src_w as usize) * (src_h as usize) * 4;
            let copied = if blt_res.is_ok() {
                Some(std::slice::from_raw_parts(bits_ptr as *const u8, byte_len).to_vec())
            } else {
                None
            };

            let _ = SelectObject(mem_dc, old_obj);
            let _ = DeleteObject(HGDIOBJ::from(dib));
            let _ = DeleteDC(mem_dc);
            let _ = ReleaseDC(None, screen_dc);

            copied.ok_or_else(|| "Windows BitBlt screen capture failed.".to_string())?
        };

        // Restore window display affinity immediately after BitBlt completes
        drop(affinity_guard);

        let (scaled_bgra, dst_w, dst_h) =
            downscale_bgra_box(&raw_bgra, src_w, src_h, MAX_CAPTURE_DIM);
        let bmp_bytes = build_top_down_bmp(&scaled_bgra, dst_w, dst_h);
        let jpeg_bytes = transcode_bmp_to_jpeg(&bmp_bytes)?;

        Ok(RawScreenCapture {
            jpeg_bytes,
            width: dst_w,
            height: dst_h,
            frontmost_app,
        })
    }

    fn downscale_bgra_box(
        src: &[u8],
        src_w: u32,
        src_h: u32,
        max_dim: u32,
    ) -> (Vec<u8>, u32, u32) {
        let longest = src_w.max(src_h);
        if longest <= max_dim {
            let mut opaque = src.to_vec();
            for px in opaque.chunks_exact_mut(4) {
                px[3] = 255;
            }
            return (opaque, src_w, src_h);
        }

        let scale = (max_dim as f64) / (longest as f64);
        let dst_w = ((src_w as f64) * scale).round().max(1.0) as u32;
        let dst_h = ((src_h as f64) * scale).round().max(1.0) as u32;
        let mut dst = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];

        for dy in 0..dst_h {
            let y0 = ((dy as u64 * src_h as u64) / dst_h as u64) as u32;
            let y1 = (((dy + 1) as u64 * src_h as u64) / dst_h as u64)
                .max((y0 + 1) as u64)
                .min(src_h as u64) as u32;

            for dx in 0..dst_w {
                let x0 = ((dx as u64 * src_w as u64) / dst_w as u64) as u32;
                let x1 = (((dx + 1) as u64 * src_w as u64) / dst_w as u64)
                    .max((x0 + 1) as u64)
                    .min(src_w as u64) as u32;

                let mut sum_b = 0u32;
                let mut sum_g = 0u32;
                let mut sum_r = 0u32;
                let mut count = 0u32;

                for sy in y0..y1 {
                    let row_offset = (sy as usize) * (src_w as usize) * 4;
                    for sx in x0..x1 {
                        let idx = row_offset + (sx as usize) * 4;
                        sum_b += src[idx] as u32;
                        sum_g += src[idx + 1] as u32;
                        sum_r += src[idx + 2] as u32;
                        count += 1;
                    }
                }

                let out_idx = ((dy as usize) * (dst_w as usize) + (dx as usize)) * 4;
                dst[out_idx] = (sum_b / count.max(1)) as u8;
                dst[out_idx + 1] = (sum_g / count.max(1)) as u8;
                dst[out_idx + 2] = (sum_r / count.max(1)) as u8;
                dst[out_idx + 3] = 255;
            }
        }

        (dst, dst_w, dst_h)
    }

    fn build_top_down_bmp(bgra: &[u8], width: u32, height: u32) -> Vec<u8> {
        let header_size = 54usize;
        let file_size = (header_size + bgra.len()) as u32;
        let mut bmp = Vec::with_capacity(file_size as usize);

        // BITMAPFILEHEADER (14 bytes)
        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&file_size.to_le_bytes());
        bmp.extend_from_slice(&0u16.to_le_bytes());
        bmp.extend_from_slice(&0u16.to_le_bytes());
        bmp.extend_from_slice(&(header_size as u32).to_le_bytes());

        // BITMAPINFOHEADER (40 bytes)
        bmp.extend_from_slice(&40u32.to_le_bytes());
        bmp.extend_from_slice(&(width as i32).to_le_bytes());
        bmp.extend_from_slice(&(-(height as i32)).to_le_bytes());
        bmp.extend_from_slice(&1u16.to_le_bytes());
        bmp.extend_from_slice(&32u16.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&(bgra.len() as u32).to_le_bytes());
        bmp.extend_from_slice(&2835i32.to_le_bytes());
        bmp.extend_from_slice(&2835i32.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());
        bmp.extend_from_slice(&0u32.to_le_bytes());

        bmp.extend_from_slice(bgra);
        bmp
    }

    fn transcode_bmp_to_jpeg(bmp_bytes: &[u8]) -> Result<Vec<u8>, String> {
        let in_stream = InMemoryRandomAccessStream::new().map_err(|e| e.to_string())?;
        let writer = DataWriter::CreateDataWriter(&in_stream).map_err(|e| e.to_string())?;
        writer.WriteBytes(bmp_bytes).map_err(|e| e.to_string())?;
        writer
            .StoreAsync()
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;
        writer
            .FlushAsync()
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;
        let _ = writer.DetachStream();
        in_stream.Seek(0).map_err(|e| e.to_string())?;

        let decoder = BitmapDecoder::CreateAsync(&in_stream)
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;
        let bitmap = decoder
            .GetSoftwareBitmapAsync()
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;

        let out_stream = InMemoryRandomAccessStream::new().map_err(|e| e.to_string())?;
        let jpeg_id = BitmapEncoder::JpegEncoderId().map_err(|e| e.to_string())?;
        let encoder = BitmapEncoder::CreateAsync(jpeg_id, &out_stream)
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;
        encoder
            .SetSoftwareBitmap(&bitmap)
            .map_err(|e| e.to_string())?;
        encoder
            .FlushAsync()
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;

        out_stream.Seek(0).map_err(|e| e.to_string())?;
        let size = out_stream.Size().map_err(|e| e.to_string())? as u32;
        let reader = DataReader::CreateDataReader(&out_stream).map_err(|e| e.to_string())?;
        reader
            .LoadAsync(size)
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;
        let mut jpeg_buf = vec![0u8; size as usize];
        reader.ReadBytes(&mut jpeg_buf).map_err(|e| e.to_string())?;
        Ok(jpeg_buf)
    }
}

#[cfg(target_os = "windows")]
fn platform_check_permissions(prompt_if_needed: bool) -> ScreenPermissions {
    win_impl::check_permissions(prompt_if_needed)
}

#[cfg(target_os = "windows")]
fn platform_open_permission_settings(kind: Option<&str>) -> Result<(), String> {
    win_impl::open_settings(kind)
}

#[cfg(target_os = "windows")]
fn platform_capture_monitor(target: &ResolvedMonitor) -> Result<RawScreenCapture, String> {
    win_impl::capture_monitor(target)
}

// ---------------- PLATFORM FALLBACK: Linux ----------------

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn platform_check_permissions(_prompt_if_needed: bool) -> ScreenPermissions {
    ScreenPermissions {
        screen_recording: false,
        accessibility: false,
        platform: std::env::consts::OS.into(),
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn platform_open_permission_settings(_kind: Option<&str>) -> Result<(), String> {
    Err("Native screen permission settings are supported on macOS and Windows.".into())
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn platform_capture_monitor(_target: &ResolvedMonitor) -> Result<RawScreenCapture, String> {
    Err("Native active-monitor screen capture is supported on macOS and Windows.".into())
}
