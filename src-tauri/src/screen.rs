use base64::Engine as _;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Monitor};

const MAX_CAPTURE_DIM: u32 = 1280;
#[allow(dead_code)]
const MAX_OCR_CAPTURE_DIM: u32 = 2200;
#[allow(dead_code)]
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
    pub window_title: Option<String>,
    pub ocr_text: Option<String>,
    pub captured_at_ms: i64,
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
    #[allow(dead_code)]
    pub phys_x: i32,
    #[allow(dead_code)]
    pub phys_y: i32,
    #[allow(dead_code)]
    pub phys_width: u32,
    #[allow(dead_code)]
    pub phys_height: u32,
    pub logical: MonitorLogicalBounds,
}

pub(crate) struct RawScreenCapture {
    pub jpeg_bytes: Vec<u8>,
    pub ocr_jpeg_bytes: Option<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub frontmost_app: String,
    pub window_title: Option<String>,
    pub monitor_bounds: Option<MonitorLogicalBounds>,
}

pub(crate) fn resolve_active_monitor_bounds(app: &AppHandle) -> Result<ResolvedMonitor, String> {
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
    platform_capture_monitor(target, false)
}

/// Same capture, plus the full-resolution copy used for reading small on-screen text.
pub(crate) fn capture_monitor_for_text(
    target: &ResolvedMonitor,
) -> Result<RawScreenCapture, String> {
    platform_capture_monitor(target, true)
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
    let (raw, ocr_text) = tokio::task::spawn_blocking(
        move || -> Result<(RawScreenCapture, Option<String>), String> {
            let captured = platform_capture_monitor(&target_for_capture, should_run_ocr)?;
            let extracted_ocr = if should_run_ocr {
                let ocr_source = captured
                    .ocr_jpeg_bytes
                    .as_deref()
                    .unwrap_or(&captured.jpeg_bytes);
                crate::ocr::ocr_image_bytes_to_markdown(ocr_source)
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            } else {
                None
            };
            Ok((captured, extracted_ocr))
        },
    )
    .await
    .map_err(|e| format!("Screen capture worker failed: {e}"))??;

    let b64 = base64::engine::general_purpose::STANDARD.encode(&raw.jpeg_bytes);
    let image_data_url = format!("data:image/jpeg;base64,{b64}");
    let resolved_monitor = raw.monitor_bounds.unwrap_or(target.logical);

    Ok(ScreenCapturePayload {
        image_data_url,
        image_width: raw.width,
        image_height: raw.height,
        monitor: resolved_monitor,
        frontmost_app: raw.frontmost_app,
        window_title: raw.window_title,
        ocr_text,
        captured_at_ms: Utc::now().timestamp_millis(),
    })
}

// ---------------- SET-OF-MARK (SoM) VISUAL TAGGING ----------------

const SOM_JPEG_QUALITY: u8 = 84;

#[derive(Clone, Debug)]
pub struct SetOfMarkAnnotated {
    pub jpeg_bytes: Vec<u8>,
    pub image_data_url: String,
    pub image_width: u32,
    pub image_height: u32,
    pub compact_index: String,
    pub tagged_count: usize,
}

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct SetOfMarkCapturePayload {
    pub image_data_url: String,
    pub image_width: u32,
    pub image_height: u32,
    pub compact_index: String,
    pub tagged_count: usize,
    pub ui: crate::accessibility::UiInspectionResult,
    pub captured_at_ms: i64,
}

/// Formats `[12] button "Export" | [14] input "Filename"` for Set-of-Mark prompts. Lines of text
/// read from the screen follow in their own "TEXT ON SCREEN (not controls)" section.
pub fn format_som_compact_index(elements: &[crate::accessibility::UiElement]) -> String {
    crate::accessibility::format_elements_compact_index(elements)
}

/// Draws subtle role-coded bounding outlines and high-contrast numbered badges (`1`, `2`, `3`...)
/// onto a captured monitor image, returning a max-1280px JPEG and compact element text index.
pub fn tag_image_with_set_of_mark(
    image_bytes: &[u8],
    monitor: &MonitorLogicalBounds,
    elements: &[crate::accessibility::UiElement],
) -> Result<SetOfMarkAnnotated, String> {
    use image::codecs::jpeg::JpegEncoder;
    use image::imageops::FilterType;
    use image::{DynamicImage, RgbaImage};

    let decoded = image::load_from_memory(image_bytes)
        .map_err(|e| format!("Failed decoding screen image for Set-of-Mark: {e}"))?;

    let resized = if decoded.width().max(decoded.height()) > MAX_CAPTURE_DIM {
        decoded.resize(MAX_CAPTURE_DIM, MAX_CAPTURE_DIM, FilterType::Triangle)
    } else {
        decoded
    };

    let mut canvas: RgbaImage = resized.to_rgba8();
    let img_w = canvas.width().max(1);
    let img_h = canvas.height().max(1);

    let mon_w = monitor.width.max(1.0);
    let mon_h = monitor.height.max(1.0);
    let font_scale: i32 = if img_w.min(img_h) < 420 { 1 } else { 2 };

    let mut resolved_boxes: Vec<(&crate::accessibility::UiElement, i32, i32, i32, i32)> =
        Vec::with_capacity(elements.len());

    for el in elements {
        let (nx, ny, nw, nh) = if el.bounds.width > 0.0 && el.bounds.height > 0.0 {
            let rx = ((el.bounds.x - monitor.x) / mon_w).clamp(0.0, 1.0);
            let ry = ((el.bounds.y - monitor.y) / mon_h).clamp(0.0, 1.0);
            let rw = (el.bounds.width / mon_w).clamp(0.0, 1.0 - rx);
            let rh = (el.bounds.height / mon_h).clamp(0.0, 1.0 - ry);
            (rx, ry, rw, rh)
        } else {
            (
                (el.norm_bounds.x as f64).clamp(0.0, 1.0),
                (el.norm_bounds.y as f64).clamp(0.0, 1.0),
                (el.norm_bounds.width as f64).clamp(0.0, 1.0),
                (el.norm_bounds.height as f64).clamp(0.0, 1.0),
            )
        };

        let x0 = ((nx * (img_w as f64)).round() as i32).clamp(0, (img_w as i32) - 1);
        let y0 = ((ny * (img_h as f64)).round() as i32).clamp(0, (img_h as i32) - 1);
        let x1 = (((nx + nw) * (img_w as f64)).round() as i32).clamp(0, (img_w as i32) - 1);
        let y1 = (((ny + nh) * (img_h as f64)).round() as i32).clamp(0, (img_h as i32) - 1);

        if x1 - x0 >= 3 && y1 - y0 >= 3 {
            resolved_boxes.push((el, x0, y0, x1, y1));
        }
    }

    for &(el, x0, y0, x1, y1) in &resolved_boxes {
        let accent = role_accent_rgb(&el.role, el.is_secure);
        draw_rect_outline_alpha(
            &mut canvas,
            (x0 - 1).max(0),
            (y0 - 1).max(0),
            (x1 + 1).min((img_w as i32) - 1),
            (y1 + 1).min((img_h as i32) - 1),
            1,
            [255, 255, 255],
            0.28,
        );
        draw_rect_outline_alpha(&mut canvas, x0, y0, x1, y1, 2, accent, 0.58);
    }

    let mut placed_badges: Vec<(i32, i32, i32, i32)> = Vec::with_capacity(resolved_boxes.len());
    for &(el, x0, y0, x1, y1) in &resolved_boxes {
        let text = el.id.to_string();
        let (bw, bh) = measure_badge(&text, font_scale);
        let (bx, by) = choose_badge_position(
            x0,
            y0,
            x1,
            y1,
            bw,
            bh,
            img_w as i32,
            img_h as i32,
            &placed_badges,
        );
        let accent = role_accent_rgb(&el.role, el.is_secure);
        draw_number_badge(&mut canvas, bx, by, bw, bh, &text, font_scale, accent);
        placed_badges.push((bx, by, bx + bw, by + bh));
    }

    let tagged_count = resolved_boxes.len();
    let rgb_image = DynamicImage::ImageRgba8(canvas).into_rgb8();
    let mut jpeg_bytes = Vec::with_capacity(140 * 1024);
    let mut encoder = JpegEncoder::new_with_quality(&mut jpeg_bytes, SOM_JPEG_QUALITY);
    encoder
        .encode_image(&rgb_image)
        .map_err(|e| format!("Failed encoding Set-of-Mark JPEG: {e}"))?;

    let b64 = base64::engine::general_purpose::STANDARD.encode(&jpeg_bytes);
    let image_data_url = format!("data:image/jpeg;base64,{b64}");
    let compact_index = format_som_compact_index(elements);

    Ok(SetOfMarkAnnotated {
        jpeg_bytes,
        image_data_url,
        image_width: img_w,
        image_height: img_h,
        compact_index,
        tagged_count,
    })
}

pub async fn capture_active_screen_with_som(
    app: &AppHandle,
) -> Result<SetOfMarkCapturePayload, String> {
    let target = resolve_active_monitor_bounds(app)?;
    tokio::task::spawn_blocking(move || {
        let raw = platform_capture_monitor(&target, false)?;
        let ui = crate::accessibility::inspect_monitor_with_capture(&target, Some(&raw))?;
        let annotated = tag_image_with_set_of_mark(&raw.jpeg_bytes, &ui.monitor, &ui.elements)?;

        Ok(SetOfMarkCapturePayload {
            image_data_url: annotated.image_data_url,
            image_width: annotated.image_width,
            image_height: annotated.image_height,
            compact_index: annotated.compact_index,
            tagged_count: annotated.tagged_count,
            ui,
            captured_at_ms: Utc::now().timestamp_millis(),
        })
    })
    .await
    .map_err(|e| format!("Set-of-Mark capture worker failed: {e}"))?
}

#[tauri::command]
pub async fn capture_set_of_mark(app: AppHandle) -> Result<SetOfMarkCapturePayload, String> {
    capture_active_screen_with_som(&app).await
}

fn role_accent_rgb(role: &str, is_secure: bool) -> [u8; 3] {
    if is_secure || role == "password_input" {
        return [245, 158, 11];
    }
    match role {
        "input" | "dropdown" => [14, 165, 233],
        "tab" | "menu_item" => [16, 185, 129],
        "checkbox" | "radio" => [139, 92, 246],
        _ => [239, 68, 68],
    }
}

#[inline]
fn blend_pixel(canvas: &mut image::RgbaImage, x: i32, y: i32, rgb: [u8; 3], alpha: f32) {
    if x < 0 || y < 0 || x >= (canvas.width() as i32) || y >= (canvas.height() as i32) {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    let px = canvas.get_pixel_mut(x as u32, y as u32);
    px[0] = ((rgb[0] as f32) * a + (px[0] as f32) * inv).round() as u8;
    px[1] = ((rgb[1] as f32) * a + (px[1] as f32) * inv).round() as u8;
    px[2] = ((rgb[2] as f32) * a + (px[2] as f32) * inv).round() as u8;
    px[3] = 255;
}

fn draw_rect_outline_alpha(
    canvas: &mut image::RgbaImage,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    thickness: i32,
    rgb: [u8; 3],
    alpha: f32,
) {
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    for t in 0..thickness {
        let left = x0 + t;
        let top = y0 + t;
        let right = x1 - t;
        let bottom = y1 - t;
        if right <= left || bottom <= top {
            break;
        }
        for x in left..=right {
            blend_pixel(canvas, x, top, rgb, alpha);
            blend_pixel(canvas, x, bottom, rgb, alpha);
        }
        for y in (top + 1)..bottom {
            blend_pixel(canvas, left, y, rgb, alpha);
            blend_pixel(canvas, right, y, rgb, alpha);
        }
    }
}

fn digit_glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [
            0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110,
        ],
        '1' => [
            0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110,
        ],
        '2' => [
            0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111,
        ],
        '3' => [
            0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110,
        ],
        '4' => [
            0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010,
        ],
        '5' => [
            0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110,
        ],
        '6' => [
            0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110,
        ],
        '7' => [
            0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000,
        ],
        '8' => [
            0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110,
        ],
        '9' => [
            0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100,
        ],
        _ => [0; 7],
    }
}

fn measure_badge(text: &str, scale: i32) -> (i32, i32) {
    let n = text.chars().count().max(1) as i32;
    let glyph_w = 5 * scale;
    let glyph_h = 7 * scale;
    let gap = scale;
    let pad_x = 2 * scale + 2;
    let pad_y = scale + 2;
    let total_w = pad_x * 2 + n * glyph_w + (n - 1) * gap;
    let total_h = pad_y * 2 + glyph_h;
    (total_w, total_h)
}

fn choose_badge_position(
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    bw: i32,
    bh: i32,
    canvas_w: i32,
    canvas_h: i32,
    placed: &[(i32, i32, i32, i32)],
) -> (i32, i32) {
    let max_x = (canvas_w - bw - 1).max(1);
    let max_y = (canvas_h - bh - 1).max(1);
    let box_h = y1 - y0;

    let mut candidates = Vec::with_capacity(7);
    if box_h < bh + 12 && y0 >= bh {
        candidates.push((x0, y0 - bh + 2));
    }
    candidates.push((x0 - 1, y0 - 1));
    candidates.push((x0 + bw + 3, y0 - 1));
    candidates.push((x0 + (bw + 3) * 2, y0 - 1));
    candidates.push((x1 - bw + 1, y0 - 1));
    candidates.push((x0 - 1, y1 - bh + 1));

    let mut best_pos = (x0.clamp(1, max_x), y0.clamp(1, max_y));
    let mut best_overlap = i32::MAX;

    for (cx, cy) in candidates {
        let px = cx.clamp(1, max_x);
        let py = cy.clamp(1, max_y);
        let pr = px + bw;
        let pb = py + bh;

        let mut overlap_area = 0i32;
        for &(ox0, oy0, ox1, oy1) in placed {
            let ix = (pr.min(ox1) - px.max(ox0)).max(0);
            let iy = (pb.min(oy1) - py.max(oy0)).max(0);
            overlap_area += ix * iy;
        }

        if overlap_area == 0 {
            return (px, py);
        }
        if overlap_area < best_overlap {
            best_overlap = overlap_area;
            best_pos = (px, py);
        }
    }

    best_pos
}

fn draw_number_badge(
    canvas: &mut image::RgbaImage,
    bx: i32,
    by: i32,
    bw: i32,
    bh: i32,
    text: &str,
    scale: i32,
    accent: [u8; 3],
) {
    for dy in -1..=bh {
        for dx in -1..=bw {
            if dx == -1 || dx == bw || dy == -1 || dy == bh {
                if (dx == -1 || dx == bw) && (dy == -1 || dy == bh) {
                    continue;
                }
                blend_pixel(canvas, bx + dx, by + dy, [255, 255, 255], 0.92);
            }
        }
    }

    for dy in 0..bh {
        for dx in 0..bw {
            if (dx == 0 || dx == bw - 1) && (dy == 0 || dy == bh - 1) {
                continue;
            }
            let is_rim = dx == 0 || dx == bw - 1 || dy == 0 || dy == bh - 1;
            if is_rim {
                blend_pixel(canvas, bx + dx, by + dy, accent, 0.96);
            } else {
                blend_pixel(canvas, bx + dx, by + dy, [15, 23, 42], 0.95);
            }
        }
    }

    let pad_x = 2 * scale + 2;
    let pad_y = scale + 2;
    let glyph_w = 5 * scale;
    let gap = scale;

    for (idx, ch) in text.chars().enumerate() {
        let rows = digit_glyph_5x7(ch);
        let start_x = bx + pad_x + (idx as i32) * (glyph_w + gap);
        let start_y = by + pad_y;

        for (ry, &mask) in rows.iter().enumerate() {
            for rx in 0..5 {
                if (mask & (1 << (4 - rx))) != 0 {
                    for sy in 0..scale {
                        for sx in 0..scale {
                            blend_pixel(
                                canvas,
                                start_x + rx * scale + sx,
                                start_y + (ry as i32) * scale + sy,
                                [255, 255, 255],
                                1.0,
                            );
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod som_tests {
    use super::*;
    use crate::accessibility::{LogicalRect, NormalizedRect, UiElement};

    #[test]
    fn formats_compact_som_index_and_tags_downscaled_jpeg() {
        let raw_img = image::RgbImage::from_pixel(1600, 1000, image::Rgb([240, 242, 245]));
        let mut src_jpeg = Vec::new();
        image::codecs::jpeg::JpegEncoder::new_with_quality(&mut src_jpeg, 85)
            .encode_image(&raw_img)
            .expect("encode synthetic jpeg");

        let mon = MonitorLogicalBounds {
            x: 0.0,
            y: 0.0,
            width: 1600.0,
            height: 1000.0,
            scale_factor: 2.0,
        };

        let elements = vec![
            UiElement {
                id: 12,
                role: "button".into(),
                label: "Export".into(),
                bounds: LogicalRect {
                    x: 200.0,
                    y: 150.0,
                    width: 120.0,
                    height: 36.0,
                },
                norm_bounds: NormalizedRect {
                    x: 0.125,
                    y: 0.15,
                    width: 0.075,
                    height: 0.036,
                },
                source: "ax".into(),
                focused: false,
                is_secure: false,
            },
            UiElement {
                id: 14,
                role: "input".into(),
                label: "Filename".into(),
                bounds: LogicalRect {
                    x: 202.0,
                    y: 152.0,
                    width: 240.0,
                    height: 36.0,
                },
                norm_bounds: NormalizedRect {
                    x: 0.126,
                    y: 0.152,
                    width: 0.15,
                    height: 0.036,
                },
                source: "ax".into(),
                focused: true,
                is_secure: false,
            },
        ];

        let tagged = tag_image_with_set_of_mark(&src_jpeg, &mon, &elements)
            .expect("Set-of-Mark tagging succeeded");

        assert_eq!(
            tagged.compact_index,
            "[12] button \"Export\" | [14] input \"Filename\""
        );
        assert_eq!(tagged.tagged_count, 2);
        assert_eq!(tagged.image_width, 1280);
        assert_eq!(tagged.image_height, 800);
        assert!(tagged.image_data_url.starts_with("data:image/jpeg;base64,"));
        assert!(!tagged.jpeg_bytes.is_empty());
    }
}

// ---------------- PLATFORM BACKEND: macOS ----------------

#[cfg(target_os = "macos")]
mod macos_impl {
    use super::{
        MonitorLogicalBounds, RawScreenCapture, ResolvedMonitor, ScreenPermissions,
        CAPTURE_JPEG_QUALITY, MAX_CAPTURE_DIM, MAX_OCR_CAPTURE_DIM,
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
            ocr_max_dim: u32,
            jpeg_quality: f64,
            out_jpeg_len: *mut usize,
            out_ocr_jpeg: *mut *mut u8,
            out_ocr_jpeg_len: *mut usize,
            out_width: *mut u32,
            out_height: *mut u32,
            out_mon_x: *mut f64,
            out_mon_y: *mut f64,
            out_mon_w: *mut f64,
            out_mon_h: *mut f64,
            out_mon_scale: *mut f64,
            out_frontmost_app: *mut *mut c_char,
            out_window_title: *mut *mut c_char,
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

    pub fn capture_monitor(
        target: &ResolvedMonitor,
        want_hires_ocr: bool,
    ) -> Result<RawScreenCapture, String> {
        let center_x = target.logical.x + target.logical.width * 0.5;
        let center_y = target.logical.y + target.logical.height * 0.5;
        let ocr_max_dim = if want_hires_ocr {
            MAX_OCR_CAPTURE_DIM
        } else {
            0
        };

        let mut jpeg_len: usize = 0;
        let mut ocr_ptr: *mut u8 = std::ptr::null_mut();
        let mut ocr_len: usize = 0;
        let mut width: u32 = 0;
        let mut height: u32 = 0;
        let mut mon_x: f64 = target.logical.x;
        let mut mon_y: f64 = target.logical.y;
        let mut mon_w: f64 = 0.0;
        let mut mon_h: f64 = 0.0;
        let mut mon_scale: f64 = target.logical.scale_factor;
        let mut app_ptr: *mut c_char = std::ptr::null_mut();
        let mut title_ptr: *mut c_char = std::ptr::null_mut();
        let mut err_ptr: *mut c_char = std::ptr::null_mut();

        let buf_ptr = unsafe {
            macos_capture_screen_jpeg(
                center_x,
                center_y,
                MAX_CAPTURE_DIM,
                ocr_max_dim,
                CAPTURE_JPEG_QUALITY,
                &mut jpeg_len,
                &mut ocr_ptr,
                &mut ocr_len,
                &mut width,
                &mut height,
                &mut mon_x,
                &mut mon_y,
                &mut mon_w,
                &mut mon_h,
                &mut mon_scale,
                &mut app_ptr,
                &mut title_ptr,
                &mut err_ptr,
            )
        };

        let frontmost_app = unsafe { take_c_string(app_ptr) }
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Desktop".into());
        let window_title = unsafe { take_c_string(title_ptr) }
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let err_msg = unsafe { take_c_string(err_ptr) };

        let ocr_jpeg_bytes = if !ocr_ptr.is_null() {
            let copied = if ocr_len > 0 {
                Some(unsafe { std::slice::from_raw_parts(ocr_ptr, ocr_len).to_vec() })
            } else {
                None
            };
            unsafe { macos_screen_free_bytes(ocr_ptr) };
            copied
        } else {
            None
        };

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

        let monitor_bounds = if mon_w > 1.0 && mon_h > 1.0 {
            Some(MonitorLogicalBounds {
                x: mon_x,
                y: mon_y,
                width: mon_w,
                height: mon_h,
                scale_factor: if mon_scale.is_finite() && mon_scale > 0.0 {
                    mon_scale
                } else {
                    target.logical.scale_factor
                },
            })
        } else {
            None
        };

        Ok(RawScreenCapture {
            jpeg_bytes,
            ocr_jpeg_bytes,
            width,
            height,
            frontmost_app,
            window_title,
            monitor_bounds,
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
fn platform_capture_monitor(
    target: &ResolvedMonitor,
    want_hires_ocr: bool,
) -> Result<RawScreenCapture, String> {
    macos_impl::capture_monitor(target, want_hires_ocr)
}

// ---------------- PLATFORM BACKEND: Windows ----------------

#[cfg(target_os = "windows")]
mod win_impl {
    use super::{
        RawScreenCapture, ResolvedMonitor, ScreenPermissions, MAX_CAPTURE_DIM, MAX_OCR_CAPTURE_DIM,
    };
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
        front_on_monitor: Option<(String, Option<String>)>,
        front_any_monitor: Option<(String, Option<String>)>,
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

    fn read_hwnd_title(hwnd: HWND) -> Option<String> {
        unsafe {
            let title_len = GetWindowTextLengthW(hwnd);
            if title_len <= 0 {
                return None;
            }
            let mut title_buf = vec![0u16; (title_len as usize) + 1];
            let copied = GetWindowTextW(hwnd, &mut title_buf);
            if copied <= 0 {
                return None;
            }
            let title = String::from_utf16_lossy(&title_buf[..copied as usize])
                .trim()
                .to_string();
            if title.is_empty()
                || title == "Program Manager"
                || title == "Windows Input Experience"
            {
                None
            } else {
                Some(title)
            }
        }
    }

    fn process_display_name_and_title(pid: u32, hwnd: HWND) -> Option<(String, Option<String>)> {
        let win_title = read_hwnd_title(hwnd);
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
                            return Some((formatted, win_title));
                        }
                    }
                }
            }
        }
        win_title.map(|t| (t.clone(), Some(t)))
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

        if read_hwnd_title(hwnd).is_none() {
            return BOOL::from(true);
        }

        if ctx.front_on_monitor.is_none() || ctx.front_any_monitor.is_none() {
            if let Some(info) = process_display_name_and_title(pid, hwnd) {
                if ctx.front_any_monitor.is_none() {
                    ctx.front_any_monitor = Some(info.clone());
                }
                let intersects = rect.left < ctx.mon_right
                    && rect.right > ctx.mon_left
                    && rect.top < ctx.mon_bottom
                    && rect.bottom > ctx.mon_top;
                if intersects && ctx.front_on_monitor.is_none() {
                    ctx.front_on_monitor = Some(info);
                }
            }
        }

        BOOL::from(true)
    }

    pub fn capture_monitor(
        target: &ResolvedMonitor,
        want_hires_ocr: bool,
    ) -> Result<RawScreenCapture, String> {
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

        let fg_external = unsafe {
            let fg = GetForegroundWindow();
            if !fg.is_invalid() {
                let mut fg_pid = 0u32;
                GetWindowThreadProcessId(fg, Some(&mut fg_pid));
                if fg_pid != 0 && fg_pid != self_pid {
                    process_display_name_and_title(fg_pid, fg)
                } else {
                    None
                }
            } else {
                None
            }
        };

        let (frontmost_app, window_title) = fg_external
            .or(scan.front_on_monitor)
            .or(scan.front_any_monitor)
            .unwrap_or_else(|| ("Desktop".into(), None));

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
                    biHeight: -(src_h as i32),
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

        drop(affinity_guard);

        let ocr_jpeg_bytes = if want_hires_ocr && src_w.max(src_h) > MAX_CAPTURE_DIM {
            let (ocr_bgra, ow, oh) =
                downscale_bgra_box(&raw_bgra, src_w, src_h, MAX_OCR_CAPTURE_DIM);
            let ocr_bmp = build_top_down_bmp(&ocr_bgra, ow, oh);
            transcode_bmp_to_jpeg(&ocr_bmp).ok()
        } else {
            None
        };

        let (scaled_bgra, dst_w, dst_h) =
            downscale_bgra_box(&raw_bgra, src_w, src_h, MAX_CAPTURE_DIM);
        let bmp_bytes = build_top_down_bmp(&scaled_bgra, dst_w, dst_h);
        let jpeg_bytes = transcode_bmp_to_jpeg(&bmp_bytes)?;

        Ok(RawScreenCapture {
            jpeg_bytes,
            ocr_jpeg_bytes,
            width: dst_w,
            height: dst_h,
            frontmost_app,
            window_title,
            monitor_bounds: None,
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

        bmp.extend_from_slice(b"BM");
        bmp.extend_from_slice(&file_size.to_le_bytes());
        bmp.extend_from_slice(&0u16.to_le_bytes());
        bmp.extend_from_slice(&0u16.to_le_bytes());
        bmp.extend_from_slice(&(header_size as u32).to_le_bytes());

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
fn platform_capture_monitor(
    target: &ResolvedMonitor,
    want_hires_ocr: bool,
) -> Result<RawScreenCapture, String> {
    win_impl::capture_monitor(target, want_hires_ocr)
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
fn platform_capture_monitor(
    _target: &ResolvedMonitor,
    _want_hires_ocr: bool,
) -> Result<RawScreenCapture, String> {
    Err("Native active-monitor screen capture is supported on macOS and Windows.".into())
}
