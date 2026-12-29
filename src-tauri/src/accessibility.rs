use crate::ocr::OcrBox;
use crate::screen::{
    capture_monitor_for_text, capture_monitor_raw, resolve_active_monitor_bounds,
    MonitorLogicalBounds, ResolvedMonitor,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use tauri::AppHandle;

const MAX_INTERACTIVE_ELEMENTS: usize = 75;
/// Element cap when the caller also asked for on-screen text ("show me / click <label>").
/// The app matches labels against the whole list; the assistant's screen tools show the model
/// only the most relevant part of it (see `screen_tools`), so it can be larger.
const MAX_ELEMENTS_WITH_TEXT: usize = 240;
const MIN_AX_ELEMENTS_BEFORE_OCR: usize = 5;
const MAX_LABEL_CHARS: usize = 76;

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct LogicalRect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct NormalizedRect {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct FrontmostAppMetadata {
    pub name: String,
    pub pid: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_title: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_bounds: Option<LogicalRect>,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct UiElement {
    pub id: usize,
    pub role: String,
    pub label: String,
    pub bounds: LogicalRect,
    pub norm_bounds: NormalizedRect,
    /// "ax" | "ocr". Lines read by OCR have role "text" (or "link" for a web address): they are
    /// words on the screen, not controls.
    pub source: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub focused: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_secure: bool,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct UiInspectionResult {
    pub app: FrontmostAppMetadata,
    pub monitor: MonitorLogicalBounds,
    pub elements: Vec<UiElement>,
    pub accessibility_trusted: bool,
    pub used_ocr_fallback: bool,
    pub ax_element_count: usize,
    pub ui_signature: String,
    pub inspected_at_ms: i64,
}

#[derive(Clone, Debug)]
struct RawUiCandidate {
    role: String,
    label: String,
    bounds: LogicalRect,
    depth: usize,
    source: &'static str,
    focused: bool,
    is_secure: bool,
}

/// Outcome of pressing an on-screen element on the user's explicit request.
#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
pub struct ElementActivationResult {
    pub ok: bool,
    /// "accessibility_press" | "mouse_click" | "press_unconfirmed" | "none"
    pub method: String,
    /// Why it failed: "accessibility_permission" | "covered_by_local_desk" |
    /// "covered_by_other_window" | "disabled" | "invalid_target" | "unsupported_platform" |
    /// "not_allowed" | "failed"
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

impl ElementActivationResult {
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn done(method: &str) -> Self {
        Self {
            ok: true,
            method: method.to_string(),
            reason: None,
        }
    }

    fn failed(reason: &str) -> Self {
        Self {
            ok: false,
            method: "none".to_string(),
            reason: Some(reason.to_string()),
        }
    }
}

struct PlatformAxSnapshot {
    accessibility_trusted: bool,
    monitor_logical: MonitorLogicalBounds,
    app: FrontmostAppMetadata,
    candidates: Vec<RawUiCandidate>,
}

// ---------------- TAURI COMMAND & CORE PIPELINE ----------------

/// Lists the controls in the frontmost window. With `include_text`, on-screen text found by OCR
/// is always merged in (not only when Accessibility exposes too little), so anything the user can
/// read can be pointed at by name.
#[tauri::command]
pub async fn inspect_active_ui(
    app: AppHandle,
    include_text: Option<bool>,
) -> Result<UiInspectionResult, String> {
    let target_mon = resolve_active_monitor_bounds(&app)?;
    let include_text = include_text.unwrap_or(false);
    tokio::task::spawn_blocking(move || inspect_monitor_inner(&target_mon, None, include_text))
        .await
        .map_err(|e| format!("UI inspection worker failed: {e}"))?
}

/// Presses the control at `rect` (global logical points, as reported by `inspect_active_ui`) in
/// the app with process id `pid`. This is the path for a click the user asked for directly
/// ("click it", "click Export"). The assistant's own clicks go through `screen_tools`, which
/// applies its own checks before calling `activate_element_blocking`.
#[tauri::command]
pub async fn activate_screen_element(
    window: tauri::WebviewWindow,
    state: tauri::State<'_, crate::AppState>,
    pid: u32,
    rect: LogicalRect,
) -> Result<ElementActivationResult, String> {
    // Enforced here as well as in the UI: only the quick bar may press things, and only while
    // the user has "See screen" switched on.
    let see_screen_on = state
        .quick_bar_see_screen
        .load(std::sync::atomic::Ordering::SeqCst);
    if window.label() != crate::QUICK_BAR_LABEL || !see_screen_on {
        return Ok(ElementActivationResult::failed("not_allowed"));
    }

    let result = tokio::task::spawn_blocking(move || platform_activate_element(pid, rect))
        .await
        .map_err(|e| format!("Element activation worker failed: {e}"))?;
    // Local audit trail. Coordinates only: labels may contain what is on the user's screen.
    eprintln!(
        "[screen-action] activate pid={} at=({:.0},{:.0}) size={:.0}x{:.0} ok={} method={} reason={}",
        pid,
        rect.x,
        rect.y,
        rect.width,
        rect.height,
        result.ok,
        result.method,
        result.reason.as_deref().unwrap_or("-")
    );
    Ok(result)
}

/// Blocking. Lists the controls of the frontmost window on `target_mon`.
pub(crate) fn inspect_monitor_blocking(
    target_mon: &ResolvedMonitor,
    include_text: bool,
) -> Result<UiInspectionResult, String> {
    inspect_monitor_inner(target_mon, None, include_text)
}

/// Blocking. Presses the control at `rect`. The caller decides whether that is allowed.
pub(crate) fn activate_element_blocking(pid: u32, rect: LogicalRect) -> ElementActivationResult {
    platform_activate_element(pid, rect)
}

pub(crate) fn inspect_monitor_with_capture(
    target_mon: &ResolvedMonitor,
    pre_captured: Option<&crate::screen::RawScreenCapture>,
) -> Result<UiInspectionResult, String> {
    inspect_monitor_inner(target_mon, pre_captured, false)
}

fn inspect_monitor_inner(
    target_mon: &ResolvedMonitor,
    pre_captured: Option<&crate::screen::RawScreenCapture>,
    include_text: bool,
) -> Result<UiInspectionResult, String> {
    let snapshot = platform_inspect_active_ui(target_mon)?;
    let monitor = snapshot.monitor_logical;
    let mut app_meta = snapshot.app;

    let ax_filtered = filter_and_dedupe_candidates(
        snapshot.candidates,
        &monitor,
        app_meta.window_bounds.as_ref(),
    );
    let ax_element_count = ax_filtered.len();

    let (final_candidates, used_ocr_fallback) = if include_text
        || ax_element_count < MIN_AX_ELEMENTS_BEFORE_OCR
    {
        match build_ocr_fallback_candidates_from_opt(
            target_mon,
            &monitor,
            app_meta.window_bounds.as_ref(),
            pre_captured,
            include_text,
        ) {
            Ok((ocr_candidates, captured_app_name)) => {
                if (app_meta.name.is_empty() || app_meta.name == "Desktop")
                    && !captured_app_name.is_empty()
                {
                    app_meta.name = captured_app_name;
                }
                if ocr_candidates.is_empty() {
                    (ax_filtered, false)
                } else {
                    let mut combined = ax_filtered;
                    combined.extend(ocr_candidates);
                    let merged = filter_and_dedupe_candidates(
                        combined,
                        &monitor,
                        app_meta.window_bounds.as_ref(),
                    );
                    (merged, true)
                }
            }
            Err(_) => (ax_filtered, false),
        }
    } else {
        (ax_filtered, false)
    };

    let elements = cap_order_and_number_elements(
        final_candidates,
        &monitor,
        app_meta.window_bounds.as_ref(),
        if include_text {
            MAX_ELEMENTS_WITH_TEXT
        } else {
            MAX_INTERACTIVE_ELEMENTS
        },
    );
    let ui_signature = compute_ui_signature(&app_meta, &elements);

    Ok(UiInspectionResult {
        app: app_meta,
        monitor,
        elements,
        accessibility_trusted: snapshot.accessibility_trusted,
        used_ocr_fallback,
        ax_element_count,
        ui_signature,
        inspected_at_ms: Utc::now().timestamp_millis(),
    })
}

/// `[12] button "Export" | [14] input "Filename"`, controls first. Lines of text read from the
/// screen follow in their own section, so a model never mistakes a heading or a sentence for a
/// button: `TEXT ON SCREEN (not controls): [3] text "Welcome back"`.
pub fn format_elements_compact_index(elements: &[UiElement]) -> String {
    let entry = |el: &UiElement| {
        let clean_label = el
            .label
            .replace('"', "'")
            .replace('|', "/")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        format!("[{}] {} \"{}\"", el.id, el.role, clean_label)
    };
    let controls: Vec<String> = elements
        .iter()
        .filter(|el| el.role != "text")
        .map(|el| entry(el))
        .collect();
    let text: Vec<String> = elements
        .iter()
        .filter(|el| el.role == "text")
        .map(|el| entry(el))
        .collect();

    let mut out = controls.join(" | ");
    if !text.is_empty() {
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str("TEXT ON SCREEN (not controls): ");
        out.push_str(&text.join(" | "));
    }
    out
}

/// How useful an element is in a list given to the model, from what it is rather than where it
/// is. Real controls rank above text read from the screen.
pub(crate) fn listing_relevance(el: &UiElement) -> f32 {
    let mut score = role_relevance(&el.role);
    if el.focused {
        score += 35.0;
    }
    if el.source == "ax" {
        score += 10.0;
    }
    let char_len = el.label.chars().count();
    if (2..=48).contains(&char_len) && default_label_for_role(&el.role) != Some(el.label.as_str()) {
        score += 9.0;
    }
    score
}

// ---------------- FILTERING, DEDUPLICATION, RANKING & OCR FALLBACK ----------------

fn sanitize_and_truncate_label(raw: &str, max_chars: usize) -> String {
    let filtered: String = raw
        .chars()
        .filter(|&c| {
            !c.is_control()
                && !matches!(c, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\u{FFFC}')
        })
        .collect();

    let collapsed = filtered.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }

    let mut cut: String = collapsed.chars().take(max_chars).collect();
    if let Some(space_idx) = cut.rfind(' ') {
        if space_idx > max_chars / 2 {
            cut.truncate(space_idx);
        }
    }
    format!("{}…", cut.trim_end())
}

fn default_label_for_role(role: &str) -> Option<&'static str> {
    match role {
        "input" => Some("Text field"),
        "password_input" => Some("Password"),
        "dropdown" => Some("Dropdown"),
        _ => None,
    }
}

fn intersect_rect(a: &LogicalRect, b: &LogicalRect) -> Option<LogicalRect> {
    let left = a.x.max(b.x);
    let top = a.y.max(b.y);
    let right = (a.x + a.width).min(b.x + b.width);
    let bottom = (a.y + a.height).min(b.y + b.height);
    if right > left && bottom > top {
        Some(LogicalRect {
            x: left,
            y: top,
            width: right - left,
            height: bottom - top,
        })
    } else {
        None
    }
}

fn rect_area(r: &LogicalRect) -> f64 {
    r.width.max(0.0) * r.height.max(0.0)
}

fn rect_iou_and_containment(a: &LogicalRect, b: &LogicalRect) -> (f64, f64) {
    let Some(inter) = intersect_rect(a, b) else {
        return (0.0, 0.0);
    };
    let inter_area = rect_area(&inter);
    let area_a = rect_area(a);
    let area_b = rect_area(b);
    let min_area = area_a.min(area_b);
    let union_area = (area_a + area_b - inter_area).max(1e-6);

    let iou = inter_area / union_area;
    let containment = if min_area > 1e-6 {
        inter_area / min_area
    } else {
        0.0
    };
    (iou, containment)
}

fn labels_equivalent(a: &str, b: &str) -> bool {
    let norm = |s: &str| {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect::<String>()
    };
    let na = norm(a);
    let nb = norm(b);
    if na.is_empty() || nb.is_empty() {
        return na == nb;
    }
    na == nb || (na.len() >= 5 && nb.contains(&na)) || (nb.len() >= 5 && na.contains(&nb))
}

fn role_specificity(role: &str) -> i32 {
    match role {
        "password_input" | "input" | "dropdown" | "checkbox" | "radio" => 5,
        // A file or folder item is what a list row in Finder stands for.
        "tab" | "menu_item" | "file" | "folder" => 4,
        "button" | "link" => 3,
        "list_row" => 1,
        "text" => 0,
        _ => 2,
    }
}

/// The part of an element's relevance that comes from its role alone.
fn role_relevance(role: &str) -> f32 {
    match role {
        "input" | "password_input" | "dropdown" | "checkbox" | "radio" => 28.0,
        "tab" | "menu_item" => 24.0,
        "button" => 20.0,
        "file" | "folder" => 18.0,
        "list_row" => 16.0,
        "link" => 15.0,
        "text" => 8.0,
        _ => 14.0,
    }
}

fn candidate_quality(c: &RawUiCandidate) -> i32 {
    let source_bonus = if c.source == "ax" { 20 } else { 0 };
    let focus_bonus = if c.focused { 15 } else { 0 };
    let label_bonus = if !c.label.is_empty()
        && default_label_for_role(&c.role) != Some(c.label.as_str())
    {
        12
    } else {
        0
    };
    source_bonus + focus_bonus + label_bonus + role_specificity(&c.role) * 4 - (c.depth.min(20) as i32)
}

fn filter_and_dedupe_candidates(
    raw: Vec<RawUiCandidate>,
    monitor: &MonitorLogicalBounds,
    _window_bounds: Option<&LogicalRect>,
) -> Vec<RawUiCandidate> {
    let mon_rect = LogicalRect {
        x: monitor.x,
        y: monitor.y,
        width: monitor.width.max(1.0),
        height: monitor.height.max(1.0),
    };
    let mon_area = rect_area(&mon_rect);

    let mut valid: Vec<RawUiCandidate> = Vec::with_capacity(raw.len());
    for mut cand in raw {
        if !cand.bounds.x.is_finite()
            || !cand.bounds.y.is_finite()
            || !cand.bounds.width.is_finite()
            || !cand.bounds.height.is_finite()
        {
            continue;
        }

        let Some(clipped) = intersect_rect(&cand.bounds, &mon_rect) else {
            continue;
        };
        if clipped.width < 6.0 || clipped.height < 6.0 || rect_area(&clipped) < 64.0 {
            continue;
        }
        // Exclude full-screen / full-window background wrapper panes
        if clipped.width > mon_rect.width * 0.94 && clipped.height > mon_rect.height * 0.88 {
            continue;
        }
        if rect_area(&clipped) > mon_area * 0.80 {
            continue;
        }

        let cleaned_label = sanitize_and_truncate_label(&cand.label, MAX_LABEL_CHARS);
        let final_label = if cleaned_label.is_empty() {
            match default_label_for_role(&cand.role) {
                Some(fallback) => fallback.to_string(),
                None => continue,
            }
        } else {
            cleaned_label
        };

        cand.bounds = clipped;
        cand.label = final_label;
        valid.push(cand);
    }

    // Deduplicate overlapping / deeply nested duplicate elements
    let mut kept: Vec<RawUiCandidate> = Vec::with_capacity(valid.len());
    'outer: for cand in valid {
        for existing in &mut kept {
            let (iou, containment) = rect_iou_and_containment(&cand.bounds, &existing.bounds);
            let min_a = rect_area(&cand.bounds).min(rect_area(&existing.bounds));
            let max_a = rect_area(&cand.bounds).max(rect_area(&existing.bounds)).max(1.0);
            let size_ratio = min_a / max_a;

            let is_duplicate = iou >= 0.78
                || (containment >= 0.88
                    && (labels_equivalent(&cand.label, &existing.label) || size_ratio >= 0.58));

            if is_duplicate {
                // Text read from the screen never stands in for a real control: the control
                // knows its role and can be pressed reliably, the line of text cannot.
                let replace = match (cand.source, existing.source) {
                    ("ocr", "ax") => false,
                    ("ax", "ocr") => true,
                    _ => candidate_quality(&cand) > candidate_quality(existing),
                };
                if replace {
                    *existing = cand;
                }
                continue 'outer;
            }
        }
        kept.push(cand);
    }

    kept
}

fn base_relevance_score(
    c: &RawUiCandidate,
    window_bounds: Option<&LogicalRect>,
) -> f32 {
    let mut score = 0.0f32;
    if c.focused {
        score += 35.0;
    }
    if c.source == "ax" {
        score += 10.0;
    }
    score += role_relevance(&c.role);

    let char_len = c.label.chars().count();
    if (2..=48).contains(&char_len) && default_label_for_role(&c.role) != Some(c.label.as_str()) {
        score += 9.0;
    }

    if let Some(wb) = window_bounds {
        if intersect_rect(&c.bounds, wb).is_some() {
            score += 12.0;
        }
    }

    let area = rect_area(&c.bounds);
    if (250.0..=120_000.0).contains(&area) {
        score += 5.0;
    }

    score
}

fn round_1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
}

fn round_4(v: f64) -> f32 {
    ((v * 10_000.0).round() / 10_000.0) as f32
}

fn cap_order_and_number_elements(
    mut candidates: Vec<RawUiCandidate>,
    monitor: &MonitorLogicalBounds,
    window_bounds: Option<&LogicalRect>,
    max_elements: usize,
) -> Vec<UiElement> {
    if candidates.len() > max_elements {
        // Sort initially by base score + top-to-bottom order, then apply diminishing returns
        // after the 20th item of the same role so a 60-item list never starves buttons/inputs.
        candidates.sort_by(|a, b| {
            let sa = base_relevance_score(a, window_bounds);
            let sb = base_relevance_score(b, window_bounds);
            sb.partial_cmp(&sa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| {
                    a.bounds
                        .y
                        .partial_cmp(&b.bounds.y)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        let mut role_counts: HashMap<String, usize> = HashMap::new();
        let mut rescored: Vec<(f32, RawUiCandidate)> = Vec::with_capacity(candidates.len());
        for cand in candidates {
            let count = role_counts.entry(cand.role.clone()).or_insert(0);
            *count += 1;
            let base = base_relevance_score(&cand, window_bounds);
            let repetition_penalty = ((*count).saturating_sub(20) as f32) * 1.75;
            rescored.push((base - repetition_penalty, cand));
        }

        rescored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
        candidates = rescored
            .into_iter()
            .take(max_elements)
            .map(|(_, c)| c)
            .collect();
    }

    // Sort in natural visual reading order (quantizing Y into 18px horizontal bands)
    candidates.sort_by(|a, b| {
        let band_a = ((a.bounds.y - monitor.y) / 18.0).floor() as i64;
        let band_b = ((b.bounds.y - monitor.y) / 18.0).floor() as i64;
        band_a.cmp(&band_b).then_with(|| {
            a.bounds
                .x
                .partial_cmp(&b.bounds.x)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    let mon_w = monitor.width.max(1.0);
    let mon_h = monitor.height.max(1.0);

    candidates
        .into_iter()
        .enumerate()
        .map(|(idx, c)| {
            let nx = ((c.bounds.x - monitor.x) / mon_w).clamp(0.0, 1.0);
            let ny = ((c.bounds.y - monitor.y) / mon_h).clamp(0.0, 1.0);
            let nw = (c.bounds.width / mon_w).clamp(0.0, 1.0 - nx);
            let nh = (c.bounds.height / mon_h).clamp(0.0, 1.0 - ny);

            UiElement {
                id: idx + 1,
                role: c.role,
                label: c.label,
                bounds: LogicalRect {
                    x: round_1(c.bounds.x),
                    y: round_1(c.bounds.y),
                    width: round_1(c.bounds.width),
                    height: round_1(c.bounds.height),
                },
                norm_bounds: NormalizedRect {
                    x: round_4(nx),
                    y: round_4(ny),
                    width: round_4(nw),
                    height: round_4(nh),
                },
                source: c.source.to_string(),
                focused: c.focused,
                is_secure: c.is_secure,
            }
        })
        .collect()
}

fn build_ocr_fallback_candidates_from_opt(
    target_mon: &ResolvedMonitor,
    monitor: &MonitorLogicalBounds,
    window_bounds: Option<&LogicalRect>,
    pre_captured: Option<&crate::screen::RawScreenCapture>,
    prefer_hi_res_text: bool,
) -> Result<(Vec<RawUiCandidate>, String), String> {
    let owned_shot;
    let shot = match pre_captured {
        Some(existing) => existing,
        None => {
            owned_shot = if prefer_hi_res_text {
                capture_monitor_for_text(target_mon)?
            } else {
                capture_monitor_raw(target_mon)?
            };
            &owned_shot
        }
    };

    // The capture picks its display on its own. If it took a different display than the one
    // whose controls were read, its text boxes would be mapped onto the wrong screen: drop them.
    if let Some(shot_monitor) = shot.monitor_bounds.as_ref() {
        if !same_display(shot_monitor, monitor) {
            return Ok((Vec::new(), String::new()));
        }
    }

    // Small UI text reads far more reliably from the full-resolution capture. Boxes are
    // normalised to the image, so either source maps to the same screen coordinates.
    let ocr_source: &[u8] = if prefer_hi_res_text {
        shot.ocr_jpeg_bytes.as_deref().unwrap_or(&shot.jpeg_bytes)
    } else {
        &shot.jpeg_bytes
    };
    let boxes = crate::ocr::ocr_image_bytes_to_boxes(ocr_source)?;
    let grouped = group_ocr_boxes_into_targets(boxes);

    let all_candidates: Vec<RawUiCandidate> = grouped
        .into_iter()
        .map(|b| {
            let lx = monitor.x + (b.x as f64) * monitor.width;
            let ly = monitor.y + (b.y as f64) * monitor.height;
            let lw = (b.w as f64) * monitor.width;
            let lh = (b.h as f64) * monitor.height;
            let trimmed = b.text.trim();
            // A line read from the screen is text, not a control; only a web address is
            // treated as a link.
            let inferred_role = if trimmed.starts_with("http://")
                || trimmed.starts_with("https://")
                || trimmed.starts_with("www.")
            {
                "link"
            } else {
                "text"
            };

            RawUiCandidate {
                role: inferred_role.to_string(),
                label: trimmed.to_string(),
                bounds: LogicalRect {
                    x: lx,
                    y: ly,
                    width: lw,
                    height: lh,
                },
                depth: 1,
                source: "ocr",
                focused: false,
                is_secure: false,
            }
        })
        .collect();

    if let Some(wb) = window_bounds {
        let in_win: Vec<RawUiCandidate> = all_candidates
            .iter()
            .filter(|c| intersect_rect(&c.bounds, wb).is_some())
            .cloned()
            .collect();
        if in_win.len() >= MIN_AX_ELEMENTS_BEFORE_OCR {
            return Ok((in_win, shot.frontmost_app.clone()));
        }
    }

    Ok((all_candidates, shot.frontmost_app.clone()))
}

/// True when two monitor rectangles describe the same display (allowing for rounding).
fn same_display(a: &MonitorLogicalBounds, b: &MonitorLogicalBounds) -> bool {
    const TOLERANCE: f64 = 2.0;
    (a.x - b.x).abs() <= TOLERANCE
        && (a.y - b.y).abs() <= TOLERANCE
        && (a.width - b.width).abs() <= TOLERANCE
        && (a.height - b.height).abs() <= TOLERANCE
}

fn group_ocr_boxes_into_targets(mut boxes: Vec<OcrBox>) -> Vec<OcrBox> {
    boxes.retain(|b| {
        let t = b.text.trim();
        !t.is_empty() && b.w > 0.003 && b.h > 0.003 && t.chars().any(|c| c.is_alphanumeric())
    });
    if boxes.is_empty() {
        return Vec::new();
    }

    let mut heights: Vec<f32> = boxes
        .iter()
        .map(|b| b.h)
        .filter(|&h| h > 0.002 && h < 0.20)
        .collect();
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_h = if heights.is_empty() {
        0.018
    } else {
        heights[heights.len() / 2].clamp(0.008, 0.05)
    };

    boxes.sort_by(|a, b| {
        let ca = a.y + a.h * 0.5;
        let cb = b.y + b.h * 0.5;
        ca.partial_cmp(&cb)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal))
    });

    let row_tol = median_h * 0.58;
    let mut rows: Vec<(f32, Vec<OcrBox>)> = Vec::new();
    for b in boxes {
        let cy = b.y + b.h * 0.5;
        if let Some((avg_cy, items)) = rows.last_mut() {
            if (cy - *avg_cy).abs() <= row_tol {
                let n = items.len() as f32;
                *avg_cy = (*avg_cy * n + cy) / (n + 1.0);
                items.push(b);
                continue;
            }
        }
        rows.push((cy, vec![b]));
    }

    let merge_gap = (median_h * 1.1).max(0.018);
    let mut targets: Vec<OcrBox> = Vec::new();

    for (_, mut items) in rows {
        items.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal));
        let mut cur: Option<OcrBox> = None;

        for item in items {
            let word = item.text.trim();
            if let Some(mut prev) = cur.take() {
                let gap = item.x - (prev.x + prev.w);
                let combined_w = (item.x + item.w).max(prev.x + prev.w) - prev.x;
                let combined_chars = prev.text.chars().count() + 1 + word.chars().count();

                if gap <= merge_gap && combined_w <= 0.42 && combined_chars <= 56 {
                    let right = (prev.x + prev.w).max(item.x + item.w);
                    let bottom = (prev.y + prev.h).max(item.y + item.h);
                    prev.x = prev.x.min(item.x);
                    prev.y = prev.y.min(item.y);
                    prev.w = right - prev.x;
                    prev.h = bottom - prev.y;
                    prev.text.push(' ');
                    prev.text.push_str(word);
                    cur = Some(prev);
                    continue;
                }
                targets.push(prev);
            }
            cur = Some(OcrBox {
                text: word.to_string(),
                ..item
            });
        }

        if let Some(last) = cur {
            targets.push(last);
        }
    }

    targets
        .into_iter()
        .filter(|b| b.text.chars().count() >= 2 || b.w >= 0.012)
        .collect()
}

fn compute_ui_signature(app: &FrontmostAppMetadata, elements: &[UiElement]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(app.name.as_bytes());
    hasher.update(b"|");
    if let Some(ref title) = app.window_title {
        hasher.update(title.as_bytes());
    }
    hasher.update(b"\n");
    for el in elements {
        let qx = (el.norm_bounds.x * 50.0).round() as i32;
        let qy = (el.norm_bounds.y * 50.0).round() as i32;
        hasher.update(format!("{}:{}:{}:{}\n", el.role, el.label, qx, qy).as_bytes());
    }
    let hex = format!("{:x}", hasher.finalize());
    hex[..16].to_string()
}

// ---------------- PLATFORM BACKEND: macOS (`AXUIElement`) ----------------

#[cfg(target_os = "macos")]
mod macos_ax {
    use super::{
        ElementActivationResult, FrontmostAppMetadata, LogicalRect, MonitorLogicalBounds,
        PlatformAxSnapshot, RawUiCandidate, ResolvedMonitor,
    };
    use serde::Deserialize;
    use std::ffi::{CStr, CString};
    use std::os::raw::{c_char, c_int};

    extern "C" {
        fn macos_ax_inspect_active_ui(
            mon_x: f64,
            mon_y: f64,
            mon_w: f64,
            mon_h: f64,
        ) -> *mut c_char;
        fn macos_ax_free_string(ptr: *mut c_char);
        fn macos_ax_activate_element(pid: c_int, x: f64, y: f64, w: f64, h: f64) -> c_int;
        fn macos_ax_type_text(pid: c_int, utf8_text: *const c_char) -> c_int;
        fn macos_ax_press_key(pid: c_int, keycode: c_int, modifiers: c_int, repeat: c_int)
            -> c_int;
        fn macos_ax_scroll(
            pid: c_int,
            x: f64,
            y: f64,
            has_point: c_int,
            pages_down: f64,
            pages_right: f64,
        ) -> c_int;
        fn macos_ax_mouse_click(
            pid: c_int,
            x: f64,
            y: f64,
            w: f64,
            h: f64,
            right_button: c_int,
            click_count: c_int,
        ) -> c_int;
        fn macos_open_application(
            name_utf8: *const c_char,
            out_name: *mut *mut c_char,
            out_pid: *mut c_int,
            out_partial: *mut c_int,
        ) -> c_int;
        fn macos_ax_open_element(
            pid: c_int,
            x: f64,
            y: f64,
            w: f64,
            h: f64,
            allow_risky: c_int,
        ) -> c_int;
    }

    fn input_result(code: c_int) -> Result<(), &'static str> {
        match code {
            1 | 2 => Ok(()),
            -1 => Err("accessibility_permission"),
            -2 => Err("covered_by_local_desk"),
            -3 => Err("invalid_target"),
            -5 => Err("covered_by_other_window"),
            -6 => Err("not_frontmost"),
            -7 => Err("secure_field"),
            _ => Err("failed"),
        }
    }

    pub fn type_text(pid: u32, text: &str) -> Result<(), &'static str> {
        let Ok(pid) = c_int::try_from(pid) else {
            return Err("invalid_target");
        };
        let Ok(c_text) = CString::new(text) else {
            return Err("invalid_target");
        };
        input_result(unsafe { macos_ax_type_text(pid, c_text.as_ptr()) })
    }

    pub fn press_key(pid: u32, keycode: u16, modifiers: u8, repeat: u8) -> Result<(), &'static str> {
        let Ok(pid) = c_int::try_from(pid) else {
            return Err("invalid_target");
        };
        input_result(unsafe {
            macos_ax_press_key(
                pid,
                c_int::from(keycode),
                c_int::from(modifiers),
                c_int::from(repeat),
            )
        })
    }

    pub fn scroll(
        pid: u32,
        at: Option<(f64, f64)>,
        pages_down: f64,
        pages_right: f64,
    ) -> Result<(), &'static str> {
        let Ok(pid) = c_int::try_from(pid) else {
            return Err("invalid_target");
        };
        let (x, y) = at.unwrap_or((0.0, 0.0));
        input_result(unsafe {
            macos_ax_scroll(
                pid,
                x,
                y,
                c_int::from(at.is_some()),
                pages_down,
                pages_right,
            )
        })
    }

    pub fn mouse_click(
        pid: u32,
        rect: LogicalRect,
        right_button: bool,
        click_count: u8,
    ) -> ElementActivationResult {
        let Ok(pid) = c_int::try_from(pid) else {
            return ElementActivationResult::failed("invalid_target");
        };
        let code = unsafe {
            macos_ax_mouse_click(
                pid,
                rect.x,
                rect.y,
                rect.width,
                rect.height,
                c_int::from(right_button),
                c_int::from(click_count),
            )
        };
        match input_result(code) {
            Ok(()) => ElementActivationResult::done("mouse_click"),
            Err(reason) => ElementActivationResult::failed(reason),
        }
    }

    /// Opens the file, folder or item at `rect`. `Ok` says how: "ax_open" or "double_click".
    pub fn open_element(
        pid: u32,
        rect: LogicalRect,
        allow_risky: bool,
    ) -> Result<&'static str, &'static str> {
        let Ok(pid) = c_int::try_from(pid) else {
            return Err("invalid_target");
        };
        let code = unsafe {
            macos_ax_open_element(
                pid,
                rect.x,
                rect.y,
                rect.width,
                rect.height,
                c_int::from(allow_risky),
            )
        };
        match code {
            3 => Ok("ax_open"),
            2 => Ok("double_click"),
            // An application, installer, disk image or script: not opened without the user's yes.
            -9 => Err("needs_confirmation"),
            -1 => Err("accessibility_permission"),
            -2 => Err("covered_by_local_desk"),
            -3 => Err("invalid_target"),
            -4 => Err("disabled"),
            -5 => Err("covered_by_other_window"),
            -6 => Err("not_frontmost"),
            _ => Err("failed"),
        }
    }

    pub fn open_application(name: &str) -> Result<super::OpenedApp, super::OpenAppError> {
        let Ok(c_name) = CString::new(name) else {
            return Err(super::OpenAppError::NotFound);
        };
        let mut out_name: *mut c_char = std::ptr::null_mut();
        let mut out_pid: c_int = 0;
        let mut out_partial: c_int = 0;
        let code = unsafe {
            macos_open_application(c_name.as_ptr(), &mut out_name, &mut out_pid, &mut out_partial)
        };
        let reported = if out_name.is_null() {
            String::new()
        } else {
            unsafe {
                let s = CStr::from_ptr(out_name).to_string_lossy().into_owned();
                macos_ax_free_string(out_name);
                s
            }
        };
        match code {
            1 => Ok(super::OpenedApp {
                name: if reported.is_empty() {
                    name.to_string()
                } else {
                    reported
                },
                pid: u32::try_from(out_pid).unwrap_or(0),
                partial: out_partial != 0,
            }),
            -8 => Err(super::OpenAppError::Ambiguous(reported)),
            _ => Err(super::OpenAppError::NotFound),
        }
    }

    pub fn activate(pid: u32, rect: LogicalRect) -> ElementActivationResult {
        let Ok(pid) = c_int::try_from(pid) else {
            return ElementActivationResult::failed("invalid_target");
        };
        let code =
            unsafe { macos_ax_activate_element(pid, rect.x, rect.y, rect.width, rect.height) };
        match code {
            1 => ElementActivationResult::done("accessibility_press"),
            2 => ElementActivationResult::done("mouse_click"),
            3 => ElementActivationResult::done("press_unconfirmed"),
            -1 => ElementActivationResult::failed("accessibility_permission"),
            -2 => ElementActivationResult::failed("covered_by_local_desk"),
            -3 => ElementActivationResult::failed("invalid_target"),
            -4 => ElementActivationResult::failed("disabled"),
            -5 => ElementActivationResult::failed("covered_by_other_window"),
            _ => ElementActivationResult::failed("failed"),
        }
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct FfiApp {
        name: String,
        pid: u32,
        bundle_id: Option<String>,
        window_title: Option<String>,
        window_bounds: Option<LogicalRect>,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct FfiElem {
        role: String,
        label: String,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        depth: usize,
        focused: bool,
        is_secure: bool,
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "camelCase")]
    struct FfiPayload {
        accessibility_trusted: bool,
        monitor: LogicalRect,
        app: FfiApp,
        elements: Vec<FfiElem>,
    }

    pub fn inspect(target: &ResolvedMonitor) -> Result<PlatformAxSnapshot, String> {
        let ptr = unsafe {
            macos_ax_inspect_active_ui(
                target.logical.x,
                target.logical.y,
                target.logical.width,
                target.logical.height,
            )
        };
        if ptr.is_null() {
            return Err("macOS Accessibility bridge returned null.".into());
        }

        let raw_json = unsafe {
            let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
            macos_ax_free_string(ptr);
            s
        };

        let parsed: FfiPayload = serde_json::from_str(&raw_json)
            .map_err(|e| format!("Failed decoding macOS Accessibility JSON: {e}"))?;

        let monitor_logical = MonitorLogicalBounds {
            x: parsed.monitor.x,
            y: parsed.monitor.y,
            width: parsed.monitor.width.max(1.0),
            height: parsed.monitor.height.max(1.0),
            scale_factor: target.logical.scale_factor,
        };

        let candidates = parsed
            .elements
            .into_iter()
            .map(|e| RawUiCandidate {
                role: e.role,
                label: e.label,
                bounds: LogicalRect {
                    x: e.x,
                    y: e.y,
                    width: e.width,
                    height: e.height,
                },
                depth: e.depth,
                source: "ax",
                focused: e.focused,
                is_secure: e.is_secure,
            })
            .collect();

        Ok(PlatformAxSnapshot {
            accessibility_trusted: parsed.accessibility_trusted,
            monitor_logical,
            app: FrontmostAppMetadata {
                name: parsed.app.name,
                pid: parsed.app.pid,
                bundle_id: parsed.app.bundle_id,
                window_title: parsed.app.window_title,
                window_bounds: parsed.app.window_bounds,
            },
            candidates,
        })
    }
}

#[cfg(target_os = "macos")]
fn platform_inspect_active_ui(target: &ResolvedMonitor) -> Result<PlatformAxSnapshot, String> {
    macos_ax::inspect(target)
}

#[cfg(target_os = "macos")]
fn platform_activate_element(pid: u32, rect: LogicalRect) -> ElementActivationResult {
    macos_ax::activate(pid, rect)
}

/// Clicking is implemented on macOS only; elsewhere the app can still highlight the element.
#[cfg(not(target_os = "macos"))]
fn platform_activate_element(_pid: u32, _rect: LogicalRect) -> ElementActivationResult {
    ElementActivationResult::failed("unsupported_platform")
}

// ---------------- KEYBOARD, SCROLLING, APP SWITCHING (assistant's screen tools) ----------------
//
// All blocking, macOS only for now. The caller (`screen_tools`) decides whether an action is
// allowed; these only carry it out. An `Err` is a short reason code, never screen content.

/// An application that was opened or brought to the front.
pub(crate) struct OpenedApp {
    pub name: String,
    pub pid: u32,
    /// The name asked for was not an exact match; `name` is the closest installed app.
    pub partial: bool,
}

pub(crate) enum OpenAppError {
    NotFound,
    /// Several applications match; the string lists their names.
    Ambiguous(String),
}

/// Types text into whatever `pid` has focused. Refuses password fields ("secure_field").
pub(crate) fn type_text_blocking(pid: u32, text: &str) -> Result<(), &'static str> {
    #[cfg(target_os = "macos")]
    {
        macos_ax::type_text(pid, text)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, text);
        Err("unsupported_platform")
    }
}

/// Presses a key (macOS virtual key code) with modifiers (1 command, 2 shift, 4 option, 8 control).
pub(crate) fn press_key_blocking(
    pid: u32,
    keycode: u16,
    modifiers: u8,
    repeat: u8,
) -> Result<(), &'static str> {
    #[cfg(target_os = "macos")]
    {
        macos_ax::press_key(pid, keycode, modifiers, repeat)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, keycode, modifiers, repeat);
        Err("unsupported_platform")
    }
}

/// Scrolls the window of `pid`, by fractions of its height / width. `at` places the pointer at a
/// point (global logical points) first; without it a free spot in the window is used.
pub(crate) fn scroll_blocking(
    pid: u32,
    at: Option<(f64, f64)>,
    pages_down: f64,
    pages_right: f64,
) -> Result<(), &'static str> {
    #[cfg(target_os = "macos")]
    {
        macos_ax::scroll(pid, at, pages_down, pages_right)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, at, pages_down, pages_right);
        Err("unsupported_platform")
    }
}

/// A double click or a right click at the centre of `rect`, always with the pointer.
pub(crate) fn mouse_click_blocking(
    pid: u32,
    rect: LogicalRect,
    right_button: bool,
    click_count: u8,
) -> ElementActivationResult {
    #[cfg(target_os = "macos")]
    {
        macos_ax::mouse_click(pid, rect, right_button, click_count)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, rect, right_button, click_count);
        ElementActivationResult::failed("unsupported_platform")
    }
}

/// Opens the file, folder or other item shown at `rect` (global logical points) in the app with
/// process id `pid`, the way a double click would. Applications, installers, disk images and
/// scripts are opened only with `allow_risky`; otherwise the reason is "needs_confirmation".
/// `Ok` says how it was opened: "ax_open" or "double_click". The caller decides whether opening
/// is allowed at all.
pub(crate) fn open_element_blocking(
    pid: u32,
    rect: LogicalRect,
    allow_risky: bool,
) -> Result<&'static str, &'static str> {
    #[cfg(target_os = "macos")]
    {
        macos_ax::open_element(pid, rect, allow_risky)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (pid, rect, allow_risky);
        Err("unsupported_platform")
    }
}

/// Opens an installed application by name, or switches to it if it is running.
pub(crate) fn open_application_blocking(name: &str) -> Result<OpenedApp, OpenAppError> {
    #[cfg(target_os = "macos")]
    {
        macos_ax::open_application(name)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = name;
        Err(OpenAppError::NotFound)
    }
}

// ---------------- PLATFORM BACKEND: Windows (`UI Automation`) ----------------

#[cfg(target_os = "windows")]
mod win_ax {
    use super::{
        FrontmostAppMetadata, LogicalRect, PlatformAxSnapshot, RawUiCandidate, ResolvedMonitor,
    };
    use std::collections::VecDeque;
    use std::path::Path;
    use windows::core::{BOOL, PWSTR};
    use windows::Win32::Foundation::{CloseHandle, HWND, LPARAM, RECT};
    use windows::Win32::System::Com::{
        CoCreateInstance, CoInitializeEx, CoUninitialize, CLSCTX_INPROC_SERVER,
        COINIT_MULTITHREADED,
    };
    use windows::Win32::System::Threading::{
        GetCurrentProcessId, OpenProcess, QueryFullProcessImageNameW, PROCESS_NAME_FORMAT,
        PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, IUIAutomationCacheRequest, IUIAutomationElement,
        IUIAutomationTogglePattern, IUIAutomationValuePattern, UIA_BoundingRectanglePropertyId,
        UIA_ButtonControlTypeId, UIA_CheckBoxControlTypeId, UIA_ComboBoxControlTypeId,
        UIA_ControlTypePropertyId, UIA_DataItemControlTypeId, UIA_DocumentControlTypeId,
        UIA_EditControlTypeId, UIA_HasKeyboardFocusPropertyId, UIA_HelpTextPropertyId,
        UIA_HyperlinkControlTypeId, UIA_IsEnabledPropertyId, UIA_IsOffscreenPropertyId,
        UIA_IsPasswordPropertyId, UIA_ListItemControlTypeId, UIA_MenuItemControlTypeId,
        UIA_NamePropertyId, UIA_PaneControlTypeId, UIA_RadioButtonControlTypeId,
        UIA_SliderControlTypeId, UIA_SpinnerControlTypeId, UIA_SplitButtonControlTypeId,
        UIA_TabControlTypeId, UIA_TabItemControlTypeId, UIA_TogglePatternId,
        UIA_TreeItemControlTypeId, UIA_ValuePatternId, UIA_CONTROLTYPE_ID,
    };
    use windows::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetForegroundWindow, GetWindowLongW, GetWindowRect, GetWindowTextLengthW,
        GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindowVisible, GWL_EXSTYLE,
        WS_EX_TOOLWINDOW,
    };

    const MAX_UIA_VISITED: usize = 1600;
    const MAX_UIA_DEPTH: usize = 26;
    const MAX_UIA_SIBLINGS: usize = 120;

    struct ComGuard {
        should_uninit: bool,
    }

    impl ComGuard {
        fn init() -> Self {
            let hr = unsafe { CoInitializeEx(None, COINIT_MULTITHREADED) };
            Self {
                should_uninit: hr.is_ok(),
            }
        }
    }

    impl Drop for ComGuard {
        fn drop(&mut self) {
            if self.should_uninit {
                unsafe {
                    CoUninitialize();
                }
            }
        }
    }

    #[derive(Clone)]
    struct TargetWindowMatch {
        hwnd: HWND,
        pid: u32,
        app_name: String,
        window_title: Option<String>,
        phys_rect: RECT,
    }

    struct WinFindCtx {
        self_pid: u32,
        mon_left: i32,
        mon_top: i32,
        mon_right: i32,
        mon_bottom: i32,
        on_monitor: Option<TargetWindowMatch>,
        any_monitor: Option<TargetWindowMatch>,
    }

    fn window_title_of(hwnd: HWND) -> Option<String> {
        unsafe {
            let len = GetWindowTextLengthW(hwnd);
            if len <= 0 {
                return None;
            }
            let mut buf = vec![0u16; (len as usize) + 1];
            let copied = GetWindowTextW(hwnd, &mut buf);
            if copied <= 0 {
                return None;
            }
            let t = String::from_utf16_lossy(&buf[..copied as usize])
                .trim()
                .to_string();
            if t.is_empty() || t == "Program Manager" || t == "Windows Input Experience" {
                None
            } else {
                Some(t)
            }
        }
    }

    fn process_name_of(pid: u32, fallback_title: Option<&str>) -> String {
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
                    let full = String::from_utf16_lossy(&buf[..len as usize]);
                    if let Some(stem) = Path::new(&full).file_stem().and_then(|s| s.to_str()) {
                        if !stem.eq_ignore_ascii_case("ApplicationFrameHost") {
                            let mut chars = stem.chars();
                            if let Some(first) = chars.next() {
                                return first.to_uppercase().collect::<String>() + chars.as_str();
                            }
                        }
                    }
                }
            }
        }
        fallback_title.unwrap_or("Application").to_string()
    }

    unsafe extern "system" fn enum_top_windows(hwnd: HWND, lparam: LPARAM) -> BOOL {
        let ctx = &mut *(lparam.0 as *mut WinFindCtx);
        if !IsWindowVisible(hwnd).as_bool() || IsIconic(hwnd).as_bool() {
            return BOOL::from(true);
        }

        let mut pid = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut pid));
        if pid == 0 || pid == ctx.self_pid {
            return BOOL::from(true);
        }

        let ex_style = GetWindowLongW(hwnd, GWL_EXSTYLE) as u32;
        if (ex_style & WS_EX_TOOLWINDOW.0) != 0 {
            return BOOL::from(true);
        }

        let Some(title) = window_title_of(hwnd) else {
            return BOOL::from(true);
        };

        let mut rect = RECT::default();
        if GetWindowRect(hwnd, &mut rect).is_err() {
            return BOOL::from(true);
        }
        if (rect.right - rect.left) < 40 || (rect.bottom - rect.top) < 40 {
            return BOOL::from(true);
        }

        let candidate = TargetWindowMatch {
            hwnd,
            pid,
            app_name: process_name_of(pid, Some(&title)),
            window_title: Some(title),
            phys_rect: rect,
        };

        if ctx.any_monitor.is_none() {
            ctx.any_monitor = Some(candidate.clone());
        }

        let intersects = rect.left < ctx.mon_right
            && rect.right > ctx.mon_left
            && rect.top < ctx.mon_bottom
            && rect.bottom > ctx.mon_top;
        if intersects && ctx.on_monitor.is_none() {
            ctx.on_monitor = Some(candidate);
            return BOOL::from(false);
        }

        BOOL::from(true)
    }

    fn intersect_phys_rect(a: RECT, b: RECT) -> Option<RECT> {
        let left = a.left.max(b.left);
        let top = a.top.max(b.top);
        let right = a.right.min(b.right);
        let bottom = a.bottom.min(b.bottom);
        if right > left && bottom > top {
            Some(RECT {
                left,
                top,
                right,
                bottom,
            })
        } else {
            None
        }
    }

    fn phys_to_logical(r: RECT, scale: f64) -> LogicalRect {
        LogicalRect {
            x: (r.left as f64) / scale,
            y: (r.top as f64) / scale,
            width: ((r.right - r.left) as f64) / scale,
            height: ((r.bottom - r.top) as f64) / scale,
        }
    }

    fn map_uia_role(
        ctrl_type: UIA_CONTROLTYPE_ID,
        is_password: bool,
    ) -> (Option<&'static str>, bool) {
        if is_password {
            return (Some("password_input"), true);
        }
        if ctrl_type == UIA_ButtonControlTypeId || ctrl_type == UIA_SplitButtonControlTypeId {
            (Some("button"), true)
        } else if ctrl_type == UIA_HyperlinkControlTypeId {
            (Some("link"), true)
        } else if ctrl_type == UIA_MenuItemControlTypeId {
            (Some("menu_item"), true)
        } else if ctrl_type == UIA_TabItemControlTypeId {
            (Some("tab"), true)
        } else if ctrl_type == UIA_EditControlTypeId
            || ctrl_type == UIA_SliderControlTypeId
            || ctrl_type == UIA_SpinnerControlTypeId
        {
            (Some("input"), true)
        } else if ctrl_type == UIA_CheckBoxControlTypeId {
            (Some("checkbox"), true)
        } else if ctrl_type == UIA_RadioButtonControlTypeId {
            (Some("radio"), true)
        } else if ctrl_type == UIA_ComboBoxControlTypeId {
            (Some("dropdown"), false)
        } else if ctrl_type == UIA_ListItemControlTypeId
            || ctrl_type == UIA_TreeItemControlTypeId
            || ctrl_type == UIA_DataItemControlTypeId
        {
            (Some("list_row"), false)
        } else {
            (None, false)
        }
    }

    pub fn inspect(target: &ResolvedMonitor) -> Result<PlatformAxSnapshot, String> {
        let _com = ComGuard::init();
        let self_pid = unsafe { GetCurrentProcessId() };
        let scale = target.logical.scale_factor.max(0.5);

        let mon_phys = RECT {
            left: target.phys_x,
            top: target.phys_y,
            right: target.phys_x + (target.phys_width as i32),
            bottom: target.phys_y + (target.phys_height as i32),
        };

        let mut find_ctx = WinFindCtx {
            self_pid,
            mon_left: mon_phys.left,
            mon_top: mon_phys.top,
            mon_right: mon_phys.right,
            mon_bottom: mon_phys.bottom,
            on_monitor: None,
            any_monitor: None,
        };

        unsafe {
            let _ = EnumWindows(
                Some(enum_top_windows),
                LPARAM(&mut find_ctx as *mut WinFindCtx as isize),
            );
        }

        let target_win = find_ctx
            .on_monitor
            .or_else(|| {
                unsafe {
                    let fg = GetForegroundWindow();
                    if !fg.is_invalid() {
                        let mut fg_pid = 0u32;
                        GetWindowThreadProcessId(fg, Some(&mut fg_pid));
                        if fg_pid != 0 && fg_pid != self_pid {
                            let mut r = RECT::default();
                            if GetWindowRect(fg, &mut r).is_ok() && (r.right - r.left) >= 40 {
                                let title = window_title_of(fg);
                                return Some(TargetWindowMatch {
                                    hwnd: fg,
                                    pid: fg_pid,
                                    app_name: process_name_of(fg_pid, title.as_deref()),
                                    window_title: title,
                                    phys_rect: r,
                                });
                            }
                        }
                    }
                }
                None
            })
            .or(find_ctx.any_monitor);

        let Some(win_match) = target_win else {
            return Ok(PlatformAxSnapshot {
                accessibility_trusted: true,
                monitor_logical: target.logical.clone(),
                app: FrontmostAppMetadata {
                    name: "Desktop".into(),
                    pid: 0,
                    bundle_id: None,
                    window_title: None,
                    window_bounds: None,
                },
                candidates: Vec::new(),
            });
        };

        let mut candidates = Vec::new();

        unsafe {
            let uia: IUIAutomation =
                CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
                    .map_err(|e| format!("Failed creating Windows CUIAutomation: {e}"))?;

            let cache_req: IUIAutomationCacheRequest = uia
                .CreateCacheRequest()
                .map_err(|e| format!("Failed creating UIA cache request: {e}"))?;
            let _ = cache_req.AddProperty(UIA_ControlTypePropertyId);
            let _ = cache_req.AddProperty(UIA_NamePropertyId);
            let _ = cache_req.AddProperty(UIA_HelpTextPropertyId);
            let _ = cache_req.AddProperty(UIA_IsEnabledPropertyId);
            let _ = cache_req.AddProperty(UIA_IsOffscreenPropertyId);
            let _ = cache_req.AddProperty(UIA_IsPasswordPropertyId);
            let _ = cache_req.AddProperty(UIA_BoundingRectanglePropertyId);
            let _ = cache_req.AddProperty(UIA_HasKeyboardFocusPropertyId);

            let walker = uia
                .ControlViewWalker()
                .map_err(|e| format!("Failed creating UIA ControlViewWalker: {e}"))?;

            if let Ok(root_elem) = uia.ElementFromHandleBuildCache(win_match.hwnd, &cache_req) {
                let initial_clip =
                    intersect_phys_rect(mon_phys, win_match.phys_rect).unwrap_or(mon_phys);

                let mut queue: VecDeque<(IUIAutomationElement, usize, RECT)> = VecDeque::new();
                queue.push_back((root_elem, 0, initial_clip));

                let mut visited = 0usize;
                while let Some((elem, depth, clip)) = queue.pop_front() {
                    if visited >= MAX_UIA_VISITED {
                        break;
                    }
                    visited += 1;

                    let ctrl_type = elem.CachedControlType().unwrap_or(UIA_CONTROLTYPE_ID(0));
                    let enabled = elem.CachedIsEnabled().map(|b| b.as_bool()).unwrap_or(true);
                    let offscreen = elem
                        .CachedIsOffscreen()
                        .map(|b| b.as_bool())
                        .unwrap_or(false);
                    let is_password = elem
                        .CachedIsPassword()
                        .map(|b| b.as_bool())
                        .unwrap_or(false);
                    let focused = elem
                        .CachedHasKeyboardFocus()
                        .map(|b| b.as_bool())
                        .unwrap_or(false);

                    let elem_rect_opt = elem
                        .CachedBoundingRectangle()
                        .ok()
                        .filter(|r| r.right > r.left && r.bottom > r.top);

                    let mut next_clip = clip;
                    if let Some(er) = elem_rect_opt {
                        if ctrl_type == UIA_PaneControlTypeId
                            || ctrl_type == UIA_DocumentControlTypeId
                            || ctrl_type == UIA_TabControlTypeId
                        {
                            if let Some(tightened) = intersect_phys_rect(clip, er) {
                                next_clip = tightened;
                            } else {
                                continue;
                            }
                        }
                    }

                    let (norm_role_opt, is_atomic_leaf) = map_uia_role(ctrl_type, is_password);

                    if let (Some(norm_role), Some(er)) = (norm_role_opt, elem_rect_opt) {
                        if enabled && !offscreen {
                            if let Some(vis_phys) = intersect_phys_rect(clip, er) {
                                let logical_rect = phys_to_logical(vis_phys, scale);
                                if logical_rect.width >= 6.0 && logical_rect.height >= 6.0 {
                                    let name = elem
                                        .CachedName()
                                        .map(|s| s.to_string())
                                        .unwrap_or_default();
                                    let help = elem
                                        .CachedHelpText()
                                        .map(|s| s.to_string())
                                        .unwrap_or_default();

                                    let mut label = if !name.trim().is_empty() {
                                        name.trim().to_string()
                                    } else {
                                        help.trim().to_string()
                                    };

                                    if (norm_role == "input" || norm_role == "dropdown")
                                        && !is_password
                                    {
                                        if let Ok(vp) =
                                            elem.GetCurrentPatternAs::<IUIAutomationValuePattern>(
                                                UIA_ValuePatternId,
                                            )
                                        {
                                            if let Ok(v_bstr) = vp.CurrentValue() {
                                                let v = v_bstr.to_string();
                                                let vt = v.trim();
                                                if !vt.is_empty() && vt != label {
                                                    label = if label.is_empty() {
                                                        vt.to_string()
                                                    } else {
                                                        format!("{label} ({vt})")
                                                    };
                                                }
                                            }
                                        }
                                    } else if norm_role == "checkbox" && !label.is_empty() {
                                        if let Ok(tp) =
                                            elem.GetCurrentPatternAs::<IUIAutomationTogglePattern>(
                                                UIA_TogglePatternId,
                                            )
                                        {
                                            if let Ok(st) = tp.CurrentToggleState() {
                                                if st.0 == 1 {
                                                    label = format!("{label} [checked]");
                                                }
                                            }
                                        }
                                    }

                                    candidates.push(RawUiCandidate {
                                        role: norm_role.to_string(),
                                        label,
                                        bounds: logical_rect,
                                        depth,
                                        source: "ax",
                                        focused,
                                        is_secure: is_password,
                                    });
                                }
                            }
                        }
                    }

                    if is_atomic_leaf || depth >= MAX_UIA_DEPTH {
                        continue;
                    }

                    if let Ok(mut child) = walker.GetFirstChildElementBuildCache(&elem, &cache_req)
                    {
                        let mut count = 0usize;
                        loop {
                            queue.push_back((child.clone(), depth + 1, next_clip));
                            count += 1;
                            if count >= MAX_UIA_SIBLINGS {
                                break;
                            }
                            match walker.GetNextSiblingElementBuildCache(&child, &cache_req) {
                                Ok(next) => child = next,
                                Err(_) => break,
                            }
                        }
                    }
                }
            }
        }

        Ok(PlatformAxSnapshot {
            accessibility_trusted: true,
            monitor_logical: target.logical.clone(),
            app: FrontmostAppMetadata {
                name: win_match.app_name,
                pid: win_match.pid,
                bundle_id: None,
                window_title: win_match.window_title,
                window_bounds: Some(phys_to_logical(win_match.phys_rect, scale)),
            },
            candidates,
        })
    }
}

#[cfg(target_os = "windows")]
fn platform_inspect_active_ui(target: &ResolvedMonitor) -> Result<PlatformAxSnapshot, String> {
    win_ax::inspect(target)
}

// ---------------- PLATFORM FALLBACK: Linux ----------------

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn platform_inspect_active_ui(target: &ResolvedMonitor) -> Result<PlatformAxSnapshot, String> {
    Ok(PlatformAxSnapshot {
        accessibility_trusted: false,
        monitor_logical: target.logical.clone(),
        app: FrontmostAppMetadata {
            name: "Desktop".into(),
            pid: 0,
            bundle_id: None,
            window_title: None,
            window_bounds: None,
        },
        candidates: Vec::new(),
    })
}

// ---------------- UNIT TESTS ----------------

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_monitor() -> MonitorLogicalBounds {
        MonitorLogicalBounds {
            x: 0.0,
            y: 0.0,
            width: 1440.0,
            height: 900.0,
            scale_factor: 2.0,
        }
    }

    #[test]
    fn deduplicates_nested_elements_and_assigns_reading_order_ids() {
        let mon = dummy_monitor();
        let raw = vec![
            // Nested wrapper + inner button with same bounds & label
            RawUiCandidate {
                role: "list_row".into(),
                label: "Appearance".into(),
                bounds: LogicalRect {
                    x: 40.0,
                    y: 120.0,
                    width: 180.0,
                    height: 32.0,
                },
                depth: 4,
                source: "ax",
                focused: false,
                is_secure: false,
            },
            RawUiCandidate {
                role: "button".into(),
                label: "Appearance".into(),
                bounds: LogicalRect {
                    x: 42.0,
                    y: 121.0,
                    width: 176.0,
                    height: 30.0,
                },
                depth: 6,
                source: "ax",
                focused: false,
                is_secure: false,
            },
            // Off-screen element (should be filtered out)
            RawUiCandidate {
                role: "button".into(),
                label: "Offscreen Footer".into(),
                bounds: LogicalRect {
                    x: 100.0,
                    y: 1500.0,
                    width: 120.0,
                    height: 30.0,
                },
                depth: 3,
                source: "ax",
                focused: false,
                is_secure: false,
            },
            // Top toolbar search input (should receive id = 1 in top-to-bottom order)
            RawUiCandidate {
                role: "input".into(),
                label: "".into(),
                bounds: LogicalRect {
                    x: 40.0,
                    y: 48.0,
                    width: 220.0,
                    height: 28.0,
                },
                depth: 3,
                source: "ax",
                focused: true,
                is_secure: false,
            },
        ];

        let deduped = filter_and_dedupe_candidates(raw, &mon, None);
        assert_eq!(deduped.len(), 2);

        let numbered = cap_order_and_number_elements(deduped, &mon, None, 75);
        assert_eq!(numbered.len(), 2);
        assert_eq!(numbered[0].id, 1);
        assert_eq!(numbered[0].role, "input");
        assert_eq!(numbered[0].label, "Text field");
        assert_eq!(numbered[1].id, 2);
        assert_eq!(numbered[1].role, "button");
        assert_eq!(numbered[1].label, "Appearance");
    }

    #[test]
    fn caps_large_element_sets_to_75_preserving_high_value_controls() {
        let mon = dummy_monitor();
        let mut raw = Vec::new();
        for i in 0..100 {
            raw.push(RawUiCandidate {
                role: "list_row".into(),
                label: format!("Row {i}"),
                bounds: LogicalRect {
                    x: 20.0 + ((i % 4) as f64) * 260.0,
                    y: 80.0 + ((i / 4) as f64) * 28.0,
                    width: 240.0,
                    height: 24.0,
                },
                depth: 5,
                source: "ax",
                focused: false,
                is_secure: false,
            });
        }
        raw.push(RawUiCandidate {
            role: "button".into(),
            label: "Export PDF".into(),
            bounds: LogicalRect {
                x: 1200.0,
                y: 820.0,
                width: 120.0,
                height: 32.0,
            },
            depth: 3,
            source: "ax",
            focused: false,
            is_secure: false,
        });

        let deduped = filter_and_dedupe_candidates(raw, &mon, None);
        let numbered = cap_order_and_number_elements(deduped, &mon, None, 75);
        assert_eq!(numbered.len(), 75);
        assert!(numbered.iter().any(|e| e.label == "Export PDF"));
    }

    #[test]
    fn merges_adjacent_ocr_words_into_single_clickable_target() {
        let boxes = vec![
            OcrBox {
                text: "Save".into(),
                x: 0.20,
                y: 0.50,
                w: 0.04,
                h: 0.022,
            },
            OcrBox {
                text: "Changes".into(),
                x: 0.248,
                y: 0.50,
                w: 0.06,
                h: 0.022,
            },
            OcrBox {
                text: "Cancel".into(),
                x: 0.42,
                y: 0.50,
                w: 0.05,
                h: 0.022,
            },
        ];

        let grouped = group_ocr_boxes_into_targets(boxes);
        assert_eq!(grouped.len(), 2);
        assert_eq!(grouped[0].text, "Save Changes");
        assert_eq!(grouped[1].text, "Cancel");
    }

    fn candidate(
        role: &str,
        label: &str,
        bounds: LogicalRect,
        depth: usize,
        source: &'static str,
    ) -> RawUiCandidate {
        RawUiCandidate {
            role: role.into(),
            label: label.into(),
            bounds,
            depth,
            source,
            focused: false,
            is_secure: false,
        }
    }

    #[test]
    fn text_read_from_the_screen_never_replaces_a_real_control() {
        let mon = dummy_monitor();
        let row_bounds = LogicalRect {
            x: 40.0,
            y: 200.0,
            width: 260.0,
            height: 26.0,
        };
        // A deep sidebar row scores low on its own; the OCR line on top of it must not win.
        let ax_row = candidate("list_row", "Shared with me 3 items", row_bounds, 20, "ax");
        let ocr_line = candidate(
            "text",
            "Shared with me",
            LogicalRect {
                x: 48.0,
                y: 203.0,
                width: 230.0,
                height: 20.0,
            },
            1,
            "ocr",
        );
        let kept = filter_and_dedupe_candidates(vec![ax_row.clone(), ocr_line.clone()], &mon, None);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].source, "ax");
        assert_eq!(kept[0].role, "list_row");

        // The same the other way round: a control found after the text replaces it.
        let kept = filter_and_dedupe_candidates(vec![ocr_line, ax_row], &mon, None);
        assert_eq!(kept.len(), 1);
        assert_eq!(kept[0].source, "ax");
    }

    fn ui_element(id: usize, role: &str, label: &str, source: &str) -> UiElement {
        UiElement {
            id,
            role: role.into(),
            label: label.into(),
            bounds: LogicalRect {
                x: 10.0,
                y: 20.0 * id as f64,
                width: 100.0,
                height: 18.0,
            },
            norm_bounds: NormalizedRect {
                x: 0.0,
                y: 0.0,
                width: 0.0,
                height: 0.0,
            },
            source: source.into(),
            focused: false,
            is_secure: false,
        }
    }

    #[test]
    fn screen_text_is_listed_apart_from_the_controls() {
        let elements = vec![
            ui_element(1, "text", "Welcome back", "ocr"),
            ui_element(2, "button", "Export", "ax"),
            ui_element(3, "text", "Say \"hi\" | bye", "ocr"),
            ui_element(4, "link", "https://example.com", "ocr"),
        ];
        assert_eq!(
            format_elements_compact_index(&elements),
            "[2] button \"Export\" | [4] link \"https://example.com\"\nTEXT ON SCREEN (not controls): [1] text \"Welcome back\" | [3] text \"Say 'hi' / bye\""
        );

        let only_controls = vec![ui_element(1, "button", "Export", "ax")];
        assert_eq!(format_elements_compact_index(&only_controls), "[1] button \"Export\"");

        let only_text = vec![ui_element(1, "text", "Hello", "ocr")];
        assert_eq!(
            format_elements_compact_index(&only_text),
            "TEXT ON SCREEN (not controls): [1] text \"Hello\""
        );

        // Controls are worth more in a list than text, and files more than plain rows.
        let file = listing_relevance(&ui_element(1, "file", "report.pdf", "ax"));
        let row = listing_relevance(&ui_element(2, "list_row", "report.pdf", "ax"));
        let text = listing_relevance(&ui_element(3, "text", "report.pdf", "ocr"));
        assert!(file >= row && row > text);
    }

    #[test]
    fn displays_are_compared_with_rounding_slack() {
        let main = dummy_monitor();
        let mut nearly = dummy_monitor();
        nearly.width += 0.5;
        assert!(same_display(&main, &nearly));
        let mut other = dummy_monitor();
        other.x = 1440.0;
        assert!(!same_display(&main, &other));
    }
}
