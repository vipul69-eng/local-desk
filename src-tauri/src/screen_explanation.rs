use crate::accessibility::{self, UiElement};
use tauri::AppHandle;

const MAX_LISTED_CONTROLS: usize = 50;

pub async fn inspect_controls(app: &AppHandle) -> Result<String, String> {
    let target = crate::screen::resolve_active_monitor_bounds(app)?;
    let ui = tokio::task::spawn_blocking(move || {
        accessibility::inspect_monitor_blocking(&target, false)
    })
    .await
    .map_err(|error| format!("Screen control inspection worker failed: {error}"))??;

    Ok(format_controls(&ui.elements, ui.accessibility_trusted))
}

fn format_controls(elements: &[UiElement], accessibility_trusted: bool) -> String {
    let mut controls: Vec<&UiElement> = elements
        .iter()
        .filter(|element| element.role != "text" && !element.label.trim().is_empty())
        .collect();
    controls.sort_by(|a, b| {
        accessibility::listing_relevance(b)
            .partial_cmp(&accessibility::listing_relevance(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.id.cmp(&b.id))
    });
    let omitted = controls.len().saturating_sub(MAX_LISTED_CONTROLS);
    controls.truncate(MAX_LISTED_CONTROLS);
    controls.sort_by_key(|element| element.id);

    let mut result = String::from(
        "VISIBLE CONTROLS (read-only reference for explaining the screen; never interact with them):",
    );
    if !accessibility_trusted {
        result.push_str(
            "\nAccessibility details may be incomplete. Use the screenshot and OCR as the source of truth.",
        );
    }
    if controls.is_empty() {
        result.push_str("\nNo accessible controls were detected; use the screenshot and OCR.");
        return result;
    }

    for element in controls {
        let label = element
            .label
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .replace('"', "'")
            .chars()
            .take(100)
            .collect::<String>();
        let x = element.norm_bounds.x + element.norm_bounds.width / 2.0;
        let y = element.norm_bounds.y + element.norm_bounds.height / 2.0;
        let horizontal = if x < 0.34 {
            "left"
        } else if x > 0.66 {
            "right"
        } else {
            "center"
        };
        let vertical = if y < 0.34 {
            "top"
        } else if y > 0.66 {
            "bottom"
        } else {
            "middle"
        };
        result.push_str(&format!(
            "\n- {} \"{}\" ({vertical} {horizontal})",
            element.role, label
        ));
    }
    if omitted > 0 {
        result.push_str(&format!("\n- {omitted} additional controls omitted."));
    }
    result
}

#[cfg(test)]
mod tests {
    use super::format_controls;
    use crate::accessibility::{LogicalRect, NormalizedRect, UiElement};

    fn control(id: usize, role: &str, label: &str, x: f32, y: f32) -> UiElement {
        UiElement {
            id,
            role: role.to_string(),
            label: label.to_string(),
            bounds: LogicalRect {
                x: 0.0,
                y: 0.0,
                width: 10.0,
                height: 10.0,
            },
            norm_bounds: NormalizedRect {
                x,
                y,
                width: 0.1,
                height: 0.1,
            },
            source: "ax".to_string(),
            focused: false,
            is_secure: false,
        }
    }

    #[test]
    fn lists_controls_as_read_only_guidance_with_positions() {
        let result = format_controls(
            &[
                control(1, "button", "Export", 0.8, 0.0),
                control(2, "text", "Page heading", 0.4, 0.4),
            ],
            true,
        );

        assert!(result.contains("read-only reference"));
        assert!(result.contains("button \"Export\" (top right)"));
        assert!(!result.contains("Page heading"));
    }
}
