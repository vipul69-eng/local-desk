use serde::Deserialize;

#[derive(Deserialize, Clone, Debug)]
pub struct OcrBox {
    pub text: String,
    /// Normalized top-left coordinates in [0.0, 1.0]
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

#[derive(Clone, Debug)]
struct Cell {
    x_start: f32,
    x_end: f32,
    text: String,
}

#[derive(Clone, Debug)]
struct VisualRow {
    y_top: f32,
    y_bottom: f32,
    cells: Vec<Cell>,
}

// ---------------- PUBLIC CROSS-PLATFORM ENTRY POINTS ----------------

pub fn ocr_image_bytes_to_markdown(bytes: &[u8]) -> Result<String, String> {
    let boxes = ocr_image_bytes_boxes(bytes)?;
    Ok(reconstruct_layout_markdown(boxes))
}

pub fn ocr_image_bytes_to_boxes(bytes: &[u8]) -> Result<Vec<OcrBox>, String> {
    ocr_image_bytes_boxes(bytes)
}

pub fn ocr_pdf_page_to_markdown(pdf_bytes: &[u8], page_index_zero_based: usize) -> Result<String, String> {
    let boxes = ocr_pdf_page_boxes(pdf_bytes, page_index_zero_based)?;
    Ok(reconstruct_layout_markdown(boxes))
}

pub fn pdf_page_count(pdf_bytes: &[u8]) -> usize {
    platform_pdf_page_count(pdf_bytes)
}

pub fn render_pdf_page_jpeg(
    pdf_bytes: &[u8],
    page_index_zero_based: usize,
    max_dim: u32,
) -> Result<Vec<u8>, String> {
    platform_render_pdf_page_jpeg(pdf_bytes, page_index_zero_based, max_dim)
}

// ---------------- SPATIAL LAYOUT & MARKDOWN TABLE RECONSTRUCTOR ----------------

pub fn reconstruct_layout_markdown(mut boxes: Vec<OcrBox>) -> String {
    boxes.retain(|b| !b.text.trim().is_empty());
    if boxes.is_empty() {
        return String::new();
    }

    // 1. Estimate typical line height via median
    let mut heights: Vec<f32> = boxes
        .iter()
        .map(|b| b.h)
        .filter(|&h| h > 0.002 && h < 0.25)
        .collect();
    heights.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_h = if heights.is_empty() {
        0.02
    } else {
        heights[heights.len() / 2].clamp(0.008, 0.06)
    };

    // 2. Sort top-to-bottom by vertical center, then left-to-right
    boxes.sort_by(|a, b| {
        let ca = a.y + a.h * 0.5;
        let cb = b.y + b.h * 0.5;
        ca.partial_cmp(&cb)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal))
    });

    // 3. Group into horizontal visual rows
    let row_tol = median_h * 0.62;
    let mut raw_rows: Vec<(f32, Vec<OcrBox>)> = Vec::new();
    for b in boxes {
        let cy = b.y + b.h * 0.5;
        if let Some((avg_cy, row_items)) = raw_rows.last_mut() {
            if (cy - *avg_cy).abs() <= row_tol {
                let n = row_items.len() as f32;
                *avg_cy = (*avg_cy * n + cy) / (n + 1.0);
                row_items.push(b);
                continue;
            }
        }
        raw_rows.push((cy, vec![b]));
    }

    // 4. Within each row, merge close words into cells; split wide horizontal gaps into separate table cells
    let cell_gap_threshold = (median_h * 1.15).max(0.022);
    let mut rows: Vec<VisualRow> = Vec::with_capacity(raw_rows.len());

    for (_, mut items) in raw_rows {
        items.sort_by(|a, b| a.x.partial_cmp(&b.x).unwrap_or(std::cmp::Ordering::Equal));
        let y_top = items.iter().map(|b| b.y).fold(f32::INFINITY, f32::min);
        let y_bottom = items
            .iter()
            .map(|b| b.y + b.h)
            .fold(f32::NEG_INFINITY, f32::max);

        let mut cells: Vec<Cell> = Vec::new();
        for item in items {
            let text = item.text.trim();
            if text.is_empty() {
                continue;
            }
            let x_end = item.x + item.w;
            if let Some(prev) = cells.last_mut() {
                let gap = item.x - prev.x_end;
                if gap <= cell_gap_threshold {
                    prev.text.push(' ');
                    prev.text.push_str(text);
                    prev.x_end = prev.x_end.max(x_end);
                    continue;
                }
            }
            cells.push(Cell {
                x_start: item.x,
                x_end,
                text: text.to_string(),
            });
        }

        if !cells.is_empty() {
            rows.push(VisualRow {
                y_top,
                y_bottom,
                cells,
            });
        }
    }

    // 5. Emit Markdown: contiguous multi-column blocks become pipe tables; prose stays natural paragraphs
    let mut output_lines: Vec<String> = Vec::new();
    let mut i = 0usize;

    while i < rows.len() {
        if rows[i].cells.len() >= 2 {
            let mut end = i + 1;
            let mut multi_col_rows = 1usize;

            while end < rows.len() {
                let v_gap = rows[end].y_top - rows[end - 1].y_bottom;
                if v_gap > median_h * 3.0 {
                    break;
                }
                if rows[end].cells.len() >= 2 {
                    multi_col_rows += 1;
                    end += 1;
                } else {
                    break;
                }
            }

            if multi_col_rows >= 2 {
                if !output_lines.is_empty() && !output_lines.last().unwrap().is_empty() {
                    output_lines.push(String::new());
                }
                output_lines.extend(render_markdown_table(&rows[i..end]));
                output_lines.push(String::new());
                i = end;
                continue;
            }
        }

        // Regular prose or single key-value line
        if i > 0 && !output_lines.is_empty() && !output_lines.last().unwrap().is_empty() {
            let v_gap = rows[i].y_top - rows[i - 1].y_bottom;
            if v_gap > median_h * 1.15 {
                output_lines.push(String::new());
            }
        }
        let joined = rows[i]
            .cells
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        output_lines.push(joined);
        i += 1;
    }

    output_lines.join("\n").trim().to_string()
}

fn render_markdown_table(block: &[VisualRow]) -> Vec<String> {
    // Cluster all cell X-starts into aligned column anchors (within 4.5% of page width)
    let mut anchors: Vec<f32> = Vec::new();
    let mut all_starts: Vec<f32> = block
        .iter()
        .flat_map(|r| r.cells.iter().map(|c| c.x_start))
        .collect();
    all_starts.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    for x in all_starts {
        if let Some(last) = anchors.last_mut() {
            if (x - *last).abs() <= 0.048 {
                *last = (*last + x) * 0.5;
                continue;
            }
        }
        anchors.push(x);
    }

    // Cells that looked separate can still share one column anchor; that's not a table.
    if anchors.len() < 2 {
        return block
            .iter()
            .map(|r| r.cells.iter().map(|c| c.text.as_str()).collect::<Vec<_>>().join(" "))
            .collect();
    }
    let col_count = anchors.len().min(12);
    let anchors = &anchors[..col_count];

    let mut md_rows: Vec<String> = Vec::with_capacity(block.len() + 1);

    for (row_idx, row) in block.iter().enumerate() {
        let mut grid = vec![String::new(); col_count];
        for cell in &row.cells {
            let mut best_col = 0usize;
            let mut best_dist = f32::INFINITY;
            for (ci, &ax) in anchors.iter().enumerate() {
                let d = (cell.x_start - ax).abs();
                if d < best_dist {
                    best_dist = d;
                    best_col = ci;
                }
            }
            let safe_text = cell.text.replace('|', "\\|");
            if !grid[best_col].is_empty() {
                grid[best_col].push(' ');
            }
            grid[best_col].push_str(&safe_text);
        }

        md_rows.push(format!("| {} |", grid.join(" | ")));
        if row_idx == 0 {
            let sep = vec!["---"; col_count].join(" | ");
            md_rows.push(format!("| {sep} |"));
        }
    }

    md_rows
}

// ---------------- PLATFORM BACKEND: macOS (Apple Vision + CoreGraphics) ----------------

#[cfg(target_os = "macos")]
mod macos_ffi {
    use super::OcrBox;
    use std::ffi::CStr;
    use std::os::raw::c_char;

    extern "C" {
        fn macos_ocr_image_bytes(bytes: *const u8, len: usize) -> *mut c_char;
        fn macos_pdf_page_count(pdf_bytes: *const u8, len: usize) -> usize;
        fn macos_ocr_pdf_page(pdf_bytes: *const u8, len: usize, page_index: usize) -> *mut c_char;
        fn macos_render_pdf_page_jpeg(
            pdf_bytes: *const u8,
            len: usize,
            page_index: usize,
            max_dim: f64,
            out_len: *mut usize,
        ) -> *mut u8;
        fn macos_ocr_free_string(ptr: *mut c_char);
        fn macos_ocr_free_bytes(ptr: *mut u8);
    }

    fn take_json_boxes(ptr: *mut c_char) -> Result<Vec<OcrBox>, String> {
        if ptr.is_null() {
            return Err("macOS Vision OCR returned no result.".into());
        }
        let json_str = unsafe {
            let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
            macos_ocr_free_string(ptr);
            s
        };
        serde_json::from_str::<Vec<OcrBox>>(&json_str)
            .map_err(|e| format!("Failed decoding macOS Vision OCR output: {e}"))
    }

    pub fn ocr_image(bytes: &[u8]) -> Result<Vec<OcrBox>, String> {
        let ptr = unsafe { macos_ocr_image_bytes(bytes.as_ptr(), bytes.len()) };
        take_json_boxes(ptr)
    }

    pub fn ocr_pdf_page(pdf_bytes: &[u8], page_index: usize) -> Result<Vec<OcrBox>, String> {
        let ptr = unsafe { macos_ocr_pdf_page(pdf_bytes.as_ptr(), pdf_bytes.len(), page_index) };
        take_json_boxes(ptr)
    }

    pub fn pdf_page_count(pdf_bytes: &[u8]) -> usize {
        unsafe { macos_pdf_page_count(pdf_bytes.as_ptr(), pdf_bytes.len()) }
    }

    pub fn render_pdf_page_jpeg(
        pdf_bytes: &[u8],
        page_index: usize,
        max_dim: u32,
    ) -> Result<Vec<u8>, String> {
        let mut out_len: usize = 0;
        let ptr = unsafe {
            macos_render_pdf_page_jpeg(
                pdf_bytes.as_ptr(),
                pdf_bytes.len(),
                page_index,
                max_dim as f64,
                &mut out_len,
            )
        };
        if ptr.is_null() || out_len == 0 {
            return Err("Failed rendering PDF page to JPEG on macOS.".into());
        }
        let vec = unsafe {
            let slice = std::slice::from_raw_parts(ptr, out_len);
            let copied = slice.to_vec();
            macos_ocr_free_bytes(ptr);
            copied
        };
        Ok(vec)
    }
}

#[cfg(target_os = "macos")]
fn ocr_image_bytes_boxes(bytes: &[u8]) -> Result<Vec<OcrBox>, String> {
    macos_ffi::ocr_image(bytes)
}

#[cfg(target_os = "macos")]
fn ocr_pdf_page_boxes(pdf_bytes: &[u8], page_index: usize) -> Result<Vec<OcrBox>, String> {
    macos_ffi::ocr_pdf_page(pdf_bytes, page_index)
}

#[cfg(target_os = "macos")]
fn platform_pdf_page_count(pdf_bytes: &[u8]) -> usize {
    macos_ffi::pdf_page_count(pdf_bytes)
}

#[cfg(target_os = "macos")]
fn platform_render_pdf_page_jpeg(
    pdf_bytes: &[u8],
    page_index: usize,
    max_dim: u32,
) -> Result<Vec<u8>, String> {
    macos_ffi::render_pdf_page_jpeg(pdf_bytes, page_index, max_dim)
}

// ---------------- PLATFORM BACKEND: Windows (Windows.Media.Ocr + Windows.Data.Pdf) ----------------

#[cfg(target_os = "windows")]
mod win_ocr {
    use super::OcrBox;
    use windows::Data::Pdf::{PdfDocument, PdfPageRenderOptions};
    use windows::Graphics::Imaging::{BitmapDecoder, BitmapEncoder, BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine;
    use windows::Storage::Streams::{DataReader, DataWriter, InMemoryRandomAccessStream};

    fn bytes_to_stream(bytes: &[u8]) -> Result<InMemoryRandomAccessStream, String> {
        let stream = InMemoryRandomAccessStream::new().map_err(|e| e.to_string())?;
        let writer = DataWriter::CreateDataWriter(&stream).map_err(|e| e.to_string())?;
        writer.WriteBytes(bytes).map_err(|e| e.to_string())?;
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
        stream.Seek(0).map_err(|e| e.to_string())?;
        Ok(stream)
    }

    fn ocr_stream(stream: &InMemoryRandomAccessStream) -> Result<Vec<OcrBox>, String> {
        let decoder = BitmapDecoder::CreateAsync(stream)
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;
        let raw_bitmap = decoder
            .GetSoftwareBitmapAsync()
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;

        let width = raw_bitmap.PixelWidth().map_err(|e| e.to_string())?.max(1) as f32;
        let height = raw_bitmap.PixelHeight().map_err(|e| e.to_string())?.max(1) as f32;

        let bgra = SoftwareBitmap::Convert(&raw_bitmap, BitmapPixelFormat::Bgra8)
            .map_err(|e| e.to_string())?;

        let engine = OcrEngine::TryCreateFromUserProfileLanguages()
            .map_err(|e| format!("Windows OCR language pack unavailable: {e}"))?;

        let result = engine
            .RecognizeAsync(&bgra)
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;

        let mut boxes = Vec::new();
        let lines = result.Lines().map_err(|e| e.to_string())?;
        for line in lines {
            let words = line.Words().map_err(|e| e.to_string())?;
            for word in words {
                let text = word.Text().map_err(|e| e.to_string())?.to_string();
                let r = word.BoundingRect().map_err(|e| e.to_string())?;
                boxes.push(OcrBox {
                    text,
                    x: (r.X / width).clamp(0.0, 1.0),
                    y: (r.Y / height).clamp(0.0, 1.0),
                    w: (r.Width / width).clamp(0.0, 1.0),
                    h: (r.Height / height).clamp(0.0, 1.0),
                });
            }
        }
        Ok(boxes)
    }

    pub fn ocr_image(bytes: &[u8]) -> Result<Vec<OcrBox>, String> {
        let stream = bytes_to_stream(bytes)?;
        ocr_stream(&stream)
    }

    pub fn pdf_page_count(pdf_bytes: &[u8]) -> usize {
        let Ok(stream) = bytes_to_stream(pdf_bytes) else {
            return 0;
        };
        let Ok(op) = PdfDocument::LoadFromStreamAsync(&stream) else {
            return 0;
        };
        let Ok(doc) = op.get() else {
            return 0;
        };
        doc.PageCount().unwrap_or(0) as usize
    }

    fn render_pdf_page_stream(
        pdf_bytes: &[u8],
        page_index: usize,
        target_dpi: f32,
        max_dim: u32,
        as_jpeg: bool,
    ) -> Result<InMemoryRandomAccessStream, String> {
        let stream = bytes_to_stream(pdf_bytes)?;
        let doc = PdfDocument::LoadFromStreamAsync(&stream)
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;

        let page = doc.GetPage(page_index as u32).map_err(|e| e.to_string())?;
        let size = page.Size().map_err(|e| e.to_string())?;

        let mut scale = target_dpi / 96.0;
        let longest = size.Width.max(size.Height) * scale;
        if longest > max_dim as f32 {
            scale = (max_dim as f32) / size.Width.max(size.Height).max(1.0);
        }
        let dest_w = (size.Width * scale).round().max(1.0) as u32;
        let dest_h = (size.Height * scale).round().max(1.0) as u32;

        let opts = PdfPageRenderOptions::new().map_err(|e| e.to_string())?;
        opts.SetDestinationWidth(dest_w).map_err(|e| e.to_string())?;
        opts.SetDestinationHeight(dest_h).map_err(|e| e.to_string())?;
        if as_jpeg {
            let jpeg_id = BitmapEncoder::JpegEncoderId().map_err(|e| e.to_string())?;
            opts.SetBitmapEncoderId(jpeg_id).map_err(|e| e.to_string())?;
        }

        let out_stream = InMemoryRandomAccessStream::new().map_err(|e| e.to_string())?;
        page.RenderWithOptionsToStreamAsync(&out_stream, &opts)
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;
        out_stream.Seek(0).map_err(|e| e.to_string())?;
        Ok(out_stream)
    }

    pub fn ocr_pdf_page(pdf_bytes: &[u8], page_index: usize) -> Result<Vec<OcrBox>, String> {
        let rendered = render_pdf_page_stream(pdf_bytes, page_index, 200.0, 2200, false)?;
        ocr_stream(&rendered)
    }

    pub fn render_pdf_page_jpeg(
        pdf_bytes: &[u8],
        page_index: usize,
        max_dim: u32,
    ) -> Result<Vec<u8>, String> {
        let rendered = render_pdf_page_stream(pdf_bytes, page_index, 150.0, max_dim, true)?;
        let size = rendered.Size().map_err(|e| e.to_string())? as u32;
        let reader = DataReader::CreateDataReader(&rendered).map_err(|e| e.to_string())?;
        reader
            .LoadAsync(size)
            .map_err(|e| e.to_string())?
            .get()
            .map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; size as usize];
        reader.ReadBytes(&mut buf).map_err(|e| e.to_string())?;
        Ok(buf)
    }
}

#[cfg(target_os = "windows")]
fn ocr_image_bytes_boxes(bytes: &[u8]) -> Result<Vec<OcrBox>, String> {
    win_ocr::ocr_image(bytes)
}

#[cfg(target_os = "windows")]
fn ocr_pdf_page_boxes(pdf_bytes: &[u8], page_index: usize) -> Result<Vec<OcrBox>, String> {
    win_ocr::ocr_pdf_page(pdf_bytes, page_index)
}

#[cfg(target_os = "windows")]
fn platform_pdf_page_count(pdf_bytes: &[u8]) -> usize {
    win_ocr::pdf_page_count(pdf_bytes)
}

#[cfg(target_os = "windows")]
fn platform_render_pdf_page_jpeg(
    pdf_bytes: &[u8],
    page_index: usize,
    max_dim: u32,
) -> Result<Vec<u8>, String> {
    win_ocr::render_pdf_page_jpeg(pdf_bytes, page_index, max_dim)
}

// ---------------- PLATFORM FALLBACK: Linux ----------------

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn ocr_image_bytes_boxes(_bytes: &[u8]) -> Result<Vec<OcrBox>, String> {
    Err("Native OS OCR is built in on macOS and Windows.".into())
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn ocr_pdf_page_boxes(_pdf_bytes: &[u8], _page_index: usize) -> Result<Vec<OcrBox>, String> {
    Err("Native OS PDF OCR is built in on macOS and Windows.".into())
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn platform_pdf_page_count(_pdf_bytes: &[u8]) -> usize {
    0
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn platform_render_pdf_page_jpeg(
    _pdf_bytes: &[u8],
    _page_index: usize,
    _max_dim: u32,
) -> Result<Vec<u8>, String> {
    Err("Native OS PDF page rendering is built in on macOS and Windows.".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn b(text: &str, x: f32, y: f32, w: f32) -> OcrBox {
        OcrBox { text: text.into(), x, y, w, h: 0.02 }
    }

    #[test]
    fn cells_sharing_one_column_anchor_do_not_panic() {
        let boxes = vec![
            b("a", 0.10, 0.10, 0.005),
            b("b", 0.13, 0.10, 0.05),
            b("c", 0.10, 0.125, 0.005),
            b("d", 0.13, 0.125, 0.05),
        ];
        let out = reconstruct_layout_markdown(boxes);
        assert!(out.contains('a') && out.contains('d'));
    }
}
