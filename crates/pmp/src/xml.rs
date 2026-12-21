//! Streaming reader for pmp2sdp's legacy XML schema.
use crate::{require, PolynomialMatrix, PolynomialMatrixProgram, Result};
use quick_xml::{events::Event, Reader};
use std::io::BufRead;

enum Token {
    Open(String),
    Close,
    Text(String),
    Eof,
}
struct Xml<R> {
    reader: Reader<R>,
    buffer: Vec<u8>,
    started: bool,
    declared: bool,
}
impl<R: BufRead> Xml<R> {
    fn new(input: R) -> Self {
        let mut reader = Reader::from_reader(input);
        reader.config_mut().expand_empty_elements = true;
        reader.config_mut().check_comments = true;
        Self {
            reader,
            buffer: Vec::new(),
            started: false,
            declared: false,
        }
    }
    fn next(&mut self) -> Result<Token> {
        loop {
            self.buffer.clear();
            match self.reader.read_event_into(&mut self.buffer)? {
                Event::Start(node) => {
                    self.started = true;
                    // Validate attributes even though this schema does not use them.
                    for attribute in node.attributes() {
                        attribute?.decode_and_unescape_value(self.reader.decoder())?;
                    }
                    return Ok(Token::Open(
                        std::str::from_utf8(node.name().as_ref())?.to_owned(),
                    ));
                }
                Event::End(_) => return Ok(Token::Close),
                Event::Text(text) => {
                    if text.as_ref().iter().all(u8::is_ascii_whitespace) {
                        continue;
                    }
                    return Ok(Token::Text(text.unescape()?.into_owned()));
                }
                Event::CData(text) => return Ok(Token::Text(text.decode()?.into_owned())),
                Event::Decl(_) => {
                    require(!self.started && !self.declared, "misplaced XML declaration")?;
                    self.declared = true;
                }
                Event::Comment(_) | Event::PI(_) => {}
                Event::DocType(_) => return Err("XML document types are not supported".into()),
                Event::Eof => return Ok(Token::Eof),
                Event::Empty(_) => unreachable!("empty elements are expanded"),
            }
        }
    }
    fn child(&mut self) -> Result<Option<String>> {
        loop {
            match self.next()? {
                Token::Open(name) => return Ok(Some(name)),
                Token::Close => return Ok(None),
                Token::Text(text) => require(text.trim().is_empty(), "unexpected XML text")?,
                Token::Eof => return Err("unexpected end of XML".into()),
            }
        }
    }
    /// Read the next child open tag name without allocating if it matches
    /// `expected`, returning `Ok(true)` on matching open tag, `Ok(false)` on
    /// parent close tag, or `Err` on unexpected tag/text/EOF.
    fn child_expect(&mut self, expected: &[u8]) -> Result<bool> {
        loop {
            self.buffer.clear();
            match self.reader.read_event_into(&mut self.buffer)? {
                Event::Start(node) => {
                    self.started = true;
                    for attribute in node.attributes() {
                        attribute?.decode_and_unescape_value(self.reader.decoder())?;
                    }
                    let name = node.name();
                    if name.as_ref() != expected {
                        let got = std::str::from_utf8(name.as_ref()).unwrap_or("?");
                        let exp = std::str::from_utf8(expected).unwrap_or("?");
                        return Err(format!("expected <{exp}>, got <{got}>").into());
                    }
                    return Ok(true);
                }
                Event::End(_) => return Ok(false),
                Event::Text(text) => {
                    require(
                        text.as_ref().iter().all(u8::is_ascii_whitespace),
                        "unexpected XML text",
                    )?;
                }
                Event::Decl(_) => {
                    require(!self.started && !self.declared, "misplaced XML declaration")?;
                    self.declared = true;
                }
                Event::Comment(_) | Event::PI(_) => {}
                Event::DocType(_) => return Err("XML document types are not supported".into()),
                Event::Eof => return Err("unexpected end of XML".into()),
                Event::CData(_) => return Err("unexpected XML CDATA".into()),
                Event::Empty(_) => unreachable!("empty elements are expanded"),
            }
        }
    }
    fn scalar(&mut self) -> Result<String> {
        let mut text = String::new();
        loop {
            self.buffer.clear();
            match self.reader.read_event_into(&mut self.buffer)? {
                Event::Text(part) => {
                    let raw = part.as_ref();
                    // Fast path: pure ASCII numeric text without entities (&).
                    if !raw.contains(&b'&') {
                        let s = std::str::from_utf8(raw)?;
                        let trimmed = if text.is_empty() { s.trim_start() } else { s };
                        if !trimmed.is_empty() {
                            if text.is_empty() {
                                text = trimmed.to_owned();
                            } else {
                                text.push_str(trimmed);
                            }
                        }
                    } else {
                        let unescaped = part.unescape()?;
                        let trimmed = if text.is_empty() {
                            unescaped.trim_start()
                        } else {
                            unescaped.as_ref()
                        };
                        if !trimmed.is_empty() {
                            text.push_str(trimmed);
                        }
                    }
                }
                Event::CData(part) => {
                    let s = part.decode()?;
                    let trimmed = if text.is_empty() {
                        s.trim_start()
                    } else {
                        s.as_ref()
                    };
                    if !trimmed.is_empty() {
                        text.push_str(trimmed);
                    }
                }
                Event::End(_) => {
                    let end = text.trim_end().len();
                    text.truncate(end);
                    return Ok(text);
                }
                Event::Comment(_) | Event::PI(_) => {}
                _ => return Err("expected scalar XML text".into()),
            }
        }
    }
    fn vector(&mut self, tag: &[u8]) -> Result<Vec<String>> {
        let mut values = Vec::new();
        while self.child_expect(tag)? {
            values.push(self.scalar()?);
        }
        Ok(values)
    }
    fn polynomials(&mut self) -> Result<Vec<Vec<String>>> {
        let mut polys = Vec::new();
        while self.child_expect(b"polynomial")? {
            polys.push(self.vector(b"coeff")?);
        }
        Ok(polys)
    }
    fn matrix(&mut self) -> Result<PolynomialMatrix> {
        let (mut rows, mut cols, mut elements) = (None, None, None);
        let mut matrix = PolynomialMatrix::default();
        let mut seen = std::collections::HashSet::new();
        while let Some(name) = self.child()? {
            require(seen.insert(name.clone()), "duplicate XML matrix field")?;
            match name.as_str() {
                "rows" => rows = Some(self.scalar()?.parse::<usize>()?),
                "cols" => cols = Some(self.scalar()?.parse::<usize>()?),
                "elements" => {
                    let mut vectors = Vec::new();
                    while self.child_expect(b"polynomialVector")? {
                        vectors.push(self.polynomials()?);
                    }
                    elements = Some(vectors);
                }
                "samplePoints" => matrix.sample_points = Some(self.vector(b"elt")?),
                "sampleScalings" => matrix.sample_scalings = Some(self.vector(b"elt")?),
                "bilinearBasis" => matrix.bilinear_basis = Some(self.polynomials()?),
                _ => return Err(format!("unknown XML matrix field <{name}>").into()),
            }
        }
        let rows = rows.ok_or("missing <rows>")?;
        let cols = cols.ok_or("missing <cols>")?;
        let elements = elements.ok_or("missing <elements>")?;
        require(
            rows > 0 && rows == cols,
            "XML polynomial matrix must be nonempty and square",
        )?;
        require(
            rows.checked_mul(cols) == Some(elements.len()),
            "XML element count does not match rows and cols",
        )?;
        let mut elements = elements.into_iter();
        matrix.polynomials = (0..rows)
            .map(|_| elements.by_ref().take(cols).collect())
            .collect();
        Ok(matrix)
    }
}
pub(crate) fn scan(
    input: impl BufRead,
    mut emit: Option<&mut dyn FnMut(PolynomialMatrix) -> Result<()>>,
) -> Result<crate::stream::Header> {
    let mut xml = Xml::new(input);
    require(
        xml.child()?.as_deref() == Some("sdp"),
        "expected <sdp> root",
    )?;
    let (mut objective, mut matrices) = (None, None);
    while let Some(name) = xml.child()? {
        match name.as_str() {
            "objective" => {
                require(objective.is_none(), "duplicate <objective>")?;
                objective = Some(xml.vector(b"elt")?);
            }
            "polynomialVectorMatrices" => {
                require(matrices.is_none(), "duplicate <polynomialVectorMatrices>")?;
                let mut count = 0usize;
                while xml.child_expect(b"polynomialVectorMatrix")? {
                    if let Some(emit) = &mut emit {
                        emit(xml.matrix()?)?;
                    } else {
                        // First pass needs only the header and block count.
                        // The conversion pass validates all matrix fields.
                        xml.reader.read_to_end_into(
                            quick_xml::name::QName(b"polynomialVectorMatrix"),
                            &mut xml.buffer,
                        )?;
                    }
                    count = count.checked_add(1).ok_or("too many matrices")?;
                }
                matrices = Some(count);
            }
            _ => return Err(format!("unknown XML field <{name}>").into()),
        }
    }
    loop {
        match xml.next()? {
            Token::Eof => break,
            Token::Text(text) if text.trim().is_empty() => {}
            _ => return Err("content after XML root".into()),
        }
    }
    Ok(crate::stream::Header {
        objective: objective.ok_or("missing <objective>")?,
        normalization: None,
        count: matrices.ok_or("missing <polynomialVectorMatrices>")?,
    })
}

/// Parse a single `<polynomialVectorMatrix>...</polynomialVectorMatrix>` raw
/// XML byte slice into a [`PolynomialMatrix`] on a worker thread.
pub(crate) fn parse_matrix_bytes(raw: &[u8]) -> Result<PolynomialMatrix> {
    let mut xml = Xml::new(std::io::Cursor::new(raw));
    require(
        xml.child_expect(b"polynomialVectorMatrix")?,
        "expected <polynomialVectorMatrix>",
    )?;
    let matrix = xml.matrix()?;
    loop {
        match xml.next()? {
            Token::Eof => break,
            Token::Text(text) if text.trim().is_empty() => {}
            _ => return Err("trailing content after <polynomialVectorMatrix>".into()),
        }
    }
    Ok(matrix)
}

/// Find the first occurrence of `needle` in `haystack`, anchoring the inner
/// scan on a rare byte inside `needle` (such as `'M'` in `</polynomialVectorMatrix>`
/// rather than `'<'`, which occurs on every `<coeff>` tag).
#[inline]
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let n = needle.len();
    if n == 0 {
        return Some(0);
    }
    if haystack.len() < n {
        return None;
    }
    // Prefer an uppercase ASCII byte (rare in numeric XML bodies) as the scan
    // anchor; otherwise fall back to the penultimate byte when ending in `'>'`.
    let anchor = needle
        .iter()
        .rposition(|b| b.is_ascii_uppercase())
        .unwrap_or_else(|| {
            if n >= 2 && needle[n - 1] == b'>' {
                n - 2
            } else {
                n - 1
            }
        });
    let key = needle[anchor];
    let mut pos = 0usize;
    let limit = haystack.len() - n + 1;
    while pos < limit {
        let Some(rel) = haystack[pos + anchor..limit + anchor]
            .iter()
            .position(|&b| b == key)
        else {
            return None;
        };
        let i = pos + rel;
        if &haystack[i..i + n] == needle {
            return Some(i);
        }
        pos = i + 1;
    }
    None
}

/// Fast single-pass XML block framer for standard SDPB XML files
/// (`<sdp><objective>...</objective><polynomialVectorMatrices>...</polynomialVectorMatrices></sdp>`):
/// parses `<objective>` once, then frames each raw
/// `<polynomialVectorMatrix>...</polynomialVectorMatrix>` byte chunk on the
/// reader thread at multi-GB/s so all worker threads run XML parsing +
/// high-precision conversion in parallel. Returns `Ok(None)` if the input uses
/// an unusual layout (e.g. comments/CDATA around top-level tags or reversed
/// section order), letting the caller fall back transparently.
pub(crate) fn frame_blocks_single_pass(
    mut input: impl std::io::Read,
    on_objective: &mut dyn FnMut(&[String]) -> Result<()>,
    emit_raw: &mut dyn FnMut(Vec<u8>) -> Result<()>,
) -> Result<Option<usize>> {
    const CHUNK: usize = 8 << 20;
    const OPEN_OBJ: &[u8] = b"<objective>";
    const CLOSE_OBJ: &[u8] = b"</objective>";
    const OPEN_MATS: &[u8] = b"<polynomialVectorMatrices>";
    const CLOSE_MATS: &[u8] = b"</polynomialVectorMatrices>";
    const OPEN_MAT: &[u8] = b"<polynomialVectorMatrix>";
    const CLOSE_MAT: &[u8] = b"</polynomialVectorMatrix>";

    let mut buf: Vec<u8> = Vec::with_capacity(CHUNK);
    let mut tmp = vec![0u8; CHUNK];
    let mut eof = false;

    let mut fill = |buf: &mut Vec<u8>, eof: &mut bool| -> Result<bool> {
        if *eof {
            return Ok(false);
        }
        let n = input.read(&mut tmp)?;
        if n == 0 {
            *eof = true;
            return Ok(false);
        }
        buf.extend_from_slice(&tmp[..n]);
        Ok(true)
    };

    // Read until we have the `<objective>...</objective>` header and `<polynomialVectorMatrices>`.
    let mats_start = loop {
        if find_subslice(&buf, b"<!--").is_some() || find_subslice(&buf, b"<![CDATA[").is_some() {
            return Ok(None);
        }
        if let Some(mpos) = find_subslice(&buf, OPEN_MATS) {
            if let Some(opos) = find_subslice(&buf[..mpos], OPEN_OBJ) {
                if let Some(cend) = find_subslice(&buf[opos..mpos], CLOSE_OBJ) {
                    let obj_end = opos + cend + CLOSE_OBJ.len();
                    // Validate prefix contains `<sdp>` and parse `<objective>` with the full Xml parser.
                    if find_subslice(&buf[..opos], b"<sdp>").is_none() {
                        return Ok(None);
                    }
                    let mut xml = Xml::new(std::io::Cursor::new(&buf[opos..obj_end]));
                    require(xml.child_expect(b"objective")?, "expected <objective>")?;
                    let objective = xml.vector(b"elt")?;
                    on_objective(&objective)?;
                    break mpos + OPEN_MATS.len();
                }
            }
            // `<polynomialVectorMatrices>` appeared before `<objective>`: fall back.
            return Ok(None);
        }
        if !fill(&mut buf, &mut eof)? {
            return Ok(None);
        }
        if buf.len() > 64 << 20 {
            // Unusually huge header without `<polynomialVectorMatrices>`: fall back.
            return Ok(None);
        }
    };

    let mut cursor = mats_start;
    let mut count = 0usize;
    let mut search_from = 0usize;
    let compact = |buf: &mut Vec<u8>, cursor: &mut usize| {
        if *cursor >= (1 << 20) && *cursor * 2 >= buf.len() {
            buf.drain(..*cursor);
            *cursor = 0;
        }
    };
    loop {
        // Trim leading ASCII whitespace before the next tag.
        let ws = buf[cursor..]
            .iter()
            .take_while(|b| b.is_ascii_whitespace())
            .count();
        if ws > 0 {
            cursor += ws;
            search_from = search_from.saturating_sub(ws);
        }
        let avail = buf.len() - cursor;
        if avail < CLOSE_MATS.len() && !eof {
            compact(&mut buf, &mut cursor);
            fill(&mut buf, &mut eof)?;
            continue;
        }
        if buf[cursor..].starts_with(CLOSE_MATS) {
            cursor += CLOSE_MATS.len();
            break;
        }
        if !buf[cursor..].starts_with(OPEN_MAT) {
            if !eof && avail < OPEN_MAT.len() {
                compact(&mut buf, &mut cursor);
                fill(&mut buf, &mut eof)?;
                continue;
            }
            return Err("unexpected tag inside <polynomialVectorMatrices>".into());
        }
        // Scan forward for `</polynomialVectorMatrix>`.
        let close_pos = loop {
            let start = search_from.max(OPEN_MAT.len());
            let view = &buf[cursor..];
            if start < view.len() {
                if let Some(rel) = find_subslice(&view[start..], CLOSE_MAT) {
                    break start + rel + CLOSE_MAT.len();
                }
                search_from = view.len().saturating_sub(CLOSE_MAT.len());
            }
            compact(&mut buf, &mut cursor);
            if !fill(&mut buf, &mut eof)? {
                return Err("unterminated <polynomialVectorMatrix>".into());
            }
        };
        let raw = buf[cursor..cursor + close_pos].to_vec();
        cursor += close_pos;
        search_from = 0;
        compact(&mut buf, &mut cursor);
        emit_raw(raw)?;
        count = count.checked_add(1).ok_or("too many matrices")?;
    }

    // Drain remainder and verify closing `</sdp>` and whitespace only.
    while fill(&mut buf, &mut eof)? {}
    let tail = std::str::from_utf8(&buf[cursor..])?.trim();
    require(tail == "</sdp>", "expected closing </sdp> after matrices")?;
    Ok(Some(count))
}

pub(crate) fn read(input: impl BufRead) -> Result<PolynomialMatrixProgram> {
    let mut matrices = Vec::new();
    let header = scan(
        input,
        Some(&mut |matrix| {
            matrices.push(matrix);
            Ok(())
        }),
    )?;
    Ok(PolynomialMatrixProgram {
        objective: header.objective,
        normalization: None,
        matrices,
    })
}
