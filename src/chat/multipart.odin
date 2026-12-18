package chat

import "core:fmt"
import "core:strings"

// Multipart_Limits bounds a multipart/form-data body. The body itself is
// already in memory, so these keep a hostile one from fanning out.
Multipart_Limits :: struct {
	max_parts:        int,
	// max_part_bytes bounds each part's content, and max_header_bytes each
	// part's header block.
	max_part_bytes:   int,
	max_header_bytes: int,
}

DEFAULT_MULTIPART_LIMITS :: Multipart_Limits {
	max_parts        = 16,
	max_part_bytes   = 64 << 20,
	max_header_bytes = 8 << 10,
}

// MAX_BOUNDARY_LENGTH is RFC 2046's limit on a boundary.
MAX_BOUNDARY_LENGTH :: 70

// Form_Part is one field of a form. `data` slices the request body.
Form_Part :: struct {
	name:         string,
	filename:     string,
	content_type: string,
	data:         string,
}

// multipart_boundary extracts the boundary from a `multipart/form-data`
// Content-Type value, quoted or not.
multipart_boundary :: proc(content_type: string) -> (boundary: string, ok: bool) {
	media, params := split_header_value(content_type)
	if !strings.equal_fold(strings.trim_space(media), "multipart/form-data") {
		return "", false
	}
	value, found := header_param(params, "boundary")
	if !found || value == "" || len(value) > MAX_BOUNDARY_LENGTH {
		return "", false
	}
	for char in transmute([]u8)value {
		if char < 0x20 || char >= 0x7f || char == '"' {
			return "", false
		}
	}
	return value, true
}

// multipart_parse splits `body` at `boundary`. A delimiter is `--boundary`
// at the start of a line and followed by CRLF or `--`, so body bytes that merely
// begin like the boundary stay content. The result slices `body`; the slice
// itself is allocated with `allocator`.
multipart_parse :: proc(
	body, boundary: string,
	limits := DEFAULT_MULTIPART_LIMITS,
	allocator := context.allocator,
) -> (
	parts: []Form_Part,
	failure: string,
) {
	context.allocator = allocator
	if boundary == "" || len(boundary) > MAX_BOUNDARY_LENGTH {
		return nil, "the multipart boundary is missing or too long"
	}
	delimiter := strings.concatenate({"\r\n--", boundary}, context.temp_allocator)
	// Treat the body as if a CRLF preceded it, so a first delimiter matches.
	rest := body
	start, found := find_delimiter(rest, delimiter[2:], true)
	if !found {
		return nil, "the multipart body has no opening boundary"
	}
	rest = rest[start:]
	list := make([dynamic]Form_Part)
	for {
		// rest begins right after a delimiter: `--` ends the form.
		if strings.has_prefix(rest, "--") {
			break
		}
		// Skip transport padding up to the CRLF.
		line_end := strings.index(rest, "\r\n")
		if line_end < 0 {
			return nil, "the multipart body ends inside a boundary line"
		}
		for char in transmute([]u8)rest[:line_end] {
			if char != ' ' && char != '\t' {
				return nil, "the multipart boundary line is malformed"
			}
		}
		rest = rest[line_end + 2:]
		if len(list) >= limits.max_parts {
			return nil, fmt.aprintf("the multipart body has more than %d parts", limits.max_parts)
		}
		header_end: int
		header: string
		if strings.has_prefix(rest, "\r\n") {
			header_end = 0
		} else {
			header_end = strings.index(rest, "\r\n\r\n")
			if header_end < 0 {
				return nil, "a multipart part has no header terminator"
			}
			header_end += 2
		}
		if header_end > limits.max_header_bytes {
			return nil, "a multipart part header is too large"
		}
		header = rest[:header_end]
		rest = rest[header_end + 2:]
		end, has_end := find_delimiter(rest, delimiter, false)
		if !has_end {
			return nil, "the multipart body has no closing boundary"
		}
		content_end := end - len(delimiter)
		if content_end > limits.max_part_bytes {
			return nil, fmt.aprintf("a multipart part is larger than %d bytes", limits.max_part_bytes)
		}
		part, part_failure := form_part_headers(header)
		if part_failure != "" {
			return nil, part_failure
		}
		part.data = rest[:content_end]
		append(&list, part)
		rest = rest[end:]
	}
	return list[:], ""
}

// find_delimiter returns the offset just past the first real delimiter in
// `text`: `needle` followed by CRLF, whitespace padding or `--`. With
// `at_start` it accepts a delimiter at offset 0 (needle has no CRLF then).
@(private = "file")
find_delimiter :: proc(text, needle: string, at_start: bool) -> (after: int, found: bool) {
	offset := 0
	for {
		at := strings.index(text[offset:], needle)
		if at < 0 {
			return 0, false
		}
		at += offset
		after = at + len(needle)
		line_start := at == 0 || (at >= 2 && text[at-2:at] == "\r\n")
		if !at_start || line_start {
			tail := text[after:]
			if strings.has_prefix(tail, "\r\n") || strings.has_prefix(tail, "--") || (len(tail) > 0 && (tail[0] == ' ' || tail[0] == '\t')) {
				return after, true
			}
		}
		offset = at + 1
	}
}

// form_part_headers reads Content-Disposition and Content-Type from a part's
// header lines, each ending in CRLF.
@(private = "file")
form_part_headers :: proc(header: string) -> (part: Form_Part, failure: string) {
	header := header
	has_disposition := false
	for line in strings.split_lines_iterator(&header) {
		colon := strings.index_byte(line, ':')
		if colon <= 0 {
			return {}, "a multipart part header line is malformed"
		}
		key := line[:colon]
		value := strings.trim_space(line[colon + 1:])
		switch {
		case strings.equal_fold(key, "content-disposition"):
			kind, params := split_header_value(value)
			if !strings.equal_fold(strings.trim_space(kind), "form-data") {
				return {}, "a multipart part is not form-data"
			}
			name, has_name := header_param(params, "name")
			if !has_name || name == "" || len(name) > 256 {
				return {}, "a multipart part has no usable name"
			}
			part.name = name
			part.filename, _ = header_param(params, "filename")
			has_disposition = true
		case strings.equal_fold(key, "content-type"):
			part.content_type = value
		}
	}
	if !has_disposition {
		return {}, "a multipart part has no Content-Disposition"
	}
	return part, ""
}

// split_header_value splits `type; a=b; c="d"` into the leading token and the
// parameter text.
@(private = "file")
split_header_value :: proc(value: string) -> (head, params: string) {
	if semicolon := strings.index_byte(value, ';'); semicolon >= 0 {
		return value[:semicolon], value[semicolon + 1:]
	}
	return value, ""
}

// header_param finds one `key=value` or `key="value"` parameter,
// case-insensitively. Quoted values may hold `;` and `\"`-escaped quotes; an
// escaped value is returned as it appears, with the backslashes dropped.
@(private = "file")
header_param :: proc(params, key: string) -> (value: string, found: bool) {
	rest := params
	for {
		rest = strings.trim_left(rest, " \t;")
		if rest == "" {
			return "", false
		}
		equals := strings.index_byte(rest, '=')
		if equals < 0 {
			return "", false
		}
		name := strings.trim_space(rest[:equals])
		rest = rest[equals + 1:]
		current: string
		if strings.has_prefix(rest, "\"") {
			end := 1
			escaped := false
			for end < len(rest) && (escaped || rest[end] != '"') {
				escaped = !escaped && rest[end] == '\\'
				end += 1
			}
			if end >= len(rest) {
				return "", false
			}
			current, _ = strings.replace_all(rest[1:end], "\\\"", "\"", context.temp_allocator)
			rest = rest[end + 1:]
		} else {
			end := strings.index_byte(rest, ';')
			if end < 0 {
				end = len(rest)
			}
			current = strings.trim_space(rest[:end])
			rest = rest[end:]
		}
		if strings.equal_fold(name, key) {
			return current, true
		}
	}
}

// Transcription_Form is a `/v1/audio/transcriptions` request. Strings slice
// the body or are cloned with the allocator given to transcription_form_parse.
Transcription_Form :: struct {
	file:            string,
	filename:        string,
	model:           string,
	language:        string,
	prompt:          string,
	// response_format is "json" when the form set none.
	response_format: string,
}

// MAX_FORM_FIELD_BYTES bounds each text field of a transcription form.
MAX_FORM_FIELD_BYTES :: 16 << 10

// transcription_form_parse reads the OpenAI transcription fields from the
// parts. `file` is required; a repeated known field, an oversize text field and
// any response_format other than "json", "text" or "verbose_json" fail. Unknown fields are ignored.
transcription_form_parse :: proc(parts: []Form_Part) -> (form: Transcription_Form, failure: string) {
	form.response_format = "json"
	seen: bit_set[0 ..< 8]
	for part in parts {
		index: int
		switch part.name {
		case "file":
			index = 0
		case "model":
			index = 1
		case "language":
			index = 2
		case "prompt":
			index = 3
		case "response_format":
			index = 4
		case:
			continue
		}
		if index in seen {
			return {}, fmt.aprintf("the form field `%s` is repeated", part.name)
		}
		seen += {index}
		if index > 0 && len(part.data) > MAX_FORM_FIELD_BYTES {
			return {}, fmt.aprintf("the form field `%s` is larger than %d bytes", part.name, MAX_FORM_FIELD_BYTES)
		}
		switch index {
		case 0:
			form.file = part.data
			form.filename = part.filename
		case 1:
			form.model = part.data
		case 2:
			form.language = strings.trim_space(part.data)
		case 3:
			form.prompt = part.data
		case 4:
			form.response_format = strings.trim_space(part.data)
		}
	}
	if 0 not_in seen || form.file == "" {
		return {}, "the form needs a non-empty `file` field"
	}
	switch form.response_format {
	case "json", "text", "verbose_json":
	case:
		return {}, "response_format must be \"json\", \"text\" or \"verbose_json\""
	}
	return form, ""
}
