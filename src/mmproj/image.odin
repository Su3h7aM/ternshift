package mmproj

import "core:encoding/base64"
import "core:image"
// The format packages register their loaders with `core:image` from @(init).
import _ "core:image/bmp"
import _ "core:image/jpeg"
import _ "core:image/png"
import "core:math"
import "core:mem"
import "core:os"
import "core:strings"

// MAX_IMAGE_PIXELS bounds a decoded image so a hostile header cannot request
// an unbounded buffer: 2^28 pixels is 16384 x 16384.
MAX_IMAGE_PIXELS :: 1 << 28

// DEFAULT_MAX_URI_BYTES bounds the decoded payload of a data URI.
DEFAULT_MAX_URI_BYTES :: 32 * 1024 * 1024

// pixels_fit reports whether `w x h` is a positive size with at most
// `max_pixels` pixels, checked by division so `w*h` cannot overflow.
pixels_fit :: proc(w, h, max_pixels: int) -> bool {
	return w > 0 && h > 0 && max_pixels > 0 && w <= max_pixels / h
}

// rgb_buffer_fits reports whether `pixels` holds a `w x h` RGB image, checking
// the size by division before computing `w*h*3`.
rgb_buffer_fits :: proc(w, h: int, pixels: []u8) -> bool {
	if w <= 0 || h <= 0 || w > max(int) / 3 / h {
		return false
	}
	return len(pixels) >= w*h*3
}

// image_make allocates a zeroed `w x h` RGB image.
image_make :: proc(w, h: int, allocator := context.allocator) -> (Image_RGB, Error) {
	if !pixels_fit(w, h, MAX_IMAGE_PIXELS) {
		return {}, .Bad_Image
	}
	pixels, err := make([]u8, w*h*3, allocator)
	if err != nil {
		return {}, .Out_Of_Memory
	}
	return Image_RGB{width = w, height = h, pixels = pixels, allocator = allocator}, .None
}

// image_destroy releases the pixel buffer. Destroying a zero value is a no-op.
image_destroy :: proc(img: ^Image_RGB) {
	if img == nil {
		return
	}
	if img.pixels != nil {
		delete(img.pixels, img.allocator)
	}
	img^ = {}
}

// decode_image_file reads and decodes a PNG, JPEG or BMP file into RGB.
decode_image_file :: proc(path: string, allocator := context.allocator) -> (Image_RGB, Error) {
	data, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil {
		return {}, .Read_Failed
	}
	defer delete(data, context.temp_allocator)
	return decode_image_bytes(data, allocator)
}

// decode_image_bytes decodes an encoded PNG, JPEG or BMP image into 8-bit RGB.
// Gray is replicated into the three channels, alpha is dropped without
// blending (as PIL's `convert("RGB")` does), and 16-bit samples keep their
// high byte.
decode_image_bytes :: proc(data: []u8, allocator := context.allocator) -> (out: Image_RGB, err: Error) {
	if len(data) == 0 {
		return {}, .Image_Decode_Failed
	}
	// Probe the header first so a hostile size is rejected before the decoder
	// allocates the full pixel buffer.
	info, info_err := image.load_from_bytes(data, {.info}, context.temp_allocator)
	if info_err != nil || info == nil {
		if info != nil {
			image.destroy(info, context.temp_allocator)
		}
		// core:image applies its own MAX_DIMENSIONS cap while reading headers.
		if general, is_general := info_err.(image.General_Image_Error); is_general &&
		   general == .Image_Dimensions_Too_Large {
			return {}, .Image_Too_Large
		}
		return {}, .Image_Decode_Failed
	}
	info_w, info_h := info.width, info.height
	image.destroy(info, context.temp_allocator)
	if !pixels_fit(info_w, info_h, MAX_IMAGE_PIXELS) {
		return {}, .Image_Too_Large
	}

	decoded, load_err := image.load_from_bytes(data, {}, context.temp_allocator)
	if load_err != nil || decoded == nil {
		if decoded != nil {
			image.destroy(decoded, context.temp_allocator)
		}
		return {}, .Image_Decode_Failed
	}
	defer image.destroy(decoded, context.temp_allocator)

	w, h, channels, depth := decoded.width, decoded.height, decoded.channels, decoded.depth
	if channels < 1 || channels > 4 || (depth != 8 && depth != 16) {
		return {}, .Image_Decode_Failed
	}
	bytes_per_sample := depth / 8
	if w != info_w || h != info_h || !pixels_fit(w, h, MAX_IMAGE_PIXELS) {
		return {}, .Image_Too_Large
	}
	// w*h <= MAX_IMAGE_PIXELS, so w*h*channels*bytes_per_sample (at most 8x) fits.
	if len(decoded.pixels) < w*h*channels*bytes_per_sample {
		return {}, .Image_Decode_Failed
	}
	out = image_make(w, h, allocator) or_return
	src := decoded.pixels[:]
	for i in 0..<w*h {
		rgb: [3]u8
		for c in 0..<3 {
			channel := c
			if channels < 3 {
				channel = 0
			}
			base := (i*channels + channel)*bytes_per_sample
			// 16-bit samples are stored in native (little-endian) order.
			rgb[c] = bytes_per_sample == 1 ? src[base] : src[base+1]
		}
		out.pixels[i*3+0] = rgb[0]
		out.pixels[i*3+1] = rgb[1]
		out.pixels[i*3+2] = rgb[2]
	}
	return out, .None
}

// parse_data_uri splits `data:image/<fmt>;base64,<payload>` and returns the
// image format and the base64 payload, both borrowing `uri`.
parse_data_uri :: proc(uri: string) -> (format: string, payload: string, err: Error) {
	text := strings.trim_space(uri)
	if len(text) < 5 || !strings.equal_fold(text[:5], "data:") {
		return "", "", .Bad_Data_URI
	}
	comma := strings.index_byte(text, ',')
	if comma < 0 {
		return "", "", .Bad_Data_URI
	}
	header := text[5:comma]
	payload = text[comma+1:]
	semi := strings.last_index_byte(header, ';')
	if semi < 0 || !strings.equal_fold(header[semi+1:], "base64") {
		return "", "", .Bad_Data_URI
	}
	mime := header[:semi]
	// Parameters such as `;charset=...` may sit between the type and `;base64`.
	if param := strings.index_byte(mime, ';'); param >= 0 {
		mime = mime[:param]
	}
	if len(mime) <= 6 || !strings.equal_fold(mime[:6], "image/") {
		return "", "", .Bad_Data_URI
	}
	if len(payload) == 0 {
		return "", "", .Bad_Data_URI
	}
	return mime[6:], payload, .None
}

// decode_data_uri decodes a base64 `data:image/...` URI. Payloads whose
// decoded size would exceed `max_bytes` are rejected before decoding.
decode_data_uri :: proc(
	uri: string,
	max_bytes := DEFAULT_MAX_URI_BYTES,
	allocator := context.allocator,
) -> (Image_RGB, Error) {
	_, payload, err := parse_data_uri(uri)
	if err != .None {
		return {}, err
	}
	if len(payload)/4*3 > max_bytes + 3 {
		return {}, .Image_Too_Large
	}
	bytes, decode_err := base64.decode(payload, base64.DEC_TABLE, context.temp_allocator)
	if decode_err != nil {
		return {}, .Bad_Data_URI
	}
	defer delete(bytes, context.temp_allocator)
	if len(bytes) > max_bytes {
		return {}, .Image_Too_Large
	}
	return decode_image_bytes(bytes, allocator)
}

// round_half_even rounds like Python's `round`.
@(private)
round_half_even :: proc(x: f64) -> f64 {
	r := math.round(x)
	if abs(x - math.trunc(x)) == 0.5 {
		r = 2*math.round(x/2)
	}
	return r
}

// MAX_ASPECT_RATIO is the largest long:short side ratio smart_resize accepts,
// as in the Qwen2/3-VL processor.
MAX_ASPECT_RATIO :: 200

// smart_resize_dims is Qwen2/3-VL `smart_resize`: the closest size whose sides
// are multiples of `factor`, keeping the aspect ratio, with the pixel count
// inside `[min_pixels, max_pixels]`. Each side is at least `factor`. It fails
// on invalid inputs, an aspect ratio above MAX_ASPECT_RATIO, or a result
// outside `max_pixels`.
smart_resize_dims :: proc(w, h, factor, min_pixels, max_pixels: int) -> (out_w, out_h: int, ok: bool) {
	if w <= 0 || h <= 0 || factor <= 0 || max_pixels <= 0 {
		return 0, 0, false
	}
	if max(w, h) / min(w, h) > MAX_ASPECT_RATIO ||
	   (max(w, h) % min(w, h) != 0 && max(w, h) / min(w, h) == MAX_ASPECT_RATIO) {
		return 0, 0, false
	}
	fw, fh, ff := f64(w), f64(h), f64(factor)
	h_bar := max(ff, round_half_even(fh/ff)*ff)
	w_bar := max(ff, round_half_even(fw/ff)*ff)
	if h_bar*w_bar > f64(max_pixels) {
		beta := math.sqrt(fh*fw/f64(max_pixels))
		h_bar = max(ff, math.floor(fh/beta/ff)*ff)
		w_bar = max(ff, math.floor(fw/beta/ff)*ff)
	} else if h_bar*w_bar < f64(min_pixels) {
		beta := math.sqrt(f64(min_pixels)/(fh*fw))
		h_bar = math.ceil(fh*beta/ff)*ff
		w_bar = math.ceil(fw*beta/ff)*ff
	}
	if w_bar > f64(max(int)/2) || h_bar > f64(max(int)/2) {
		return 0, 0, false
	}
	out_w, out_h = int(w_bar), int(h_bar)
	if !pixels_fit(out_w, out_h, max_pixels) {
		return 0, 0, false
	}
	return out_w, out_h, true
}

// bicubic_weight is the Keys cubic with a = -0.5, PIL's BICUBIC kernel.
@(private)
bicubic_weight :: proc(t: f64) -> f64 {
	A :: -0.5
	x := abs(t)
	if x < 1 {
		return ((A + 2)*x - (A + 3))*x*x + 1
	}
	if x < 2 {
		return (((x - 5)*x + 8)*x - 4)*A
	}
	return 0
}

// Resample_Coeffs holds, for each output index, the first input index and the
// normalized weights of its taps (`taps` per output, zero padded).
@(private)
Resample_Coeffs :: struct {
	first: []int,
	count: []int,
	taps:  int,
	weights: []f64,
}

// resample_coeffs follows PIL's `precompute_coeffs`: pixel centers aligned,
// and the kernel widened by the scale when downsampling (antialiasing).
@(private)
resample_coeffs :: proc(in_size, out_size: int, allocator: mem.Allocator) -> (c: Resample_Coeffs, err: Error) {
	SUPPORT :: 2.0
	scale := f64(in_size)/f64(out_size)
	filter_scale := max(scale, 1.0)
	support := SUPPORT*filter_scale
	taps := int(math.ceil(support))*2 + 1
	first, e1 := make([]int, out_size, allocator)
	count, e2 := make([]int, out_size, allocator)
	weights, e3 := make([]f64, out_size*taps, allocator)
	c = {first = first, count = count, taps = taps, weights = weights}
	if e1 != nil || e2 != nil || e3 != nil {
		resample_coeffs_destroy(&c, allocator)
		return {}, .Out_Of_Memory
	}
	inv := 1.0/filter_scale
	for xx in 0..<out_size {
		center := (f64(xx) + 0.5)*scale
		xmin := max(int(center - support + 0.5), 0)
		xmax := min(int(center + support + 0.5), in_size) - xmin
		xmax = min(xmax, taps)
		row := weights[xx*taps:][:taps]
		total := 0.0
		for x in 0..<xmax {
			wgt := bicubic_weight((f64(x + xmin) - center + 0.5)*inv)
			row[x] = wgt
			total += wgt
		}
		if total != 0 {
			for x in 0..<xmax {
				row[x] /= total
			}
		}
		first[xx] = xmin
		count[xx] = xmax
	}
	return c, .None
}

@(private)
resample_coeffs_destroy :: proc(c: ^Resample_Coeffs, allocator: mem.Allocator) {
	delete(c.first, allocator)
	delete(c.count, allocator)
	delete(c.weights, allocator)
	c^ = {}
}

@(private)
clip_u8 :: proc(v: f64) -> u8 {
	r := math.round(v)
	return u8(clamp(r, 0, 255))
}

// resize_bicubic_rgb resizes with PIL's BICUBIC resampling (antialiased when
// downsampling): a horizontal pass, then a vertical one, each rounded to 8 bits
// as PIL does. A same-size resize returns a copy.
resize_bicubic_rgb :: proc(
	img: Image_RGB,
	out_w, out_h: int,
	allocator := context.allocator,
) -> (out: Image_RGB, err: Error) {
	if !rgb_buffer_fits(img.width, img.height, img.pixels) {
		return {}, .Bad_Image
	}
	out = image_make(out_w, out_h, allocator) or_return
	if out_w == img.width && out_h == img.height {
		copy(out.pixels, img.pixels)
		return out, .None
	}
	defer if err != .None {
		image_destroy(&out)
	}
	tmp := context.temp_allocator
	horizontal, herr := resample_coeffs(img.width, out_w, tmp)
	if herr != .None {
		return out, herr
	}
	defer resample_coeffs_destroy(&horizontal, tmp)
	vertical, verr := resample_coeffs(img.height, out_h, tmp)
	if verr != .None {
		return out, verr
	}
	defer resample_coeffs_destroy(&vertical, tmp)

	mid, merr := make([]u8, out_w*img.height*3, tmp)
	if merr != nil {
		return out, .Out_Of_Memory
	}
	defer delete(mid, tmp)
	for y in 0..<img.height {
		src := img.pixels[y*img.width*3:]
		dst := mid[y*out_w*3:]
		for xx in 0..<out_w {
			weights := horizontal.weights[xx*horizontal.taps:]
			x0 := horizontal.first[xx]
			for c in 0..<3 {
				acc := 0.0
				for k in 0..<horizontal.count[xx] {
					acc += f64(src[(x0+k)*3+c])*weights[k]
				}
				dst[xx*3+c] = clip_u8(acc)
			}
		}
	}
	row := out_w*3
	for yy in 0..<out_h {
		weights := vertical.weights[yy*vertical.taps:]
		y0 := vertical.first[yy]
		dst := out.pixels[yy*row:]
		for i in 0..<row {
			acc := 0.0
			for k in 0..<vertical.count[yy] {
				acc += f64(mid[(y0+k)*row+i])*weights[k]
			}
			dst[i] = clip_u8(acc)
		}
	}
	return out, .None
}
