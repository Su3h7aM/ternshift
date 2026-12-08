package gguf

// get_kv returns the metadata entry for `key` in O(1). The result borrows the
// file and stays valid until `close`.
get_kv :: proc(file: ^File, key: string) -> (^KV, bool) {
	index, found := file.kv_index[key]
	if !found {
		return nil, false
	}
	return &file.kvs[index], true
}

// get_value returns the raw metadata value for `key`.
get_value :: proc(file: ^File, key: string) -> (Value, bool) {
	kv, found := get_kv(file, key)
	if !found {
		return nil, false
	}
	return kv.value, true
}

// get_array returns an ARRAY metadata value. The typed slices inside it are
// owned by the file.
get_array :: proc(file: ^File, key: string) -> (Array, bool) {
	value, found := get_value(file, key)
	if !found {
		return {}, false
	}
	array, is_array := value.(Array)
	return array, is_array
}

// value_u64 reads any unsigned integer metadata value.
@(private)
value_u64 :: proc(value: Value) -> (u64, bool) {
	switch v in value {
	case u8:
		return u64(v), true
	case u16:
		return u64(v), true
	case u32:
		return u64(v), true
	case u64:
		return v, true
	case i8:
		return signed_to_u64(i64(v))
	case i16:
		return signed_to_u64(i64(v))
	case i32:
		return signed_to_u64(i64(v))
	case i64:
		return signed_to_u64(v)
	case f32, f64, bool, string, Array:
		return 0, false
	}
	return 0, false
}

@(private)
signed_to_u64 :: proc(value: i64) -> (u64, bool) {
	if value < 0 {
		return 0, false
	}
	return u64(value), true
}

// value_i64 reads any signed integer metadata value.
@(private)
value_i64 :: proc(value: Value) -> (i64, bool) {
	switch v in value {
	case i8:
		return i64(v), true
	case i16:
		return i64(v), true
	case i32:
		return i64(v), true
	case i64:
		return v, true
	case u8:
		return i64(v), true
	case u16:
		return i64(v), true
	case u32:
		return i64(v), true
	case u64:
		if v > u64(max(i64)) {
			return 0, false
		}
		return i64(v), true
	case f32, f64, bool, string, Array:
		return 0, false
	}
	return 0, false
}

// value_f64 reads any floating point metadata value.
@(private)
value_f64 :: proc(value: Value) -> (f64, bool) {
	switch v in value {
	case f32:
		return f64(v), true
	case f64:
		return v, true
	case u8, u16, u32, u64, i8, i16, i32, i64, bool, string, Array:
		return 0, false
	}
	return 0, false
}

// get_u8 returns an unsigned integer metadata value narrowed to u8.
get_u8 :: proc(file: ^File, key: string) -> (u8, bool) {
	value, found := get_value(file, key)
	if !found {
		return 0, false
	}
	wide, ok := value_u64(value)
	if !ok || wide > u64(max(u8)) {
		return 0, false
	}
	return u8(wide), true
}

// get_u16 returns an unsigned integer metadata value narrowed to u16.
get_u16 :: proc(file: ^File, key: string) -> (u16, bool) {
	value, found := get_value(file, key)
	if !found {
		return 0, false
	}
	wide, ok := value_u64(value)
	if !ok || wide > u64(max(u16)) {
		return 0, false
	}
	return u16(wide), true
}

// get_u32 returns an unsigned integer metadata value narrowed to u32.
get_u32 :: proc(file: ^File, key: string) -> (u32, bool) {
	value, found := get_value(file, key)
	if !found {
		return 0, false
	}
	wide, ok := value_u64(value)
	if !ok || wide > u64(max(u32)) {
		return 0, false
	}
	return u32(wide), true
}

// get_u64 returns an unsigned integer metadata value.
get_u64 :: proc(file: ^File, key: string) -> (u64, bool) {
	value, found := get_value(file, key)
	if !found {
		return 0, false
	}
	return value_u64(value)
}

// get_i32 returns a signed integer metadata value narrowed to i32.
get_i32 :: proc(file: ^File, key: string) -> (i32, bool) {
	value, found := get_value(file, key)
	if !found {
		return 0, false
	}
	wide, ok := value_i64(value)
	if !ok || wide < i64(min(i32)) || wide > i64(max(i32)) {
		return 0, false
	}
	return i32(wide), true
}

// get_i64 returns a signed integer metadata value.
get_i64 :: proc(file: ^File, key: string) -> (i64, bool) {
	value, found := get_value(file, key)
	if !found {
		return 0, false
	}
	return value_i64(value)
}

// get_f32 returns a floating point metadata value narrowed to f32.
get_f32 :: proc(file: ^File, key: string) -> (f32, bool) {
	value, found := get_value(file, key)
	if !found {
		return 0, false
	}
	wide, ok := value_f64(value)
	return f32(wide), ok
}

// get_f64 returns a floating point metadata value.
get_f64 :: proc(file: ^File, key: string) -> (f64, bool) {
	value, found := get_value(file, key)
	if !found {
		return 0, false
	}
	return value_f64(value)
}

// get_bool returns a boolean metadata value.
get_bool :: proc(file: ^File, key: string) -> (bool, bool) {
	value, found := get_value(file, key)
	if !found {
		return false, false
	}
	flag, ok := value.(bool)
	return flag, ok
}

// get_string returns a string metadata value. The string is owned by the file.
get_string :: proc(file: ^File, key: string) -> (string, bool) {
	value, found := get_value(file, key)
	if !found {
		return "", false
	}
	text, ok := value.(string)
	return text, ok
}

// typed_array views an array's typed storage when the element type matches.
@(private)
typed_array :: proc(file: ^File, key: string, $T: typeid) -> ([]T, bool) {
	array, found := get_array(file, key)
	if !found {
		return nil, false
	}
	values, ok := array.data.([]T)
	return values, ok
}

// get_string_array returns a string array. The slice and its strings are owned
// by the file; it is the usual accessor for `tokenizer.ggml.tokens`.
get_string_array :: proc(file: ^File, key: string) -> ([]string, bool) {
	return typed_array(file, key, string)
}

// get_u8_array returns a u8 array.
get_u8_array :: proc(file: ^File, key: string) -> ([]u8, bool) {
	return typed_array(file, key, u8)
}

// get_u32_array returns a u32 array.
get_u32_array :: proc(file: ^File, key: string) -> ([]u32, bool) {
	return typed_array(file, key, u32)
}

// get_i32_array returns an i32 array, the type most GGUF tokenizer arrays use.
get_i32_array :: proc(file: ^File, key: string) -> ([]i32, bool) {
	return typed_array(file, key, i32)
}

// get_u64_array returns a u64 array.
get_u64_array :: proc(file: ^File, key: string) -> ([]u64, bool) {
	return typed_array(file, key, u64)
}

// get_i64_array returns an i64 array.
get_i64_array :: proc(file: ^File, key: string) -> ([]i64, bool) {
	return typed_array(file, key, i64)
}

// get_f32_array returns an f32 array.
get_f32_array :: proc(file: ^File, key: string) -> ([]f32, bool) {
	return typed_array(file, key, f32)
}

// get_f64_array returns an f64 array.
get_f64_array :: proc(file: ^File, key: string) -> ([]f64, bool) {
	return typed_array(file, key, f64)
}

// get_bool_array returns a bool array.
get_bool_array :: proc(file: ^File, key: string) -> ([]bool, bool) {
	return typed_array(file, key, bool)
}
