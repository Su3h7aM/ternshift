#if !defined(_WIN32) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BENTO_IMPLEMENTATION
#include "bento.h"
#include "bento_shim.h"

#if defined(__GNUC__) || defined(__clang__)
#define TS_EXPORT __attribute__((visibility("default")))
#else
#define TS_EXPORT
#endif

static void* ts_alloc(void* udata, SKDLength size, SKDLength alignment) {
	(void)udata;
	if (alignment < sizeof(void*)) {
		alignment = sizeof(void*);
	}
	const SKDLength extra = alignment + sizeof(void*);
	unsigned char* const raw = size > SKD_LENGTH_MAX - extra
		? NULL
		: (unsigned char*)malloc(size + extra);
	if (!raw) {
		return NULL;
	}
	unsigned char* const start = raw + sizeof(void*);
	void** const data = (void**)SKD_ALIGN((SKDAddress)start, alignment);
	data[-1] = raw;
	return data;
}

static void ts_free(void* udata, void* data, SKDLength size, SKDLength alignment) {
	(void)udata;
	(void)size;
	(void)alignment;
	if (!data) {
		return;
	}
	free(((void**)data)[-1]);
}

static void* ts_realloc(void* udata, void* data, SKDLength old_size, SKDLength new_size,
                        SKDLength alignment)
{
	if (!data) {
		return ts_alloc(udata, new_size, alignment);
	}
	(void)udata;
	if (alignment < sizeof(void*)) {
		alignment = sizeof(void*);
	}
	const SKDLength extra = alignment + sizeof(void*);
	unsigned char* const raw = (unsigned char*)((void**)data)[-1];
	const SKDLength offset = (SKDLength)((unsigned char*)data - raw);
	unsigned char* const moved = new_size > SKD_LENGTH_MAX - extra
		? NULL
		: (unsigned char*)realloc(raw, new_size + extra);
	if (!moved) {
		return NULL;
	}
	void** const fresh = (void**)SKD_ALIGN((SKDAddress)(moved + sizeof(void*)), alignment);
	if ((unsigned char*)fresh != moved + offset) {
		memmove(fresh, moved + offset, SKD_MIN(old_size, new_size));
	}
	fresh[-1] = moved;
	return fresh;
}

static SKDBool ts_random_fill(void* udata, void* data, SKDLength size) {
	(void)udata;
	FILE* const file = fopen("/dev/urandom", "rb");
	if (!file) {
		return false;
	}
	const SKDBool ok = fread(data, 1, size, file) == size;
	fclose(file);
	return ok;
}

static const SKDAllocator TS_HEAP = { ts_alloc, ts_realloc, ts_free, NULL };
static const SKDRandom    TS_RANDOM = { ts_random_fill, NULL };

typedef struct TS_Diag_Buf {
	SKDBufferStream stream;
	SKDBool         has_output;
} TS_Diag_Buf;

static void ts_report_display(void* udata, const SKDDiagnostic* diag) {
	TS_Diag_Buf* const buf = (TS_Diag_Buf*)udata;
	buf->has_output = true;
	const SKDString kind = skd_diagnostic_kind_name(diag->kind);
	if (skd_string_length(diag->file) != 0 && diag->line != 0) {
		skd_fmt(&buf->stream.stream, "{}:{}:{}: {}: {}\n",
			diag->file, (SKDUint64)diag->line, (SKDUint64)diag->column, kind, diag->message);
	} else if (skd_string_length(diag->file) != 0) {
		skd_fmt(&buf->stream.stream, "{}: {}: {}\n", diag->file, kind, diag->message);
	} else {
		skd_fmt(&buf->stream.stream, "{}: {}\n", kind, diag->message);
	}
}

typedef struct TS_Session {
	SKDSystem   system;
	SKDReporter reporter;
	SKDContext  ctx;
	TS_Diag_Buf diag;
	SKDBool     ready;
} TS_Session;

static SKDBool ts_session_init(TS_Session* s) {
	memset(s, 0, sizeof *s);
	skd_buffer_stream_init(&s->diag.stream, NULL, &TS_HEAP);
	s->system.allocator = &TS_HEAP;
	s->system.random = &TS_RANDOM;
	s->reporter.display = ts_report_display;
	s->reporter.udata = &s->diag;
	s->ready = skd_context_init(&s->ctx, &s->system, &s->reporter);
	return s->ready;
}

static char* ts_session_take_diag(TS_Session* s) {
	if (!s->diag.has_output) {
		return NULL;
	}
	SKDString text;
	if (skd_buffer_stream_result(&s->diag.stream, &text) != SKD_STATUS_OK) {
		return NULL;
	}
	const size_t n = skd_string_length(text);
	char* const out = (char*)malloc(n + 1);
	if (!out) {
		return NULL;
	}
	if (n > 0) {
		memcpy(out, skd_slice_data(text), n);
	}
	out[n] = '\0';
	return out;
}

static void ts_session_fini(TS_Session* s) {
	if (s->ready) {
		skd_context_fini(&s->ctx);
	}
	skd_buffer_stream_fini(&s->diag.stream);
}

static SKDString ts_cstr(const char* s) {
	return s ? skd_string_make((SKDUint8*)(uintptr_t)s, strlen(s)) : skd_string_make(NULL, 0);
}

static SKDStatus ts_read_module_bytes(SKDIRModule* module, const uint8_t* data, size_t size,
                                      SKDContext* ctx)
{
	skd_ir_module_init(module, ctx);
	SKDUint8* const clone = (SKDUint8*)skd_alloc(ctx, &module->arena.allocator, size, 16, false);
	if (!clone) {
		return SKD_STATUS_OOM;
	}
	if (size > 0) {
		memcpy(clone, data, size);
	}
	SKDStatus status = skd_ir_image_read(module, skd_string_make(clone, size), ctx);
	if (status == SKD_STATUS_OK) {
		status = skd_ir_verify(module, ctx);
	}
	return status;
}

#define TS_MAX_IMPORTS 64

typedef struct TS_Import_Loader {
	SKDContext*        ctx;
	const char* const* dirs;
	size_t             dir_count;
	SKDIRModule        loaded[TS_MAX_IMPORTS];
	size_t             loaded_count;
} TS_Import_Loader;

static SKDStatus ts_load_file_bytes(const char* path, uint8_t** out_data, size_t* out_size) {
	FILE* const f = fopen(path, "rb");
	if (!f) {
		return SKD_STATUS_NOT_FOUND;
	}
	if (fseek(f, 0, SEEK_END) != 0) {
		fclose(f);
		return SKD_STATUS_IO;
	}
	const long len = ftell(f);
	if (len < 0) {
		fclose(f);
		return SKD_STATUS_IO;
	}
	if (fseek(f, 0, SEEK_SET) != 0) {
		fclose(f);
		return SKD_STATUS_IO;
	}
	uint8_t* const buf = (uint8_t*)malloc((size_t)len + 1);
	if (!buf) {
		fclose(f);
		return SKD_STATUS_OOM;
	}
	if (len > 0 && fread(buf, 1, (size_t)len, f) != (size_t)len) {
		free(buf);
		fclose(f);
		return SKD_STATUS_IO;
	}
	fclose(f);
	*out_data = buf;
	*out_size = (size_t)len;
	return SKD_STATUS_OK;
}

static SKDStatus ts_import_cb(void* udata, SKDString name, SKDDiagnostic at,
                              const SKDIRModule** out)
{
	TS_Import_Loader* const loader = (TS_Import_Loader*)udata;
	for (size_t i = 0; i < loader->loaded_count; i++) {
		if (skd_string_equal(loader->loaded[i].name, name)) {
			*out = &loader->loaded[i];
			return SKD_STATUS_OK;
		}
	}
	if (loader->loaded_count >= TS_MAX_IMPORTS) {
		skd_report(loader->ctx, at, "too many imported modules");
		return SKD_STATUS_INVALID;
	}
	const size_t name_len = skd_string_length(name);
	for (size_t i = 0; i < loader->dir_count; i++) {
		const char* const dir = loader->dirs[i];
		if (!dir) {
			continue;
		}
		const size_t dir_len = strlen(dir);
		const size_t path_len = dir_len + 1 + name_len + 4;
		char* const path = (char*)malloc(path_len + 1);
		if (!path) {
			return SKD_STATUS_OOM;
		}
		memcpy(path, dir, dir_len);
		path[dir_len] = '/';
		memcpy(path + dir_len + 1, skd_slice_data(name), name_len);
		memcpy(path + dir_len + 1 + name_len, ".sbc", 5);

		uint8_t* bytes = NULL;
		size_t   bytes_len = 0;
		const SKDStatus load_status = ts_load_file_bytes(path, &bytes, &bytes_len);
		free(path);
		if (load_status == SKD_STATUS_NOT_FOUND) {
			continue;
		}
		if (load_status != SKD_STATUS_OK) {
			return load_status;
		}
		SKDIRModule* const mod = &loader->loaded[loader->loaded_count];
		const SKDStatus read_status = ts_read_module_bytes(mod, bytes, bytes_len, loader->ctx);
		free(bytes);
		loader->loaded_count++;
		if (read_status != SKD_STATUS_OK) {
			return read_status;
		}
		if (!skd_string_equal(mod->name, name)) {
			skd_report(loader->ctx, at, "imported module name mismatch: got '{}', expected '{}'",
				mod->name, name);
			return SKD_STATUS_INVALID;
		}
		*out = mod;
		return SKD_STATUS_OK;
	}
	skd_report(loader->ctx, at, "cannot find module '{}.sbc' in import search paths", name);
	return SKD_STATUS_NOT_FOUND;
}

static SKDBool ts_parse_feature_value(const SKDType* type, SKDString text, SKDUint64* lane) {
	const SKDType* const underlying = skd_type_underlying(type);
	const SKDBool real = skd_type_is_float(underlying);
	const SKDBool negative = skd_string_length(text) > 0 && skd_string_at(text, 0) == '-';
	const SKDString digits = skd_string_drop(text, negative);
	SKDUint64 magnitude = 0;
	if (type->kind == SKD_TYPE_KIND_ENUM) {
		const SKDString name = skd_string_length(text) > 0 && skd_string_at(text, 0) == '.'
			? skd_string_drop(text, 1)
			: text;
		const SKDLength n_names = skd_type_name_count(type);
		SKDLength id = 0;
		while (id < n_names && !skd_string_equal(skd_type_name(type, id), name)) {
			id++;
		}
		*lane = id < n_names ? (SKDUint64)skd_type_enum_items(type)[id].value : 0;
		return id < n_names;
	} else if (type->kind == SKD_TYPE_KIND_DOMAIN && real) {
		const SKDBool parsed = skd_const_parse(digits, SKD_CONST_RADIX_ANY, underlying, &magnitude);
		*lane = negative ? magnitude ^ (1ull << SKD_F32_SIGN) : magnitude;
		return parsed;
	} else if (type->kind == SKD_TYPE_KIND_DOMAIN) {
		const SKDBool parsed = skd_const_parse_integer(digits, SKD_CONST_RADIX_ANY, &magnitude);
		*lane = negative ? 0 - magnitude : magnitude;
		return parsed;
	}
	*lane = skd_string_equal(text, SKD_STRING("true"));
	return *lane || skd_string_equal(text, SKD_STRING("false"));
}

static const SKDType* ts_find_feature_type(SKDIRModule* module, SKDContext* ctx, SKDString name) {
	SKDLength cursor = SKD_TABLE_START;
	SKDUint32 id = 0;
	while (skd_ir_find_symbol(module, ctx, name, SKD_IR_SYMBOL_GLOBAL, &cursor, &id)) {
		const SKDType* const type = skd_slice_load(module->globals, id)->symbol.type;
		if (skd_type_is_feature(type)) {
			return type;
		}
	}
	return NULL;
}

static SKDStatus ts_instantiate_features(SKDContext* ctx, SKDIRModule* module,
                                         const Ternshift_Bento_Feature* features,
                                         size_t feature_count)
{
	if (feature_count == 0) {
		return SKD_STATUS_OK;
	}
	const SKDDiagnostic diag = skd_diagnostic_bare(SKD_STATUS_INVALID);
	SKDArena* const scratch = skd_acquire_scratch(ctx);
	SKDIRFeature* const list = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDIRFeature, feature_count, true);
	if (!list) {
		skd_release_scratch(ctx, scratch);
		return SKD_STATUS_OOM;
	}
	size_t list_count = 0;
	SKDStatus status = SKD_STATUS_OK;

	for (size_t i = 0; i < feature_count; i++) {
		const SKDString fname = ts_cstr(features[i].feature);
		SKDBool seen = false;
		for (size_t k = 0; k < i; k++) {
			if (skd_string_equal(ts_cstr(features[k].feature), fname)) {
				seen = true;
				break;
			}
		}
		if (seen) {
			continue;
		}
		const SKDType* const type = ts_find_feature_type(module, ctx, fname);
		if (!type) {
			skd_report(ctx, diag, "undeclared feature '{}'", fname);
			status = SKD_STATUS_INVALID;
			goto cleanup;
		}
		const SKDTypeFields members = skd_type_fields(type);
		const SKDLength mcount = skd_slice_length(members);
		SKDUint8* const bytes = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDUint8, type->size, true);
		SKDUint64* const lanes = SKD_ALLOC_ARRAY(ctx, &scratch->allocator, SKDUint64, mcount, true);
		if (!bytes || !lanes) {
			status = SKD_STATUS_OOM;
			goto cleanup;
		}
		for skd_slice_enumerate(m, members) {
			const SKDTypeField* const member = skd_slice_addr(members, m);
			const Ternshift_Bento_Feature* found = NULL;
			for (size_t j = 0; j < feature_count; j++) {
				if (skd_string_equal(ts_cstr(features[j].feature), fname)
				 && skd_string_equal(ts_cstr(features[j].field), member->name))
				{
					found = &features[j];
					break;
				}
			}
			if (!found) {
				skd_report(ctx, diag, "feature '{}.{}' was not provided", fname, member->name);
				status = SKD_STATUS_INVALID;
				goto cleanup;
			}
			if (!ts_parse_feature_value(member->type, ts_cstr(found->value), &lanes[m])) {
				skd_report(ctx, diag, "invalid value '{}' for '{}.{}'",
					ts_cstr(found->value), fname, member->name);
				status = SKD_STATUS_INVALID;
				goto cleanup;
			}
		}
		SKDLength at = 0;
		skd_const_store(type, bytes, lanes, &at);
		list[list_count].name = fname;
		list[list_count].payload = skd_agg(SKDBytes){ bytes, type->size };
		list_count++;
	}

	{
		SKDIRInstantiateOptions inst = skd_ir_instantiate_default_options();
		inst.features = skd_agg(SKDIRFeatures){ list, list_count };
		status = skd_ir_instantiate(&inst, module, ctx);
	}
cleanup:
	skd_release_scratch(ctx, scratch);
	return status;
}

TS_EXPORT const char* ternshift_bento_version(void) {
	return "0.1.1-alpha";
}

TS_EXPORT Ternshift_Bento_Result ternshift_bento_compile_sbc(
	const char*                         name,
	const char*                         source,
	size_t                              source_len,
	const Ternshift_Bento_Module_Bytes* imports,
	size_t                              import_count,
	const char* const*                  import_dirs,
	size_t                              import_dir_count)
{
	Ternshift_Bento_Result res;
	memset(&res, 0, sizeof res);
	TS_Session session;
	if (!ts_session_init(&session)) {
		res.status = -1;
		return res;
	}

	TS_Import_Loader loader;
	memset(&loader, 0, sizeof loader);
	loader.ctx = &session.ctx;
	loader.dirs = import_dirs;
	loader.dir_count = import_dir_count;

	SKDStatus status = SKD_STATUS_OK;
	for (size_t i = 0; i < import_count && status == SKD_STATUS_OK; i++) {
		if (loader.loaded_count >= TS_MAX_IMPORTS) {
			status = SKD_STATUS_INVALID;
			break;
		}
		status = ts_read_module_bytes(&loader.loaded[loader.loaded_count],
			imports[i].data, imports[i].size, &session.ctx);
		loader.loaded_count++;
	}

	BTOAST ast;
	SKDBool has_ast = false;
	SKDIRModule module;
	SKDBool has_module = false;

	if (status == SKD_STATUS_OK) {
		BTOParseOptions popts = bto_parse_default_options();
		popts.name = ts_cstr(name ? name : "<memory>.bento");
		popts.source = skd_string_make((SKDUint8*)(uintptr_t)source, source_len);
		popts.import = skd_agg(BTOImport){ ts_import_cb, &loader };
		status = bto_parse(&popts, &ast, &session.ctx);
		has_ast = true;
	}
	if (status == SKD_STATUS_OK) {
		BTOCompileOptions copts = bto_compile_default_options();
		copts.ast = &ast;
		status = bto_compile(&copts, &module, &session.ctx);
		has_module = true;
	}
	if (status == SKD_STATUS_OK) {
		status = skd_ir_verify(&module, &session.ctx);
	}

	if (status == SKD_STATUS_OK) {
		SKDBufferStream out;
		skd_buffer_stream_init(&out, NULL, &TS_HEAP);
		status = skd_ir_image_write(&module, &out.stream, &session.ctx);
		SKDString bytes;
		if (status == SKD_STATUS_OK) {
			status = skd_buffer_stream_result(&out, &bytes);
		}
		if (status == SKD_STATUS_OK) {
			const size_t n = skd_string_length(bytes);
			res.data = (uint8_t*)malloc(n);
			if (!res.data && n > 0) {
				status = SKD_STATUS_OOM;
			} else {
				if (n > 0) {
					memcpy(res.data, skd_slice_data(bytes), n);
				}
				res.size = n;
			}
		}
		skd_buffer_stream_fini(&out);
	}

	if (has_module) {
		skd_ir_module_fini(&module);
	}
	if (has_ast) {
		bto_ast_fini(&ast);
	}
	for (size_t i = 0; i < loader.loaded_count; i++) {
		skd_ir_module_fini(&loader.loaded[i]);
	}
	res.status = (int32_t)status;
	res.diagnostics = ts_session_take_diag(&session);
	ts_session_fini(&session);
	return res;
}

TS_EXPORT Ternshift_Bento_Result ternshift_bento_link_spirv(
	const Ternshift_Bento_Module_Bytes*  modules,
	size_t                               module_count,
	const Ternshift_Bento_Spirv_Options* options)
{
	Ternshift_Bento_Result res;
	memset(&res, 0, sizeof res);
	if (!modules || module_count == 0 || module_count > TS_MAX_IMPORTS) {
		res.status = (int32_t)SKD_STATUS_INVALID;
		return res;
	}

	TS_Session session;
	if (!ts_session_init(&session)) {
		res.status = -1;
		return res;
	}

	SKDIRModule parsed[TS_MAX_IMPORTS];
	const SKDIRModule* ptrs[TS_MAX_IMPORTS];
	size_t parsed_count = 0;
	SKDStatus status = SKD_STATUS_OK;

	for (size_t i = 0; i < module_count && status == SKD_STATUS_OK; i++) {
		status = ts_read_module_bytes(&parsed[i], modules[i].data, modules[i].size, &session.ctx);
		ptrs[i] = &parsed[i];
		parsed_count++;
	}

	SKDIRModule linked;
	SKDBool has_linked = false;
	SKDIRModule* target_mod = &parsed[0];

	if (status == SKD_STATUS_OK && module_count > 1) {
		SKDLinkOptions lopts = skd_link_default_options();
		lopts.modules = skd_agg(SKDIRModules){ ptrs, module_count };
		status = skd_link(&lopts, &linked, &session.ctx);
		has_linked = true;
		if (status == SKD_STATUS_OK) {
			status = skd_ir_verify(&linked, &session.ctx);
		}
		target_mod = &linked;
	}

	if (status == SKD_STATUS_OK && options && options->feature_count > 0) {
		status = ts_instantiate_features(&session.ctx, target_mod,
			options->features, options->feature_count);
	}

	if (status == SKD_STATUS_OK) {
		SKDGenOptions gopts = skd_gen_default_options();
		gopts.target = SKD_STRING("spirv");
		gopts.entry = (options && options->entry && options->entry[0])
			? ts_cstr(options->entry)
			: SKD_STRING("main");
		gopts.environment = (options && options->environment && options->environment[0])
			? ts_cstr(options->environment)
			: SKD_STRING("vulkan1.2");
		const uint32_t flags = options ? options->flags : 0u;
		if (flags & TERNSHIFT_BENTO_OPT) {
			gopts.opt = SKD_OPT_ALL;
		}
		if (flags & TERNSHIFT_BENTO_MATH_ALL) {
			gopts.math_override = true;
			gopts.math_flags = (1u << SKD_IR_FAST_COUNT) - 1u;
		} else if (flags & TERNSHIFT_BENTO_MATH_CONTRACT) {
			gopts.math_override = true;
			gopts.math_flags = SKD_IR_FAST_ALLOWCONTRACT;
		}
		if (flags & TERNSHIFT_BENTO_VK_SCALAR_BLOCK_LAYOUT) {
			gopts.vk_scalar_block_layout = true;
		}
		if (flags & TERNSHIFT_BENTO_VK_INTEGER_DOT_PRODUCT) {
			gopts.vk_shader_integer_dot_product = true;
		}
		if (flags & TERNSHIFT_BENTO_VK_TRINARY_MINMAX) {
			gopts.vk_shader_trinary_minmax = true;
		}
		if (flags & TERNSHIFT_BENTO_VK_SUBGROUP_ROTATE) {
			gopts.vk_shader_subgroup_rotate = true;
		}
		if (flags & TERNSHIFT_BENTO_VK_MIXED_FLOAT_DOT_PRODUCT) {
			gopts.vk_shader_mixed_float_dot_product = true;
		}
		if (flags & TERNSHIFT_BENTO_VK_ATOMIC_FLOAT) {
			gopts.vk_shader_atomic_float = true;
		}
		if (flags & TERNSHIFT_BENTO_VK_SIGNED_ZERO_INF_NAN_PRESERVE) {
			gopts.vk_signed_zero_inf_nan_preserve = true;
		}

		SKDBufferStream code;
		skd_buffer_stream_init(&code, NULL, &TS_HEAP);
		status = skd_gen(&gopts, target_mod, &code.stream, &session.ctx);
		SKDString bytes;
		if (status == SKD_STATUS_OK) {
			status = skd_buffer_stream_result(&code, &bytes);
		}
		if (status == SKD_STATUS_OK) {
			const size_t n = skd_string_length(bytes);
			res.data = (uint8_t*)malloc(n);
			if (!res.data && n > 0) {
				status = SKD_STATUS_OOM;
			} else {
				if (n > 0) {
					memcpy(res.data, skd_slice_data(bytes), n);
				}
				res.size = n;
			}
		}
		skd_buffer_stream_fini(&code);
	}

	if (has_linked) {
		skd_ir_module_fini(&linked);
	}
	for (size_t i = 0; i < parsed_count; i++) {
		skd_ir_module_fini(&parsed[i]);
	}
	res.status = (int32_t)status;
	res.diagnostics = ts_session_take_diag(&session);
	ts_session_fini(&session);
	return res;
}

TS_EXPORT void ternshift_bento_result_free(Ternshift_Bento_Result* result) {
	if (!result) {
		return;
	}
	free(result->data);
	free(result->diagnostics);
	memset(result, 0, sizeof *result);
}
