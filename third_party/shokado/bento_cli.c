#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bento_shim.h"

static uint8_t* read_file(const char* path, size_t* out_size) {
	FILE* const f = fopen(path, "rb");
	if (!f) {
		fprintf(stderr, "bento-compile: cannot open '%s'\n", path);
		return NULL;
	}
	fseek(f, 0, SEEK_END);
	const long len = ftell(f);
	fseek(f, 0, SEEK_SET);
	if (len < 0) {
		fclose(f);
		return NULL;
	}
	uint8_t* const buf = (uint8_t*)malloc((size_t)len + 1);
	if (!buf) {
		fclose(f);
		return NULL;
	}
	if (len > 0 && fread(buf, 1, (size_t)len, f) != (size_t)len) {
		free(buf);
		fclose(f);
		return NULL;
	}
	buf[len] = '\0';
	fclose(f);
	*out_size = (size_t)len;
	return buf;
}

static int write_file(const char* path, const uint8_t* data, size_t size) {
	FILE* const f = fopen(path, "wb");
	if (!f) {
		fprintf(stderr, "bento-compile: cannot open '%s' for writing\n", path);
		return 1;
	}
	const int ok = (size == 0 || fwrite(data, 1, size, f) == size) && fclose(f) == 0;
	if (!ok) {
		fprintf(stderr, "bento-compile: failed writing '%s'\n", path);
		return 1;
	}
	return 0;
}

int main(int argc, char** argv) {
	int mode_sbc = 0;
	int mode_spirv = 0;
	const char* out_path = NULL;
	const char* entry = "main";
	const char* env = "vulkan1.2";
	uint32_t flags = TERNSHIFT_BENTO_OPT | TERNSHIFT_BENTO_MATH_CONTRACT;

	const char* import_dirs[32];
	size_t import_dir_count = 0;
	const char* inputs[64];
	size_t input_count = 0;
	Ternshift_Bento_Feature features[64];
	char* feature_copies[64];
	size_t feature_count = 0;

	for (int i = 1; i < argc; i++) {
		const char* arg = argv[i];
		if (strcmp(arg, "--compile-sbc") == 0) {
			mode_sbc = 1;
		} else if (strcmp(arg, "--link-spirv") == 0) {
			mode_spirv = 1;
		} else if (strcmp(arg, "-o") == 0 && i + 1 < argc) {
			out_path = argv[++i];
		} else if (strcmp(arg, "-I") == 0 && i + 1 < argc) {
			if (import_dir_count < 32) {
				import_dirs[import_dir_count++] = argv[++i];
			}
		} else if (strncmp(arg, "--entry=", 8) == 0) {
			entry = arg + 8;
		} else if (strncmp(arg, "--env=", 6) == 0) {
			env = arg + 6;
		} else if (strcmp(arg, "--no-opt") == 0) {
			flags &= ~TERNSHIFT_BENTO_OPT;
		} else if (strcmp(arg, "--strict-math") == 0) {
			flags &= ~(TERNSHIFT_BENTO_MATH_CONTRACT | TERNSHIFT_BENTO_MATH_ALL);
		} else if (strcmp(arg, "--fast-math") == 0) {
			flags |= TERNSHIFT_BENTO_MATH_ALL;
		} else if (strcmp(arg, "--vk-scalar-block-layout") == 0) {
			flags |= TERNSHIFT_BENTO_VK_SCALAR_BLOCK_LAYOUT;
		} else if (strcmp(arg, "--vk-integer-dot-product") == 0) {
			flags |= TERNSHIFT_BENTO_VK_INTEGER_DOT_PRODUCT;
		} else if (strcmp(arg, "--vk-trinary-minmax") == 0) {
			flags |= TERNSHIFT_BENTO_VK_TRINARY_MINMAX;
		} else if (strcmp(arg, "--vk-subgroup-rotate") == 0) {
			flags |= TERNSHIFT_BENTO_VK_SUBGROUP_ROTATE;
		} else if (strcmp(arg, "--vk-signed-zero-inf-nan-preserve") == 0) {
			flags |= TERNSHIFT_BENTO_VK_SIGNED_ZERO_INF_NAN_PRESERVE;
		} else if (strncmp(arg, "--feature=", 10) == 0) {
			if (feature_count < 64) {
				const size_t flen = strlen(arg + 10);
				char* copy = (char*)malloc(flen + 1);
				if (!copy) {
					return 1;
				}
				memcpy(copy, arg + 10, flen + 1);
				char* eq = strchr(copy, '=');
				char* dot = eq ? strchr(copy, '.') : NULL;
				if (!eq || !dot || dot > eq) {
					fprintf(stderr, "bento-compile: bad --feature '%s' (want Name.Field=Value)\n", arg + 10);
					free(copy);
					return 2;
				}
				*dot = '\0';
				*eq = '\0';
				feature_copies[feature_count] = copy;
				features[feature_count].feature = copy;
				features[feature_count].field = dot + 1;
				features[feature_count].value = eq + 1;
				feature_count++;
			}
		} else if (strcmp(arg, "--version") == 0) {
			printf("ternshift bento-compile (Shokado %s)\n", ternshift_bento_version());
			return 0;
		} else if (arg[0] == '-') {
			fprintf(stderr, "bento-compile: unknown option '%s'\n", arg);
			return 2;
		} else if (input_count < 64) {
			inputs[input_count++] = arg;
		}
	}

	int rc = 0;
	if (mode_sbc && !mode_spirv && input_count == 1 && out_path) {
		size_t src_len = 0;
		uint8_t* src = read_file(inputs[0], &src_len);
		if (!src) {
			return 1;
		}
		Ternshift_Bento_Result res = ternshift_bento_compile_sbc(
			inputs[0], (const char*)src, src_len, NULL, 0, import_dirs, import_dir_count);
		free(src);
		if (res.diagnostics) {
			fputs(res.diagnostics, stderr);
		}
		if (res.status != 0) {
			fprintf(stderr, "bento-compile: compile failed (status %d)\n", res.status);
			rc = 1;
		} else {
			rc = write_file(out_path, res.data, res.size);
		}
		ternshift_bento_result_free(&res);
	} else if (mode_spirv && !mode_sbc && input_count >= 1 && out_path) {
		Ternshift_Bento_Module_Bytes mods[64];
		uint8_t* owned[64];
		size_t loaded = 0;
		for (size_t i = 0; i < input_count; i++) {
			size_t sz = 0;
			owned[i] = read_file(inputs[i], &sz);
			if (!owned[i]) {
				rc = 1;
				break;
			}
			mods[i].data = owned[i];
			mods[i].size = sz;
			loaded++;
		}
		if (rc == 0) {
			Ternshift_Bento_Spirv_Options opts;
			memset(&opts, 0, sizeof opts);
			opts.entry = entry;
			opts.environment = env;
			opts.flags = flags;
			opts.features = features;
			opts.feature_count = feature_count;
			Ternshift_Bento_Result res = ternshift_bento_link_spirv(mods, loaded, &opts);
			if (res.diagnostics) {
				fputs(res.diagnostics, stderr);
			}
			if (res.status != 0) {
				fprintf(stderr, "bento-compile: link/spirv failed (status %d)\n", res.status);
				rc = 1;
			} else {
				rc = write_file(out_path, res.data, res.size);
			}
			ternshift_bento_result_free(&res);
		}
		for (size_t i = 0; i < loaded; i++) {
			free(owned[i]);
		}
	} else {
		fprintf(stderr,
			"usage:\n"
			"  bento-compile --compile-sbc [-I dir]... -o out.sbc in.bento\n"
			"  bento-compile --link-spirv [--entry=main] [--env=vulkan1.2] [--feature=F.K=V]... -o out.spv a.sbc...\n");
		rc = 2;
	}

	for (size_t i = 0; i < feature_count; i++) {
		free(feature_copies[i]);
	}
	return rc;
}
