package main

import "core:os"
import "core:path/filepath"
import "core:strings"
import "core:testing"
import "core:time"

router_test_destroy :: proc(router: ^Router) {
	for model in router.models {
		for name, value in model.options {
			delete(name)
			delete(value)
		}
		delete(model.options)
		delete(model.id)
		delete(model.path)
		free(model)
	}
	delete(router.models)
	delete(router.cli)
}

@(test)
router_query_param_decodes_values :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	value, found := router_query_param("reload=1&model=ggml-org%2Fgemma%3AQ4_K_M&x=a+b", "model")
	testing.expect(t, found)
	testing.expect_value(t, value, "ggml-org/gemma:Q4_K_M")
	spaced, spaced_found := router_query_param("x=a+b", "x")
	testing.expect(t, spaced_found)
	testing.expect_value(t, spaced, "a b")
	_, missing := router_query_param("a=1", "b")
	testing.expect(t, !missing)
	flag, flag_found := router_query_param("reload", "reload")
	testing.expect(t, flag_found)
	testing.expect_value(t, flag, "")
}

@(test)
router_option_args_are_sorted_and_explicit :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	merged := make(map[string]string, context.temp_allocator)
	merged["temp"] = "0.2"
	merged["ctx"] = "4096"
	args := router_option_args(merged, context.temp_allocator)
	testing.expect_value(t, len(args), 2)
	testing.expect_value(t, args[0], "--ctx=4096")
	testing.expect_value(t, args[1], "--temp=0.2")
}

@(test)
router_preset_merges_global_model_and_command_line :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	router := Router {
		cli = make(map[string]string),
	}
	defer router_test_destroy(&router)
	router.cli["threads"] = "6"
	known := router_add_model(&router, "known", "/models/known.gguf", "models_dir")
	preset := `
version = 1

[*]
c = 4096
temp = 0.5

; options for a model that --models-dir found
[known]
temp = 0.1
load-on-startup = true
stop-timeout = 30

# a model that only the preset knows
[custom]
model = /models/custom.gguf
top-k = 10
`
	router_apply_preset(&router, preset)
	testing.expect_value(t, len(router.models), 2)
	testing.expect_value(t, known.options["ctx"], "4096")
	testing.expect_value(t, known.options["temp"], "0.1")
	testing.expect(t, known.load_on_startup)
	testing.expect_value(t, known.stop_timeout, 30 * time.Second)
	testing.expect(t, "load-on-startup" not_in known.options)

	custom := router_find_model(&router, "custom")
	testing.expect(t, custom != nil)
	testing.expect_value(t, custom.path, "/models/custom.gguf")
	testing.expect_value(t, custom.source, "preset")
	testing.expect_value(t, custom.options["temp"], "0.5")
	testing.expect_value(t, custom.options["top-k"], "10")
	testing.expect(t, !custom.load_on_startup)
	testing.expect_value(t, custom.stop_timeout, ROUTER_STOP_TIMEOUT)

	merged := router_merged_options(&router, known, context.temp_allocator)
	testing.expect_value(t, merged["threads"], "6")
	testing.expect_value(t, merged["temp"], "0.1")
	// The router's command line wins over the preset.
	router.cli["temp"] = "0.9"
	again := router_merged_options(&router, known, context.temp_allocator)
	testing.expect_value(t, again["temp"], "0.9")
}

@(test)
router_scans_files_directories_and_links :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	root, make_err := os.make_directory_temp("", "ternshift-router-test-*", context.temp_allocator)
	if make_err != nil {
		testing.fail_now(t, "cannot create a temporary directory")
	}
	defer os.remove_all(root)
	write :: proc(path: string) {
		_ = os.write_entire_file(path, "x")
	}
	join :: proc(root, name: string) -> string {
		return strings.concatenate({root, "/", name}, context.temp_allocator)
	}
	write(join(root, "plain.gguf"))
	write(join(root, "mmproj-F16.gguf"))
	write(join(root, "notes.txt"))
	_ = os.make_directory(join(root, "split"))
	write(join(root, "split/model-00002-of-00002.gguf"))
	write(join(root, "split/model-00001-of-00002.gguf"))
	write(join(root, "split/mmproj-F16.gguf"))
	_ = os.make_directory(join(root, "empty"))
	_ = os.symlink(join(root, "plain.gguf"), join(root, "linked.gguf"))

	router := Router {
		models_dir = root,
		cli        = make(map[string]string),
	}
	defer router_test_destroy(&router)
	router_scan_models_dir(&router)
	ids := make([dynamic]string, context.temp_allocator)
	for model in router.models {
		append(&ids, model.id)
	}
	testing.expect_value(t, strings.join(ids[:], ",", context.temp_allocator), "linked,plain,split")
	split := router_find_model(&router, "split")
	testing.expect(t, split != nil)
	testing.expect_value(t, filepath.base(split.path), "model-00001-of-00002.gguf")
}

@(test)
router_model_list_reports_status_and_failures :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	router := Router {
		max_models = 1,
		autoload   = true,
		cli        = make(map[string]string),
	}
	defer router_test_destroy(&router)
	model := router_add_model(&router, "m", "/models/m.gguf", "models_dir")
	listing := router_models_json(&router, context.temp_allocator)
	testing.expect(t, strings.contains(listing, `"id":"m"`))
	testing.expect(t, strings.contains(listing, `"status":{"value":"unloaded","args":[]}`))
	model.status = .Loaded
	model.args = []string{"ternshift", "serve", "/models/m.gguf"}
	listing = router_models_json(&router, context.temp_allocator)
	testing.expect(t, strings.contains(listing, `"value":"loaded","args":["ternshift","serve","/models/m.gguf"]`))
	model.status = .Unloaded
	model.failed = true
	model.exit_code = 1
	listing = router_models_json(&router, context.temp_allocator)
	testing.expect(t, strings.contains(listing, `"exit_code":1,"failed":true`))
	model.args = nil
	props := router_props_json(&router, context.temp_allocator)
	testing.expect(t, strings.contains(props, `"role":"router"`))
	testing.expect(t, strings.contains(props, `"max_instances":1`))
}
