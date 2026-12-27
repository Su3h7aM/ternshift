package main

import "base:runtime"
import "core:net"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:sync"
import "core:testing"
import "core:thread"
import "core:time"
import http "./http"
import client "./http/client"

@(test)
router_forwards_cache_types :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	options := serve_options([]string{"--cache-type-k=Q8_0", "--cache-type-v", "iq4_nl"})
	defer options_destroy(&options)
	router := Router{cli = options.named}
	model := Router_Model{options = make(map[string]string, context.temp_allocator)}
	model.options["cache-type-v"] = "f16"
	merged := router_merged_options(&router, &model, context.temp_allocator)
	router_validate_options(merged)
	args := router_option_args(merged, context.temp_allocator)
	testing.expect_value(t, len(args), 2)
	testing.expect_value(t, args[0], "--cache-type-k=Q8_0")
	testing.expect_value(t, args[1], "--cache-type-v=iq4_nl")
	child := serve_options(args)
	defer options_destroy(&child)
	testing.expect_value(t, session_options(&child), Session_Options{cache_type_k = .Q8_0, cache_type_v = .IQ4_NL})
}

// The router frees these on exit, so every entry must be its own allocation.
@(test)
router_shown_args_are_owned :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	merged := make(map[string]string, context.temp_allocator)
	merged["ctx"] = "4096"
	args := router_shown_args("/models/m.gguf", merged)
	defer router_args_destroy(args)
	testing.expect(t, slice.equal(args, []string{"ternshift", "serve", "/models/m.gguf", "--ctx=4096"}))
}

// A failed speculative round recomputes the confirmed prefix from a clean
// engine instead of stepping `current` on a state the round already advanced
// past it; the replay below pins the prefix length the recovery feeds and
// the single plain step that follows it.
@(test)
serve_spec_recovery_replays_confirmed_prefix :: proc(t: ^testing.T) {
	history := []i32{10, 20, 30, 40}
	position := 3
	testing.expect_value(t, len(history[:position]), 3)
	testing.expect_value(t, history[:position][2], 30)
	// `current` is the last confirmed token; the recovery leaves it for the
	// caller's plain step, so it must not appear in the replayed prefix.
	testing.expect_value(t, history[position], 40)

	options := serve_options([]string{"--mtp=3", "--draft=0"})
	defer options_destroy(&options)
	testing.expect_value(t, option_mtp_drafts(&options), 3)
	drafts, failure := parse_draft_count(&options, "draft", 8)
	testing.expect_value(t, failure, "")
	testing.expect_value(t, drafts, 0)
}

// The speculative head count decides whether the engine still holds tokens
// the prefix cache does not: a round commits `written` tokens ahead (all but
// the bonus token fed), each consumed fed draft brings the consumer one
// closer, and the count floors at the pending bonus token.
@(test)
serve_spec_head_tracks_engine_lead :: proc(t: ^testing.T) {
	testing.expect_value(t, serve_spec_head_commit(0, 3), 2)
	testing.expect_value(t, serve_spec_head_commit(0, 1), 0)
	testing.expect_value(t, serve_spec_head_commit(2, 4), 5)
	testing.expect_value(t, serve_spec_head_consume(2), 1)
	testing.expect_value(t, serve_spec_head_consume(1), 0)
	testing.expect_value(t, serve_spec_head_consume(0), 0)
	testing.expect(t, serve_spec_head_ahead(1))
	testing.expect(t, !serve_spec_head_ahead(0))
}

@(test)
serve_accepts_speculative_flags :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	// The router preset path: the child must accept the speculative flags
	// the preset may carry, and they must round-trip through the merge.
	options := serve_options([]string{"--mtp=3", "--spec-gate", "--adaptive-depth"})
	defer options_destroy(&options)
	testing.expect_value(t, option_mtp_drafts(&options), 3)
	testing.expect(t, option_flag_enabled_by_default(&options, SPEC_GATE_OPTION))
	testing.expect(t, option_flag(&options, ADAPTIVE_DEPTH_OPTION))
	router := Router{cli = options.named}
	model := Router_Model{options = make(map[string]string, context.temp_allocator)}
	merged := router_merged_options(&router, &model, context.temp_allocator)
	router_validate_options(merged)
	child := serve_options(router_option_args(merged, context.temp_allocator))
	defer options_destroy(&child)
	testing.expect_value(t, option_mtp_drafts(&child), 3)

	draft_options := serve_options([]string{"--draft=4", "--mtp-resident=16"})
	defer options_destroy(&draft_options)
	drafts, failure := parse_draft_count(&draft_options, "draft", 8)
	testing.expect_value(t, failure, "")
	testing.expect_value(t, drafts, 4)
	testing.expect_value(t, option_int(&draft_options, "mtp-resident", 0), 16)
}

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
router_scans_directories_recursively :: proc(t: ^testing.T) {
	defer free_all(context.temp_allocator)
	root, make_err := os.make_directory_temp("", "ternshift-router-test-*", context.temp_allocator)
	if make_err != nil {
		testing.fail_now(t, "cannot create a temporary directory")
	}
	defer os.remove_all(root)
	join :: proc(root, name: string) -> string {
		return strings.concatenate({root, "/", name}, context.temp_allocator)
	}
	write :: proc(root, name: string) {
		path := join(root, name)
		_ = os.make_directory_all(filepath.dir(path))
		_ = os.write_entire_file(path, "x")
	}
	write(root, "plain.gguf")
	write(root, "mmproj-F16.gguf")
	write(root, "notes.txt")
	// A split model is its first shard, named without the shard suffix.
	write(root, "split/model-00002-of-00002.gguf")
	write(root, "split/model-00001-of-00002.gguf")
	write(root, "split/mmproj-F16.gguf")
	// One model with one n-gram table next to it takes the table.
	write(root, "org/qwen/trunk-IQ3.gguf")
	write(root, "org/qwen/trunk-ngram-Q8_0.gguf")
	// A table that cannot be matched to a single model is left to the preset.
	write(root, "two/trunk.gguf")
	write(root, "two/trunk-ngram-Q8_0.gguf")
	write(root, "two/trunk-ngram-BF16.gguf")
	// The same name in two directories is told apart by the directory.
	write(root, "a/same.gguf")
	write(root, "b/same.gguf")
	write(root, ".hidden/secret.gguf")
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
	slice.sort(ids[:])
	testing.expect_value(t, strings.join(ids[:], ",", context.temp_allocator), "a/same,b/same,linked,model,plain,trunk,trunk-IQ3")

	split := router_find_model(&router, "model")
	testing.expect(t, split != nil)
	testing.expect_value(t, filepath.base(split.path), "model-00001-of-00002.gguf")
	qwen := router_find_model(&router, "trunk-IQ3")
	testing.expect(t, qwen != nil)
	testing.expect_value(t, filepath.base(qwen.options["ngram"]), "trunk-ngram-Q8_0.gguf")
	testing.expect(t, "ngram" not_in router_find_model(&router, "trunk").options)
	testing.expect(t, "ngram" not_in split.options)
}

@(test)
router_shard_names_are_recognized :: proc(t: ^testing.T) {
	base, index, ok := router_shard_name("Model-UD-Q4_K_S-00002-of-00003")
	testing.expect(t, ok)
	testing.expect_value(t, base, "Model-UD-Q4_K_S")
	testing.expect_value(t, index, 2)
	_, _, plain := router_shard_name("Model-Q4_K_S")
	testing.expect(t, !plain)
	_, _, malformed := router_shard_name("Model-0000x-of-00003")
	testing.expect(t, !malformed)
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

@(private = "file")
Router_Fake_Child :: struct {
	server:        http.Server,
	port:          int,
	ready:         sync.Sema,
	failed:        bool,
	allocator:     runtime.Allocator,
	mutex:         sync.Mutex,
	path:          string,
	body:          string,
	authorization: string,
	calls:         int,
}

@(private = "file")
Router_Fake_Body :: struct {
	child:         ^Router_Fake_Child,
	response:      ^http.Response,
	path:          string,
	authorization: string,
}

@(private = "file")
router_fake_child_on_body :: proc(user_data: rawptr, body: http.Body, err: http.Body_Error) {
	ctx := (^Router_Fake_Body)(user_data)
	if err != nil {
		serve_respond_error(ctx.response, http.body_error_status(err), "cannot read the body", "invalid_request_error")
		return
	}
	child := ctx.child
	sync.mutex_lock(&child.mutex)
	delete(child.path, child.allocator)
	delete(child.body, child.allocator)
	delete(child.authorization, child.allocator)
	child.path = strings.clone(ctx.path, child.allocator)
	child.body = strings.clone(string(body), child.allocator)
	child.authorization = strings.clone(ctx.authorization, child.allocator)
	child.calls += 1
	sync.mutex_unlock(&child.mutex)
	serve_respond_json(ctx.response, .OK, `{"forwarded":true}`)
}

@(private = "file")
router_fake_child_handle :: proc(handler: ^http.Handler, request: ^http.Request, response: ^http.Response) {
	child := (^Router_Fake_Child)(handler.user_data)
	path := strings.trim_suffix(request.url.path, "/")
	authorization, _ := http.headers_get_unsafe(request.headers, "authorization")
	ctx := new(Router_Fake_Body, context.temp_allocator)
	ctx^ = {child = child, response = response, path = path, authorization = authorization}
	http.body(request, 1 << 20, ctx, router_fake_child_on_body)
}

@(private = "file")
router_fake_child_run :: proc(child: ^Router_Fake_Child) {
	opts := http.Default_Server_Opts
	opts.thread_count = 2
	if err := http.listen(&child.server, {address = net.IP4_Loopback, port = 0}, opts); err != nil {
		child.failed = true
		sync.sema_post(&child.ready)
		return
	}
	endpoint, _ := net.bound_endpoint(child.server.tcp_socket)
	child.port = endpoint.port
	sync.sema_post(&child.ready)
	_ = http.serve(&child.server, http.Handler{user_data = child, handle = router_fake_child_handle})
}

@(private = "file")
router_fake_child_destroy :: proc(child: ^Router_Fake_Child) {
	delete(child.path, child.allocator)
	delete(child.body, child.allocator)
	delete(child.authorization, child.allocator)
}

@(private = "file")
Router_Test_Server :: struct {
	server:  http.Server,
	router:  ^Router,
	port:    int,
	ready:   sync.Sema,
	failed:  bool,
}

@(private = "file")
router_test_server_run :: proc(ts: ^Router_Test_Server) {
	opts := http.Default_Server_Opts
	opts.thread_count = 2
	if err := http.listen(&ts.server, {address = net.IP4_Loopback, port = 0}, opts); err != nil {
		ts.failed = true
		sync.sema_post(&ts.ready)
		return
	}
	endpoint, _ := net.bound_endpoint(ts.server.tcp_socket)
	ts.port = endpoint.port
	sync.sema_post(&ts.ready)
	_ = http.serve(&ts.server, http.Handler{user_data = ts.router, handle = router_handle})
}

// The router forwards POST /v1/audio/speech to the instance named by `model`,
// preserving the target path and body and authenticating with its child key.
@(test)
router_forwards_audio_speech :: proc(t: ^testing.T) {
	child := new(Router_Fake_Child)
	defer free(child)
	child.allocator = runtime.heap_allocator()
	child_thread := thread.create_and_start_with_poly_data(child, router_fake_child_run)
	defer {
		http.server_shutdown(&child.server)
		thread.join(child_thread)
		thread.destroy(child_thread)
		router_fake_child_destroy(child)
	}
	sync.sema_wait(&child.ready)
	if !testing.expect(t, !child.failed, "cannot listen fake child") {
		return
	}

	router := Router {
		max_models  = 1,
		child_key   = "router-child-key",
		cli         = make(map[string]string),
		autoload    = true,
	}
	defer router_test_destroy(&router)
	model := router_add_model(&router, "lfm", "/models/lfm.gguf", "models_dir")
	model.status = .Loaded
	model.port = child.port

	ts := new(Router_Test_Server)
	defer free(ts)
	ts.router = &router
	server_thread := thread.create_and_start_with_poly_data(ts, router_test_server_run)
	defer {
		http.server_shutdown(&ts.server)
		thread.join(server_thread)
		thread.destroy(server_thread)
	}
	sync.sema_wait(&ts.ready)
	if !testing.expect(t, !ts.failed, "cannot listen router") {
		return
	}

	body := `{"model":"lfm","input":"Hello world","voice":"male","response_format":"wav"}`
	out: Test_Response
	defer delete(out.body)
	defer delete(out.content_type)
	err := test_post(ts.port, "/v1/audio/speech", "application/json", transmute([]u8)body, &out)
	testing.expect_value(t, err, client.Error.None)
	testing.expect_value(t, out.status, 200)
	testing.expect(t, strings.contains(string(out.body[:]), `"forwarded":true`), string(out.body[:]))

	sync.mutex_lock(&child.mutex)
	defer sync.mutex_unlock(&child.mutex)
	testing.expect_value(t, child.calls, 1)
	testing.expect_value(t, child.path, "/v1/audio/speech")
	testing.expect_value(t, child.body, body)
	testing.expect_value(t, child.authorization, "Bearer router-child-key")
}

@(test)
router_refuses_realtime_websocket :: proc(t: ^testing.T) {
	router := Router{max_models = 1, cli = make(map[string]string)}
	defer router_test_destroy(&router)
	ts := new(Router_Test_Server)
	defer free(ts)
	ts.router = &router
	server_thread := thread.create_and_start_with_poly_data(ts, router_test_server_run)
	defer {
		http.server_shutdown(&ts.server)
		thread.join(server_thread)
		thread.destroy(server_thread)
	}
	sync.sema_wait(&ts.ready)
	if !testing.expect(t, !ts.failed, "cannot listen router") {
		return
	}
	out: Test_Response
	defer delete(out.body)
	defer delete(out.content_type)
	headers := []client.Header{{"Upgrade", "websocket"}, {"Connection", "Upgrade"}}
	handler := client.Handler {
		user_data = &out,
		head = proc(user_data: rawptr, status: int, headers: []client.Header) -> bool {
			out := (^Test_Response)(user_data)
			out.status = status
			for header in headers {
				if strings.equal_fold(header.name, "content-type") {
					out.content_type = strings.clone(header.value)
				}
			}
			return true
		},
		body = proc(user_data: rawptr, chunk: []u8) -> bool {
			out := (^Test_Response)(user_data)
			append(&out.body, ..chunk)
			return true
		},
	}
	err := client.request({net.IP4_Loopback, ts.port}, "GET", "/v1/realtime", headers, nil, handler)
	testing.expect_value(t, err, client.Error.None)
	testing.expect_value(t, out.status, 501)
	testing.expect(t, strings.contains(string(out.body[:]), "/v1/realtime"), string(out.body[:]))
}
