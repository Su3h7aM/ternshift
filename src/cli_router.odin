package main

import "base:runtime"
import "core:fmt"
import "core:math/rand"
import "core:mem"
import "core:nbio"
import "core:net"
import "core:os"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:sync"
import "core:sys/linux"
import "core:thread"
import "core:time"
import chat "./chat"
import gguf "./gguf"
import http "./http"
import client "./http/client"
import mmproj "./mmproj"

// The router is `ternshift serve` started without a model file. It lists the
// models it finds, starts a `ternshift serve` child for each one on demand and
// forwards requests to the child that the request names, the way llama.cpp's
// `llama-server` does in router mode. The router never touches a GPU; a model
// that crashes takes down its own process and nothing else.

// ROUTER_ONLY_OPTIONS are the serve options the router owns. They are never
// passed on to a model instance.
ROUTER_ONLY_OPTIONS :: []string{"host", "port", "api-key", "alias", "models-dir", "models-preset", "models-max", "no-models-autoload"}

// ROUTER_MODELS_MAX_DEFAULT is how many models stay loaded at once. llama.cpp
// defaults to 4, but it sizes each model's context to the free device memory.
// A ternshift instance claims the device for itself, so the default is one.
ROUTER_MODELS_MAX_DEFAULT :: 1

// ROUTER_STOP_TIMEOUT is how long an unloading model may take to exit before
// it is killed.
ROUTER_STOP_TIMEOUT :: 10 * time.Second

Router_Status :: enum u8 {
	Unloaded,
	Loading,
	Loaded,
}

router_status_string :: proc(status: Router_Status) -> string {
	switch status {
	case .Unloaded:
		return "unloaded"
	case .Loading:
		return "loading"
	case .Loaded:
		return "loaded"
	}
	return "unloaded"
}

// Router_Model is one model the router can start. The fields after `options`
// belong to the router and change under Router.mutex.
Router_Model :: struct {
	id:              string,
	path:            string,
	source:          string,
	// context_length is the context of the model file, or 0 when unknown.
	context_length:  int,
	// image and audio tell what a chat can attach, from the --mmproj file.
	image, audio:    bool,
	// options are the serve options of this model's preset, `[*]` merged in.
	options:         map[string]string,
	load_on_startup: bool,
	stop_timeout:    time.Duration,
	status:          Router_Status,
	started:         time.Tick,
	port:            int,
	process:         os.Process,
	args:            []string,
	unloading:       bool,
	kill_at:         time.Tick,
	failed:          bool,
	exit_code:       int,
	// active counts the requests being served, so a busy model is never evicted.
	active:          int,
	last_used:       time.Tick,
	monitor:         ^thread.Thread,
}

Router :: struct {
	server:       http.Server,
	mutex:        sync.Mutex,
	// changed is signalled whenever a model changes status.
	changed:      sync.Cond,
	models:       [dynamic]^Router_Model,
	exe:          string,
	api_key:      string,
	// child_key is the secret the router presents to its instances, so another
	// local process cannot use them directly.
	child_key:    string,
	models_dir:   string,
	preset_path:  string,
	max_models:   int,
	autoload:     bool,
	stopping:     bool,
	// cli holds the serve options of the router's own command line that every
	// instance inherits.
	cli:          map[string]string,
	// events are the `/models/sse` subscribers.
	events:       [dynamic]^http.Stream,
	last_event:   string,
}

// command_router runs the router until SIGINT.
command_router :: proc(options: ^Options) {
	router := new(Router)
	defer free(router)
	router.autoload = !option_flag(options, "no-models-autoload")
	router.max_models = option_int(options, "models-max", ROUTER_MODELS_MAX_DEFAULT)
	if router.max_models < 0 {
		fail("--models-max must not be negative")
	}
	router.models_dir = option_string(options, "models-dir", "")
	router.preset_path = option_string(options, "models-preset", "")
	if router.models_dir == "" && router.preset_path == "" {
		fail("serve needs a GGUF path, --models-dir or --models-preset")
	}
	router.api_key = option_string(options, "api-key", os.get_env("TERNSHIFT_API_KEY", context.temp_allocator))
	exe, exe_err := os.get_executable_path(context.allocator)
	if exe_err != nil {
		fail("cannot find the ternshift executable")
	}
	router.exe = exe
	router.child_key = fmt.aprintf("%x%x", rand.uint64(), rand.uint64())
	router.cli = make(map[string]string)
	for name, value in options.named {
		if !slice.contains(ROUTER_ONLY_OPTIONS, name) {
			router.cli[name] = value
		}
	}
	// An option that does not parse is the user's to fix now, not on the
	// first request.
	router_validate_options(router.cli)
	router_load_models(router)
	defer router_destroy(router)

	host := option_string(options, "host", "127.0.0.1")
	port := option_int(options, "port", 9931)
	if port <= 0 || port > 65535 {
		fail("--port needs a number from 1 to 65535")
	}
	address, address_ok := serve_parse_host(host)
	if !address_ok {
		fail(fmt.tprintf("--host needs an IP address or localhost, got %q", host))
	}
	opts := http.Default_Server_Opts
	opts.thread_count = SERVE_HTTP_THREADS
	if err := http.listen(&router.server, {address = address, port = port}, opts); err != nil {
		fail(fmt.tprintf("cannot listen on %s:%d: %v", host, port, err))
	}
	if err := http.server_shutdown_on_interrupt(&router.server); err != nil {
		fail(fmt.tprintf("cannot watch for SIGINT: %v", err))
	}
	fmt.eprintfln("ternshift: router at http://%s:%d/v1 with %d models (at most %d loaded)", host, port, len(router.models), router.max_models)
	for model in router.models {
		if model.load_on_startup {
			router_load_async(router, model)
		}
	}
	handler := http.Handler {
		user_data = router,
		handle    = router_handle,
	}
	// An open event stream or a loading model would keep the server from
	// finishing its shutdown, so a watcher ends them as soon as it starts.
	watcher := thread.create_and_start_with_poly_data(router, router_watch_shutdown)
	if err := http.serve(&router.server, handler); err != nil {
		fmt.eprintfln("ternshift: router stopped: %v", err)
	}
	router_unload_all(router)
	thread.join(watcher)
	thread.destroy(watcher)
}

// router_watch_shutdown waits for the server to start closing, then asks every
// instance to exit and ends the event streams. It returns once that is done.
@(private)
router_watch_shutdown :: proc(router: ^Router) {
	for !http.server_closing(&router.server) {
		time.sleep(50 * time.Millisecond)
	}
	router_begin_stop(router)
}

// router_validate_options parses serve options the way a serve child will,
// so a typo is reported by the router instead of by every instance.
@(private)
router_validate_options :: proc(merged: map[string]string) {
	args := router_option_args(merged, context.temp_allocator)
	probe := serve_options(args)
	_ = session_options(&probe)
	options_destroy(&probe)
}

// router_option_args turns options into `--name=value` arguments in a fixed
// order.
@(private)
router_option_args :: proc(merged: map[string]string, allocator := context.allocator) -> []string {
	names := make([dynamic]string, context.temp_allocator)
	for name in merged {
		append(&names, name)
	}
	slice.sort(names[:])
	args := make([]string, len(names), allocator)
	for name, index in names {
		args[index] = fmt.aprintf("--%s=%s", name, merged[name], allocator = allocator)
	}
	return args
}

// router_shown_args builds the command the model list shows. It leaves out the
// secrets and the port. The caller owns the strings.
@(private)
router_shown_args :: proc(path: string, merged: map[string]string) -> []string {
	options := router_option_args(merged)
	defer delete(options)
	shown := make([]string, 3+len(options))
	shown[0] = strings.clone("ternshift")
	shown[1] = strings.clone("serve")
	shown[2] = strings.clone(path)
	copy(shown[3:], options)
	return shown
}

@(private)
router_args_destroy :: proc(args: []string) {
	for argument in args {
		delete(argument)
	}
	delete(args)
}

// router_destroy frees what the router owns after every instance has exited.
@(private)
router_destroy :: proc(router: ^Router) {
	for model in router.models {
		for name, value in model.options {
			delete(name)
			delete(value)
		}
		delete(model.options)
		router_args_destroy(model.args)
		delete(model.id)
		delete(model.path)
		free(model)
	}
	delete(router.models)
	delete(router.cli)
	delete(router.events)
	delete(router.last_event)
	delete(router.child_key)
	delete(router.exe)
}

// ---------------------------------------------------------------------------
// Model discovery and presets

// router_load_models fills router.models from --models-dir and then applies
// --models-preset on top.
@(private)
router_load_models :: proc(router: ^Router) {
	if router.models_dir != "" {
		router_scan_models_dir(router)
	}
	if router.preset_path != "" {
		data, read_err := os.read_entire_file(router.preset_path, context.allocator)
		if read_err != nil {
			fail(fmt.tprintf("cannot read --models-preset %s: %v", router.preset_path, read_err))
		}
		defer delete(data)
		router_apply_preset(router, string(data))
	}
	router_read_inputs(router)
}

// router_read_inputs finds what a chat can attach to each model. The options of
// the models must be complete. A projector that cannot be read counts as none:
// the instance reports the error when it loads the model.
@(private)
router_read_inputs :: proc(router: ^Router) {
	for index := 0; ; index += 1 {
		model: ^Router_Model
		if sync.mutex_guard(&router.mutex) {
			if index >= len(router.models) {
				return
			}
			model = router.models[index]
		}
		path, found := router_merged_options(router, model, context.temp_allocator)["mmproj"]
		if !found {
			continue
		}
		image, audio, _ := mmproj.chat_inputs(path)
		if sync.mutex_guard(&router.mutex) {
			model.image, model.audio = image, audio
		}
	}
}

// ROUTER_SCAN_DEPTH bounds the directory walk, which also ends a symbolic link
// that points back up the tree.
ROUTER_SCAN_DEPTH :: 8

// Router_Found is a model file found while walking --models-dir. The strings
// belong to the entry.
@(private)
Router_Found :: struct {
	id:    string,
	path:  string,
	dir:   string,
	// ngram is the n-gram table that sits next to the model, when there is
	// exactly one.
	ngram: string,
}

@(private)
router_found_destroy :: proc(found: ^[dynamic]Router_Found) {
	for entry in found {
		delete(entry.id)
		delete(entry.path)
		delete(entry.dir)
		delete(entry.ngram)
	}
	delete(found^)
}

// router_scan_models_dir adds the models found under --models-dir, which is
// searched recursively. See router_walk for what counts as a model.
@(private)
router_scan_models_dir :: proc(router: ^Router) {
	found := make([dynamic]Router_Found)
	defer router_found_destroy(&found)
	router_walk(router.models_dir, router.models_dir, 0, &found)
	// Two models with the same name in different directories are told apart
	// by their directory.
	duplicated := make([]bool, len(found), context.temp_allocator)
	for entry, index in found {
		for other, other_index in found {
			if other_index != index && other.id == entry.id {
				duplicated[index] = true
			}
		}
	}
	for &entry, index in found {
		if !duplicated[index] {
			continue
		}
		relative := strings.trim_left(strings.trim_prefix(entry.dir, router.models_dir), "/")
		if relative != "" {
			renamed := strings.concatenate({relative, "/", entry.id})
			delete(entry.id)
			entry.id = renamed
		}
	}
	for entry in found {
		if router_find_model(router, entry.id) != nil {
			continue
		}
		model := router_add_model(router, entry.id, entry.path, "models_dir")
		if entry.ngram != "" {
			router_set_preset_option(model, "ngram", entry.ngram)
		}
	}
}

// router_walk collects the models of one directory and then of its
// subdirectories. A model is a .gguf file; a split model is its first shard
// (`name-00001-of-00003.gguf`) and takes the name without the shard suffix.
// Projector files (`mmproj*`) are not models. A file with `ngram` in its name
// is the n-gram table of a Qwen4 trunk: it is passed as --ngram when it is the
// only table and the only model of its directory, and otherwise the preset
// has to say which one.
@(private)
router_walk :: proc(root, directory: string, depth: int, found: ^[dynamic]Router_Found) {
	entries, err := os.read_all_directory_by_path(directory, context.allocator)
	if err != nil {
		if depth == 0 {
			fail(fmt.tprintf("cannot read --models-dir %s: %v", directory, err))
		}
		return
	}
	defer os.file_info_slice_delete(entries, context.allocator)
	slice.sort_by(entries, proc(a, b: os.File_Info) -> bool {return a.name < b.name})
	first := len(found)
	tables := make([dynamic]string, context.temp_allocator)
	subdirectories := make([dynamic]string, context.temp_allocator)
	for entry in entries {
		if strings.has_prefix(entry.name, ".") {
			continue
		}
		#partial switch router_entry_type(entry) {
		case .Regular:
			if !strings.has_suffix(entry.name, ".gguf") || strings.has_prefix(entry.name, "mmproj") {
				continue
			}
			if strings.contains(strings.to_lower(entry.name, context.temp_allocator), "ngram") {
				append(&tables, entry.fullpath)
				continue
			}
			stem := strings.trim_suffix(entry.name, ".gguf")
			if base, index, is_shard := router_shard_name(stem); is_shard {
				if index != 1 {
					continue
				}
				stem = base
			}
			append(found, Router_Found{id = strings.clone(stem), path = strings.clone(entry.fullpath), dir = strings.clone(directory)})
		case .Directory:
			append(&subdirectories, strings.clone(entry.fullpath, context.temp_allocator))
		}
	}
	models := len(found) - first
	switch {
	case models == 1 && len(tables) == 1:
		found[first].ngram = strings.clone(tables[0])
	case models > 0 && len(tables) > 0:
		fmt.eprintfln(
			"ternshift: %s holds %d models and %d n-gram tables; set `ngram` for the Qwen4 model in --models-preset",
			directory, models, len(tables),
		)
	}
	if depth < ROUTER_SCAN_DEPTH {
		for subdirectory in subdirectories {
			router_walk(root, subdirectory, depth + 1, found)
		}
	}
}

// router_shard_name splits `name-00002-of-00003` into the name and the shard
// number.
@(private)
router_shard_name :: proc(stem: string) -> (base: string, index: int, ok: bool) {
	SUFFIX :: len("-00001-of-00003")
	if len(stem) <= SUFFIX {
		return
	}
	suffix := stem[len(stem) - SUFFIX:]
	if suffix[0] != '-' || suffix[6:10] != "-of-" {
		return
	}
	for position in ([]int{1, 2, 3, 4, 5, 10, 11, 12, 13, 14}) {
		if suffix[position] < '0' || suffix[position] > '9' {
			return
		}
	}
	for position in 1 ..= 5 {
		index = index * 10 + int(suffix[position] - '0')
	}
	return stem[:len(stem) - SUFFIX], index, true
}

// router_entry_type is the type of a directory entry, following a symbolic
// link to what it points at, so a models directory of links works.
@(private)
router_entry_type :: proc(entry: os.File_Info) -> os.File_Type {
	if entry.type != .Symlink {
		return entry.type
	}
	target, err := os.stat(entry.fullpath, context.temp_allocator)
	if err != nil {
		return .Undetermined
	}
	return target.type
}

@(private)
router_add_model :: proc(router: ^Router, id, path, source: string) -> ^Router_Model {
	model := new(Router_Model)
	model.id = strings.clone(id)
	model.path = strings.clone(path)
	model.context_length = router_context_length(path)
	model.source = source
	model.options = make(map[string]string)
	model.stop_timeout = ROUTER_STOP_TIMEOUT
	sync.mutex_lock(&router.mutex)
	append(&router.models, model)
	sync.mutex_unlock(&router.mutex)
	return model
}

// router_context_length reads the context length from the header of a model
// file. It returns 0 for a file that it cannot read: the instance reports the
// error when it loads the model.
@(private)
router_context_length :: proc(path: string) -> int {
	file, err := gguf.open(path, .Cold_Fd)
	if err != .None {
		return 0
	}
	defer gguf.close(file)
	architecture, has_architecture := gguf.get_string(file, "general.architecture")
	if !has_architecture {
		return 0
	}
	length, _ := gguf.get_u32(file, fmt.tprintf("%s.context_length", architecture))
	return int(length)
}

// router_model_ctx is the context that the instance of a model has, or 0 when
// the router does not know it. It is the same before and after the load.
@(private)
router_model_ctx :: proc(router: ^Router, model: ^Router_Model) -> int {
	if model.context_length == 0 {
		return 0
	}
	ctx := SERVE_CTX_DEFAULT
	if value, found := router_merged_options(router, model, context.temp_allocator)["ctx"]; found {
		parsed, ok := strconv.parse_int(value)
		if !ok || parsed <= 0 {
			return 0
		}
		ctx = parsed
	}
	return clamp_positions(ctx, model.context_length)
}

// router_find_model looks a model up by id. Models are only ever added, so
// the pointer stays valid; the list itself changes under the mutex.
@(private)
router_find_model :: proc(router: ^Router, id: string) -> ^Router_Model {
	sync.mutex_lock(&router.mutex)
	defer sync.mutex_unlock(&router.mutex)
	return router_find_model_locked(router, id)
}

@(private)
router_find_model_locked :: proc(router: ^Router, id: string) -> ^Router_Model {
	for model in router.models {
		if model.id == id {
			return model
		}
	}
	return nil
}

// router_apply_preset reads an INI file of model presets. A `[*]` section
// holds options for every model; any other section is a model, either one
// found in --models-dir (its options are added) or a new one with a `model`
// path. Keys are serve option names without the dashes.
@(private)
router_apply_preset :: proc(router: ^Router, text: string) {
	Section :: struct {
		name:    string,
		options: map[string]string,
	}
	sections := make([dynamic]Section, context.temp_allocator)
	current := -1
	text := text
	for raw_line in strings.split_lines_iterator(&text) {
		line := strings.trim_space(raw_line)
		if line == "" || line[0] == ';' || line[0] == '#' {
			continue
		}
		if line[0] == '[' && line[len(line) - 1] == ']' {
			append(&sections, Section{name = strings.trim_space(line[1:len(line) - 1]), options = make(map[string]string, context.temp_allocator)})
			current = len(sections) - 1
			continue
		}
		separator := strings.index_byte(line, '=')
		if separator <= 0 {
			fail(fmt.tprintf("--models-preset: cannot read line %q", line))
		}
		key := router_preset_key(strings.trim_space(line[:separator]))
		value := strings.trim_space(line[separator + 1:])
		if current < 0 {
			// Top-level keys, such as `version`, carry no model options.
			continue
		}
		sections[current].options[key] = value
	}
	global: map[string]string
	for section in sections {
		if section.name == "*" {
			global = section.options
		}
	}
	for section in sections {
		if section.name == "*" {
			continue
		}
		model := router_find_model(router, section.name)
		if model == nil {
			path, has_path := section.options["model"]
			if !has_path {
				fail(fmt.tprintf("--models-preset: [%s] is not a model in --models-dir and has no `model` path", section.name))
			}
			model = router_add_model(router, section.name, path, "preset")
		} else if path, has_path := section.options["model"]; has_path {
			delete(model.path)
			model.path = strings.clone(path)
			model.context_length = router_context_length(path)
		}
		for name, value in global {
			router_set_preset_option(model, name, value)
		}
		for name, value in section.options {
			router_set_preset_option(model, name, value)
		}
	}
	// Models of --models-dir that have no section still get the `[*]` options.
	for model in router.models {
		for name, value in global {
			if name not_in model.options {
				router_set_preset_option(model, name, value)
			}
		}
	}
	// A preset that does not parse is reported now.
	for model in router.models {
		router_validate_options(router_merged_options(router, model, context.temp_allocator))
	}
}

@(private)
router_preset_key :: proc(raw: string) -> string {
	key := strings.trim_left(raw, "-")
	switch key {
	case "c":
		return "ctx"
	case "t":
		return "threads"
	case "m":
		return "model"
	}
	return key
}

// router_set_preset_option stores a preset key. Keys that steer the router
// rather than the instance are consumed here.
@(private)
router_set_preset_option :: proc(model: ^Router_Model, name, value: string) {
	switch name {
	case "model", "version":
	case "load-on-startup":
		model.load_on_startup = value == "true" || value == "1" || value == "yes" || value == "on"
	case "stop-timeout":
		seconds := 0
		for character in value {
			if character < '0' || character > '9' {
				fail(fmt.tprintf("--models-preset: stop-timeout of [%s] needs a number of seconds", model.id))
			}
			seconds = seconds * 10 + int(character - '0')
		}
		model.stop_timeout = time.Duration(seconds) * time.Second
	case:
		if old, found := model.options[name]; found {
			delete(old)
			model.options[name] = strings.clone(value)
		} else {
			model.options[strings.clone(name)] = strings.clone(value)
		}
	}
}

// router_merged_options combines the model's preset with the router's own
// command line. The command line wins, as in llama.cpp.
@(private)
router_merged_options :: proc(router: ^Router, model: ^Router_Model, allocator := context.allocator) -> map[string]string {
	merged := make(map[string]string, allocator)
	for name, value in model.options {
		merged[name] = value
	}
	for name, value in router.cli {
		merged[name] = value
	}
	return merged
}

// ---------------------------------------------------------------------------
// Instances

// router_pick_port asks the kernel for a free loopback port.
@(private)
router_pick_port :: proc() -> int {
	socket, err := net.listen_tcp({net.IP4_Loopback, 0})
	if err != nil {
		return 0
	}
	defer net.close(socket)
	endpoint, endpoint_err := net.bound_endpoint(socket)
	if endpoint_err != nil {
		return 0
	}
	return endpoint.port
}

// router_spawn starts the instance of a model. Router.mutex must be held.
@(private)
router_spawn :: proc(router: ^Router, model: ^Router_Model) -> bool {
	port := router_pick_port()
	if port == 0 {
		model.failed = true
		return false
	}
	merged := router_merged_options(router, model, context.temp_allocator)
	options := router_option_args(merged, context.allocator)
	defer {
		for option in options {
			delete(option)
		}
		delete(options)
	}
	command := make([dynamic]string, context.temp_allocator)
	append(&command, router.exe, "serve", model.path)
	append(&command, "--host=127.0.0.1", fmt.tprintf("--port=%d", port), fmt.tprintf("--alias=%s", model.id), fmt.tprintf("--api-key=%s", router.child_key))
	append(&command, ..options)
	process, err := os.process_start(
		{
			command = command[:],
			stdout  = os.stderr,
			stderr  = os.stderr,
		},
	)
	if err != nil {
		fmt.eprintfln("ternshift: cannot start the instance of %s: %v", model.id, err)
		model.failed = true
		model.exit_code = 127
		return false
	}
	router_args_destroy(model.args)
	model.args = router_shown_args(model.path, merged)
	model.process = process
	model.port = port
	model.status = .Loading
	model.started = time.tick_now()
	model.failed = false
	model.exit_code = 0
	model.unloading = false
	model.last_used = time.tick_now()
	if model.monitor != nil {
		thread.join(model.monitor)
		thread.destroy(model.monitor)
	}
	model.monitor = thread.create_and_start_with_poly_data2(model, router, router_monitor)
	fmt.eprintfln("ternshift: [%s] loading %s on port %d", model.id, model.path, port)
	router_notify_locked(router, model)
	return true
}

// router_monitor watches one instance from start to exit: it marks the model
// loaded once the instance accepts connections, enforces the kill deadline of
// an unload and records how the instance ended.
@(private)
router_monitor :: proc(model: ^Router_Model, router: ^Router) {
	for {
		sync.mutex_lock(&router.mutex)
		probing := model.status == .Loading
		port := model.port
		process := model.process
		kill_due := model.unloading && time.tick_since(model.kill_at) >= 0
		sync.mutex_unlock(&router.mutex)

		if kill_due {
			_ = os.process_kill(process)
		}
		if probing {
			if socket, err := net.dial_tcp_from_endpoint({net.IP4_Loopback, port}); err == nil {
				net.close(socket)
				sync.mutex_lock(&router.mutex)
				if model.status == .Loading {
					model.status = .Loaded
					model.last_used = time.tick_now()
					fmt.eprintfln("ternshift: [%s] loaded in %.1f s", model.id, time.duration_seconds(time.tick_since(model.started)))
					router_notify_locked(router, model)
					sync.cond_broadcast(&router.changed)
				}
				sync.mutex_unlock(&router.mutex)
			}
		}
		state, wait_err := os.process_wait(process, 100 * time.Millisecond)
		if wait_err == .Timeout {
			continue
		}
		sync.mutex_lock(&router.mutex)
		model.status = .Unloaded
		model.port = 0
		model.failed = !model.unloading && !(state.exited && state.success)
		model.exit_code = state.exit_code
		model.unloading = false
		router_notify_locked(router, model)
		sync.cond_broadcast(&router.changed)
		sync.mutex_unlock(&router.mutex)
		if model.failed {
			fmt.eprintfln("ternshift: [%s] instance exited with code %d", model.id, model.exit_code)
		} else {
			fmt.eprintfln("ternshift: [%s] unloaded", model.id)
		}
		return
	}
}

// router_request_unload asks a running instance to exit; it is killed when it
// takes longer than the model's stop timeout. Router.mutex must be held.
@(private)
router_request_unload :: proc(model: ^Router_Model) {
	if model.status == .Unloaded || model.unloading {
		return
	}
	model.unloading = true
	fmt.eprintfln("ternshift: [%s] unloading", model.id)
	model.kill_at = time.tick_add(time.tick_now(), model.stop_timeout)
	_ = linux.kill(linux.Pid(model.process.pid), .SIGINT)
}

// router_running counts the instances that hold a device. Router.mutex held.
@(private)
router_running :: proc(router: ^Router) -> int {
	count := 0
	for model in router.models {
		if model.status != .Unloaded {
			count += 1
		}
	}
	return count
}

// Router_Load_Error says why a model cannot serve a request.
Router_Load_Error :: enum u8 {
	None,
	Not_Loaded,
	Failed,
	Stopping,
}

// router_acquire makes the model ready and marks it busy; the caller must call
// router_release. With `load` false a model that is not loaded is refused.
// It blocks while the model loads, so it never runs on a server thread.
@(private)
router_acquire :: proc(router: ^Router, model: ^Router_Model, load: bool) -> (port: int, err: Router_Load_Error) {
	sync.mutex_lock(&router.mutex)
	defer sync.mutex_unlock(&router.mutex)
	for {
		if router.stopping {
			return 0, .Stopping
		}
		switch {
		case model.status == .Loaded && !model.unloading:
			model.active += 1
			model.last_used = time.tick_now()
			return model.port, .None
		case model.status == .Loading && !model.unloading:
			sync.cond_wait(&router.changed, &router.mutex)
		case model.status != .Unloaded:
			// It is on its way out; wait for it, then start it again.
			if !load {
				return 0, .Not_Loaded
			}
			sync.cond_wait(&router.changed, &router.mutex)
		case:
			if !load {
				return 0, .Not_Loaded
			}
			if !router_make_room(router, model) {
				continue
			}
			if !router_spawn(router, model) {
				return 0, .Failed
			}
		}
		if model.status == .Unloaded && model.failed {
			return 0, .Failed
		}
	}
}

// router_make_room unloads the least recently used idle models until a new
// instance fits under --models-max. It reports false after it waited, so the
// caller looks at the state again. Router.mutex must be held.
@(private)
router_make_room :: proc(router: ^Router, model: ^Router_Model) -> bool {
	if router.max_models == 0 || router_running(router) < router.max_models {
		return true
	}
	victim: ^Router_Model
	for other in router.models {
		if other == model || other.status != .Loaded || other.unloading || other.active > 0 {
			continue
		}
		if victim == nil || time.tick_diff(other.last_used, victim.last_used) > 0 {
			victim = other
		}
	}
	if victim == nil {
		// Everything loaded is busy or on its way out. Waiting for an idle
		// model would stall a request for as long as a stream lasts, so load
		// beyond the limit, as llama.cpp does when nothing can be unloaded.
		for other in router.models {
			if other.unloading {
				sync.cond_wait(&router.changed, &router.mutex)
				return false
			}
		}
		return true
	}
	router_request_unload(victim)
	sync.cond_wait(&router.changed, &router.mutex)
	return false
}

@(private)
router_release :: proc(router: ^Router, model: ^Router_Model) {
	sync.mutex_lock(&router.mutex)
	model.active -= 1
	model.last_used = time.tick_now()
	sync.mutex_unlock(&router.mutex)
}

// router_load_async starts a model in the background, for POST /models/load
// and load-on-startup.
@(private)
router_load_async :: proc(router: ^Router, model: ^Router_Model) {
	_ = thread.create_and_start_with_poly_data2(router, model, proc(router: ^Router, model: ^Router_Model) {
			if _, err := router_acquire(router, model, true); err == .None {
				router_release(router, model)
			}
		}, self_cleanup = true)
}

// router_begin_stop refuses new work, asks every instance to exit and ends
// the event streams. It may run more than once.
@(private)
router_begin_stop :: proc(router: ^Router) {
	sync.mutex_lock(&router.mutex)
	router.stopping = true
	for model in router.models {
		router_request_unload(model)
	}
	sync.cond_broadcast(&router.changed)
	for stream in router.events {
		http.stream_finish(stream)
	}
	clear(&router.events)
	sync.mutex_unlock(&router.mutex)
}

// router_unload_all stops every instance and waits for them to exit.
@(private)
router_unload_all :: proc(router: ^Router) {
	router_begin_stop(router)
	for model in router.models {
		if model.monitor != nil {
			thread.join(model.monitor)
			thread.destroy(model.monitor)
			model.monitor = nil
		}
	}
}

// ---------------------------------------------------------------------------
// Model events (GET /models/sse)

// router_notify_locked publishes a model's status to the SSE subscribers.
// Router.mutex must be held.
@(private)
router_notify_locked :: proc(router: ^Router, model: ^Router_Model) {
	builder := strings.builder_make(context.temp_allocator)
	strings.write_string(&builder, `{"model":`)
	chat.json_write_string(&builder, model.id)
	fmt.sbprintf(&builder, `,"event":"model_status","data":{{"status":"%s"}}}}`, router_status_string(model.status))
	delete(router.last_event)
	router.last_event = strings.clone(strings.to_string(builder))
	frame := fmt.tprintf("data: %s\n\n", router.last_event)
	for index := len(router.events) - 1; index >= 0; index -= 1 {
		if !http.stream_write_string(router.events[index], frame) {
			http.stream_finish(router.events[index])
			unordered_remove(&router.events, index)
		}
	}
}

// ---------------------------------------------------------------------------
// HTTP

@(private)
router_authorized :: proc(router: ^Router, request: ^http.Request) -> bool {
	if router.api_key == "" {
		return true
	}
	if value, found := http.headers_get_unsafe(request.headers, "authorization"); found {
		if strings.trim_space(strings.trim_prefix(value, "Bearer ")) == router.api_key {
			return true
		}
	}
	if value, found := http.headers_get_unsafe(request.headers, "x-api-key"); found && value == router.api_key {
		return true
	}
	return false
}

// router_query_param returns the decoded value of a query parameter.
@(private)
router_query_param :: proc(query, name: string) -> (value: string, found: bool) {
	rest := query
	for pair in strings.split_iterator(&rest, "&") {
		separator := strings.index_byte(pair, '=')
		key, raw := pair, ""
		if separator >= 0 {
			key, raw = pair[:separator], pair[separator + 1:]
		}
		if key == name {
			spaced, _ := strings.replace_all(raw, "+", " ", context.temp_allocator)
			decoded, ok := net.percent_decode(spaced, context.temp_allocator)
			return decoded if ok else raw, true
		}
	}
	return
}

@(private)
router_handle :: proc(handler: ^http.Handler, request: ^http.Request, response: ^http.Response) {
	router := (^Router)(handler.user_data)
	serve_cors(response)
	line := request.line.(http.Requestline)
	path := strings.trim_suffix(request.url.path, "/")
	if line.method == .Options {
		_, _ = http.headers_set(&response.headers, "access-control-allow-methods", "GET, POST, DELETE, OPTIONS")
		_, _ = http.headers_set(&response.headers, "access-control-allow-headers", "authorization, content-type, x-api-key")
		http.respond(response, http.Status.No_Content)
		return
	}
	if path == "/health" || path == "/v1/health" {
		serve_respond_json(response, .OK, `{"status":"ok"}`)
		return
	}
	if !router_authorized(router, request) {
		serve_respond_error(response, .Unauthorized, "invalid or missing API key", "authentication_error")
		return
	}
	switch path {
	case "/v1/models", "/models":
		if line.method != .Get {
			serve_respond_error(response, .Method_Not_Allowed, "use GET", "invalid_request_error")
			return
		}
		if _, reload := router_query_param(request.url.query, "reload"); reload {
			router_reload(router)
		}
		serve_respond_json(response, .OK, router_models_json(router, context.temp_allocator))
	case "/models/load", "/models/unload":
		if line.method != .Post {
			serve_respond_error(response, .Method_Not_Allowed, "use POST", "invalid_request_error")
			return
		}
		context_data := new(Router_Body_Context, context.temp_allocator)
		context_data^ = {router = router, response = response, query = request.url.query, load = path == "/models/load"}
		http.body(request, 1 * mem.Megabyte, context_data, router_on_control_body)
	case "/models/sse":
		router_subscribe(router, response)
	case "/props":
		if line.method != .Get {
			serve_respond_error(response, .Method_Not_Allowed, "use GET", "invalid_request_error")
			return
		}
		name, has_model := router_query_param(request.url.query, "model")
		if !has_model || name == "" {
			serve_respond_json(response, .OK, router_props_json(router, context.temp_allocator))
			return
		}
		router_forward(router, response, request, name, "GET", nil)
	case "/v1/chat/completions", "/chat/completions", "/v1/completions", "/completions",
	     "/v1/audio/speech", "/audio/speech", "/tts", "/v1/systemone", "/systemone":
		if line.method != .Post {
			serve_respond_error(response, .Method_Not_Allowed, "use POST", "invalid_request_error")
			return
		}
		context_data := new(Router_Body_Context, context.temp_allocator)
		context_data^ = {router = router, response = response, query = request.url.query}
		// The target keeps the path the client used so the instance sees the
		// same endpoint.
		context_data.target = strings.clone(request.url.path, context.temp_allocator)
		http.body(request, SERVE_BODY_LIMIT, context_data, router_on_completion_body)
	case "/v1/realtime":
		// The router's HTTP client forwards ordinary request/response pairs;
		// a WebSocket is a bidirectional upgraded socket and is refused here.
		serve_respond_error(
			response, .Not_Implemented,
			"the router does not proxy WebSocket /v1/realtime; connect to the model instance directly",
			"invalid_request_error",
		)
	case "/v1/audio/transcriptions", "/audio/transcriptions":
		if line.method != .Post {
			serve_respond_error(response, .Method_Not_Allowed, "use POST", "invalid_request_error")
			return
		}
		context_data := new(Router_Body_Context, context.temp_allocator)
		context_data^ = {router = router, response = response, query = request.url.query}
		context_data.target = strings.clone(request.url.path, context.temp_allocator)
		content_type, _ := http.headers_get_unsafe(request.headers, "content-type")
		context_data.content_type = strings.clone(content_type, context.temp_allocator)
		http.body(request, SERVE_BODY_LIMIT, context_data, router_on_transcription_body)
	case:
		serve_respond_error(response, .Not_Found, fmt.tprintf("no route for %s", request.url.path), "invalid_request_error")
	}
}

@(private)
Router_Body_Context :: struct {
	content_type: string,
	router:   ^Router,
	response: ^http.Response,
	query:    string,
	load:     bool,
	target:   string,
}

// router_on_control_body handles POST /models/load and /models/unload.
@(private)
router_on_control_body :: proc(user_data: rawptr, body: http.Body, err: http.Body_Error) {
	context_data := (^Router_Body_Context)(user_data)
	router, response := context_data.router, context_data.response
	if err != nil {
		serve_respond_error(response, http.body_error_status(err), "cannot read the request body", "invalid_request_error")
		return
	}
	value, parsed := chat.json_parse(string(body), context.temp_allocator)
	name, has_name := chat.json_get_string(value, "model")
	if !parsed || !has_name {
		serve_respond_error(response, .Bad_Request, "model is required", "invalid_request_error")
		return
	}
	model := router_find_model(router, name)
	if model == nil {
		serve_respond_error(response, .Not_Found, "model is not found", "not_found_error")
		return
	}
	if context_data.load {
		sync.mutex_lock(&router.mutex)
		running := model.status != .Unloaded
		sync.mutex_unlock(&router.mutex)
		if running {
			serve_respond_error(response, .Bad_Request, "model is already running", "invalid_request_error")
			return
		}
		router_load_async(router, model)
		serve_respond_json(response, .OK, `{"success":true}`)
		return
	}
	sync.mutex_lock(&router.mutex)
	running := model.status != .Unloaded
	if running {
		router_request_unload(model)
	}
	sync.mutex_unlock(&router.mutex)
	if !running {
		serve_respond_error(response, .Bad_Request, "model is not running", "invalid_request_error")
		return
	}
	wait, _ := router_query_param(context_data.query, "wait")
	if wait == "1" || wait == "true" {
		// Waiting blocks, so it runs off the server thread and answers later.
		job := new(Router_Wait_Job, runtime.heap_allocator())
		job^ = {router, model, response, nbio.current_thread_event_loop()}
		_ = thread.create_and_start_with_poly_data(job, router_wait_unloaded, self_cleanup = true)
		return
	}
	serve_respond_json(response, .OK, `{"success":true}`)
}

@(private)
Router_Wait_Job :: struct {
	router:   ^Router,
	model:    ^Router_Model,
	response: ^http.Response,
	loop:     ^nbio.Event_Loop,
}

@(private)
router_wait_unloaded :: proc(job: ^Router_Wait_Job) {
	sync.mutex_lock(&job.router.mutex)
	for job.model.status != .Unloaded {
		sync.cond_wait(&job.router.changed, &job.router.mutex)
	}
	sync.mutex_unlock(&job.router.mutex)
	nbio.next_tick_poly(job, proc(_: ^nbio.Operation, job: ^Router_Wait_Job) {
		serve_respond_json(job.response, .OK, `{"success":true}`)
		free(job, runtime.heap_allocator())
	}, job.loop)
}

// router_on_transcription_body routes a multipart transcription request by the
// `model` form field and forwards the body untouched, boundary included.
@(private)
router_on_transcription_body :: proc(user_data: rawptr, body: http.Body, err: http.Body_Error) {
	context_data := (^Router_Body_Context)(user_data)
	router, response := context_data.router, context_data.response
	if err != nil {
		serve_respond_error(response, http.body_error_status(err), "cannot read the request body", "invalid_request_error")
		return
	}
	form, failure := serve_transcription_form(string(body), context_data.content_type)
	if failure != "" {
		serve_respond_error(response, .Bad_Request, failure, "invalid_request_error")
		return
	}
	if form.model == "" {
		serve_respond_error(response, .Bad_Request, "model name is missing from the request", "invalid_request_error")
		return
	}
	model := router_find_model(router, form.model)
	if model == nil {
		serve_respond_error(response, .Bad_Request, fmt.tprintf("model '%s' not found", form.model), "invalid_request_error")
		return
	}
	autoload := router.autoload
	if text, found := router_query_param(context_data.query, "autoload"); found {
		autoload = text == "true" || text == "1"
	}
	router_proxy(router, model, response, "POST", context_data.target, context_data.query, transmute([]u8)string(body), autoload, context_data.content_type)
}

// router_on_completion_body routes a chat or completion request by the model
// it names.
@(private)
router_on_completion_body :: proc(user_data: rawptr, body: http.Body, err: http.Body_Error) {
	context_data := (^Router_Body_Context)(user_data)
	router, response := context_data.router, context_data.response
	if err != nil {
		serve_respond_error(response, http.body_error_status(err), "cannot read the request body", "invalid_request_error")
		return
	}
	value, parsed := chat.json_parse(string(body), context.temp_allocator)
	if !parsed {
		serve_respond_error(response, .Bad_Request, "request body is not valid JSON", "invalid_request_error")
		return
	}
	name, has_name := chat.json_get_string(value, "model")
	if !has_name || name == "" {
		serve_respond_error(response, .Bad_Request, "model name is missing from the request", "invalid_request_error")
		return
	}
	model := router_find_model(router, name)
	if model == nil {
		serve_respond_error(response, .Bad_Request, fmt.tprintf("model '%s' not found", name), "invalid_request_error")
		return
	}
	autoload := router.autoload
	if text, found := router_query_param(context_data.query, "autoload"); found {
		autoload = text == "true" || text == "1"
	}
	router_proxy(router, model, response, "POST", context_data.target, context_data.query, transmute([]u8)string(body), autoload)
}

// router_forward handles a GET for a named model, such as /props?model=.
@(private)
router_forward :: proc(router: ^Router, response: ^http.Response, request: ^http.Request, name, method: string, body: []u8) {
	model := router_find_model(router, name)
	if model == nil {
		serve_respond_error(response, .Bad_Request, fmt.tprintf("model '%s' not found", name), "invalid_request_error")
		return
	}
	autoload := router.autoload
	if text, found := router_query_param(request.url.query, "autoload"); found {
		autoload = text == "true" || text == "1"
	}
	router_proxy(router, model, response, method, request.url.path, request.url.query, body, autoload)
}

// Router_Proxy_Job is one forwarded request. It lives on the heap because a
// thread of its own runs it after the server thread's handler returned.
@(private)
Router_Proxy_Job :: struct {
	router:       ^Router,
	model:        ^Router_Model,
	method:       string,
	target:       string,
	// request_type is the Content-Type sent to the instance.
	request_type: string,
	body:         []u8,
	autoload:     bool,
	response:     ^http.Response,
	loop:         ^nbio.Event_Loop,
	stream:       ^http.Stream,
	// Set by the proxy thread for the server thread to read.
	status:       int,
	content_type: string,
	message:      string,
	ready:        sync.Sema,
}

// router_proxy copies the request and starts the thread that forwards it. The
// thread waits for the model to load, which can take a long time, so no
// server thread does it.
@(private)
router_proxy :: proc(router: ^Router, model: ^Router_Model, response: ^http.Response, method, path, query: string, body: []u8, autoload: bool, content_type := "application/json") {
	allocator := runtime.heap_allocator()
	job := new(Router_Proxy_Job, allocator)
	job.request_type = strings.clone(content_type, allocator)
	job.router = router
	job.model = model
	job.method = method
	// The model parameter is the router's, not the instance's.
	job.target = strings.clone(path, allocator)
	if query != "" {
		job.target = strings.concatenate({path, "?", query}, allocator)
	}
	job.body = slice.clone(body, allocator)
	job.autoload = autoload
	job.response = response
	job.loop = nbio.current_thread_event_loop()
	if thread.create_and_start_with_poly_data(job, router_proxy_run, self_cleanup = true) == nil {
		router_proxy_free(job)
		serve_respond_error(response, .Internal_Server_Error, "cannot start the proxy thread", "server_error")
	}
}

@(private)
router_proxy_free :: proc(job: ^Router_Proxy_Job) {
	allocator := runtime.heap_allocator()
	delete(job.target, allocator)
	delete(job.request_type, allocator)
	delete(job.body, allocator)
	delete(job.content_type, allocator)
	delete(job.message, allocator)
	free(job, allocator)
}

// router_proxy_fail answers on the server thread with an error.
@(private)
router_proxy_fail :: proc(job: ^Router_Proxy_Job, status: http.Status, message: string) {
	job.status = int(status)
	job.message = strings.clone(message, runtime.heap_allocator())
	nbio.next_tick_poly(job, proc(_: ^nbio.Operation, job: ^Router_Proxy_Job) {
		serve_respond_error(job.response, http.Status(job.status), job.message, "server_error")
		router_proxy_free(job)
	}, job.loop)
}

@(private)
router_proxy_run :: proc(job: ^Router_Proxy_Job) {
	router := job.router
	port, load_err := router_acquire(router, job.model, job.autoload)
	switch load_err {
	case .None:
	case .Not_Loaded:
		router_proxy_fail(job, .Bad_Request, fmt.tprintf("model '%s' is not loaded", job.model.id))
		return
	case .Failed:
		router_proxy_fail(job, .Internal_Server_Error, fmt.tprintf("model '%s' failed to load", job.model.id))
		return
	case .Stopping:
		router_proxy_fail(job, .Service_Unavailable, "the server is shutting down")
		return
	}
	// `job` is freed on the success paths below, so hold the model directly
	// for the deferred release.
	model := job.model
	defer router_release(router, model)

	headers := []client.Header{{"Content-Type", job.request_type}, {"Authorization", strings.concatenate({"Bearer ", router.child_key}, context.temp_allocator)}}
	handler := client.Handler {
		user_data = job,
		head      = router_proxy_head,
		body      = router_proxy_body,
	}
	err := client.request({net.IP4_Loopback, port}, job.method, job.target, headers, job.body, handler, runtime.heap_allocator())
	switch {
	case job.stream != nil:
		// The head went out; all that is left is to end the body.
		http.stream_finish(job.stream)
		router_proxy_free(job)
	case job.status != 0:
		// The head arrived but the client's connection could not be streamed
		// to; stream_begin already closed it.
		router_proxy_free(job)
	case:
		router_proxy_fail(job, .Bad_Gateway, fmt.tprintf("model '%s' did not answer (%v)", job.model.id, err))
	}
}

// router_proxy_head starts the client's response with the instance's status
// and media type. The stream is created on the server thread.
@(private)
router_proxy_head :: proc(user_data: rawptr, status: int, headers: []client.Header) -> bool {
	job := (^Router_Proxy_Job)(user_data)
	job.status = status
	for header in headers {
		if strings.equal_fold(header.name, "content-type") {
			job.content_type = strings.clone(header.value, runtime.heap_allocator())
		}
	}
	nbio.next_tick_poly(job, proc(_: ^nbio.Operation, job: ^Router_Proxy_Job) {
		response := job.response
		if job.content_type != "" {
			_, _ = http.headers_set(&response.headers, "content-type", job.content_type)
		}
		if strings.has_prefix(job.content_type, "text/event-stream") {
			_, _ = http.headers_set(&response.headers, "cache-control", "no-cache")
		}
		response.status = http.Status(job.status)
		job.stream = http.stream_begin(response, runtime.heap_allocator())
		sync.sema_post(&job.ready)
	}, job.loop)
	sync.sema_wait(&job.ready)
	return job.stream != nil
}

@(private)
router_proxy_body :: proc(user_data: rawptr, chunk: []u8) -> bool {
	job := (^Router_Proxy_Job)(user_data)
	return http.stream_write(job.stream, chunk)
}

// router_reload rescans --models-dir and adds the models that appeared. A
// model whose file is gone stays listed until the router restarts, because a
// request may be holding it.
@(private)
router_reload :: proc(router: ^Router) {
	if router.models_dir != "" {
		router_scan_models_dir(router)
		router_read_inputs(router)
	}
}

// ---------------------------------------------------------------------------
// Responses

@(private)
router_models_json :: proc(router: ^Router, allocator := context.allocator) -> string {
	builder := strings.builder_make(allocator)
	now := time.to_unix_seconds(time.now())
	strings.write_string(&builder, `{"object":"list","data":[`)
	sync.mutex_lock(&router.mutex)
	defer sync.mutex_unlock(&router.mutex)
	for model, index in router.models {
		if index > 0 {
			strings.write_byte(&builder, ',')
		}
		strings.write_string(&builder, `{"id":`)
		chat.json_write_string(&builder, model.id)
		fmt.sbprintf(&builder, `,"aliases":[],"tags":[],"object":"model","owned_by":"ternshift","created":%d,"path":`, now)
		chat.json_write_string(&builder, model.path)
		fmt.sbprintf(&builder, `,"status":{{"value":"%s","args":[`, router_status_string(model.status))
		for argument, argument_index in model.args {
			if argument_index > 0 {
				strings.write_byte(&builder, ',')
			}
			chat.json_write_string(&builder, argument)
		}
		strings.write_byte(&builder, ']')
		if model.failed {
			fmt.sbprintf(&builder, `,"exit_code":%d,"failed":true`, model.exit_code)
		}
		strings.write_string(&builder, `},`)
		serve_write_architecture(&builder, model.image, model.audio)
		strings.write_string(&builder, `,"source":"`)
		strings.write_string(&builder, model.source)
		strings.write_string(&builder, `","can_remove":false`)
		if ctx := router_model_ctx(router, model); ctx > 0 {
			// llama.cpp reports `context_length` for each model and `meta` for a
			// loaded one. Clients prefer `meta.n_ctx` to a value that they saved.
			fmt.sbprintf(&builder, `,"context_length":%d,"meta":{{"n_ctx":%d,"n_ctx_train":%d}}`, ctx, ctx, model.context_length)
		}
		strings.write_byte(&builder, '}')
	}
	strings.write_string(&builder, "]}")
	return strings.to_string(builder)
}

@(private)
router_props_json :: proc(router: ^Router, allocator := context.allocator) -> string {
	return fmt.aprintf(
		`{{"role":"router","max_instances":%d,"models_autoload":%v,"model_alias":"ternshift","model_path":"none","default_generation_settings":{{"params":{{}},"n_ctx":0}},"build_info":"ternshift"}}`,
		router.max_models,
		router.autoload,
		allocator = allocator,
	)
}

// router_subscribe opens the model event stream. The last event is replayed
// so a client that connects late knows the latest change.
@(private)
router_subscribe :: proc(router: ^Router, response: ^http.Response) {
	_, _ = http.headers_set(&response.headers, "content-type", "text/event-stream")
	_, _ = http.headers_set(&response.headers, "cache-control", "no-cache")
	response.status = .OK
	stream := http.stream_begin(response, runtime.heap_allocator())
	if stream == nil {
		return
	}
	sync.mutex_lock(&router.mutex)
	defer sync.mutex_unlock(&router.mutex)
	if router.stopping {
		http.stream_finish(stream)
		return
	}
	if router.last_event != "" {
		_ = http.stream_write_string(stream, fmt.tprintf("data: %s\n\n", router.last_event))
	}
	append(&router.events, stream)
}
