package shokado

import "base:runtime"
import "core:fmt"
import "core:os"
import "core:strings"
import "core:sync"
import "core:thread"
import "ir"

// Batch_Link_Job is one link_spirv call in a batch. module_indices select
// entries of the shared module table that link_spirv_batch receives, so a
// module that many jobs import is decoded once.
Batch_Link_Job :: struct {
	name: string,
	module_indices: []int,
	opts: Link_Options,
}

// Batch_Link_Result is the outcome of one job. The caller owns spirv and
// diagnostics.
Batch_Link_Result :: struct {
	spirv: []u8,
	diagnostics: string,
	err: Error,
}

@(private)
Pool_Task :: struct {
	next: int,
	count: int,
	data: rawptr,
	work: proc(data: rawptr, index: int),
	allocator: runtime.Allocator,
}

// run_parallel calls work(data, i) once for every i in [0, count) on a pool of
// threads that claim indices from a shared counter.
@(private)
run_parallel :: proc(count: int, workers: int, data: rawptr, work: proc(data: rawptr, index: int), allocator: runtime.Allocator) {
	count_workers := workers
	if count_workers <= 0 { count_workers = os.get_processor_core_count() }
	count_workers = clamp(count_workers, 1, max(count, 1))
	task := Pool_Task{count = count, data = data, work = work, allocator = allocator}
	if count_workers == 1 {
		for index in 0 ..< count { work(data, index) }
		return
	}
	threads := make([]^thread.Thread, count_workers, allocator)
	defer delete(threads, allocator)
	for &worker in threads {
		worker = thread.create(proc(self: ^thread.Thread) {
			task := (^Pool_Task)(self.data)
			context.allocator = task.allocator
			for {
				index := sync.atomic_add(&task.next, 1)
				if index >= task.count { break }
				task.work(task.data, index)
				free_all(context.temp_allocator)
			}
		})
		worker.data = &task
		thread.start(worker)
	}
	for worker in threads {
		thread.join(worker)
		thread.destroy(worker)
	}
}

@(private)
Decode_Batch :: struct {
	bytes: [][]u8,
	modules: []ir.Module,
	ok: []bool,
	diagnostics: []string,
	allocator: runtime.Allocator,
}

// link_spirv_batch links many jobs that share a table of `.sbc` modules. Each
// module is decoded once, then workers link the jobs against the read-only
// decoded modules. The output of every job matches link_spirv on the same
// modules and options. workers <= 0 uses one worker per CPU core. The
// allocator must be safe to call from several threads. The caller owns each
// result.
link_spirv_batch :: proc(
	module_bytes: [][]u8,
	jobs: []Batch_Link_Job,
	workers: int = 0,
	allocator := context.allocator,
) -> []Batch_Link_Result {
	results := make([]Batch_Link_Result, len(jobs), allocator)
	if len(jobs) == 0 { return results }

	decode := Decode_Batch{
		bytes = module_bytes,
		modules = make([]ir.Module, len(module_bytes), allocator),
		ok = make([]bool, len(module_bytes), allocator),
		diagnostics = make([]string, len(module_bytes), allocator),
		allocator = allocator,
	}
	defer {
		for index in 0 ..< len(decode.modules) {
			if decode.ok[index] { ir.module_destroy(&decode.modules[index]) }
			delete(decode.diagnostics[index], allocator)
		}
		delete(decode.diagnostics, allocator)
		delete(decode.ok, allocator)
		delete(decode.modules, allocator)
	}
	run_parallel(len(module_bytes), workers, &decode, proc(data: rawptr, index: int) {
		state := (^Decode_Batch)(data)
		diags: ir.Diagnostics
		ir.diagnostics_init(&diags, state.allocator)
		defer ir.diagnostics_destroy(&diags)
		label := fmt.tprintf("module %d", index)
		state.ok[index] = decode_verified(state.bytes[index], &state.modules[index], &diags, state.allocator, label)
		if !state.ok[index] {
			state.diagnostics[index] = format_diagnostics(&diags, state.allocator)
		}
	}, allocator)

	Link_Batch :: struct {
		decode: ^Decode_Batch,
		jobs: []Batch_Link_Job,
		results: []Batch_Link_Result,
		allocator: runtime.Allocator,
	}
	link := Link_Batch{&decode, jobs, results, allocator}
	run_parallel(len(jobs), workers, &link, proc(data: rawptr, index: int) {
		state := (^Link_Batch)(data)
		job := state.jobs[index]
		result := &state.results[index]
		inputs := make([]^ir.Module, len(job.module_indices), state.allocator)
		defer delete(inputs, state.allocator)
		if len(inputs) == 0 {
			result.spirv, result.diagnostics, result.err = link_spirv(nil, job.opts, state.allocator)
			return
		}
		for module_index, slot in job.module_indices {
			if module_index < 0 || module_index >= len(state.decode.modules) {
				result.diagnostics = strings.clone("module index out of range\n", state.allocator)
				result.err = .Link_Failed
				return
			}
			if !state.decode.ok[module_index] {
				text := state.decode.diagnostics[module_index]
				result.diagnostics = strings.clone(text if text != "" else "cannot decode module\n", state.allocator)
				result.err = .Decode_Failed
				return
			}
			inputs[slot] = &state.decode.modules[module_index]
		}
		result.spirv, result.diagnostics, result.err = link_decoded(inputs, job.opts, state.allocator)
	}, allocator)
	return results
}

// batch_results_destroy frees the results that link_spirv_batch returned.
batch_results_destroy :: proc(results: []Batch_Link_Result, allocator := context.allocator) {
	for result in results {
		delete(result.spirv, allocator)
		delete(result.diagnostics, allocator)
	}
	delete(results, allocator)
}
