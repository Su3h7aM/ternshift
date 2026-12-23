package shokado

import "core:testing"

@(test)
test_link_batch_matches_single_threaded :: proc(t: ^testing.T) {
	names := [?]string{
		"third_party/shokado/std.bento", "shaders/lib/subgroups.bento", "shaders/lib/reduce.bento",
		"shaders/lib/topk.bento", "shaders/kernels/argmax.bento",
	}
	built: [len(names)][]u8
	count := 0
	defer for index in 0 ..< count { delete(built[index]) }
	for name in names {
		bytes, ok := compile_repo_file(t, name, built[:count])
		if !ok { return }
		built[count] = bytes
		count += 1
	}

	modes := [?]string{"Native", "Portable", "Subgroup"}
	finish := [?]string{"true", "false"}
	// Features alias this storage until the batch is done.
	overrides: [len(modes) * len(finish)][3]Feature_Override
	indices := []int{0, 1, 2, 3, 4}
	jobs: [len(overrides)]Batch_Link_Job
	for mode, m in modes {
		for value, f in finish {
			slot := m * len(finish) + f
			overrides[slot] = {
				{"subgroups", "SubgroupSpec", "Mode", mode},
				{"subgroups", "SubgroupSpec", "Width", "Runtime"},
				{"", "ArgmaxSpec", "Finish", value},
			}
			jobs[slot] = {
				name = mode, module_indices = indices,
				opts = {entry = "main", features = overrides[slot][:], flags = DEFAULT_FLAGS},
			}
		}
	}

	results := link_spirv_batch(built[:], jobs[:], 4)
	defer batch_results_destroy(results)
	if !testing.expect_value(t, len(results), len(jobs)) { return }
	for job, index in jobs {
		expected, diagnostics, err := link_spirv(built[:], job.opts)
		defer delete(expected)
		defer delete(diagnostics)
		if !testing.expectf(t, err == .None, "single link %d: %v\n%s", index, err, diagnostics) { continue }
		result := results[index]
		testing.expectf(t, result.err == .None, "batch link %d: %v\n%s", index, result.err, result.diagnostics)
		testing.expectf(t, string(result.spirv) == string(expected), "job %d differs from link_spirv", index)
	}
}

@(test)
test_link_batch_reports_errors :: proc(t: ^testing.T) {
	garbage := [][]u8{{1, 2, 3, 4}}
	jobs := []Batch_Link_Job{{name = "bad", module_indices = {0}}, {name = "range", module_indices = {7}}, {name = "empty"}}
	results := link_spirv_batch(garbage, jobs, 2)
	defer batch_results_destroy(results)
	testing.expect_value(t, results[0].err, Error.Decode_Failed)
	testing.expect_value(t, results[1].err, Error.Link_Failed)
	testing.expect_value(t, results[2].err, Error.Link_Failed)
	empty := link_spirv_batch(nil, nil)
	defer batch_results_destroy(empty)
	testing.expect_value(t, len(empty), 0)
}
