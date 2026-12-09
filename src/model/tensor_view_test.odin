package model

import gguf "../gguf"
import "core:testing"

@(test)
test_tensor_view_build_rejects_bad_geometry :: proc(t: ^testing.T) {
	file: gguf.File
	cases := []gguf.Tensor {
		{type = .F32, n_dims = 0},
		{type = .F32, n_dims = 3, dims = {4, 2, 2, 0}},
		{type = .F32, n_dims = 2, dims = {0, 1, 0, 0}},
		{type = .F32, n_dims = 2, dims = {4, 0, 0, 0}},
		{type = .F32, n_dims = 2, dims = {4, max(u64), 0, 0}},
		{type = .F32, n_dims = 2, dims = {u64(max(int)), 2, 0, 0}},
		{type = .Q4_K, n_dims = 2, dims = {255, 1, 0, 0}},
	}
	for &info in cases {
		_, err := tensor_view_build(&file, &info, 2)
		testing.expectf(t, err == .Invalid_Shape, "dims %v gave %v", info.dims, err)
	}
}
