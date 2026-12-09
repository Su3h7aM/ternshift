package model

@(private)
Qwen4_Route_Trace :: struct {
	ids:     []u32,
	flips:   []int,
	recorded: []bool,
	compared: []bool,
	rows:    int,
	layers:  int,
	top_k:   int,
	row:     int,
	record:  bool,
}

@(private)
qwen4_route_trace :: proc(trace: ^Qwen4_Route_Trace, layer, tokens: int, ids: []u32) {
	if trace == nil || layer < 0 || layer >= trace.layers || trace.row < 0 ||
	   tokens <= 0 || tokens > trace.rows-trace.row || len(ids) < tokens*trace.top_k {
		return
	}
	for token in 0 ..< tokens {
		index := (layer*trace.rows+trace.row+token)*trace.top_k
		source := ids[token*trace.top_k:][:trace.top_k]
		reference := trace.ids[index:][:trace.top_k]
		if trace.record {
			copy(reference, source)
			trace.recorded[layer*trace.rows+trace.row+token] = true
		} else {
			trace.compared[layer*trace.rows+trace.row+token] = true
			for expert in reference {
				found := false
				for selected in source {
					if expert == selected {
						found = true
						break
					}
				}
				trace.flips[layer*trace.rows+trace.row+token] += int(!found)
			}
		}
	}
}
