package decision

import "../chat"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strconv"
import "core:strings"

DEFAULT_TEMPERATURE :: 1.3373984098434448

Calibration_Pair :: struct {
	raw:        f64,
	calibrated: f64,
}

Calibration :: struct {
	name:  string,
	knots: []Calibration_Pair,
}

// through is piecewise linear through increasing knots, flat past the ends;
// an empty table is the identity.
through :: proc(knots: []Calibration_Pair, value: f64) -> f64 {
	if len(knots) == 0 {
		return value
	}
	index := len(knots)
	for knot, i in knots {
		if knot.raw >= value {
			index = i
			break
		}
	}
	if index == 0 {
		return knots[0].calibrated
	}
	if index == len(knots) {
		return knots[len(knots)-1].calibrated
	}
	a, b := knots[index-1], knots[index]
	return a.calibrated + (value-a.raw)*(b.calibrated-a.calibrated)/(b.raw-a.raw)
}

find_table :: proc(calibration: []Calibration, name: string) -> []Calibration_Pair {
	for table in calibration {
		if table.name == name {
			return table.knots
		}
	}
	return nil
}

probabilities :: proc(question: Question, row: []f32, temperature: f64) -> ([]f64, Error) {
	if !(temperature > 0) || math.is_inf(temperature) || len(question.options) == 0 {
		return nil, .Invalid_Logits
	}
	values := make([]f64, len(question.options))
	for option, index in question.options {
		if len(option.group) == 0 {
			return nil, .Invalid_Logits
		}
		for id, form in option.group {
			if id < 0 || int(id) >= len(row) || math.is_nan(row[id]) || math.is_inf(row[id]) {
				return nil, .Invalid_Logits
			}
			if form == 0 || f64(row[id]) > values[index] {
				values[index] = f64(row[id])
			}
		}
	}
	peak := values[0]
	for value in values {
		peak = max(peak, value)
	}
	total: f64
	for &value in values {
		value = math.exp((value-peak)/temperature)
		total += value
	}
	for &value in values {
		value /= total
	}
	return values, .None
}

extract_scores :: proc(row: []f32, groups: [][]i32, scores: ^[dynamic]f64) -> Error {
	for group in groups {
		if len(group) == 0 {
			return .Invalid_Logits
		}
		best := -math.INF_F64
		for id, index in group {
			if id < 0 || int(id) >= len(row) || math.is_nan(row[id]) || math.is_inf(row[id], 1) {
				return .Invalid_Logits
			}
			if index == 0 || f64(row[id]) > best {
				best = f64(row[id])
			}
		}
		append(scores, best)
	}
	return .None
}

number :: proc(value: f64) -> chat.Number {
	buffer: [64]byte
	return chat.Number(strings.clone(strconv.write_float(buffer[:], value, 'g', -1, 64, {})))
}

choice_index :: proc(options: []Option, probs: []f64, best: int, threshold: f64) -> int {
	if threshold == 0 {
		return best
	}
	for option, index in options {
		text := text_of(option.description) if truthy(option.description) else option.key
		text, _ = strings.replace_all(strings.to_lower(strings.trim_space(text)), "’", "'")
		switch strings.trim_right(text, ".!") {
		case "i don't know", "i do not know", "i don't know the answer", "i do not know the answer":
			total, peak := f64(0), f64(0)
			for prob, other in probs {
				if index != other {
					total += prob
					peak = max(peak, prob)
				}
			}
			return index if total <= 0 || peak < threshold*total else best
		}
	}
	return best
}

answer :: proc(request: Request, question: Question, probs: []f64) -> chat.Object {
	if question.kind == .Noul {
		return chat.Object(slice.clone([]chat.Member{{"type", string("noul")}, {"noul", number(probs[0])}}))
	}
	distribution := make(chat.Object, len(probs))
	best := 0
	for prob, index in probs {
		distribution[index] = {question.options[index].key, number(prob)}
		if prob > probs[best] {
			best = index
		}
	}
	if question.kind == .Choice {
		pick := choice_index(question.options, probs, best, request.abstain_below)
		return chat.Object(slice.clone([]chat.Member{
			{"type", string("choice")}, {"choice", question.options[pick].key},
			{"probabilities", distribution}, {"confidence", number(probs[pick])},
		}))
	}
	legend := make(chat.Object, len(probs))
	mass, mean := f64(0), f64(0)
	median := 0
	for option, index in question.options {
		legend[index] = {option.key, option.description}
		if mass < 0.5 {
			median = index
		}
		mass += probs[index]
		mean += f64(index)*probs[index]
	}
	score := f64(median)
	switch request.score_readout {
	case "mean":
		score = mean
	case "argmax":
		score = f64(best)
	}
	return chat.Object(slice.clone([]chat.Member{
		{"type", string("score")}, {"score", number(score)}, {"legend", legend},
		{"probabilities", distribution}, {"confidence", number(probs[best])},
	}))
}

softmax_slice :: proc(values: []f64) -> []f64 {
	probs := make([]f64, len(values))
	peak := values[0]
	for value in values {
		peak = max(peak, value)
	}
	total: f64
	for value, index in values {
		probs[index] = math.exp(value - peak)
		total += probs[index]
	}
	for &prob in probs {
		prob /= total
	}
	return probs
}

box_ordered :: proc(a, b, step: f64) -> (low, high: f64) {
	if a < b {
		return a, b
	}
	half := step/2
	middle := min(1-half, max(half, (a+b)/2))
	return middle-half, middle+half
}

box_rectangle :: proc(edges: [4]f64, step: f64) -> [4]f64 {
	top, bottom := box_ordered(edges[0], edges[1], step)
	left, right := box_ordered(edges[2], edges[3], step)
	return {top, bottom, left, right}
}

box_iou :: proc(a, b: [4]f64) -> f64 {
	overlap := max(0.0, min(a[1], b[1])-max(a[0], b[0])) * max(0.0, min(a[3], b[3])-max(a[2], b[2]))
	return overlap / ((a[1]-a[0])*(a[3]-a[2]) + (b[1]-b[0])*(b[3]-b[2]) - overlap)
}

box_confidence :: proc(edges: [4][]f64, box: [4]f64, values: []f64, step: f64) -> f64 {
	N_DRAWS :: 512
	cdfs: [4][]f64
	for k in 0 ..< 4 {
		cdfs[k] = make([]f64, len(edges[k]))
		mass := f64(0)
		for p, i in edges[k] {
			mass += p
			cdfs[k][i] = mass
		}
	}
	bases := [4]int{2, 3, 5, 7}
	hits := 0
	for i in 1 ..= N_DRAWS {
		drawn: [4]f64
		for k in 0 ..< 4 {
			u := f64(0)
			scale := f64(1)
			for j := i; j > 0; j /= bases[k] {
				scale /= f64(bases[k])
				u += f64(j%bases[k])*scale
			}
			at := len(cdfs[k])
			for cdf, idx in cdfs[k] {
				if cdf >= u {
					at = idx
					break
				}
			}
			drawn[k] = values[min(len(values)-1, at)]
		}
		if box_iou(box_rectangle(drawn, step), box) >= 0.5 {
			hits += 1
		}
	}
	return f64(hits)/f64(N_DRAWS)
}

box_json :: proc(box: [4]f64) -> chat.Object {
	return chat.Object(slice.clone([]chat.Member{
		{"top", number(box[0])}, {"bottom", number(box[1])},
		{"left", number(box[2])}, {"right", number(box[3])},
	}))
}

present_prob :: proc(scores: []f64, base: int) -> f64 {
	pair := []f64{scores[base], scores[base+1]}
	return softmax_slice(pair)[0]
}

Box_Result :: struct {
	box:        [4]f64,
	object:     chat.Object,
	confidence: f64,
}

read_box_block :: proc(
	plan: Plan,
	scores: []f64,
	base: int,
	values: []f64,
	step: f64,
) -> (edges: [4][]f64, box: [4]f64, ok: bool) {
	n_values := len(values)
	if base + 2 + 4*n_values > len(scores) {
		return edges, box, false
	}
	for k in 0 ..< 4 {
		start := base + 2 + k*n_values
		edges[k] = softmax_slice(scores[start:start+n_values])
		mass := f64(0)
		box[k] = values[n_values-1]
		for i in 0 ..< n_values {
			mass += edges[k][i]
			if mass >= 0.5 {
				box[k] = values[i]
				break
			}
		}
	}
	box = box_rectangle(box, step)
	return edges, box, true
}

box_less :: proc(a, b: Box_Result) -> bool {
	if a.box[2] != b.box[2] {
		return a.box[2] < b.box[2]
	}
	return a.box[0] < b.box[0]
}

answer_typed :: proc(
	plan: Plan,
	question: Question,
	scores: []f64,
	calibration: []Calibration,
) -> (result: chat.Object, err: Error) {
	switch question.kind {
	case .Choice:
		table := find_table(calibration, "multiple")
		choices := make([dynamic]chat.Value)
		probabilities_obj := make(chat.Object, len(question.options))
		if len(scores) != 2*len(question.options) {
			return {}, .Invalid_Logits
		}
		for option, i in question.options {
			p := through(table, 1/(1+math.exp(scores[2*i+1]-scores[2*i])))
			if p >= 0.5 {
				append(&choices, option.key)
			}
			probabilities_obj[i] = {option.key, number(p)}
		}
		return chat.Object(slice.clone([]chat.Member{
			{"type", string("choice")}, {"choices", chat.Array(choices[:])},
			{"probabilities", probabilities_obj},
		})), .None
	case .Number:
		if len(scores) != question.n_values {
			return {}, .Invalid_Logits
		}
		table := find_table(calibration, "estimate")
		swapped := make([]Calibration_Pair, len(table))
		for knot, i in table {
			swapped[i] = Calibration_Pair{raw = knot.calibrated, calibrated = knot.raw}
		}
		probs := softmax_slice(scores)
		values := grid_values(Grid{question.low, question.high, question.n_values})
		levels := [3]f64{through(swapped, 0.1), through(swapped, 0.5), through(swapped, 0.9)}
		quantiles := [3]f64{values[len(values)-1], values[len(values)-1], values[len(values)-1]}
		is_set := [3]bool{}
		mass := f64(0)
		for i in 0 ..< len(values) {
			mass += probs[i]
			for k in 0 ..< 3 {
				if !is_set[k] && mass >= levels[k] {
					quantiles[k] = values[i]
					is_set[k] = true
				}
			}
		}
		interval := make([]chat.Value, 2)
		interval[0] = number(quantiles[0])
		interval[1] = number(quantiles[2])
		return chat.Object(slice.clone([]chat.Member{
			{"type", string("number")}, {"number", number(quantiles[1])},
			{"interval", chat.Array(interval)}, {"unit", question.unit},
		})), .None
	case .Box, .Boxes:
		grid := plan.edge.grid
		values := grid_values(grid)
		step := (grid.high-grid.low)/f64(grid.n_values-1)
		n_block := 2 + 4*grid.n_values
		blocks := 1 if question.kind == .Box else question.n_blocks
		if len(scores) != blocks*n_block {
			return {}, .Invalid_Logits
		}
		if question.kind == .Box {
			found := through(find_table(calibration, "found:box"), present_prob(scores, 0))
			if found < 0.5 {
				return chat.Object(slice.clone([]chat.Member{
					{"type", string("box")}, {"box", nil}, {"found", number(found)}, {"confidence", number(0.0)},
				})), .None
			}
			edges, box, ok := read_box_block(plan, scores, 0, values, step)
			if !ok {
				return {}, .Invalid_Logits
			}
			confidence := through(find_table(calibration, "box"), box_confidence(edges, box, values, step))
			return chat.Object(slice.clone([]chat.Member{
				{"type", string("box")}, {"box", box_json(box)},
				{"found", number(found)}, {"confidence", number(confidence)},
			})), .None
		}
		table_found := find_table(calibration, "found:boxes")
		table_conf := find_table(calibration, "boxes")
		presence := make([]chat.Value, blocks)
		found_boxes := make([dynamic]Box_Result)
		below := f64(1.0)
		is_cut := false
		for b in 0 ..< blocks {
			below = min(below, through(table_found, present_prob(scores, b*n_block)))
			presence[b] = number(below)
			is_cut = is_cut || below < 0.5
			if !is_cut {
				edges, box, ok := read_box_block(plan, scores, b*n_block, values, step)
				if !ok {
					return {}, .Invalid_Logits
				}
				confidence := through(table_conf, box_confidence(edges, box, values, step))
				item_object := chat.Object(slice.clone([]chat.Member{
					{"box", box_json(box)}, {"found", number(below)}, {"confidence", number(confidence)},
				}))
				append(&found_boxes, Box_Result{box = box, object = item_object, confidence = confidence})
			}
		}
		for i := 1; i < len(found_boxes); i += 1 {
			item := found_boxes[i]
			j := i
			for j > 0 && box_less(item, found_boxes[j-1]) {
				found_boxes[j] = found_boxes[j-1]
				j -= 1
			}
			found_boxes[j] = item
		}
		boxes := make([]chat.Value, len(found_boxes))
		for item, i in found_boxes {
			boxes[i] = item.object
		}
		count := len(found_boxes)
		at_least := count > 0 && count == blocks
		return chat.Object(slice.clone([]chat.Member{
			{"type", string("boxes")}, {"boxes", chat.Array(boxes)},
			{"count", chat.Number(fmt.aprintf("%d", count))},
			{"at_least", at_least}, {"presence", chat.Array(presence)},
		})), .None
	case .Noul, .Score:
		return {}, .Invalid_Request
	}
	return {}, .Invalid_Request
}

response :: proc(
	plan: Plan,
	rows: [][]f32,
	model: string,
	temperature: f64 = DEFAULT_TEMPERATURE,
	calibration: []Calibration = nil,
) -> (body: string, err: Error) {
	if len(plan.request.questions) != len(plan.readouts) {
		return "", .Invalid_Logits
	}
	row_index := 0
	for readouts in plan.readouts {
		row_index += len(readouts)
	}
	if len(rows) != row_index {
		return "", .Invalid_Logits
	}
	answers := make(chat.Object, len(plan.request.questions))
	row_index = 0
	for question, index in plan.request.questions {
		if typed(question) {
			scores := make([dynamic]f64)
			for readout in plan.readouts[index] {
				if row_index >= len(rows) {
					return "", .Invalid_Logits
				}
				extract_scores(rows[row_index], readout.groups, &scores) or_return
				row_index += 1
			}
			result := answer_typed(plan, question, scores[:], calibration) or_return
			answers[index] = {question.name, result}
		} else {
			if row_index >= len(rows) {
				return "", .Invalid_Logits
			}
			probs := probabilities(question, rows[row_index], temperature) or_return
			row_index += 1
			answers[index] = {question.name, answer(plan.request, question, probs)}
		}
	}
	usage := chat.Object{{"input_tokens", chat.Number(fmt.aprint(plan.input_tokens))}, {"output_tokens", chat.Number("0")}}
	return chat.json_to_string(chat.Object{{"model", model}, {"answers", answers}, {"usage", usage}}), .None
}
