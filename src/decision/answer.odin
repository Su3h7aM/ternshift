package decision

import "../chat"
import "core:fmt"
import "core:math"
import "core:slice"
import "core:strconv"
import "core:strings"

DEFAULT_TEMPERATURE :: 1.3373984098434448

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

response :: proc(plan: Plan, rows: [][]f32, model: string, temperature: f64 = DEFAULT_TEMPERATURE) -> (body: string, err: Error) {
	if len(rows) != len(plan.request.questions) {
		return "", .Invalid_Logits
	}
	answers := make(chat.Object, len(rows))
	for question, index in plan.request.questions {
		probs := probabilities(question, rows[index], temperature) or_return
		answers[index] = {question.name, answer(plan.request, question, probs)}
	}
	usage := chat.Object{{"input_tokens", chat.Number(fmt.aprint(plan.input_tokens))}, {"output_tokens", chat.Number("0")}}
	return chat.json_to_string(chat.Object{{"model", model}, {"answers", answers}, {"usage", usage}}), .None
}
