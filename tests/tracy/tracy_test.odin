package tracy

import "core:encoding/json"
import "core:fmt"
import "core:net"
import "core:os"
import "core:strings"
import "core:testing"

// The program that the test captures.
FIXTURE :: `package main

import "core:c/libc"
import "core:fmt"
import "core:os"
import "core:thread"
import "core:time"
import "repo:tracy"

work :: proc() {
	tracy.thread_name("worker")
	for i in 0 ..< 5 {
		tracy.zone("work", u64(i))
	}
}

pool_worker :: proc() {
	tracy.thread_name("pool.worker.1")
	tracy.zone("pool.job")
}

// Two decode steps. The second has parts that overlap, with a known priority.
latency :: proc() {
	when tracy.ENABLED {
		@(static) submit := tracy.Source_Location{"submit", "decode", "gpu", 0, 0}
		@(static) dispatch := tracy.Source_Location{"a", "decode", "gpu", 0, 0}
		@(static) upload := tracy.Source_Location{"copy.expert_upload", "decode", "gpu bytes=8192", 0, 0}
		name :: "compute"
		start := time.tick_now()
		tracy.___tracy_emit_gpu_new_context_serial({gpu_time = 0, period = 1, ctx = 0, type = 2})
		tracy.___tracy_emit_gpu_context_name_serial({ctx = 0, name = name, len = len(name)})
		// The GPU time of now.
		stamp :: proc(start: time.Tick, query: u16) {
			tracy.___tracy_emit_gpu_time_serial({gpu_time = i64(time.tick_since(start)), query_id = query, ctx = 0})
		}
		tracy.zone("bench.decode")
		{
			tracy.zone("qwen4.vk_token")
			time.sleep(time.Millisecond)
		}
		tracy.zone("qwen4.vk_token")
		tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&submit)), query_id = 0, ctx = 0})
		{
			// A read and a wait while a dispatch runs: GPU busy.
			tracy.zone("gpu.wait")
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&dispatch)), query_id = 1, ctx = 0})
			stamp(start, 0)
			stamp(start, 1)
			{
				tracy.zone("io.expert_read")
				time.sleep(60 * time.Millisecond)
			}
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = 2, ctx = 0})
			stamp(start, 2)
			// Then a read with no dispatch, then only the wait.
			{
				read := tracy.zone("io.expert_read")
				tracy.zone_bytes(read, 4096)
				time.sleep(20 * time.Millisecond)
			}
			time.sleep(20 * time.Millisecond)
		}
		{
			// An upload with no dispatch over the first half of host work.
			tracy.zone("work.host")
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&upload)), query_id = 3, ctx = 0})
			stamp(start, 3)
			time.sleep(20 * time.Millisecond)
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = 4, ctx = 0})
			stamp(start, 4)
			time.sleep(20 * time.Millisecond)
		}
		tracy.___tracy_emit_gpu_zone_end_serial({query_id = 5, ctx = 0})
		stamp(start, 5)
		time.sleep(20 * time.Millisecond)
		tracy.plot("moe.misses", 3)
	}
}

hc :: proc() {
	when tracy.ENABLED {
		@(static) submit := tracy.Source_Location{"submit", "decode", "gpu", 0, 0}
		@(static) up := tracy.Source_Location{"fitq_hc_up.spv", "decode", "gpu groups=64x1x1 rows=8192 cols=256 batch=1 bytes=2200000", 0, 0}
		name :: "compute"
		tracy.___tracy_emit_gpu_new_context_serial({gpu_time = 0, period = 1, ctx = 0, type = 2})
		tracy.___tracy_emit_gpu_context_name_serial({ctx = 0, name = name, len = len(name)})
		start := time.tick_now()
		stamp :: proc(start: time.Tick, query: u16) {
			tracy.___tracy_emit_gpu_time_serial({gpu_time = i64(time.tick_since(start)), query_id = query, ctx = 0})
		}
		tracy.zone("hc.test")
		tracy.message("gpu.batch lane=compute batch=1 buffers=1 first=0")
		tracy.message("gpu.buffer lane=compute seq=0 batch=1 parent=1 zones=1 untimed=0 missing=0")
		tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&submit)), query_id = 0, ctx = 0})
		tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&up)), query_id = 1, ctx = 0})
		stamp(start, 0)
		stamp(start, 1)
		time.sleep(5 * time.Millisecond)
		tracy.___tracy_emit_gpu_zone_end_serial({query_id = 2, ctx = 0})
		stamp(start, 2)
		tracy.___tracy_emit_gpu_zone_end_serial({query_id = 3, ctx = 0})
		stamp(start, 3)
	}
}

Diff_Child :: struct {
	loc: ^tracy.Source_Location,
	dur: i64,
}

submit_location := tracy.Source_Location{"submit", "prefill", "gpu", 0, 0}
cut := tracy.Source_Location{"cut", "main", "main.odin", 1, 0}

main :: proc() {
	when tracy.ENABLED {
		defer if len(os.args) > 1 && os.args[1] == "windows" {
			tracy.end(0)
		}
		if len(os.args) > 1 && os.args[1] == "latency" {
			latency()
			tracy.exit(0)
		}
		if len(os.args) > 1 && os.args[1] == "hc" {
			hc()
			tracy.exit(0)
		}
		if len(os.args) > 1 && os.args[1] == "windows" {
			// Chunks of 100 tokens. The one at 200 is the first after 150 and ends the prompt.
			for position in ([]int{0, 100, 200}) {
				tracy.window_chunk(position, 100, position == 200)
				tracy.zone("chunk", u64(position))
				tracy.zone_dynamic(fmt.tprintf("chunk.%d", position))
			}
			tokens := 0
			tracy.window_decode(300, &tokens)
			tracy.zone("decode")
			tokens = 7
			{
				// A chunk in a decode opens and closes nothing.
				tracy.window_chunk(300, 1, true)
			}
			tracy.zone("decode.rest")
			return
		}
		if len(os.args) > 1 && os.args[1] == "samples" {
			burn :: #force_no_inline proc(until: time.Duration) -> (x: f64) {
				x = 1.5
				for start := time.tick_now(); time.tick_since(start) < until; {
					for _ in 0 ..< 10000 {
						x = 1/(x + 1)
					}
				}
				return
			}
			sum := burn(50*time.Millisecond)
			{
				tracy.zone("work.burn")
				sum += burn(200*time.Millisecond)
			}
			tracy.exit(0 if sum > 0 else 1)
		}
		if len(os.args) > 1 && os.args[1] == "mem" {
			// Synthetic memory and transfer records.
			{
				tracy.zone("bench.prefill")
				tracy.memory_alloc(0x1000, 3 << 20, "vram")
				tracy.memory_alloc(0x2000, 1 << 20, "vram")
				tracy.message("mem.before pool=vram bytes=1048576")
				tracy.message("mem.use what=weights pool=vram bytes=3145728")
				tracy.message("expert.cache bytes=4096 budget=8192 reserve=1024 resident=3 experts=9")
				tracy.plot("mem.vram_evicted_bytes", 2 << 20)
				tracy.plot("mem.page_faults_major", 7)
			}
			tracy.memory_free(0x2000, "vram")
			{
				tracy.zone("bench.decode")
				time.sleep(time.Millisecond)
				tracy.message("decode.tokens n=2")
				read := tracy.zone("io.expert_read")
				tracy.zone_bytes(read, 4096)
				tracy.plot("io.read_bytes", 4096)
				tracy.plot("host.copy_bytes", 2048)
				{
					move := tracy.zone("tier.move")
					tracy.zone_text(move, "move=SSD->RAM purpose=expert mechanism=io_uring label=default bytes=8192 qd=64 hit=0 cpu_ns=1000000")
					time.sleep(5 * time.Millisecond)
				}
				{
					move := tracy.zone("tier.move")
					tracy.zone_text(move, "move=SSD->RAM purpose=expert mechanism=io_uring label=default bytes=4096 qd=64 hit=0")
					time.sleep(3 * time.Millisecond)
				}
				{
					move := tracy.zone("tier.move")
					tracy.zone_text(move, "move=RAM->VRAM purpose=expert mechanism=staging_sdma bytes=4096 qd=1 hit=1")
					time.sleep(2 * time.Millisecond)
				}
				{
					wait := tracy.zone("tier.wait")
					tracy.zone_text(wait, "move=SSD->RAM purpose=expert mechanism=io_uring label=default")
					time.sleep(time.Millisecond)
				}
				tracy.message("tier.disk label=default path=/tmp/sample bytes=4096 allocated=8192")
			}
			@(static) submit := tracy.Source_Location{"submit", "decode", "gpu", 0, 0}
			@(static) copy := tracy.Source_Location{"copy.expert_upload", "decode", "gpu bytes=2000", 0, 0}
			name :: "compute"
			tracy.___tracy_emit_gpu_new_context_serial({gpu_time = 0, period = 1, ctx = 0, type = 2})
			tracy.___tracy_emit_gpu_context_name_serial({ctx = 0, name = name, len = len(name)})
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&submit)), query_id = 0, ctx = 0})
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&copy)), query_id = 1, ctx = 0})
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = 2, ctx = 0})
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = 3, ctx = 0})
			for t, id in ([]i64{0, 1000, 2000, 3000}) {
				tracy.___tracy_emit_gpu_time_serial({gpu_time = t, query_id = u16(id), ctx = 0})
			}
			tracy.exit(0)
		}
		if len(os.args) > 1 && os.args[1] == "spec" {
			// Three rounds that verify, one that does not, and seven plain steps of 10 ms.
			{
				tracy.message("run.info arch=lfm3 name=LFM3-1.7B-QAD-Q4_0.gguf quant=Q4_0 model_bytes=1049615680 device=AMD_Radeon_RX_580_Series threads=4 ctx=512 chunk=512 gpu_layers=16 temp=0 top_k=50 seed=1 build=test")
				tracy.message("run.prompt tokens=3 hash=0123456789abcdef")
				tracy.zone("test.round")
				tracy.message("spec.round kind=mtp depth=2 drafted=2 accepted=2 emitted=3 draft_ns=2000000 verify_ns=12000000 commit_ns=1000000 total_ns=16000000")
			}
			tracy.message("spec.round kind=mtp depth=2 drafted=2 accepted=0 emitted=1 draft_ns=2000000 verify_ns=12000000 total_ns=14000000")
			tracy.message("spec.round kind=mtp depth=2 drafted=1 accepted=1 emitted=2 draft_ns=1000000 verify_ns=14000000 total_ns=15000000")
			tracy.message("spec.round kind=mtp depth=2 drafted=1 accepted=0 emitted=1 draft_ns=1000000 trunk_ns=10000000 total_ns=11000000")
			for i in 0 ..< 7 {
				tracy.message("spec.plain kind=mtp reason=first emitted=1 total_ns=10000000" if i < 3 else "spec.plain kind=mtp reason=paused emitted=1 total_ns=10000000")
			}
			tracy.exit(0)
		}
		if len(os.args) > 1 && (os.args[1] == "plain" || os.args[1] == "plain-alt") {
			if os.args[1] == "plain" {
				tracy.message("run.info arch=lfm3 name=LFM3-1.7B-QAD-Q4_0.gguf quant=Q4_0 model_bytes=1049615680 device=AMD_Radeon_RX_580_Series threads=4 ctx=512 chunk=512 gpu_layers=16 temp=0 top_k=50 seed=1 build=test")
				tracy.message("run.prompt tokens=3 hash=0123456789abcdef")
			} else {
				tracy.message("run.info arch=lfm3 name=Other.gguf quant=Q8_0 model_bytes=42 device=CPU threads=4 ctx=512 chunk=512 gpu_layers=16 temp=0 top_k=50 seed=1 build=test")
				tracy.message("run.prompt tokens=3 hash=fedcba9876543210")
			}
			for _ in 0 ..< 8 {
				tracy.zone("qwen4.vk_token")
				time.sleep(time.Millisecond)
			}
			tracy.exit(0)
		}
		if len(os.args) > 2 && os.args[1] == "diff" {
			after := os.args[2] == "after"
			@(static) submit := tracy.Source_Location{"submit", "diff", "gpu", 0, 0}
			@(static) alpha := tracy.Source_Location{"alpha", "diff", "gpu", 0, 0}
			@(static) beta := tracy.Source_Location{"beta", "diff", "gpu", 0, 0}
			@(static) copy_before := tracy.Source_Location{"copy.expert_upload", "diff", "gpu bytes=500", 0, 0}
			@(static) copy_after := tracy.Source_Location{"copy.expert_upload", "diff", "gpu bytes=700", 0, 0}
			children: [6]Diff_Child
			n := 0
			for _ in 0 ..< 2 {
				children[n] = {&alpha, 1000}
				n += 1
			}
			if after {
				children[n] = {&alpha, 1000}
				n += 1
			}
			children[n] = {&beta, 1000}
			n += 1
			children[n] = {&beta, after ? 4000 : 3000}
			n += 1
			children[n] = {(after ? &copy_after : &copy_before), 1000}
			n += 1
			tracy.message("gpu.batch lane=compute batch=1 buffers=1 first=0")
			tracy.message(fmt.tprintf("gpu.buffer lane=compute seq=0 batch=1 parent=1 zones=%d untimed=0 missing=0", n))
			name :: "compute"
			tracy.___tracy_emit_gpu_new_context_serial({gpu_time = 0, period = 1, ctx = 0, type = 2})
			tracy.___tracy_emit_gpu_context_name_serial({ctx = 0, name = name, len = len(name)})
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&submit)), query_id = 0, ctx = 0})
			for child, i in children[:n] {
				tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(child.loc)), query_id = u16(1 + 2 * i), ctx = 0})
				tracy.___tracy_emit_gpu_zone_end_serial({query_id = u16(2 + 2 * i), ctx = 0})
			}
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = u16(1 + 2 * n), ctx = 0})
			tracy.___tracy_emit_gpu_time_serial({gpu_time = 0, query_id = 0, ctx = 0})
			t := i64(100)
			for child, i in children[:n] {
				tracy.___tracy_emit_gpu_time_serial({gpu_time = t, query_id = u16(1 + 2 * i), ctx = 0})
				t += child.dur
				tracy.___tracy_emit_gpu_time_serial({gpu_time = t, query_id = u16(2 + 2 * i), ctx = 0})
			}
			tracy.___tracy_emit_gpu_time_serial({gpu_time = t, query_id = u16(1 + 2 * n), ctx = 0})
			mem_size := u64(after ? 4 << 20 : 3 << 20)
			tracy.memory_alloc(0x1000, mem_size, "vram")
			tracy.message("mem.before pool=vram bytes=1048576")
			tracy.message(fmt.tprintf("mem.use what=weights pool=vram bytes=%d", mem_size))
			tracy.plot("mem.vram_card_bytes", f64(after ? 11 << 20 : 10 << 20))
			tracy.memory_free(0x1000, "vram")
			tracy.message(after ? "run.info arch=x86_64 name=model quant=q5 device=vk" : "run.info arch=x86_64 name=model quant=q4 device=vk")
			tracy.message(after ? "run.prompt tokens=10 hash=bb" : "run.prompt tokens=10 hash=aa")
			{
				tracy.zone("bench.decode")
				if after {
					tracy.zone("qwen4.vk_token")
					tracy.zone("qwen4.vk_token")
				} else {
					tracy.zone("qwen4.vk_token")
				}
			}
			tracy.exit(0)
		}
		if len(os.args) > 1 {
			// A run that stops early: an open zone and no end mark.
			z := tracy.___tracy_emit_zone_begin(&cut, 1)
			_ = z
			time.sleep(500 * time.Millisecond)
			libc._Exit(0)
		}
		tracy.message("run.info arch=lfm3 name=LFM3-1.7B-QAD-Q4_0.gguf quant=Q4_0 model_bytes=1049615680 device=AMD_Radeon_RX_580_Series threads=4 ctx=512 chunk=512 gpu_layers=16 temp=0 top_k=50 seed=1 build=test")
		tracy.message("run.prompt tokens=3 hash=0123456789abcdef")
		tracy.plot("gpu.clock_mhz", 300)
		tracy.plot("gpu.clock_mhz", 900)
		tracy.plot("gpu.clock_mhz", 600)
		tracy.plot("gpu.mem_clock_mhz", 500)
		tracy.plot("gpu.temp_c", 42)
		tracy.plot("gpu.power_w", 48.5)
		{
			tracy.zone("fix.step", 7)
			tracy.zone("first")
			tracy.zone_dynamic("runtime name")
			tracy.message("hello")
			tracy.plot("tokens", 3)
		}
		t := thread.create_and_start(work)
		work()
		thread.destroy(t)

		tracy.message("gpu.batch lane=compute batch=1 buffers=2 first=0")
		tracy.message("gpu.batch lane=transfer batch=1 buffers=1 first=0")
		tracy.message("gpu.clock lane=compute mode=calibrated deviation_ns=40")
		tracy.message("gpu.buffer lane=compute seq=0 batch=1 parent=1 zones=2 untimed=0 missing=0")
		tracy.message("gpu.buffer lane=compute seq=1 batch=1 parent=1 zones=1 untimed=1 missing=1")
		tracy.message("gpu.buffer lane=transfer seq=0 batch=1 parent=1 zones=1 untimed=0 missing=0")
		tracy.message("gpu.pipeline name=a vgprs=64 sgprs=32 spilled_vgprs=0 spilled_sgprs=0 code_bytes=1234")
		tracy.message("gpu.pipeline name=b vgprs=32 sgprs=16 spilled_vgprs=4 spilled_sgprs=0 code_bytes=567")
		tracy.message("gpu.pipeline name=b vgprs=32 sgprs=16 spilled_vgprs=4 spilled_sgprs=0 code_bytes=567")
		// Two dispatches of one submission that overlap on the GPU.
		@(static) submit := tracy.Source_Location{"submit", "prefill", "gpu", 0, 0}
		@(static) a := tracy.Source_Location{"a", "prefill", "gpu groups=4x1x1 rows=2 cols=3 batch=1 bytes=10000", 4, 0}
		@(static) b := tracy.Source_Location{"b", "prefill", "gpu", 0, 0}
		name :: "compute"
		tracy.___tracy_emit_gpu_new_context_serial({gpu_time = 1000, period = 1, ctx = 0, type = 2})
		tracy.___tracy_emit_gpu_context_name_serial({ctx = 0, name = name, len = len(name)})
		tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&submit)), query_id = 0, ctx = 0})
		for location, i in ([]^tracy.Source_Location{&a, &b}) {
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(location)), query_id = u16(2 + 2 * i), ctx = 0})
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = u16(3 + 2 * i), ctx = 0})
		}
		tracy.___tracy_emit_gpu_zone_end_serial({query_id = 1, ctx = 0})
		for time, id in ([]i64{2000, 9000, 2000, 7000, 5000, 9000}) {
			tracy.___tracy_emit_gpu_time_serial({gpu_time = time, query_id = u16(id), ctx = 0})
		}
		// A second buffer of the batch, with time that no dispatch covers, and after a
		// later submit a third one 1 s after the start.
		buffer :: proc(child: ^tracy.Source_Location, first: u16, times: [4]i64) {
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(&submit_location)), query_id = first, ctx = 0})
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(child)), query_id = first + 1, ctx = 0})
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = first + 2, ctx = 0})
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = first + 3, ctx = 0})
			for time, i in times {
				tracy.___tracy_emit_gpu_time_serial({gpu_time = time, query_id = first + u16(i), ctx = 0})
			}
		}
		buffer(&b, 10, {20000, 21000, 25000, 30000})
		time.sleep(20 * time.Millisecond)
		tracy.message("gpu.batch lane=compute batch=2 buffers=1 first=2")
		tracy.message("gpu.buffer lane=compute seq=2 batch=2 parent=1 zones=1 untimed=0 missing=0")
		buffer(&b, 20, {1_000_000_000, 1_000_000_000, 1_000_004_000, 1_000_004_000})
		// A second queue with one dispatch of 10 s, so that it crosses both windows.
		@(static) long := tracy.Source_Location{"long", "decode", "gpu", 0, 0}
		tracy.___tracy_emit_gpu_new_context_serial({gpu_time = 0, period = 1, ctx = 1, type = 2})
		other :: "transfer"
		tracy.___tracy_emit_gpu_context_name_serial({ctx = 1, name = other, len = len(other)})
		for location, i in ([]^tracy.Source_Location{&submit, &long}) {
			tracy.___tracy_emit_gpu_zone_begin_serial({srcloc = u64(uintptr(location)), query_id = u16(2 * i), ctx = 1})
		}
		for id in ([]u16{3, 1}) {
			tracy.___tracy_emit_gpu_zone_end_serial({query_id = id, ctx = 1})
		}
		// Tracy reads a large step back in GPU time as a counter overflow.
		for id in ([]u16{0, 2, 3, 1}) {
			tracy.___tracy_emit_gpu_time_serial({gpu_time = 10_000_000_000 if id % 2 == 1 else 0, query_id = id, ctx = 1})
		}
		{
			tracy.zone("test.outer")
			for _ in 0 ..< 2 {
				time.sleep(time.Millisecond)
				tracy.zone("test.window")
				tracy.plot("missed", 1)
				tracy.plot("missed", 2)
				time.sleep(time.Millisecond)
			}
		}
		{
			// One dispatch of a pool, then two decode tokens.
			tracy.zone("pool.dispatch")
			{
				tracy.zone("pool.job")
			}
			worker := thread.create_and_start(pool_worker)
			thread.destroy(worker)
			tracy.zone("pool.join")
		}
		for misses in ([]f64{1, 3}) {
			tracy.zone("qwen4.vk_token")
			tracy.plot("moe.tokens", 1)
			tracy.plot("moe.hits", 4 - misses)
			tracy.plot("moe.misses", misses)
		}
		tracy.plot("drafter.hits", 6)
		tracy.plot("drafter.misses", 2)
		tracy.message("untimed: copy")
		{
			z := tracy.zone("sample")
			tracy.zone_text(z, "path=greedy n=16 kept=1 nonfinite=3")
		}
		{
			tracy.zone("serve.run")
			tracy.message("serve.request id=1 queue_ns=1000000 prefill_ns=2000000 ttft_ns=3500000 decode_ns=4000000 prompt=10 cached=2 output=8 reason=stop")
		}
		{
			tracy.zone("serve.run")
			{
				tracy.zone("media.decode")
				{
					tracy.zone("media.resample")
					time.sleep(time.Millisecond)
				}
				time.sleep(time.Millisecond)
			}
			{
				encode := tracy.zone("media.encode")
				tracy.zone_text(encode, "tokens=6")
				{
					tracy.zone("encoder.mel")
					time.sleep(time.Millisecond)
				}
				time.sleep(time.Millisecond)
			}
			tracy.message("serve.request id=2 queue_ns=3000000 prefill_ns=4000000 ttft_ns=7500000 decode_ns=8000000 prompt=20 cached=0 output=4 reason=length")
		}
		tracy.exit(0)
	}
}
`

record :: proc(t: ^testing.T, capture, program, trace: string, argument: ..string) -> bool {
	// A free port, so that parallel runs do not meet.
	socket, listen_err := net.listen_tcp({net.IP4_Loopback, 0})
	if !testing.expect(t, listen_err == nil) {
		return false
	}
	endpoint, _ := net.bound_endpoint(socket)
	net.close(socket)
	port := fmt.tprint(endpoint.port)

	// The capture starts first. timeout stops it if the program never connects.
	// A kill of timeout would leave the capture to run, so always wait for it.
	recorder, start_err := os.process_start({command = {"timeout", "-k", "5", "60", capture, "-o", trace, "-p", port}})
	if !testing.expect(t, start_err == nil) {
		return false
	}
	env, _ := os.environ(context.temp_allocator)
	with_port := make([dynamic]string, context.temp_allocator)
	append(&with_port, ..env)
	append(&with_port, fmt.tprintf("TRACY_PORT=%s", port), "TRACY_NO_EXIT=1")
	if len(argument) > 0 && argument[0] == "samples" {
		append(&with_port, "TRACY_NO_SYS_TRACE=0")
	}
	if len(argument) > 0 && argument[0] == "windows" {
		append(&with_port, "TERNSHIFT_TRACE_WINDOWS=150,last,decode")
	}
	command := make([dynamic]string, context.temp_allocator)
	append(&command, "timeout", "30", program)
	append(&command, ..argument)
	ran, stdout, stderr, err := os.process_exec({command = command[:], env = with_port[:]}, context.temp_allocator)
	testing.expectf(t, err == nil && ran.success, "%v: %v %s %s", command, err, stdout, stderr)
	state, wait_err := os.process_wait(recorder)
	return testing.expect(t, err == nil && ran.success && wait_err == nil && state.success)
}

// It needs the output of scripts/tracy-lib and passes without it. It also tests
// the trace reader of scripts/lib/tracy-report.
@(test)
a_capture_gets_every_event_of_a_short_run :: proc(t: ^testing.T) {
	root :: #directory + "../../"
	capture :: root + "build/tracy/bin/tracy-capture"
	export :: root + "build/tracy/bin/tracy-csvexport"
	report :: root + "build/tracy/bin/tracy-report"
	if !os.exists(capture) || !os.exists(export) || !os.exists(report) || !os.exists(root + "build/tracy/libTracyClient.a") {
		return
	}
	dir, dir_err := os.make_directory_temp("", "ternshift-tracy-*", context.temp_allocator)
	if !testing.expect(t, dir_err == nil) {
		return
	}
	defer os.remove_all(dir)
	program := fmt.tprintf("%s/program", dir)
	trace := fmt.tprintf("%s/trace.tracy", dir)

	run :: proc(t: ^testing.T, command: []string, env: []string = nil) -> (string, bool) {
		state, stdout, stderr, err := os.process_exec({command = command, env = env}, context.temp_allocator)
		ok := err == nil && state.success
		testing.expectf(t, ok, "%v: %v %s %s", command, err, stdout, stderr)
		return string(stdout), ok
	}
	source := fmt.tprintf("%s/main.odin", dir)
	if !testing.expect(t, os.write_entire_file(source, FIXTURE) == nil) {
		return
	}
	build := []string{"odin", "build", source, "-file", "-collection:repo=" + root + "src", "-define:TERNSHIFT_TRACY=true", "-debug", fmt.tprintf("-out:%s", program)}
	if _, built := run(t, build); !built {
		return
	}

	cut := fmt.tprintf("%s/cut.tracy", dir)
	records := fmt.tprintf("%s/memory.tracy", dir)
	if !record(t, capture, program, records, "mem") {
		return
	}
	memory, _ := run(t, {report, "memory", records, "--json"})
	for want in ([]string {
		`"name":"vram","peak_bytes":5242880,"final_bytes":4194304,"before_connection_bytes":1048576,"allocs":2,"frees":1,"at_use_bytes":5242880,"unnamed_bytes":2097152,"use":{"weights":3145728}`,
		`"bytes":3145728,`,
		`"zone":"bench.prefill"`,
		`"name":"before_first_prefill"`,
	}) {
		testing.expectf(t, strings.contains(memory, want), "no %q in:\n%s", want, memory)
	}
	memory_text, _ := run(t, {report, "memory", records})
	for want in ([]string{"expert.cache bytes=4096 budget=8192 reserve=1024 resident=3 experts=9\n", "moved to system memory, largest sample: 2.00 MiB\n"}) {
		testing.expectf(t, strings.contains(memory_text, want), "no %q in:\n%s", want, memory_text)
	}
	sampled := fmt.tprintf("%s/samples.tracy", dir)
	if !record(t, capture, program, sampled, "samples") {
		return
	}
	Samples :: struct {
		samples:   int,
		sample_ms: f64,
		functions: []struct {
			name: string,
			self: int,
		},
		lines:     []struct {
			line, function: string,
			self:           int,
		},
		zones:     []struct {
			name:        string,
			self, total: int,
		},
	}
	hot_text, _ := run(t, {report, "samples", sampled, "--within", "work.burn", "--json"})
	hot: Samples
	if testing.expectf(t, json.unmarshal_string(hot_text, &hot, allocator = context.temp_allocator) == nil, "samples:\n%s", hot_text) &&
	   hot.samples > 0 { // The kernel can forbid samples, for example in a container.
		testing.expectf(t, f64(hot.samples)*hot.sample_ms < 400, "samples outside the zone:\n%s", hot_text)
		if testing.expect(t, len(hot.functions) > 0 && len(hot.lines) > 0) {
			first := hot.functions[0]
			testing.expectf(t, strings.contains(first.name, "burn") && 2*first.self > hot.samples, "samples:\n%s", hot_text)
			testing.expectf(t, strings.contains(hot.lines[0].line, "main.odin:"), "samples:\n%s", hot_text)
			testing.expectf(t, len(hot.zones) == 1 && hot.zones[0].name == "work.burn" && hot.zones[0].total == hot.samples, "samples:\n%s", hot_text)
		}
	}
	transfers, _ := run(t, {report, "transfers", records, "--json"})
	for want in ([]string {
		`"decode_tokens":2,"gpu_copies_without_bytes":0`,
		`"io_read_bytes":4096,"host_copy_bytes":2048,"io_read_bytes_per_token":2048,"host_copy_bytes_per_token":1024,`,
		`"direction":"host->GPU","purpose":"copy.expert_upload","count":1,"bytes":2000,"ms":0.001000,"gb_s":2.000,`,
		`"direction":"file->host","purpose":"io.expert_read","count":1,"bytes":4096,`,
		`"decode_bytes_per_token":2048,`,
		`"move":"SSD->RAM","purpose":"expert","mechanism":"io_uring","label":"default","count":2,"bytes":12288,`,
		`"request_only":false,`,
		`"qd_mean":64.000,"qd_max":64,"wait_ms":`,
		`"hits":0,"misses":2,`,
		`"sizes":[{"bytes":4096,"class":"4 KiB","count":1,`,
		`{"bytes":8192,"class":"8 KiB","count":1,`,
		`"move":"RAM->VRAM","purpose":"expert","mechanism":"staging_sdma","label":"","count":1,"bytes":4096,`,
		`"hits":1,"misses":0,"cpu_ms":0.000000,"faults":0,"outcome":"hit","sizes":[{"bytes":4096,"class":"4 KiB","count":1,`,
		`"disk_files":[{"label":"default","path":"/tmp/sample","bytes":4096,"allocated":8192}]`,
	}) {
		testing.expectf(t, strings.contains(transfers, want), "no %q in:\n%s", want, transfers)
	}
	transfers_text, _ := run(t, {report, "transfers", records})
	for want in ([]string {
		"move\tpurpose\tmechanism\tlabel\tcount\tMiB\tGB/s\tms\tp50_ms\tp95_ms\tp99_ms\tmax_ms\tqd_mean\tqd_max\twait_ms\thits\tmisses\tcpu_ms\tfaults\toutcome\n",
		"SSD->RAM\texpert\tio_uring\tdefault\t2\t0.01\t",
		"RAM->VRAM\texpert\tstaging_sdma\t\t1\t0.00\t",
		"By size class:",
		"SSD->RAM\texpert\tio_uring\tdefault\t4096\t4 KiB\t1\t0.00\t",
		"SSD->RAM\texpert\tio_uring\tdefault\t8192\t8 KiB\t1\t0.01\t",
		"default\t/tmp/sample\t0.00\t0.01\n",
	}) {
		testing.expectf(t, strings.contains(transfers_text, want), "no %q in:\n%s", want, transfers_text)
	}
	// Old traces with no run or GPU state records still give a summary.
	old, _ := run(t, {report, "summary", records, "--json"})
	testing.expectf(t, strings.contains(old, `"run":{},"gpu_state":{}`), "old summary:\n%s", old)
	old_text, _ := run(t, {report, "summary", records})
	testing.expectf(t, !strings.contains(old_text, "Run:") && !strings.contains(old_text, "GPU state:"), "old text:\n%s", old_text)

	if !record(t, capture, program, trace) || !record(t, capture, program, cut, "cut") {
		return
	}

	zones, _ := run(t, {export, trace})
	for want in ([]string{"first,", "runtime name,", "work,"}) {
		testing.expectf(t, strings.contains(zones, want), "no zone %q in:\n%s", want, zones)
	}
	events, _ := run(t, {export, "-u", trace})
	testing.expect_value(t, strings.count(events, "\nwork,"), 10)
	rows, _ := run(t, {report, "zones", trace})
	// The value of fix.step is a position, thus it has no layer.
	for want in ([]string{"gpu\tcompute\t1\tsubmit\ta\tprefill\tgpu groups=4x1x1 rows=2 cols=3 batch=1 bytes=10000\t4\t3\t", "gpu\tcompute\t1\tsubmit\tb\tprefill\tgpu\t0\t\t", "\t5000\t5000\t"}) {
		testing.expectf(t, strings.contains(rows, want), "no %q in:\n%s", want, rows)
	}
	text := rows
	for line in strings.split_lines_iterator(&text) {
		field := strings.split(line, "\t", context.temp_allocator)
		if len(field) == 14 && field[4] == "fix.step" {
			testing.expect_value(t, field[8], "")
		}
	}
	summary, _ := run(t, {report, "summary", trace, "--json"})
	// The 2000 ns of overlap go in equal parts to a and b. The second buffer has
	// 6000 ns with no dispatch. The last gap starts before its submit.
	for want in ([]string {
		`"incomplete":[]`,
		`"nonfinite":{"count":3,"first_ms":`,
		`"coverage":{"buffers":4,"zones":5,"untimed":1,"missing":1,`,
		`"unknown":[],"lost":[]`,
		`"name":"compute","wall_ms":1000.002000,"busy_ms":0.015000,"uncovered_ms":0.006000,"idle_ms":999.981000,"buffers":3,"batches":2,"longest_buffer_ms":0.010000,"longest_batch_ms":0.028000,`,
		`"clock":"calibrated 40ns"`,
		`"name":"a","count":1,"sum_ms":0.005000,"attr_ms":0.004000`,
		`"ms":999.970000,"state":"partly"`,
		`"ms":0.011000,"state":"waiting"`,
		`{"text":"untimed: copy","count":1}`,
		`"run":{"arch":"lfm3","name":"LFM3-1.7B-QAD-Q4_0.gguf","quant":"Q4_0","model_bytes":1049615680,"device":"AMD_Radeon_RX_580_Series","threads":4,"ctx":512,"chunk":512,"gpu_layers":16,"temp":0,"top_k":50,"seed":1,"build":"test"}`,
		`"gpu_state":{"gpu.clock_mhz":{"min":300.000,"mean":600.000,"max":900.000},"gpu.mem_clock_mhz":{"min":500.000,"mean":500.000,"max":500.000},"gpu.temp_c":{"min":42.000,"mean":42.000,"max":42.000},"gpu.power_w":{"min":48.500,"mean":48.500,"max":48.500}}`,
	}) {
		testing.expectf(t, strings.contains(summary, want), "no %q in:\n%s", want, summary)
	}
	summary_text, _ := run(t, {report, "summary", trace})
	for want in ([]string {
		"WARNING: 3 non-finite logits ignored by the sampler; first at ",
		"Run: arch=lfm3 name=LFM3-1.7B-QAD-Q4_0.gguf quant=Q4_0 model_bytes=1049615680 device=AMD_Radeon_RX_580_Series threads=4 ctx=512 chunk=512 gpu_layers=16 temp=0 top_k=50 seed=1 build=test",
		"GPU state: gpu.clock_mhz min=300.000 mean=600.000 max=900.000; gpu.mem_clock_mhz min=500.000 mean=500.000 max=500.000; gpu.temp_c min=42.000 mean=42.000 max=42.000; gpu.power_w min=48.500 mean=48.500 max=48.500",
	}) {
		testing.expectf(t, strings.contains(summary_text, want), "no %q in:\n%s", want, summary_text)
	}
	shapes, _ := run(t, {report, "summary", trace, "--by", "shape"})
	testing.expectf(t, strings.contains(shapes, "\ta\tgroups=4x1x1 rows=2 cols=3 batch=1 bytes=10000\t0.005\t2.000\t100.0\tn/a\tn/a\t"), "shapes:\n%s", shapes)
	room, _ := run(t, {report, "summary", trace, "--by", "shape", "--peak", "4", "--sort", "headroom"})
	testing.expectf(t, strings.contains(room, "bytes=10000\t0.005\t2.000\t50.0\tn/a\tn/a\t"), "headroom:\n%s", room)
	testing.expect(t, strings.count(shapes, "\n") <= 60)
	shaders, _ := run(t, {report, "shaders", trace})
	for want in ([]string {
		"gpu_ms\tcount\tspill\tname\tcode_bytes\tsgprs\tspilled_sgprs\tspilled_vgprs\tvgprs\n",
		"\t1\tno\ta\t1234\t32\t0\t0\t64\n",
		"\t3\tyes\tb\t567\t16\t0\t4\t32\n",
	}) {
		testing.expectf(t, strings.contains(shaders, want), "no %q in:\n%s", want, shaders)
	}
	testing.expect_value(t, strings.count(shaders, "\tb\t567\t"), 1)
	shaderJson, _ := run(t, {report, "shaders", trace, "--top", "1", "--json"})
	testing.expectf(t, strings.contains(shaderJson, `"pipelines":[{"name":"b","gpu_ms":0.012000,"count":3,"spill":true,`) &&
		!strings.contains(shaderJson, `"name":"a"`), "shaders JSON:\n%s", shaderJson)
	tokens, _ := run(t, {report, "tokens", trace, "--name", "test.window"})
	testing.expectf(t, strings.contains(tokens, "\tsum(missed)") && strings.count(tokens, "\t3\t0\t0\t0\t0\n") == 2, "tokens:\n%s", tokens)
	plots, _ := run(t, {report, "plots", trace, "--name", "missed"})
	testing.expect_value(t, strings.count(plots, "missed\t"), 4)
	experts, _ := run(t, {report, "experts", trace, "--json"})
	for want in ([]string{`"phase":"decode","samples":2,"tokens":2,"hit_rate":0.500000`, `"moe.misses":{"total":4,"mean_per_token":2.000000,"p95_per_token":3.000000}`, `"low_misses":1.000000`, `"high_misses":3.000000`, `"drafter":{"steps":1,"hits":6,"misses":2,"hit_rate":0.750000}`}) {
		testing.expectf(t, strings.contains(experts, want), "no %q in:\n%s", want, experts)
	}
	experts_text, _ := run(t, {report, "experts", trace})
	testing.expectf(t, strings.contains(experts_text, "drafter: 1 steps, hit rate 75.0% (6 hits, 2 misses)"), "experts:\n%s", experts_text)
	pool, _ := run(t, {report, "pool", trace, "--json"})
	testing.expectf(t, strings.contains(pool, `"jobs_with_no_dispatch":0`) && strings.contains(pool, `"phase":"other","dispatches":1,"single_job":0`), "pool:\n%s", pool)
	requests, _ := run(t, {report, "requests", trace})
	for want in ([]string {
		"id\tqueue_ms\tprefill_ms\tttft_ms\tdecode_ms\tmedia_ms\tmedia_tokens\ttokens_s\tprompt\tcached\toutput\treason\n",
		"1\t1.000\t2.000\t3.500\t4.000\t0.000\t0\t2000.000\t10\t2\t8\tstop\n",
		"\n2\t3.000\t4.000\t7.500\t8.000\t",
		"\t6\t500.000\t20\t0\t4\tlength\n",
		"p50\t1.000\t2.000\t3.500\t4.000\t0.000\t\t\t\t\t\t\n",
		"p95\t3.000\t4.000\t7.500\t8.000\t",
	}) {
		testing.expectf(t, strings.contains(requests, want), "no %q in:\n%s", want, requests)
	}
	requests_json, _ := run(t, {report, "requests", trace, "--json"})
	for want in ([]string {
		`"media_ms":0.000000,"media_tokens":0,"media_decode_ms":0.000000,"media_resample_ms":0.000000,"media_mel_ms":0.000000,"media_encoder_ms":0.000000`,
		`"media_tokens":6,"media_decode_ms":`,
	}) {
		testing.expectf(t, strings.contains(requests_json, want), "no %q in:\n%s", want, requests_json)
	}
	nopool, _ := run(t, {report, "pool", cut})
	testing.expectf(t, strings.contains(nopool, "The thread pool had no work"), "pool:\n%s", nopool)
	short, _ := run(t, {report, "summary", cut})
	testing.expectf(t, strings.has_prefix(short, "INCOMPLETE: no trace.end") && strings.contains(short, "1 open zones"), "cut run:\n%s", short)
	// The outer zone gives one row for each window, with one id.
	pieces, _ := run(t, {report, "zones", trace, "--name", "test.outer", "--within", "test.window"})
	lines := strings.split_lines(strings.trim_space(pieces), context.temp_allocator)
	if testing.expect_value(t, len(lines), 3) {
		testing.expect_value(t, lines[1][strings.last_index_byte(lines[1], '\t'):], lines[2][strings.last_index_byte(lines[2], '\t'):])
	}
	// The long dispatch and the outer zone are clipped to the two windows.
	within, _ := run(t, {report, "summary", trace, "--json", "--within", "test.window"})
	head := `"within":{"name":"test.window","windows":2,"ms":`
	if at := strings.index(within, head); testing.expectf(t, at >= 0, "no windows in:\n%s", within) {
		ms := within[at + len(head):]
		ms = ms[:strings.index_byte(ms, '}')]
		for want in ([]string {
			fmt.tprintf(`"name":"long","count":1,"sum_ms":%s`, ms),
			fmt.tprintf(`"name":"test.outer","count":1,"total_ms":%s`, ms),
			fmt.tprintf(`"wall_ms":%s,"busy_ms":%s,"uncovered_ms":0.000000,"idle_ms":0.000000,"buffers":1`, ms, ms),
		}) {
			testing.expectf(t, strings.contains(within, want), "no %q in:\n%s", want, within)
		}
	}
	state_unknown, _, hint, _ := os.process_exec({command = {report, "summary", trace, "--within", "no.window"}}, context.temp_allocator)
	testing.expectf(t, !state_unknown.success && strings.contains(string(hint), "test.window"), "unknown name: %s", hint)
	speculative := fmt.tprintf("%s/spec.tracy", dir)
	if !record(t, capture, program, speculative, "spec") {
		return
	}
	verdict, _ := run(t, {report, "spec", speculative, "--json"})
	for want in ([]string {
		`"steps":7,"tokens":7,"directly_after_a_round":1,"ms_per_token":10.000000,"not_verified_steps":1,`,
		`{"reason":"paused","steps":4,`,
		`"rounds":4,"not_verified":1,"drafted":6,"verified_drafts":5,"accepted":3,"nodes":0,"emitted":7,"acceptance":0.500000,"tokens_per_round":1.750000`,
		`"positions":[{"accepted":2,"drafted":3},{"accepted":1,"drafted":2}]`,
		`{"by":"depth","value":2,"rounds":3,"tokens_per_round":2.000000,"total_mean_ms":15.000000,"total_p95_ms":16.000000`,
		`"zero_rounds":2,"zero_ms":25.000000,"zero_above_plain_ms":5.000000,"rejected_draft_ms":3.000000`,
		`"result":"gain","weak":false,"ms_per_token":8.000000,"plain_ms_per_token":10.000000,"gain_percent":25.000`,
		`"break_even":[{"depth":2,"rounds":3,"acceptance":0.600000,"necessary":0.300000}]`,
	}) {
		testing.expectf(t, strings.contains(verdict, want), "no %q in:\n%s", want, verdict)
	}
	plain := fmt.tprintf("%s/plain.tracy", dir)
	plain_alt := fmt.tprintf("%s/plain-alt.tracy", dir)
	if !record(t, capture, program, plain, "plain") || !record(t, capture, program, plain_alt, "plain-alt") {
		return
	}
	matched, _ := run(t, {report, "spec", speculative, "--plain", plain, "--json"})
	testing.expectf(t, strings.contains(matched, `"warnings":[]`) && strings.contains(matched, `"steps":8,"tokens":8`), "matched spec:\n%s", matched)
	mismatch, _ := run(t, {report, "spec", speculative, "--plain", plain_alt, "--json"})
	for want in ([]string {
		`"warnings":["WARNING: model differs (`,
		`WARNING: prompt hash differs`,
		`WARNING: device differs (`,
	}) {
		testing.expectf(t, strings.contains(mismatch, want), "no %q in:\n%s", want, mismatch)
	}
	mismatch_text, _ := run(t, {report, "spec", speculative, "--plain", plain_alt})
	for want in ([]string{"WARNING: model differs (", "WARNING: prompt hash differs", "WARNING: device differs ("}) {
		testing.expectf(t, strings.contains(mismatch_text, want), "no %q in:\n%s", want, mismatch_text)
	}
	// No verdict without plain steps, here or in the second trace.
	unknown, _ := run(t, {report, "spec", speculative, "--within", "test.round", "--plain", trace, "--json"})
	testing.expectf(t, strings.contains(unknown, `"result":"unknown","weak":false,"ms_per_token":5.333333}`) && strings.contains(unknown, " plain decode steps"), "spec:\n%s", unknown)
	rounds, _ := run(t, {report, "tokens", speculative, "--name", "test.round"})
	testing.expectf(t, strings.contains(rounds, "\tmtp\t2\t2\t2\t3\t2000000\t12000000\t1000000\n"), "rounds:\n%s", rounds)
	latency_trace := fmt.tprintf("%s/latency.tracy", dir)
	if !record(t, capture, program, latency_trace, "latency") {
		return
	}
	divided, _ := run(t, {report, "latency", latency_trace, "--json"})
	Latency :: struct {
		steps, tokens: int,
		wall_ms:       f64,
		parts:         []struct {
			name:     string,
			total_ms: f64,
		},
		slowest_steps: []struct {
			step, expert_misses, read_bytes, upload_bytes: f64,
		},
	}
	latency: Latency
	if testing.expectf(t, json.unmarshal_string(divided, &latency, allocator = context.temp_allocator) == nil, "latency:\n%s", divided) {
		parts: map[string]f64
		defer delete(parts)
		sum: f64
		for part in latency.parts {
			parts[part.name] = part.total_ms
			sum += part.total_ms
		}
		testing.expect_value(t, latency.steps, 2)
		testing.expectf(t, abs(sum - latency.wall_ms) < 0.001, "parts %v, wall %v", sum, latency.wall_ms)
		// A sleep can be long, thus the parts have only low limits. A read under
		// the dispatch must not be in expert_load.
		testing.expectf(t, parts["gpu_busy"] >= 59 && parts["expert_load"] >= 39 && parts["expert_load"] < 70 &&
			parts["gpu_wait"] >= 19 && parts["cpu:work.host"] >= 19 && parts["no_name"] >= 19 && len(parts) == 5, "latency:\n%s", divided)
		if testing.expect(t, len(latency.slowest_steps) == 2) {
			slowest := latency.slowest_steps[0]
			testing.expectf(t, slowest.step == 1 && slowest.expert_misses == 3 && slowest.read_bytes == 4096 && slowest.upload_bytes == 8192, "latency:\n%s", divided)
		}
	}
	idle_text, _ := run(t, {report, "idle", latency_trace, "--within", "bench.decode", "--json"})
	Idle :: struct {
		wall_ms: f64,
		gaps:    []struct {
			cause:     string,
			count:     int,
			total_ms:  f64,
			p50_ms:    f64,
			p95_ms:    f64,
			max_ms:    f64,
		},
	}
	idle: Idle
	if testing.expectf(t, json.unmarshal_string(idle_text, &idle, allocator = context.temp_allocator) == nil, "idle:\n%s", idle_text) {
		// The trace has one submit zone over most of the run: idle at its start (1 ms,
		// the first token) and after it (20 ms). Both are inside the step zone.
		causes: map[string]f64
		defer delete(causes)
		total: f64
		for gap in idle.gaps {
			causes[gap.cause] = gap.total_ms
			total += gap.total_ms
			testing.expectf(t, gap.p50_ms <= gap.p95_ms && gap.p95_ms <= gap.max_ms && gap.max_ms <= gap.total_ms, "idle:\n%s", idle_text)
		}
		testing.expectf(t, total >= 19 && total < 40 && causes["qwen4.vk_token"] >= 19 && causes["qwen4.vk_token"] < 40 &&
			len(idle.gaps) == 1 && idle.gaps[0].count == 2, "idle:\n%s", idle_text)
	}
	idle_lines, _ := run(t, {report, "idle", latency_trace, "--within", "bench.decode"})
	testing.expectf(t, strings.contains(idle_lines, "GPU idle gaps by CPU zone") && strings.contains(idle_lines, "qwen4.vk_token\t2\t"), "idle:\n%s", idle_lines)
	// The tokens of a speculative run come from its records.
	spec_diff, _ := run(t, {report, "diff", speculative, speculative, "--json"})
	testing.expectf(t, strings.contains(spec_diff, `"tokens":{"before":14,`), "spec diff:\n%s", spec_diff)
	hc_trace := fmt.tprintf("%s/hc.tracy", dir)
	if !record(t, capture, program, hc_trace, "hc") {
		return
	}
	hc_shapes, _ := run(t, {report, "summary", hc_trace, "--by", "shape", "--peak", "100", "--peak-gflops", "1000"})
	hc_row := ""
	for line in strings.split_lines_iterator(&hc_shapes) {
		if strings.contains(line, "fitq_hc_up.spv") {
			hc_row = line
			break
		}
	}
	testing.expectf(t, strings.contains(hc_row, "groups=64x1x1 rows=8192 cols=256 batch=1 bytes=2200000"), "hc shape:\n%s", hc_shapes)
	fields := strings.split(hc_row, "\t", context.temp_allocator)
	testing.expectf(t, len(fields) >= 17 && fields[13] == "1.907" && fields[16] == "memory", "hc row:\n%s", hc_shapes)
	messages, _ := run(t, {export, "-m", trace})
	testing.expectf(t, strings.contains(messages, "hello") && strings.contains(messages, "run.info arch=lfm3") && strings.contains(messages, "run.prompt tokens=3 hash=0123456789abcdef"), "messages:\n%s", messages)

	windowed := fmt.tprintf("%s/windows.tracy", dir)
	if !record(t, capture, program, windowed, "windows") {
		return
	}
	kept, _ := run(t, {report, "zones", windowed})
	for want in ([]string{"trace.window.150", "trace.window.last", "trace.window.decode", "chunk.200", "decode.rest"}) {
		testing.expectf(t, strings.contains(kept, want), "no %q in:\n%s", want, kept)
	}
	testing.expectf(t, !strings.contains(kept, "chunk.0") && !strings.contains(kept, "chunk.100"), "zones outside the windows:\n%s", kept)
	// A window that never occurs is an error. This run has no capture.
	missing, _, missing_text, _ := os.process_exec({command = {"env", "TERNSHIFT_TRACE_WINDOWS=900", program, "windows"}}, context.temp_allocator)
	testing.expectf(t, missing.exit_code == 1 && strings.contains(string(missing_text), `window "900" never occurred`), "missing window: %v %s", missing, string(missing_text))

	beforeDiff := fmt.tprintf("%s/diff-before.tracy", dir)
	afterDiff := fmt.tprintf("%s/diff-after.tracy", dir)
	if !record(t, capture, program, beforeDiff, "diff", "before") || !record(t, capture, program, afterDiff, "diff", "after") {
		return
	}
	same, _ := run(t, {report, "diff", beforeDiff, beforeDiff, "--json"})
	for want in ([]string {
		`"wall_ms":{"before":`, `"after":`, `"change":0,"percent":0.000000`,
		`"calls_change":0,"total_ms_before":`, `"total_ms_change":0.000000`,
	}) {
		testing.expectf(t, strings.contains(same, want), "no %q in:\n%s", want, same)
	}
	withinSame, _ := run(t, {report, "diff", trace, trace, "--within", "test.window", "--json"})
	for want in ([]string{`"within":"test.window"`, `"total_ms_change":0.000000`}) {
		testing.expectf(t, strings.contains(withinSame, want), "no %q in:\n%s", want, withinSame)
	}
	changed, _ := run(t, {report, "diff", beforeDiff, afterDiff, "--json"})
	for want in ([]string {
		`"tokens":{"before":1,"after":2,"change":1,"percent":100.000000}`,
		`"different number of tokens: before=1 after=2"`,
		`{"name":"alpha","calls_before":2,"calls_after":3,"calls_change":1,"total_ms_before":0.002000,"total_ms_after":0.003000,"total_ms_change":0.001000,"total_ms_percent":50.000000`,
		`"from_calls_ms":0.001000,"from_call_ms":0.000000`,
		`{"name":"beta","calls_before":2,"calls_after":2,"calls_change":0,"total_ms_before":0.004000,"total_ms_after":0.005000,"total_ms_change":0.001000,"total_ms_percent":25.000000`,
		`"from_calls_ms":0.000000,"from_call_ms":0.001000`,
		`"mark":"noise"}`,
		`"name":"pool vram","before_bytes":4194304,"after_bytes":5242880,"change_bytes":1048576`,
		`"name":"use vram weights","before_bytes":3145728,"after_bytes":4194304,"change_bytes":1048576`,
		`"name":"card","before_bytes":10485760,"after_bytes":11534336,"change_bytes":1048576`,
		`"name":"host->GPU/copy.expert_upload","before_bytes":500,"after_bytes":700,"change_bytes":200`,
		`"key":"quant","before":"q4","after":"q5"`,
		`"key":"run.prompt[0].hash","before":"aa","after":"bb"`,
		`"caveat":"One pair of traces is not a statistical proof."`,
	}) {
		testing.expectf(t, strings.contains(changed, want), "no %q in:\n%s", want, changed)
	}
	cutDiff, _ := run(t, {report, "diff", cut, trace, "--json"})
	for want in ([]string{`"INCOMPLETE before: no trace.end`, `"1 open zones"`, `"mark":"only_after"`}) {
		testing.expectf(t, strings.contains(cutDiff, want), "no %q in:\n%s", want, cutDiff)
	}
}
