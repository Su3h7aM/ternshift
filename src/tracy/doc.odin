// Package tracy connects the engine to the Tracy profiler 0.15.1
// (https://github.com/wolfpld/tracy, BSD-3-Clause).
//
// Without -define:TERNSHIFT_TRACY=true, the procedures here compile to nothing
// and nothing is linked. scripts/build --tracy sets the define and builds the
// client with scripts/tracy-lib, which holds the client defines. The raw
// ___tracy_* procedures exist only with the define: call them in `when ENABLED`.
//
// The client is on demand: it records only while a capture is connected, so
// memory stays bounded without one. Before main, the program waits up to
// WAIT_MS for a capture that is already started, so that capture is complete.
// With TRACY_NO_EXIT=1 in the environment it waits until a capture connects.
// A capture that connects later misses the earlier events and the zones that
// are open at that time. It listens on localhost only; TRACY_PORT sets the port.
//
// The C++ runtime starts and stops the client. os.exit does not stop it and can
// lose the last events: use tracy.exit.
//
// A zone lasts until the end of the scope:
//
//	tracy.zone("decode")
//	tracy.zone("layer", u64(i))
//
// Names that are not constant must go through zone_dynamic.
package tracy
