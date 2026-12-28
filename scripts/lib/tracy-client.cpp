// The Tracy client and one function that its C API does not have. scripts/tracy-lib
// compiles this file.
#include <stdint.h>
#include "TracyClient.cpp"

// The connection that gets the events now.
extern "C" uint64_t ternshift_tracy_connection_id()
{
    return tracy::GetProfiler().ConnectionId();
}
