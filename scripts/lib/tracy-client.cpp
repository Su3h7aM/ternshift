// The Tracy client and the functions that its C API does not have. scripts/tracy-lib
// compiles this file. src/tracy/tracy.odin has the same structs.
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>

// CPU samples are opt-in: `mise run trace --sample` sets TRACY_NO_SYS_TRACE=0.
// Tracy samples by default and reads the variable in its own constructors, which
// have the priorities 101 to 108. This one is first in the file.
__attribute__( ( constructor( 101 ) ) ) static void ternshift_no_samples()
{
    setenv( "TRACY_NO_SYS_TRACE", "1", 0 );
}

// Tracy asks the kernel for 5000 samples each second of each hardware counter.
// Then the kernel changes the period of each counter to get that rate, and the
// sample counts of two counters do not give their ratio: IPC is always near 1. With
// one fixed period for the two counters of a pair, the ratio is correct.
template<typename... Args>
static long ternshift_syscall( long number, Args... args )
{
    return syscall( number, args... );
}
static long ternshift_syscall( long number, perf_event_attr* event, pid_t pid, int cpu, int group, unsigned long flags )
{
    if( number == SYS_perf_event_open && event->type == PERF_TYPE_HARDWARE )
    {
        event->freq = 0;
        switch( event->config )
        {
        case PERF_COUNT_HW_CPU_CYCLES:
        case PERF_COUNT_HW_INSTRUCTIONS: event->sample_period = 2000003; break;
        case PERF_COUNT_HW_BRANCH_INSTRUCTIONS:
        case PERF_COUNT_HW_BRANCH_MISSES: event->sample_period = 200003; break;
        default: event->sample_period = 50021; break; // cache references and misses
        }
    }
    return syscall( number, event, pid, cpu, group, flags );
}
#define syscall ternshift_syscall
#include "TracyClient.cpp"
#undef syscall

// The connection that gets the events now.
extern "C" uint64_t ternshift_tracy_connection_id()
{
    return tracy::GetProfiler().ConnectionId();
}

struct ternshift_gpu_zone
{
    uint64_t srcloc;
    int64_t start, end;
};

struct ternshift_gpu_group
{
    uint64_t connection;
    // A message before the zones. Size 0: none.
    const char* text;
    size_t size;
    // The first zone is the parent of the others.
    const ternshift_gpu_zone* zones;
    size_t count;
    int64_t gpu_time, cpu_delta;
    uint8_t context;
    // Send a calibration with gpu_time and cpu_delta first.
    uint8_t calibrate;
};

// The serial queue is private. An explicit instantiation can name a private member.
template<typename Tag, typename Tag::type Member>
struct ternshift_open
{
    friend typename Tag::type ternshift_member( Tag ) { return Member; }
};
struct ternshift_serial_lock
{
    using type = tracy::TracyMutex tracy::Profiler::*;
    friend type ternshift_member( ternshift_serial_lock );
};
struct ternshift_serial_queue
{
    using type = tracy::FastVector<tracy::QueueItem> tracy::Profiler::*;
    friend type ternshift_member( ternshift_serial_queue );
};
template struct ternshift_open<ternshift_serial_lock, &tracy::Profiler::m_serialLock>;
template struct ternshift_open<ternshift_serial_queue, &tracy::Profiler::m_serialQueue>;

// Sends the group only to `connection`, complete or not at all. A new connection
// clears the serial queue under its lock before it gets its id, so the check is
// valid while this function holds the lock. The items are those of the
// ___tracy_emit_gpu_*_serial functions. The two query ids of a zone are free again
// after its times, so a group needs only four.
extern "C" int32_t ternshift_tracy_gpu_group( const ternshift_gpu_group* group )
{
    using namespace tracy;
    auto& profiler = GetProfiler();
    const auto thread = GetThreadHandle();
    const auto context = group->context;
    auto& lock = profiler.*ternshift_member( ternshift_serial_lock{} );
    auto& queue = profiler.*ternshift_member( ternshift_serial_queue{} );

    lock.lock();
    if( !profiler.IsConnected() || profiler.ConnectionId() != group->connection )
    {
        lock.unlock();
        return 0;
    }
    const auto now = Profiler::GetTime();
    const auto begin = [&]( const ternshift_gpu_zone& zone, uint16_t query ) {
        auto item = queue.push_next();
        MemWrite( &item->hdr.type, QueueType::GpuZoneBeginSerial );
        MemWrite( &item->gpuZoneBegin.cpuTime, now );
        MemWrite( &item->gpuZoneBegin.srcloc, zone.srcloc );
        MemWrite( &item->gpuZoneBegin.thread, thread );
        MemWrite( &item->gpuZoneBegin.queryId, query );
        MemWrite( &item->gpuZoneBegin.context, context );
    };
    const auto time = [&]( int64_t value, uint16_t query ) {
        auto item = queue.push_next();
        MemWrite( &item->hdr.type, QueueType::GpuTime );
        MemWrite( &item->gpuTime.gpuTime, value );
        MemWrite( &item->gpuTime.queryId, query );
        MemWrite( &item->gpuTime.context, context );
    };
    const auto end = [&]( const ternshift_gpu_zone& zone, uint16_t query ) {
        auto item = queue.push_next();
        MemWrite( &item->hdr.type, QueueType::GpuZoneEndSerial );
        MemWrite( &item->gpuZoneEnd.cpuTime, now );
        memset( &item->gpuZoneEnd.thread, 0, sizeof( item->gpuZoneEnd.thread ) );
        MemWrite( &item->gpuZoneEnd.queryId, uint16_t( query + 1 ) );
        MemWrite( &item->gpuZoneEnd.context, context );
        time( zone.start, query );
        time( zone.end, uint16_t( query + 1 ) );
    };
    if( group->calibrate )
    {
        auto item = queue.push_next();
        MemWrite( &item->hdr.type, QueueType::GpuCalibration );
        MemWrite( &item->gpuCalibration.cpuTime, now );
        MemWrite( &item->gpuCalibration.gpuTime, group->gpu_time );
        MemWrite( &item->gpuCalibration.cpuDelta, group->cpu_delta );
        MemWrite( &item->gpuCalibration.context, context );
    }
    // Messages use another queue and no lock of this one.
    if( group->size > 0 ) ___tracy_emit_logString( 2, 0, 0, group->size, group->text );
    if( group->count > 0 )
    {
        begin( group->zones[0], 0 );
        for( size_t i = 1; i < group->count; i++ )
        {
            begin( group->zones[i], 2 );
            end( group->zones[i], 2 );
        }
        end( group->zones[0], 0 );
    }
    lock.unlock();
    return 1;
}
