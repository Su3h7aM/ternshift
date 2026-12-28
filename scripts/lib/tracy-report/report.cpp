// Reads a .tracy file: "zones" prints one TSV row for each zone, "summary" prints
// the totals. All times are on the one clock of the trace.
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "TracyFileRead.hpp"
#include "TracyWorker.hpp"

namespace {

using tracy::GpuEvent;
using tracy::ZoneEvent;

const char* const usage =
    "usage: tracy-report zones FILE [--name TEXT] [--from NS] [--to NS] [--within NAME]\n"
    "       tracy-report summary FILE [--top N] [--by kernel|phase|layer] [--json] [--within NAME]\n";

struct Options
{
    std::string name, by = "kernel", within;
    int64_t from = INT64_MIN, to = INT64_MAX;
    size_t top = 0; // 0: not given
    bool json = false;
};

// A loaded trace can hold the events in the vector itself or pointers to them.
template<class T, class F>
void Each( const tracy::Vector<tracy::short_ptr<T>>& v, F&& f )
{
    if( v.is_magic() ) for( auto& e : *reinterpret_cast<const tracy::Vector<T>*>( &v ) ) f( e );
    else for( auto& p : v ) f( *p );
}

std::string Clean( const char* s )
{
    std::string r = s;
    for( auto& c : r ) if( c == '\t' || c == '\n' || c == '\r' ) c = ' ';
    return r;
}

std::string Json( const std::string& s )
{
    std::string r = "\"";
    for( unsigned char c : s )
    {
        if( c == '"' || c == '\\' ) { r += '\\'; r += c; }
        else if( c < 0x20 ) { char b[8]; snprintf( b, sizeof( b ), "\\u%04x", c ); r += b; }
        else r += c;
    }
    return r + '"';
}

double Ms( double ns ) { return ns / 1e6; }

using Intervals = std::vector<std::pair<int64_t, int64_t>>;

Intervals Merge( Intervals v )
{
    std::sort( v.begin(), v.end() );
    Intervals r;
    for( auto& [s, e] : v )
    {
        if( r.empty() || s > r.back().second ) r.emplace_back( s, e );
        else r.back().second = std::max( r.back().second, e );
    }
    return r;
}

int64_t Total( const Intervals& v )
{
    int64_t total = 0;
    for( auto& [s, e] : v ) total += e - s;
    return total;
}

// The parts of [s, e) that are inside the sorted, disjoint windows. No window: all of it.
Intervals Clip( const Intervals& windows, int64_t s, int64_t e )
{
    if( windows.empty() ) return { { s, e } };
    Intervals r;
    auto it = std::partition_point( windows.begin(), windows.end(), [s]( auto& w ) { return w.second <= s; } );
    for( ; it != windows.end() && ( it->first < e || ( s == e && it->first <= s ) ); ++it ) r.emplace_back( std::max( s, it->first ), std::min( e, it->second ) );
    return r;
}

struct Zone
{
    bool gpu;
    const std::string* thread; // thread or context name
    int depth;
    const std::string* parent;
    std::string name, function, file, text;
    uint32_t line;
    int64_t layer, start, duration, self; // -1: none
    size_t context;                       // GPU: index of the context
    uint64_t tid;                         // CPU thread, or the thread that submits
    bool leaf;
    Intervals pieces; // the timed parts inside the windows
};

struct Reader
{
    tracy::Worker& worker;
    std::vector<std::string> contexts;
    Intervals windows;

    int64_t Inside( int64_t s, int64_t e ) const { return Total( Clip( windows, s, e ) ); }

    template<class F>
    void Cpu( const tracy::Vector<tracy::short_ptr<ZoneEvent>>& v, const std::string& thread, uint64_t tid, int depth, const std::string& parent, F& f )
    {
        Each( v, [&]( const ZoneEvent& ev ) {
            auto& loc = worker.GetSourceLocation( ev.SrcLoc() );
            Zone z { false, &thread, depth, &parent, Clean( worker.GetZoneName( ev ) ), Clean( worker.GetString( loc.function ) ),
                Clean( worker.GetString( loc.file ) ), "", loc.line, -1, ev.Start(), 0, 0, 0, tid, true };
            const auto end = ev.IsEndValid() ? ev.End() : worker.GetLastTime();
            z.pieces = Clip( windows, z.start, end );
            if( z.pieces.empty() ) return;
            z.start = z.pieces.front().first;
            z.duration = Total( z.pieces );
            if( worker.HasZoneExtra( ev ) && worker.GetZoneExtra( ev ).text.Active() )
            {
                z.text = Clean( worker.GetString( worker.GetZoneExtra( ev ).text ) );
                // Tracy stores the zone value 6 as the text "6 [0x6]".
                const auto digits = z.text.find_first_not_of( "0123456789" );
                if( digits > 0 && digits < 10 && z.text.compare( digits, 4, " [0x" ) == 0 ) z.layer = std::stoll( z.text );
            }
            z.self = z.duration;
            if( ev.HasChildren() )
            {
                z.leaf = false;
                Each( worker.GetZoneChildren( ev.Child() ), [&]( const ZoneEvent& c ) { z.self -= Inside( c.Start(), c.IsEndValid() ? c.End() : worker.GetLastTime() ); } );
            }
            f( z );
            if( ev.HasChildren() ) Cpu( worker.GetZoneChildren( ev.Child() ), thread, tid, depth + 1, z.name, f );
        } );
    }

    template<class F>
    void Gpu( const tracy::Vector<tracy::short_ptr<GpuEvent>>& v, size_t ctx, uint64_t ctxThread, int depth, const std::string& parent, F& f )
    {
        Each( v, [&]( const GpuEvent& ev ) {
            auto& loc = worker.GetSourceLocation( ev.SrcLoc() );
            Zone z { true, &contexts[ctx], depth, &parent, Clean( worker.GetZoneName( ev ) ), Clean( worker.GetString( loc.function ) ),
                Clean( worker.GetString( loc.file ) ), "", loc.line, int64_t( loc.line ) - 1, -1, -1, -1, ctx,
                ctxThread ? ctxThread : worker.DecompressThread( ev.Thread() ), ev.Child() < 0 };
            const bool timed = ev.GpuStart() >= 0 && ev.GpuEnd() >= ev.GpuStart();
            if( timed )
            {
                z.pieces = Clip( windows, ev.GpuStart(), ev.GpuEnd() );
                if( z.pieces.empty() ) return;
                z.start = z.pieces.front().first;
                z.duration = z.self = Total( z.pieces );
            }
            if( timed && !z.leaf )
            {
                Intervals children;
                Each( worker.GetGpuChildren( ev.Child() ), [&]( const GpuEvent& c ) {
                    const auto s = std::max( c.GpuStart(), ev.GpuStart() ), e = std::min( c.GpuEnd(), ev.GpuEnd() );
                    if( c.GpuStart() >= 0 && e > s ) children.emplace_back( s, e );
                } );
                for( auto& [s, e] : Merge( std::move( children ) ) ) z.self -= Inside( s, e );
            }
            f( z );
            if( !z.leaf ) Gpu( worker.GetGpuChildren( ev.Child() ), ctx, ctxThread, depth + 1, z.name, f );
        } );
    }

    // Calls f for each zone, a parent before its children.
    template<class F>
    void Walk( F&& f )
    {
        const std::string none;
        auto& gpu = worker.GetGpuData();
        contexts.clear();
        for( size_t i = 0; i < gpu.size(); i++ )
        {
            contexts.push_back( gpu[i]->name.Active() ? Clean( worker.GetString( gpu[i]->name ) ) : "gpu" + std::to_string( i ) );
        }
        for( size_t i = 0; i < gpu.size(); i++ )
        {
            for( auto& td : gpu[i]->threadData ) Gpu( td.second.timeline, i, gpu[i]->thread, 0, none, f );
        }
        for( auto& td : worker.GetThreadData() )
        {
            const std::string thread = Clean( worker.GetThreadName( td->id ) );
            Cpu( td->timeline, thread, td->id, 0, none, f );
        }
    }

    // Makes the windows from all CPU zones with this name. False: there is none.
    bool Within( const std::string& name )
    {
        Intervals all;
        std::set<std::string> suffix, outer;
        const auto dot = name.rfind( '.' );
        const std::string end = dot == std::string::npos ? "." + name : name.substr( dot );
        Walk( [&]( const Zone& z ) {
            if( z.gpu ) return;
            if( z.name == name ) all.emplace_back( z.start, z.start + z.duration );
            if( z.name.size() >= end.size() && z.name.compare( z.name.size() - end.size(), end.size(), end ) == 0 ) suffix.insert( z.name );
            if( z.depth <= 1 ) outer.insert( z.name );
        } );
        windows = Merge( std::move( all ) );
        if( Total( windows ) > 0 ) return true;
        std::vector<std::string> names( suffix.begin(), suffix.end() );
        for( auto& n : outer ) if( !suffix.count( n ) ) names.push_back( n );
        if( names.size() > 15 ) names.resize( 15 );
        fprintf( stderr, "tracy-report: no CPU zone %s in the trace. Names that can help:", name.c_str() );
        for( auto& n : names ) fprintf( stderr, " %s", n.c_str() );
        fputc( '\n', stderr );
        return false;
    }

    // Adds the self time of each zone name inside [from, to).
    void Overlap( const tracy::Vector<tracy::short_ptr<ZoneEvent>>& v, int64_t from, int64_t to, std::map<std::string, int64_t>& out )
    {
        auto clip = [&]( const ZoneEvent& ev ) {
            const auto end = ev.IsEndValid() ? ev.End() : worker.GetLastTime();
            return std::max<int64_t>( 0, std::min( end, to ) - std::max( ev.Start(), from ) );
        };
        Each( v, [&]( const ZoneEvent& ev ) {
            auto self = clip( ev );
            if( self == 0 ) return;
            if( ev.HasChildren() )
            {
                Each( worker.GetZoneChildren( ev.Child() ), [&]( const ZoneEvent& c ) { self -= clip( c ); } );
                Overlap( worker.GetZoneChildren( ev.Child() ), from, to, out );
            }
            if( self > 0 ) out[Clean( worker.GetZoneName( ev ) )] += self;
        } );
    }
};

void Zones( Reader& r, const Options& o )
{
    puts( "kind\tthread\tdepth\tparent\tname\tfunction\tfile\tline\tlayer\tstart_ns\tduration_ns\tself_ns\ttext" );
    r.Walk( [&]( const Zone& z ) {
        if( !o.name.empty() && z.name.find( o.name ) == std::string::npos ) return;
        if( ( o.from != INT64_MIN && ( z.start < 0 || z.start + z.duration < o.from ) ) || z.start > o.to ) return;
        const auto layer = z.layer < 0 ? std::string() : std::to_string( z.layer );
        printf( "%s\t%s\t%d\t%s\t%s\t%s\t%s\t%u\t%s\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%s\n", z.gpu ? "gpu" : "cpu",
            z.thread->c_str(), z.depth, z.parent->c_str(), z.name.c_str(), z.function.c_str(), z.file.c_str(), z.line, layer.c_str(),
            z.start, z.duration, z.self, z.text.c_str() );
    } );
}

struct Stat
{
    std::string name, group;
    std::vector<int64_t> durations;
    double total = 0, self = 0, attr = 0;
    std::set<uint64_t> threads;

    void Add( int64_t duration )
    {
        durations.push_back( duration );
        total += duration;
    }
    double Percentile( int p ) const
    {
        const size_t rank = ( durations.size() * p + 99 ) / 100;
        return durations[rank ? rank - 1 : 0];
    }
};

struct Leaf
{
    int64_t start, end;
    uint64_t tid;
    Stat* stat;
};

struct Context
{
    std::vector<Leaf> leaves;
    Intervals submissions;
    int64_t first = INT64_MAX, last = INT64_MIN, busy = 0, longest = 0;
};

struct Gap
{
    int64_t start, duration;
    size_t context;
    uint64_t tid;
    std::vector<std::pair<std::string, int64_t>> cpu;
};

// Gives each moment in equal parts to the leaf zones that run at that moment, so
// the attributed times add up to the busy time. Records the idle gaps.
void Sweep( Context& c, size_t index, const Intervals& windows, std::vector<Gap>& gaps )
{
    struct Edge { int64_t time; int delta; size_t leaf; };
    std::vector<Edge> edges;
    for( size_t i = 0; i < c.leaves.size(); i++ )
    {
        edges.push_back( { c.leaves[i].start, 1, i } );
        edges.push_back( { c.leaves[i].end, -1, i } );
    }
    // At one time, starts go first: zones that touch leave no gap.
    std::sort( edges.begin(), edges.end(), []( const Edge& a, const Edge& b ) {
        return a.time != b.time ? a.time < b.time : a.delta > b.delta;
    } );
    std::vector<double> begin( c.leaves.size() );
    std::vector<bool> open( c.leaves.size() );
    double share = 0;
    // With windows, the time before the first zone and after the last one is idle too.
    int64_t now = 0, idleFrom = windows.empty() ? -1 : windows.front().first;
    int active = 0;
    for( auto& e : edges )
    {
        if( active > 0 )
        {
            share += double( e.time - now ) / active;
            c.busy += e.time - now;
        }
        now = e.time;
        auto& leaf = c.leaves[e.leaf];
        // The end of a zone of length zero can come before its start.
        if( leaf.start == leaf.end ) continue;
        if( e.delta > 0 )
        {
            if( active == 0 && idleFrom >= 0 && e.time > idleFrom ) gaps.push_back( { idleFrom, e.time - idleFrom, index, leaf.tid, {} } );
            begin[e.leaf] = share;
            active++;
        }
        else
        {
            leaf.stat->attr += share - begin[e.leaf];
            if( --active == 0 ) idleFrom = e.time;
        }
    }
    if( !windows.empty() && !edges.empty() && windows.back().second > idleFrom )
    {
        gaps.push_back( { idleFrom, windows.back().second - idleFrom, index, c.leaves[edges.back().leaf].tid, {} } );
    }
}

// A zone in which the thread waits for the GPU or for other threads.
bool Waits( const std::string& name )
{
    for( const std::string end : { ".wait", "_wait", ".join" } )
    {
        if( name.size() >= end.size() && name.compare( name.size() - end.size(), end.size(), end ) == 0 ) return true;
    }
    return false;
}

void Summary( Reader& r, const std::string& path, const Options& o )
{
    std::map<std::string, Stat> kernels, cpu;
    std::vector<Context> ctx;
    size_t untimedZones = 0;
    r.Walk( [&]( const Zone& z ) {
        if( !z.gpu )
        {
            auto& s = cpu[z.name];
            s.name = z.name;
            s.Add( z.duration );
            s.self += z.self;
            s.threads.insert( z.tid );
            return;
        }
        if( ctx.size() < r.contexts.size() ) ctx.resize( r.contexts.size() );
        if( z.start < 0 )
        {
            untimedZones++;
            return;
        }
        auto& c = ctx[z.context];
        const auto end = z.pieces.back().second;
        c.first = std::min( c.first, z.start );
        c.last = std::max( c.last, end );
        if( z.depth == 0 )
        {
            c.submissions.emplace_back( z.start, end );
            c.longest = std::max( c.longest, z.duration );
        }
        if( !z.leaf ) return;
        const std::string group = o.by == "phase" ? z.function : o.by == "layer" && z.layer >= 0 ? std::to_string( z.layer ) : "";
        auto& s = kernels[z.name + '\t' + group];
        s.name = z.name;
        s.group = group;
        s.Add( z.duration );
        for( auto& [from, to] : z.pieces ) c.leaves.push_back( { from, to, z.tid, &s } );
    } );
    ctx.resize( r.contexts.size() );

    std::vector<Gap> gaps;
    double busy = 0;
    for( size_t i = 0; i < ctx.size(); i++ )
    {
        Sweep( ctx[i], i, r.windows, gaps );
        busy += ctx[i].busy;
    }
    if( !r.windows.empty() )
    {
        std::vector<Gap> inside;
        for( auto& g : gaps )
        {
            for( auto& [s, e] : Clip( r.windows, g.start, g.start + g.duration ) ) inside.push_back( { s, e - s, g.context, g.tid, {} } );
        }
        gaps = std::move( inside );
    }
    const int64_t windowTime = Total( r.windows );
    auto Wall = [&]( const Context& x ) { return !r.windows.empty() ? windowTime : x.last > x.first ? x.last - x.first : 0; };
    std::stable_sort( gaps.begin(), gaps.end(), []( const Gap& a, const Gap& b ) { return a.duration > b.duration; } );
    const size_t gapLimit = o.top ? std::min<size_t>( o.top, 10 ) : 10;
    if( gaps.size() > gapLimit ) gaps.resize( gapLimit );
    for( auto& g : gaps )
    {
        std::map<std::string, int64_t> names;
        for( auto& td : r.worker.GetThreadData() )
        {
            if( td->id == g.tid ) r.Overlap( td->timeline, g.start, g.start + g.duration, names );
        }
        g.cpu.assign( names.begin(), names.end() );
        std::stable_sort( g.cpu.begin(), g.cpu.end(), []( auto& a, auto& b ) { return a.second > b.second; } );
        if( g.cpu.size() > 3 ) g.cpu.resize( 3 );
    }

    std::map<std::string, size_t> untimedCounts;
    for( auto& m : r.worker.GetMessages() )
    {
        const char* text = r.worker.GetString( m->ref );
        if( strncmp( text, "untimed:", 8 ) == 0 && !Clip( r.windows, m->time, m->time ).empty() ) untimedCounts[Clean( text )]++;
    }
    std::vector<std::pair<std::string, size_t>> untimed( untimedCounts.begin(), untimedCounts.end() );
    std::stable_sort( untimed.begin(), untimed.end(), []( auto& a, auto& b ) { return a.second > b.second; } );

    auto sorted = []( std::map<std::string, Stat>& m, double Stat::*key ) {
        std::vector<Stat*> v;
        for( auto& [_, s] : m )
        {
            std::sort( s.durations.begin(), s.durations.end() );
            v.push_back( &s );
        }
        std::stable_sort( v.begin(), v.end(), [key]( Stat* a, Stat* b ) { return a->*key > b->*key; } );
        return v;
    };
    auto k = sorted( kernels, &Stat::attr );
    auto c = sorted( cpu, &Stat::self );
    // Text output is short by default. JSON is complete unless --top is given.
    const size_t top = o.top ? o.top : o.json ? SIZE_MAX : 15;
    const size_t kn = std::min( top, k.size() ), cn = std::min( top, c.size() );
    const size_t un = std::min( o.top ? o.top : o.json ? SIZE_MAX : 5, untimed.size() );

    if( o.json )
    {
        printf( "{\"trace\":%s,", Json( path ).c_str() );
        if( !r.windows.empty() ) printf( "\"within\":{\"name\":%s,\"windows\":%zu,\"ms\":%.6f},", Json( o.within ).c_str(), r.windows.size(), Ms( windowTime ) );
        printf( "\"contexts\":[" );
        for( size_t i = 0; i < ctx.size(); i++ )
        {
            auto& x = ctx[i];
            const auto wall = Wall( x );
            printf( "%s{\"name\":%s,\"wall_ms\":%.6f,\"busy_ms\":%.6f,\"idle_ms\":%.6f,\"submissions\":%zu,\"longest_submission_ms\":%.6f}",
                i ? "," : "", Json( r.contexts[i] ).c_str(), Ms( wall ), Ms( x.busy ), Ms( wall - x.busy ), x.submissions.size(), Ms( x.longest ) );
        }
        printf( "],\"kernels\":[" );
        for( size_t i = 0; i < kn; i++ )
        {
            auto& s = *k[i];
            const auto group = o.by == "kernel" ? std::string() : ",\"" + o.by + "\":" + Json( s.group );
            printf( "%s{\"name\":%s%s,\"count\":%zu,\"sum_ms\":%.6f,\"attr_ms\":%.6f,\"share\":%.6f,\"mean_ms\":%.6f,\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"max_ms\":%.6f}",
                i ? "," : "", Json( s.name ).c_str(), group.c_str(), s.durations.size(), Ms( s.total ), Ms( s.attr ), busy ? s.attr / busy : 0,
                Ms( s.total / s.durations.size() ), Ms( s.Percentile( 50 ) ), Ms( s.Percentile( 95 ) ), Ms( s.durations.back() ) );
        }
        printf( "],\"cpu\":[" );
        for( size_t i = 0; i < cn; i++ )
        {
            auto& s = *c[i];
            printf( "%s{\"name\":%s,\"count\":%zu,\"total_ms\":%.6f,\"self_ms\":%.6f,\"mean_ms\":%.6f,\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"max_ms\":%.6f,\"threads\":%zu}",
                i ? "," : "", Json( s.name ).c_str(), s.durations.size(), Ms( s.total ), Ms( s.self ), Ms( s.total / s.durations.size() ),
                Ms( s.Percentile( 50 ) ), Ms( s.Percentile( 95 ) ), Ms( s.durations.back() ), s.threads.size() );
        }
        printf( "],\"gaps\":[" );
        for( size_t i = 0; i < gaps.size(); i++ )
        {
            auto& g = gaps[i];
            printf( "%s{\"context\":%s,\"start_ms\":%.6f,\"ms\":%.6f,\"thread\":%s,\"cpu\":[", i ? "," : "",
                Json( r.contexts[g.context] ).c_str(), Ms( g.start ), Ms( g.duration ), Json( r.worker.GetThreadName( g.tid ) ).c_str() );
            for( size_t j = 0; j < g.cpu.size(); j++ ) printf( "%s{\"name\":%s,\"ms\":%.6f}", j ? "," : "", Json( g.cpu[j].first ).c_str(), Ms( g.cpu[j].second ) );
            printf( "]}" );
        }
        printf( "],\"untimed\":[" );
        for( size_t i = 0; i < un; i++ ) printf( "%s{\"text\":%s,\"count\":%zu}", i ? "," : "", Json( untimed[i].first ).c_str(), untimed[i].second );
        printf( "],\"gpu_zones_without_times\":%zu}\n", untimedZones );
        return;
    }

    if( !r.windows.empty() ) printf( "Within %s: %zu windows, %.3f ms. All times are clipped to them.\n", o.within.c_str(), r.windows.size(), Ms( windowTime ) );
    else if( cpu.count( "bench.prefill" ) && cpu.count( "bench.decode" ) ) puts( "Add --within bench.prefill or --within bench.decode to see one timed part of bench." );
    if( ctx.empty() ) puts( "GPU: the trace has no GPU context" );
    else puts( "GPU context\twall_ms\tbusy_ms\tidle_ms\tsubmissions\tlongest_ms" );
    for( size_t i = 0; i < ctx.size(); i++ )
    {
        auto& x = ctx[i];
        const auto wall = Wall( x );
        printf( "%s\t%.3f\t%.3f\t%.3f\t%zu\t%.3f\n", r.contexts[i].c_str(), Ms( wall ), Ms( x.busy ), Ms( wall - x.busy ), x.submissions.size(), Ms( x.longest ) );
    }
    if( !k.empty() )
    {
        printf( "\nGPU kernels (%zu of %zu, by attr_ms)\nattr_ms\tshare%%\tsum_ms\tcount\tmean_ms\tp50_ms\tp95_ms\tmax_ms\tname%s\n",
            kn, k.size(), o.by == "kernel" ? "" : ( "\t" + o.by ).c_str() );
        for( size_t i = 0; i < kn; i++ )
        {
            auto& s = *k[i];
            printf( "%.3f\t%.1f\t%.3f\t%zu\t%.4f\t%.4f\t%.4f\t%.4f\t%s%s%s\n", Ms( s.attr ), busy ? 100 * s.attr / busy : 0, Ms( s.total ),
                s.durations.size(), Ms( s.total / s.durations.size() ), Ms( s.Percentile( 50 ) ), Ms( s.Percentile( 95 ) ), Ms( s.durations.back() ),
                s.name.c_str(), o.by == "kernel" ? "" : "\t", s.group.c_str() );
        }
    }
    if( !c.empty() )
    {
        printf( "\nCPU zones (%zu of %zu, by self_ms)\nself_ms\ttotal_ms\tcount\tmean_ms\tp50_ms\tp95_ms\tmax_ms\tthreads\tkind\tname\n", cn, c.size() );
        for( size_t i = 0; i < cn; i++ )
        {
            auto& s = *c[i];
            printf( "%.3f\t%.3f\t%zu\t%.4f\t%.4f\t%.4f\t%.4f\t%zu\t%s\t%s\n", Ms( s.self ), Ms( s.total ), s.durations.size(), Ms( s.total / s.durations.size() ),
                Ms( s.Percentile( 50 ) ), Ms( s.Percentile( 95 ) ), Ms( s.durations.back() ), s.threads.size(), Waits( s.name ) ? "wait" : "work", s.name.c_str() );
        }
    }
    else puts( "\nCPU: the trace has no CPU zone" );
    if( !gaps.empty() )
    {
        puts( "\nLargest GPU idle gaps (CPU self time of the submitting thread in the gap)\nms\tat_ms\tcontext\tthread\tcpu" );
        for( auto& g : gaps )
        {
            printf( "%.3f\t%.3f\t%s\t%s\t", Ms( g.duration ), Ms( g.start ), r.contexts[g.context].c_str(), r.worker.GetThreadName( g.tid ) );
            if( g.cpu.empty() ) printf( "(no CPU zone)" );
            for( size_t j = 0; j < g.cpu.size(); j++ ) printf( "%s%s %.3f", j ? ", " : "", g.cpu[j].first.c_str(), Ms( g.cpu[j].second ) );
            putchar( '\n' );
        }
    }
    printf( "\nNot in the trace: %zu GPU zones without times, %zu kinds of untimed work\n", untimedZones, untimed.size() );
    for( size_t i = 0; i < un; i++ ) printf( "%zu x %s\n", untimed[i].second, untimed[i].first.c_str() );
}

}

int main( int argc, char** argv )
{
    if( argc < 3 || ( strcmp( argv[1], "zones" ) && strcmp( argv[1], "summary" ) ) )
    {
        fputs( usage, stderr );
        return 2;
    }
    const bool zones = strcmp( argv[1], "zones" ) == 0;
    Options o;
    for( int i = 3; i < argc; i++ )
    {
        const std::string a = argv[i];
        if( !zones && a == "--json" ) { o.json = true; continue; }
        const char* v = i + 1 < argc ? argv[++i] : nullptr;
        if( v && zones && a == "--name" ) o.name = v;
        else if( v && zones && a == "--from" ) o.from = atoll( v );
        else if( v && zones && a == "--to" ) o.to = atoll( v );
        else if( v && *v && a == "--within" ) o.within = v;
        else if( v && !zones && a == "--top" && atoll( v ) > 0 ) o.top = atoll( v );
        else if( v && !zones && a == "--by" && ( !strcmp( v, "kernel" ) || !strcmp( v, "phase" ) || !strcmp( v, "layer" ) ) ) o.by = v;
        else
        {
            fputs( usage, stderr );
            return 2;
        }
    }
    try
    {
        std::unique_ptr<tracy::FileRead> file( tracy::FileRead::Open( argv[2] ) );
        if( !file )
        {
            fprintf( stderr, "tracy-report: cannot open %s\n", argv[2] );
            return 1;
        }
        auto worker = std::make_unique<tracy::Worker>( *file, tracy::EventType::Messages, false );
        Reader reader { *worker, {}, {} };
        if( !o.within.empty() )
        {
            if( !reader.Within( o.within ) ) return 1;
            if( zones ) fprintf( stderr, "within %s: %zu windows, %.3f ms\n", o.within.c_str(), reader.windows.size(), Ms( Total( reader.windows ) ) );
        }
        if( zones ) Zones( reader, o );
        else Summary( reader, argv[2], o );
    }
    catch( ... )
    {
        fprintf( stderr, "tracy-report: %s is not a trace that Tracy 0.15.1 can read\n", argv[2] );
        return 1;
    }
    return 0;
}
