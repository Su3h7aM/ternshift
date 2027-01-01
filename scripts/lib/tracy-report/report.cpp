// Reads a .tracy file: "zones", "plots" and "tokens" print TSV rows, "summary"
// prints the totals, "spec" compares speculative rounds with plain steps,
// "latency" divides the time of each decode step, "idle" groups the GPU idle gaps
// by the CPU zone that covers them. All times are on the one clock of the trace. The engine
// sends the gpu.*, spec.* and trace.end messages that this file reads.
#include <algorithm>
#include <cmath>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "TracyFileRead.hpp"
#include "TracyWorker.hpp"

// The server gives the hardware samples only by address, and has no list of the
// addresses. An explicit instantiation can name a private member.
auto WorkerData( tracy::Worker& worker );
template<auto Member>
struct OpenWorker
{
    friend auto WorkerData( tracy::Worker& worker ) { return &( worker.*Member ); }
};
template struct OpenWorker<&tracy::Worker::m_data>;

namespace {

using tracy::GpuEvent;
using tracy::ZoneEvent;

const char* const usage =
    "usage: tracy-report zones FILE [--name TEXT] [--from NS] [--to NS] [--within NAME]\n"
    "       tracy-report plots FILE [--name TEXT] [--from NS] [--to NS] [--within NAME]\n"
    "       tracy-report tokens FILE [--name ZONE] [--within NAME]    (ZONE: qwen4.vk_token)\n"
    "       tracy-report experts|pool|transfers FILE [--within NAME] [--json]\n"
    "       tracy-report memory FILE [--top N] [--json]\n"
    "       tracy-report spec FILE [--within NAME] [--plain FILE] [--json]\n"
    "       tracy-report latency FILE [--within NAME] [--top N] [--json]\n"
    "       tracy-report idle FILE [--within NAME] [--top N] [--json]\n"
    "       tracy-report requests FILE [--json]\n"
    "       tracy-report shaders FILE [--top N] [--json]\n"
    "       tracy-report samples FILE [--within NAME] [--name THREAD] [--top N] [--json]\n"
    "       tracy-report diff BEFORE AFTER [--within NAME] [--top N] [--json]\n"
    "       tracy-report summary FILE [--top N] [--by kernel|phase|layer|shape] [--json] [--within NAME]...\n"
    "                                [--peak GB/s] [--peak-gflops N] [--sort headroom]    (with --by shape)\n"
    "diff marks a row that is in both traces as noise when its mean time for each call changes by less\n"
    "than 3% of the mean before, or by less than 3 standard errors of the difference of the two means.\n"
    "One pair of traces is not a statistical proof.\n"
    "latency divides the time of each decode step (plain token, speculative round or LFM3 chain) in --within,\n"
    "else in bench.decode. A step lasts to the start of the next one. Each moment goes to the first part that fits:\n"
    "gpu_busy (a dispatch runs), expert_load (io.expert_read, io.cold_expert or an upload copy), gpu_wait (the\n"
    "thread of the step is in gpu.wait), cpu:NAME (the innermost zone of that thread), no_name. diff takes its\n"
    "tokens and ms_per_token from the same steps.\n"
    "idle lists each GPU idle gap (a time with no buffer on the lane) under the CPU zone of the submitting\n"
    "thread with the most self time in the gap, or (no CPU zone). It prints the count, total, p50, p95 and max.\n";

struct Options
{
    std::string name, by = "kernel", plain;
    std::vector<std::string> within;
    int64_t from = INT64_MIN, to = INT64_MAX;
    size_t top = 0; // 0: not given
    bool json = false, headroom = false;
    double peak = 0, peakGflops = 0; // 0: the best rate in the trace
};

// The half-open range [s, e) is in --from and --to. A point counts at s.
bool InRange( const Options& o, int64_t s, int64_t e )
{
    return s < o.to && ( e > o.from || ( s == e && s >= o.from ) );
}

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
double MiB( double bytes ) { return bytes / ( 1 << 20 ); }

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

// The time of [s, e) that the sorted, disjoint intervals cover.
int64_t Covered( const Intervals& v, int64_t s, int64_t e )
{
    int64_t total = 0;
    auto it = std::partition_point( v.begin(), v.end(), [s]( auto& w ) { return w.second <= s; } );
    for( ; it != v.end() && it->first < e; ++it ) total += std::min( e, it->second ) - std::max( s, it->first );
    return total;
}

// Nearest rank of a sorted vector.
int64_t Rank( const std::vector<int64_t>& v, int p )
{
    if( v.empty() ) return 0;
    const size_t rank = ( v.size() * p + 99 ) / 100;
    return v[rank ? rank - 1 : 0];
}

// The value of " key=value" in a message of the engine.
std::string Field( const std::string& text, const std::string& key )
{
    const auto at = text.find( " " + key + "=" );
    if( at == std::string::npos ) return "";
    const auto from = at + key.size() + 2;
    return text.substr( from, text.find( ' ', from ) - from );
}

bool EndsWith( const std::string& name, const std::string& end )
{
    return name.size() >= end.size() && name.compare( name.size() - end.size(), end.size(), end ) == 0;
}

// The value of such a zone is a position, not a layer.
bool ValueIsPosition( const std::string& name )
{
    for( const char* word : { "step", "token", "chunk" } )
    {
        if( EndsWith( name, std::string( "." ) + word ) || EndsWith( name, std::string( "_" ) + word ) ) return true;
    }
    return false;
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
    Intervals pieces;   // the timed parts inside the windows
    Intervals children; // merged times of the direct children
    size_t id = 0;      // stable for one trace file
    size_t kids = 0;
    int64_t rawStart = -1, rawEnd = -1, emitted = 0;
};

// A dispatch whose conditional block did not run. Its time is the cost of the
// timestamps, not work.
bool Skipped( const Zone& z ) { return z.gpu && z.file.compare( 0, 11, "gpu skipped" ) == 0; }

struct Reader
{
    tracy::Worker& worker;
    std::vector<std::string> contexts;
    Intervals windows;

    size_t nextId = 0, openZones = 0;

    // Sets the clipped time of a zone. False: it is outside the windows.
    bool Place( Zone& z, int64_t s, int64_t e ) const
    {
        z.rawStart = s;
        z.rawEnd = e;
        z.pieces = Clip( windows, s, e );
        if( z.pieces.empty() ) return false;
        z.start = z.pieces.front().first;
        z.duration = z.self = Total( z.pieces );
        z.children = Merge( std::move( z.children ) );
        for( auto& [from, to] : z.pieces ) z.self -= Covered( z.children, from, to );
        return true;
    }

    template<class F>
    void Cpu( const tracy::Vector<tracy::short_ptr<ZoneEvent>>& v, const std::string& thread, uint64_t tid, int depth, const std::string& parent, F& f )
    {
        Each( v, [&]( const ZoneEvent& ev ) {
            auto& loc = worker.GetSourceLocation( ev.SrcLoc() );
            Zone z { false, &thread, depth, &parent, Clean( worker.GetZoneName( ev ) ), Clean( worker.GetString( loc.function ) ),
                Clean( worker.GetString( loc.file ) ), "", loc.line, -1, -1, -1, -1, 0, tid, true };
            z.id = nextId++;
            if( !ev.IsEndValid() ) openZones++;
            if( worker.HasZoneExtra( ev ) && worker.GetZoneExtra( ev ).text.Active() )
            {
                z.text = Clean( worker.GetString( worker.GetZoneExtra( ev ).text ) );
                // Tracy stores the zone value 6 as the text "6 [0x6]".
                const auto digits = z.text.find_first_not_of( "0123456789" );
                if( digits > 0 && digits < 10 && z.text.compare( digits, 4, " [0x" ) == 0 && !ValueIsPosition( z.name ) ) z.layer = std::stoll( z.text );
            }
            if( ev.HasChildren() )
            {
                z.leaf = false;
                Each( worker.GetZoneChildren( ev.Child() ), [&]( const ZoneEvent& c ) { z.children.emplace_back( c.Start(), c.IsEndValid() ? c.End() : worker.GetLastTime() ); } );
            }
            if( Place( z, ev.Start(), ev.IsEndValid() ? ev.End() : worker.GetLastTime() ) ) f( z );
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
            z.id = nextId++;
            z.emitted = ev.CpuStart();
            const bool timed = ev.GpuStart() >= 0 && ev.GpuEnd() >= ev.GpuStart();
            if( !timed ) openZones++;
            if( !z.leaf ) Each( worker.GetGpuChildren( ev.Child() ), [&]( const GpuEvent& c ) {
                z.kids++;
                const auto s = std::max( c.GpuStart(), ev.GpuStart() ), e = std::min( c.GpuEnd(), ev.GpuEnd() );
                if( c.GpuStart() >= 0 && e > s ) z.children.emplace_back( s, e );
            } );
            // A buffer outside the windows also goes to f, with no pieces: the
            // gpu.buffer records match the buffers by order.
            const bool inside = timed && Place( z, ev.GpuStart(), ev.GpuEnd() );
            if( !timed || inside || depth == 0 ) f( z );
            if( !z.leaf ) Gpu( worker.GetGpuChildren( ev.Child() ), ctx, ctxThread, depth + 1, z.name, f );
        } );
    }

    // Calls f for each zone, a parent before its children.
    template<class F>
    void Walk( F&& f )
    {
        const std::string none;
        nextId = openZones = 0;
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

    // Reads only the names and the ends of the CPU zones.
    void Scan( const tracy::Vector<tracy::short_ptr<ZoneEvent>>& v, int depth, const std::string& name, const std::string& end, Intervals& all, std::set<std::string>& suffix, std::set<std::string>& outer )
    {
        Each( v, [&]( const ZoneEvent& ev ) {
            const std::string zone = Clean( worker.GetZoneName( ev ) );
            if( zone == name ) all.emplace_back( ev.Start(), ev.IsEndValid() ? ev.End() : worker.GetLastTime() );
            if( EndsWith( zone, end ) ) suffix.insert( zone );
            if( depth <= 1 ) outer.insert( zone );
            if( ev.HasChildren() ) Scan( worker.GetZoneChildren( ev.Child() ), depth + 1, name, end, all, suffix, outer );
        } );
    }

    // Makes the windows from all CPU zones with this name. False: there is none.
    bool Within( const std::string& name )
    {
        Intervals all;
        std::set<std::string> suffix, outer;
        const auto dot = name.rfind( '.' );
        const std::string end = dot == std::string::npos ? "." + name : name.substr( dot );
        for( auto& td : worker.GetThreadData() ) Scan( td->timeline, 0, name, end, all, suffix, outer );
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

// The messages of the engine.
struct Record
{
    bool parent;
    std::string batch;
    int64_t zones, untimed, missing, time;
};

struct RunRecord
{
    bool present = false;
    std::vector<std::pair<std::string, std::string>> fields;
    std::map<std::string, std::string> values;
    std::set<std::string> prompt_hashes;
};

const std::string* FindRunField( const RunRecord& run, const std::string& key )
{
    const auto at = run.values.find( key );
    return at == run.values.end() ? nullptr : &at->second;
}

void CompareRun( const RunRecord& run, const RunRecord& plain, std::vector<std::string>& warnings )
{
    if( !run.present || !plain.present ) return;
    std::vector<std::string> model;
    for( const char* key : { "arch", "name", "quant", "model_bytes" } )
    {
        const auto a = FindRunField( run, key ), b = FindRunField( plain, key );
        if( !a && !b ) continue;
        if( a && b && *a == *b ) continue;
        model.push_back( std::string( key ) + " " + ( a ? *a : "-" ) + " vs " + ( b ? *b : "-" ) );
    }
    if( !model.empty() )
    {
        std::string text = "WARNING: model differs (";
        for( size_t i = 0; i < model.size(); i++ ) text += ( i ? "; " : "" ) + model[i];
        warnings.push_back( text + ")" );
    }
    if( run.prompt_hashes != plain.prompt_hashes ) warnings.push_back( "WARNING: prompt hash differs" );
    const auto a = FindRunField( run, "device" ), b = FindRunField( plain, "device" );
    if( ( a || b ) && ( !a || !b || *a != *b ) )
        warnings.push_back( "WARNING: device differs (" + ( a ? *a : "-" ) + " vs " + ( b ? *b : "-" ) + ")" );
}

struct GpuStat
{
    double min = 0, max = 0, sum = 0;
    size_t count = 0;
    void Add( double value )
    {
        if( !count ) min = max = value;
        else { min = std::min( min, value ); max = std::max( max, value ); }
        sum += value;
        count++;
    }
    double Mean() const { return count ? sum / count : 0; }
};

const char* const GPU_STATE_NAMES[] = { "gpu.clock_mhz", "gpu.mem_clock_mhz", "gpu.temp_c", "gpu.power_w" };

struct Batch
{
    int64_t time;
    uint64_t tid;
};

struct Records
{
    std::map<std::string, std::vector<Record>> buffers;       // lane
    std::map<std::string, std::map<std::string, Batch>> batches; // lane, batch id
    std::map<std::string, std::string> clocks;
    std::set<std::string> lost;
    std::vector<std::pair<int64_t, std::string>> untimed;
    RunRecord run;
    bool ended = false;
};

Records ReadRecords( tracy::Worker& worker )
{
    Records r;
    for( auto& m : worker.GetMessages() )
    {
        const std::string text = Clean( worker.GetString( m->ref ) );
        const auto kind = text.substr( 0, text.find( ' ' ) );
        const auto lane = Field( text, "lane" );
        auto number = [&]( const char* key ) { return int64_t( atoll( Field( text, key ).c_str() ) ); };
        if( kind == "gpu.buffer" ) r.buffers[lane].push_back( { number( "parent" ) == 1, Field( text, "batch" ), number( "zones" ), number( "untimed" ), number( "missing" ), m->time } );
        else if( kind == "gpu.batch" ) r.batches[lane][Field( text, "batch" )] = { m->time, worker.DecompressThread( m->thread ) };
        else if( kind == "gpu.clock" ) r.clocks[lane] = Field( text, "mode" ) + " " + Field( text, "deviation_ns" ) + "ns";
        else if( kind == "gpu.lost" ) r.lost.insert( text.substr( 9 ) );
        else if( kind == "untimed:" ) r.untimed.emplace_back( m->time, text );
        else if( kind == "trace.end" ) r.ended = true;
        else if( kind == "run.info" )
        {
            r.run = {};
            r.run.present = true;
            size_t pos = 9;
            while( pos < text.size() )
            {
                while( pos < text.size() && text[pos] == ' ' ) pos++;
                if( pos >= text.size() ) break;
                const auto end = text.find( ' ', pos );
                const auto item = text.substr( pos, end == std::string::npos ? std::string::npos : end - pos );
                const auto eq = item.find( '=' );
                if( eq != std::string::npos )
                {
                    const auto key = item.substr( 0, eq ), value = item.substr( eq + 1 );
                    if( !r.run.values.count( key ) ) r.run.fields.emplace_back( key, value );
                    r.run.values[key] = value;
                }
                if( end == std::string::npos ) break;
                pos = end;
            }
        }
        else if( kind == "run.prompt" )
        {
            if( const auto hash = Field( text, "hash" ); !hash.empty() ) r.run.prompt_hashes.insert( hash );
        }
    }
    return r;
}

void PrintRunJson( const RunRecord& run )
{
    putchar( '{' );
    bool first = true;
    for( auto& [key, value] : run.fields )
    {
        if( !first ) putchar( ',' );
        first = false;
        printf( "%s:", Json( key ).c_str() );
        bool numeric = false;
        for( const char* name : { "model_bytes", "threads", "ctx", "chunk", "depth", "gpu_layers", "expert_cache_bytes", "temp", "top_k", "seed" } )
        {
            if( key == name ) { numeric = true; break; }
        }
        if( numeric && !value.empty() )
        {
            char* end = nullptr;
            strtod( value.c_str(), &end );
            if( end && *end == '\0' ) { printf( "%s", value.c_str() ); continue; }
        }
        printf( "%s", Json( value ).c_str() );
    }
    putchar( '}' );
}

void PrintGpuStateJson( const std::map<std::string, GpuStat>& state )
{
    putchar( '{' );
    bool first = true;
    for( const char* name : GPU_STATE_NAMES )
    {
        const auto at = state.find( name );
        if( at == state.end() || !at->second.count ) continue;
        if( !first ) putchar( ',' );
        first = false;
        printf( "%s:{\"min\":%.3f,\"mean\":%.3f,\"max\":%.3f}", Json( name ).c_str(), at->second.min, at->second.Mean(), at->second.max );
    }
    putchar( '}' );
}

struct PipelineStat
{
    std::string key, value;
};

struct PipelineRecord
{
    std::string name;
    std::vector<PipelineStat> stats;
};

std::vector<PipelineRecord> ReadPipelines( tracy::Worker& worker )
{
    std::vector<PipelineRecord> r;
    // A run can create the same pipeline many times: one record is sufficient.
    std::set<std::string> seen;
    for( auto& m : worker.GetMessages() )
    {
        const std::string text = Clean( worker.GetString( m->ref ) );
        if( text.compare( 0, 12, "gpu.pipeline" ) != 0 || ( text.size() > 12 && text[12] != ' ' ) ) continue;
        if( !seen.insert( text ).second ) continue;
        PipelineRecord p;
        bool named = false;
        size_t pos = 12;
        while( pos < text.size() )
        {
            while( pos < text.size() && text[pos] == ' ' ) pos++;
            if( pos >= text.size() ) break;
            size_t end = text.find( ' ', pos );
            if( end == std::string::npos ) end = text.size();
            const auto token = text.substr( pos, end - pos );
            const auto eq = token.find( '=' );
            if( eq != std::string::npos && eq > 0 )
            {
                auto key = token.substr( 0, eq ), value = token.substr( eq + 1 );
                if( key == "name" )
                {
                    p.name = value;
                    named = true;
                }
                else p.stats.push_back( { std::move( key ), std::move( value ) } );
            }
            pos = end;
        }
        if( named ) r.push_back( std::move( p ) );
    }
    return r;
}

bool Spills( const PipelineRecord& p )
{
    for( auto& s : p.stats )
    {
        if( s.key.find( "spill" ) == std::string::npos ) continue;
        char* end = nullptr;
        const double value = strtod( s.value.c_str(), &end );
        if( end != s.value.c_str() && value > 0 ) return true;
    }
    return false;
}

void Shaders( Reader& r, const Options& o )
{
    const auto pipelines = ReadPipelines( r.worker );
    std::map<std::string, std::pair<int64_t, size_t>> times;
    r.Walk( [&]( const Zone& z ) {
        if( !z.gpu || z.depth == 0 || !z.leaf || z.pieces.empty() || Skipped( z ) ) return;
        auto& t = times[z.name];
        t.first += z.duration;
        t.second++;
    } );
    struct Row
    {
        std::string name;
        int64_t ns;
        size_t calls;
        const PipelineRecord* record;
    };
    std::vector<Row> rows;
    for( auto& p : pipelines )
    {
        auto at = times.find( p.name );
        rows.push_back( { p.name, at == times.end() ? 0 : at->second.first, at == times.end() ? 0 : at->second.second, &p } );
    }
    std::stable_sort( rows.begin(), rows.end(), []( const Row& a, const Row& b ) { return a.ns > b.ns; } );
    if( o.top && rows.size() > o.top ) rows.resize( o.top );
    if( o.json )
    {
        printf( "{\"pipelines\":[" );
        for( size_t i = 0; i < rows.size(); i++ )
        {
            auto& row = rows[i];
            printf( "%s{\"name\":%s,\"gpu_ms\":%.6f,\"count\":%zu,\"spill\":%s,\"stats\":{", i ? "," : "", Json( row.name ).c_str(), Ms( row.ns ), row.calls,
                row.record && Spills( *row.record ) ? "true" : "false" );
            if( row.record ) for( size_t j = 0; j < row.record->stats.size(); j++ )
            {
                auto& s = row.record->stats[j];
                char* end = nullptr;
                const double value = strtod( s.value.c_str(), &end );
                const bool number = !s.value.empty() && end == s.value.c_str() + s.value.size() && std::isfinite( value );
                printf( "%s%s:", j ? "," : "", Json( s.key ).c_str() );
                if( number ) printf( "%s", s.value.c_str() );
                else printf( "%s", Json( s.value ).c_str() );
            }
            printf( "}}" );
        }
        printf( "]}\n" );
        return;
    }
    std::set<std::string> keySet;
    for( auto& row : rows ) if( row.record ) for( auto& s : row.record->stats ) keySet.insert( s.key );
    printf( "gpu_ms\tcount\tspill\tname" );
    for( auto& key : keySet ) printf( "\t%s", key.c_str() );
    putchar( '\n' );
    for( auto& row : rows )
    {
        printf( "%.3f\t%zu\t%s\t%s", Ms( row.ns ), row.calls, row.record && Spills( *row.record ) ? "yes" : "no", row.name.c_str() );
        for( auto& key : keySet )
        {
            const char* value = "-";
            if( row.record ) for( auto& s : row.record->stats ) if( s.key == key )
            {
                value = s.value.c_str();
                break;
            }
            printf( "\t%s", value );
        }
        putchar( '\n' );
    }
}

// Why the trace does not hold the whole run. openZones comes from the last Walk.
std::vector<std::string> Incomplete( const Records& records, size_t openZones )
{
    std::vector<std::string> why;
    if( !records.ended ) why.push_back( "no trace.end (the run or the capture stopped early, or an older build made the trace)" );
    if( openZones ) why.push_back( std::to_string( openZones ) + " open zones" );
    return why;
}

void Warn( tracy::Worker& worker, size_t openZones )
{
    for( auto& why : Incomplete( ReadRecords( worker ), openZones ) ) fprintf( stderr, "INCOMPLETE: %s\n", why.c_str() );
}

void Zones( Reader& r, const Options& o )
{
    puts( "kind\tthread\tdepth\tparent\tname\tfunction\tfile\tline\tlayer\tstart_ns\tduration_ns\tself_ns\ttext\tid" );
    r.Walk( [&]( const Zone& z ) {
        if( !o.name.empty() && z.name.find( o.name ) == std::string::npos ) return;
        const auto layer = z.layer < 0 ? std::string() : std::to_string( z.layer );
        auto row = [&]( int64_t start, int64_t duration, int64_t self ) {
            printf( "%s\t%s\t%d\t%s\t%s\t%s\t%s\t%u\t%s\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%s\t%zu\n", z.gpu ? "gpu" : "cpu",
                z.thread->c_str(), z.depth, z.parent->c_str(), z.name.c_str(), z.function.c_str(), z.file.c_str(), z.line, layer.c_str(),
                start, duration, self, z.text.c_str(), z.id );
        };
        if( z.pieces.empty() )
        {
            if( z.rawStart < 0 && o.from == INT64_MIN && o.to == INT64_MAX ) row( -1, -1, -1 );
            return;
        }
        for( auto& [s, e] : z.pieces )
        {
            if( InRange( o, s, e ) ) row( s, e - s, e - s - Covered( z.children, s, e ) );
        }
    } );
    Warn( r.worker, r.openZones );
}

// Calls f(name, time, value) for each plot sample that the engine sent.
template<class F>
void Plots( tracy::Worker& worker, F&& f )
{
    for( auto& plot : worker.GetPlots() )
    {
        if( plot->type != tracy::PlotType::User ) continue;
        const std::string name = Clean( worker.GetString( plot->name ) );
        for( auto& item : plot->data ) f( name, item.time.Val(), item.val );
    }
}

void PrintPlots( Reader& r, const Options& o )
{
    puts( "name\ttime_ns\tvalue" );
    Plots( r.worker, [&]( const std::string& name, int64_t time, double value ) {
        if( !o.name.empty() && name.find( o.name ) == std::string::npos ) return;
        if( !InRange( o, time, time ) || Clip( r.windows, time, time ).empty() ) return;
        printf( "%s\t%" PRId64 "\t%.17g\n", name.c_str(), time, value );
    } );
    r.Walk( []( const Zone& ) {} );
    Warn( r.worker, r.openZones );
}

// One spec.round or spec.plain message of the engine. A time of -1 is not in the record.
struct SpecRow
{
    bool round;
    std::string kind, reason;
    int64_t depth, drafted, accepted, emitted, nodes;
    int64_t draft, verify, commit, trunk, total, start, end;
    uint64_t tid;
    bool Verified() const { return verify >= 0; }
    int64_t Rest() const { return total - std::max<int64_t>( 0, draft ) - std::max<int64_t>( 0, verify ) - std::max<int64_t>( 0, commit ) - std::max<int64_t>( 0, trunk ); }
};

// The records with their end inside the windows, by time.
std::vector<SpecRow> ReadSpec( const Reader& r )
{
    std::vector<SpecRow> rows;
    for( auto& m : r.worker.GetMessages() )
    {
        const std::string text = Clean( r.worker.GetString( m->ref ) );
        const bool round = text.rfind( "spec.round ", 0 ) == 0;
        if( ( !round && text.rfind( "spec.plain ", 0 ) != 0 ) || Clip( r.windows, m->time, m->time ).empty() ) continue;
        auto number = [&]( const char* key, int64_t missing ) {
            const auto v = Field( text, key );
            return v.empty() ? missing : int64_t( atoll( v.c_str() ) );
        };
        const auto total = number( "total_ns", -1 );
        const auto emitted = number( "emitted", 1 );
        if( total < 0 || emitted < 1 ) continue;
        rows.push_back( { round, Field( text, "kind" ), Field( text, "reason" ), number( "depth", 0 ), number( "drafted", 0 ), number( "accepted", 0 ), emitted, number( "nodes", 0 ),
            number( "draft_ns", -1 ), number( "verify_ns", -1 ), number( "commit_ns", -1 ), number( "trunk_ns", -1 ), total, m->time - total, m->time, r.worker.DecompressThread( m->thread ) } );
    }
    std::stable_sort( rows.begin(), rows.end(), []( auto& a, auto& b ) { return a.end < b.end; } );
    return rows;
}

// One row for each zone with the name, with the GPU time and the plot sums in it.
void Tokens( Reader& r, const Options& o )
{
    const std::string name = o.name.empty() ? "qwen4.vk_token" : o.name;
    Intervals busy, occupied;
    std::vector<Zone> tokens;
    r.Walk( [&]( const Zone& z ) {
        if( z.gpu )
        {
            if( z.pieces.empty() ) return;
            occupied.emplace_back( z.rawStart, z.rawEnd );
            if( z.depth > 0 && !Skipped( z ) ) busy.emplace_back( z.rawStart, z.rawEnd );
        }
        else if( z.name == name && InRange( o, z.rawStart, z.rawEnd ) ) tokens.push_back( z );
    } );
    busy = Merge( std::move( busy ) );
    occupied = Merge( std::move( occupied ) );
    std::stable_sort( tokens.begin(), tokens.end(), []( const Zone& a, const Zone& b ) { return a.start < b.start; } );
    std::map<std::string, std::vector<double>> sums;
    Plots( r.worker, [&]( const std::string& plot, int64_t time, double value ) {
        auto& column = sums.try_emplace( plot, tokens.size() ).first->second;
        // Tokens of one name can overlap on different threads.
        for( size_t i = 0; i < tokens.size(); i++ ) if( time >= tokens[i].rawStart && time < tokens[i].rawEnd ) column[i] += value;
    } );
    // The speculation record that ends inside the zone, for round zones.
    const auto spec = ReadSpec( r );
    printf( "index\tstart_ns\tduration_ns\tgpu_busy_ns\tgpu_uncovered_ns\tgpu_idle_ns" );
    for( auto& [plot, _] : sums ) printf( "\tsum(%s)", plot.c_str() );
    if( !spec.empty() ) printf( "\tspec\tdepth\tdrafted\taccepted\temitted\tdraft_ns\tverify_ns\tcommit_ns" );
    putchar( '\n' );
    for( size_t i = 0; i < tokens.size(); i++ )
    {
        int64_t run = 0, all = 0;
        for( auto& [s, e] : tokens[i].pieces )
        {
            run += Covered( busy, s, e );
            all += Covered( occupied, s, e );
        }
        printf( "%zu\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64, i, tokens[i].start, tokens[i].duration, run, all - run, tokens[i].duration - all );
        for( auto& [_, column] : sums ) printf( "\t%.17g", column[i] );
        if( !spec.empty() )
        {
            const auto at = std::partition_point( spec.begin(), spec.end(), [&]( auto& s ) { return s.end < tokens[i].rawStart; } );
            const auto row = std::find_if( at, spec.end(), [&]( auto& s ) { return s.tid == tokens[i].tid || s.end >= tokens[i].rawEnd; } );
            if( row == spec.end() || row->end >= tokens[i].rawEnd ) printf( "\t\t\t\t\t\t\t" );
            else
            {
                printf( "\t%s\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%" PRId64, row->round ? row->kind.c_str() : ( "plain:" + row->reason ).c_str(), row->depth, row->drafted, row->accepted, row->emitted );
                for( const auto ns : { row->draft, row->verify, row->commit } ) printf( "\t%s", ns < 0 ? "" : std::to_string( ns ).c_str() );
            }
        }
        putchar( '\n' );
    }
    if( tokens.empty() ) fprintf( stderr, "tracy-report: no CPU zone %s\n", name.c_str() );
    Warn( r.worker, r.openZones );
}

// One sample of the expert plots: the rows that one call of the engine ran.
struct Sample
{
    int64_t time;
    bool prefill;
    double rows;
    std::map<std::string, double> values;
    int64_t start = 0, end = 0; // of the token zone, end 0: none
};

// The samples in time order, each with its token zone. Calls f for each CPU zone.
template<class F>
std::vector<Sample> Samples( Reader& r, F&& f )
{
    std::vector<Sample> samples;
    Plots( r.worker, [&]( const std::string& name, int64_t time, double value ) {
        if( name == "moe.tokens" || name == "moe.prefill_tokens" ) samples.push_back( { time, name == "moe.prefill_tokens", value, {} } );
    } );
    std::stable_sort( samples.begin(), samples.end(), []( auto& a, auto& b ) { return a.time < b.time; } );
    // The other plots of a sample follow its first one.
    Plots( r.worker, [&]( const std::string& name, int64_t time, double value ) {
        if( name == "moe.tokens" || name == "moe.prefill_tokens" ) return;
        if( name.rfind( "moe.", 0 ) && name != "pool.inline_fallbacks" ) return;
        auto at = std::upper_bound( samples.begin(), samples.end(), time, []( int64_t t, const Sample& s ) { return t < s.time; } );
        if( at != samples.begin() ) ( at - 1 )->values[name] += value;
    } );
    std::vector<std::pair<int64_t, int64_t>> tokens;
    // All zones: --within selects the samples, and must not clip a token.
    const Intervals windows = std::move( r.windows );
    r.windows.clear();
    r.Walk( [&]( const Zone& z ) {
        if( z.gpu ) return;
        if( z.name == "qwen4.vk_token" || z.name == "qwen4.vk_chunk" || z.name == "inkling2.step" ) tokens.emplace_back( z.rawStart, z.rawEnd );
        f( z );
    } );
    r.windows = windows;
    std::sort( tokens.begin(), tokens.end() );
    for( auto& s : samples )
    {
        auto at = std::upper_bound( tokens.begin(), tokens.end(), std::make_pair( s.time, INT64_MAX ) );
        if( at == tokens.begin() || ( at - 1 )->second < s.time ) continue;
        s.start = ( at - 1 )->first;
        s.end = ( at - 1 )->second;
    }
    return samples;
}

bool Selected( const Reader& r, const Options& o, int64_t time )
{
    return InRange( o, time, time ) && !Clip( r.windows, time, time ).empty();
}

struct Spread
{
    std::vector<double> v;
    double total = 0;

    void Add( double x )
    {
        v.push_back( x );
        total += x;
    }
    double Mean() const { return v.empty() ? 0 : total / v.size(); }
    double P95()
    {
        if( v.empty() ) return 0;
        std::sort( v.begin(), v.end() );
        const size_t rank = ( v.size() * 95 + 99 ) / 100;
        return v[rank ? rank - 1 : 0];
    }
};

void Experts( Reader& r, const Options& o )
{
    auto samples = Samples( r, []( const Zone& ) {} );
    double drafter_hits = 0, drafter_misses = 0;
    size_t drafter_steps = 0;
    Plots( r.worker, [&]( const std::string& name, int64_t time, double value ) {
        if( name != "drafter.hits" && name != "drafter.misses" ) return;
        if( !Selected( r, o, time ) ) return;
        if( name == "drafter.hits" )
        {
            drafter_hits += value;
            drafter_steps++;
        }
        else drafter_misses += value;
    } );
    const double drafter_total = drafter_hits + drafter_misses;
    const double drafter_rate = drafter_total > 0 ? drafter_hits / drafter_total : 0;
    if( o.json ) printf( "{\"phases\":[" );
    size_t phases = 0;
    for( const bool prefill : { true, false } )
    {
        std::map<std::string, double> totals, rows;  // of each metric, and the rows that have it
        std::map<std::string, Spread> perToken;
        size_t count = 0;
        double tokens = 0;
        std::vector<std::pair<double, double>> timed; // misses and ms for each token
        for( auto& s : samples )
        {
            if( s.prefill != prefill || s.rows <= 0 || !Selected( r, o, s.time ) ) continue;
            count++;
            tokens += s.rows;
            for( auto& [name, value] : s.values )
            {
                totals[name] += value;
                rows[name] += s.rows;
                perToken[name].Add( value / s.rows );
            }
            const auto misses = s.values.find( "moe.misses" );
            if( misses != s.values.end() && s.end > s.start ) timed.emplace_back( misses->second / s.rows, Ms( s.end - s.start ) / s.rows );
        }
        if( !count ) continue;
        const char* phase = prefill ? "prefill" : "decode";
        const double hits = totals["moe.hits"], misses = totals["moe.misses"];
        std::stable_sort( timed.begin(), timed.end(), []( auto& a, auto& b ) { return a.first < b.first; } );
        const size_t quarter = timed.empty() ? 0 : std::max<size_t>( 1, timed.size() / 4 );
        double low[2] = {}, high[2] = {};
        for( size_t i = 0; i < quarter; i++ )
        {
            low[0] += timed[i].first / quarter;
            low[1] += timed[i].second / quarter;
            high[0] += timed[timed.size() - 1 - i].first / quarter;
            high[1] += timed[timed.size() - 1 - i].second / quarter;
        }
        if( o.json )
        {
            printf( "%s{\"phase\":\"%s\",\"samples\":%zu,\"tokens\":%.0f", phases ? "," : "", phase, count, tokens );
            if( hits + misses > 0 ) printf( ",\"hit_rate\":%.6f", hits / ( hits + misses ) );
            printf( ",\"metrics\":{" );
            size_t n = 0;
            for( auto& [name, total] : totals )
            {
                if( !rows.count( name ) ) continue;
                printf( "%s%s:{\"total\":%.0f,\"mean_per_token\":%.6f,\"p95_per_token\":%.6f}", n++ ? "," : "", Json( name ).c_str(), total, total / rows[name], perToken[name].P95() );
            }
            printf( "}" );
            if( quarter ) printf( ",\"token_time\":{\"quarter_samples\":%zu,\"low_misses\":%.6f,\"low_ms\":%.6f,\"high_misses\":%.6f,\"high_ms\":%.6f}", quarter, low[0], low[1], high[0], high[1] );
            printf( "}" );
        }
        else
        {
            printf( "%s%s: %zu samples, %.0f tokens", phases ? "\n" : "", phase, count, tokens );
            if( hits + misses > 0 ) printf( ", hit rate %.1f%% (%.0f hits, %.0f misses)", 100 * hits / ( hits + misses ), hits, misses );
            printf( "\nplot\ttotal\tmean_per_token\tp95_per_token\n" );
            for( auto& [name, total] : totals )
            {
                if( rows.count( name ) ) printf( "%s\t%.0f\t%.3f\t%.3f\n", name.c_str(), total, total / rows[name], perToken[name].P95() );
            }
            if( quarter ) printf( "token time (%zu samples in each quarter): fewest misses %.2f/token %.3f ms/token, most misses %.2f/token %.3f ms/token\n", quarter, low[0], low[1], high[0], high[1] );
        }
        phases++;
    }
    if( o.json )
    {
        printf( "]" );
        if( drafter_steps ) printf( ",\"drafter\":{\"steps\":%zu,\"hits\":%.0f,\"misses\":%.0f,\"hit_rate\":%.6f}", drafter_steps, drafter_hits, drafter_misses, drafter_rate );
        printf( "}\n" );
    }
    else
    {
        if( drafter_steps ) printf( "%sdrafter: %zu steps, hit rate %.1f%% (%.0f hits, %.0f misses)\n", phases ? "\n" : "", drafter_steps, 100 * drafter_rate, drafter_hits, drafter_misses );
        if( !phases && !drafter_steps ) puts( "No expert plots in the trace (or none in the windows)." );
    }
    Warn( r.worker, r.openZones );
}

struct Span
{
    int64_t start, end;
    uint64_t tid;
};

// The zones of `mise run trace --window`.
bool Window( const std::string& name ) { return name.rfind( "trace.window.", 0 ) == 0; }
bool PrefillWindow( const std::string& name ) { return Window( name ) && name != "trace.window.decode"; }

void Pool( Reader& r, const Options& o )
{
    std::vector<Span> dispatches, joins, own, workers;
    Intervals bench[2]; // prefill, decode
    const auto samples = Samples( r, [&]( const Zone& z ) {
        const Span span { z.rawStart, z.rawEnd, z.tid };
        if( z.name == "pool.dispatch" ) dispatches.push_back( span );
        else if( z.name == "pool.join" ) joins.push_back( span );
        else if( z.name == "pool.job" ) ( z.thread->rfind( "pool.worker.", 0 ) == 0 && z.depth == 0 ? workers : own ).push_back( span );
        else if( z.name == "bench.prefill" || PrefillWindow( z.name ) ) bench[0].emplace_back( z.rawStart, z.rawEnd );
        else if( z.name == "bench.decode" ) bench[1].emplace_back( z.rawStart, z.rawEnd );
    } );
    // The phase of a time: a timed part of bench, else the token zone of a sample.
    Intervals phaseTimes[2];
    if( bench[0].empty() && bench[1].empty() )
    {
        for( auto& s : samples ) if( s.end > s.start ) phaseTimes[s.prefill ? 0 : 1].emplace_back( s.start, s.end );
    }
    else
    {
        phaseTimes[0] = bench[0];
        phaseTimes[1] = bench[1];
    }
    for( auto& p : phaseTimes ) p = Merge( std::move( p ) );
    auto phase = [&]( int64_t t ) { return !Clip( phaseTimes[0].empty() ? Intervals { { 0, 0 } } : phaseTimes[0], t, t ).empty() ? 0
        : !Clip( phaseTimes[1].empty() ? Intervals { { 0, 0 } } : phaseTimes[1], t, t ).empty() ? 1 : 2; };
    auto byStart = []( const Span& a, const Span& b ) { return a.start < b.start; };
    std::sort( dispatches.begin(), dispatches.end(), byStart );
    // The caller zones of a dispatch are on its thread.
    std::map<uint64_t, std::vector<size_t>> byThread;
    for( size_t i = 0; i < dispatches.size(); i++ ) byThread[dispatches[i].tid].push_back( i );
    auto caller = [&]( const Span& s ) -> int64_t {
        auto& list = byThread[s.tid];
        auto at = std::upper_bound( list.begin(), list.end(), s.start, [&]( int64_t t, size_t i ) { return t < dispatches[i].start; } );
        // Innermost first: a dispatch can run inline in another one.
        while( at != list.begin() )
        {
            --at;
            if( s.end <= dispatches[*at].end ) return int64_t( *at );
        }
        return -1;
    };
    std::vector<std::vector<int64_t>> jobs( dispatches.size() ), wakes( dispatches.size() );
    std::vector<int64_t> join( dispatches.size(), -1 );
    for( auto& s : joins ) if( const auto i = caller( s ); i >= 0 ) join[i] = s.end - s.start;
    for( auto& s : own ) if( const auto i = caller( s ); i >= 0 ) jobs[i].push_back( s.end - s.start );
    // A worker job belongs to the last dispatch with a join that holds it.
    std::vector<size_t> parallel;
    for( size_t i = 0; i < dispatches.size(); i++ ) if( join[i] >= 0 ) parallel.push_back( i );
    size_t lost = 0;
    for( auto& s : workers )
    {
        auto at = std::upper_bound( parallel.begin(), parallel.end(), s.start, [&]( int64_t t, size_t i ) { return t < dispatches[i].start; } );
        bool found = false;
        // Only a few pools dispatch at one time.
        for( int back = 0; back < 8 && at != parallel.begin() && !found; back++ )
        {
            --at;
            if( s.end > dispatches[*at].end ) continue;
            jobs[*at].push_back( s.end - s.start );
            wakes[*at].push_back( s.start - dispatches[*at].start );
            found = true;
        }
        if( !found ) lost++;
    }
    struct Totals
    {
        size_t dispatches = 0, single = 0;
        Spread imbalance, wake, join, duration;
        double fallbacks = 0;
    } totals[3];
    for( size_t i = 0; i < dispatches.size(); i++ )
    {
        const auto& d = dispatches[i];
        if( !Selected( r, o, d.start ) ) continue;
        auto& t = totals[phase( d.start )];
        if( join[i] < 0 )
        {
            t.single++;
            continue;
        }
        t.dispatches++;
        t.duration.Add( Ms( d.end - d.start ) );
        t.join.Add( Ms( join[i] ) );
        int64_t longest = 0, sum = 0;
        for( auto j : jobs[i] )
        {
            longest = std::max( longest, j );
            sum += j;
        }
        if( !jobs[i].empty() ) t.imbalance.Add( Ms( longest - double( sum ) / jobs[i].size() ) );
        for( auto w : wakes[i] ) t.wake.Add( Ms( w ) );
    }
    bool plotted = false;
    for( auto& s : samples )
    {
        const auto at = s.values.find( "pool.inline_fallbacks" );
        if( at == s.values.end() || !Selected( r, o, s.time ) ) continue;
        totals[phase( s.time )].fallbacks += at->second;
        plotted = true;
    }
    const char* const names[3] = { "prefill", "decode", "other" };
    if( dispatches.empty() )
    {
        if( o.json ) printf( "{\"pool_work\":false,\"inline_fallbacks_measured\":%s,\"jobs_with_no_dispatch\":%zu,\"phases\":[]}\n", plotted ? "true" : "false", lost );
        else puts( "The thread pool had no work in this trace: no pool.dispatch zones." );
        Warn( r.worker, r.openZones );
        return;
    }
    if( o.json ) printf( "{\"pool_work\":true,\"inline_fallbacks_measured\":%s,\"jobs_with_no_dispatch\":%zu,\"phases\":[", plotted ? "true" : "false", lost );
    else puts( "phase\tdispatches\tsingle_job\tinline_fallbacks\tdispatch_ms\tjoin_ms\tjoin_mean_ms\timbalance_ms\timbalance_mean_ms\timbalance_p95_ms\twake_mean_ms\twake_p95_ms" );
    size_t n = 0;
    for( int i = 0; i < 3; i++ )
    {
        auto& t = totals[i];
        if( !t.dispatches && !t.single ) continue;
        if( o.json ) printf( "%s{\"phase\":\"%s\",\"dispatches\":%zu,\"single_job\":%zu,\"inline_fallbacks\":%.0f,\"dispatch_ms\":%.6f,\"join_ms\":%.6f,\"join_mean_ms\":%.6f,\"imbalance_ms\":%.6f,\"imbalance_mean_ms\":%.6f,\"imbalance_p95_ms\":%.6f,\"wake_mean_ms\":%.6f,\"wake_p95_ms\":%.6f}",
            n++ ? "," : "", names[i], t.dispatches, t.single, t.fallbacks, t.duration.total, t.join.total, t.join.Mean(), t.imbalance.total, t.imbalance.Mean(), t.imbalance.P95(), t.wake.Mean(), t.wake.P95() );
        else printf( "%s\t%zu\t%zu\t%s\t%.3f\t%.3f\t%.4f\t%.3f\t%.4f\t%.4f\t%.4f\t%.4f\n", names[i], t.dispatches, t.single,
            plotted ? std::to_string( int64_t( t.fallbacks ) ).c_str() : "-", t.duration.total, t.join.total, t.join.Mean(), t.imbalance.total, t.imbalance.Mean(), t.imbalance.P95(), t.wake.Mean(), t.wake.P95() );
    }
    if( o.json ) printf( "]}\n" );
    else if( lost ) printf( "%zu worker jobs are in no dispatch\n", lost );
    Warn( r.worker, r.openZones );
}

struct Serve_Request
{
    uint64_t id = 0;
    int64_t queue_ns = 0, prefill_ns = 0, ttft_ns = 0, decode_ns = 0;
    int64_t media_ns = 0, media_tokens = 0;
    int64_t media_decode_ns = 0, media_resample_ns = 0, media_mel_ns = 0, media_encoder_ns = 0;
    int64_t prompt = 0, cached = 0, output = 0;
    int64_t time = 0;
    uint64_t tid = 0;
    std::string reason;
};

std::vector<Serve_Request> ReadServeRequests( tracy::Worker& worker )
{
    std::vector<Serve_Request> rows;
    for( auto& m : worker.GetMessages() )
    {
        const std::string text = Clean( worker.GetString( m->ref ) );
        if( text.compare( 0, 14, "serve.request " ) != 0 ) continue;
        auto number = [&]( const char* key ) { return int64_t( atoll( Field( text, key ).c_str() ) ); };
        Serve_Request q;
        q.id = uint64_t( number( "id" ) );
        q.queue_ns = number( "queue_ns" );
        q.prefill_ns = number( "prefill_ns" );
        q.ttft_ns = number( "ttft_ns" );
        q.decode_ns = number( "decode_ns" );
        q.prompt = number( "prompt" );
        q.cached = number( "cached" );
        q.output = number( "output" );
        q.time = m->time;
        q.tid = worker.DecompressThread( m->thread );
        q.reason = Field( text, "reason" );
        rows.push_back( std::move( q ) );
    }
    std::stable_sort( rows.begin(), rows.end(), []( const auto& a, const auto& b ) { return a.id < b.id; } );
    return rows;
}

void AddServeMedia( Reader& r, std::vector<Serve_Request>& rows )
{
    struct Run
    {
        int64_t start, end;
        uint64_t tid;
    };
    struct Media
    {
        std::string name;
        int64_t start, end, tokens;
        uint64_t tid;
    };
    std::vector<Run> runs;
    std::vector<Media> media;
    r.Walk( [&]( const Zone& z ) {
        if( z.gpu ) return;
        if( z.name == "serve.run" )
        {
            runs.push_back( { z.rawStart, z.rawEnd, z.tid } );
            return;
        }
        const bool decode = z.name == "media.decode", resample = z.name == "media.resample";
        const bool encode = z.name == "media.encode", mel = z.name == "encoder.mel";
        if( !decode && !resample && !encode && !mel ) return;
        int64_t tokens = 0;
        if( encode )
        {
            const std::string value = Field( " " + z.text, "tokens" );
            if( !value.empty() ) tokens = atoll( value.c_str() );
        }
        media.push_back( { z.name, z.rawStart, z.rawEnd, tokens, z.tid } );
    } );
    for( auto& q : rows )
    {
        const Run* run = nullptr;
        for( auto& candidate : runs )
        {
            if( candidate.start < 0 || candidate.end < candidate.start ) continue;
            if( q.tid && candidate.tid != q.tid ) continue;
            if( q.time >= candidate.start && q.time <= candidate.end ) run = &candidate;
        }
        if( !run ) continue;
        int64_t decode = 0, resample = 0, encode = 0, mel = 0, tokens = 0;
        for( auto& m : media )
        {
            if( run->tid && m.tid != run->tid ) continue;
            if( m.start < run->start || m.end > run->end ) continue;
            const int64_t duration = std::max<int64_t>( 0, m.end - m.start );
            if( m.name == "media.decode" ) decode += duration;
            else if( m.name == "media.resample" ) resample += duration;
            else if( m.name == "media.encode" )
            {
                encode += duration;
                tokens += m.tokens;
            }
            else mel += duration;
        }
        q.media_resample_ns = resample;
        q.media_decode_ns = std::max<int64_t>( 0, decode - resample );
        q.media_mel_ns = mel;
        q.media_encoder_ns = std::max<int64_t>( 0, encode - mel );
        q.media_tokens = tokens;
        q.media_ns = q.media_decode_ns + q.media_resample_ns + q.media_mel_ns + q.media_encoder_ns;
    }
}

double ServeTokensPerSecond( const Serve_Request& q )
{
    return q.decode_ns > 0 ? double( q.output ) * 1e9 / double( q.decode_ns ) : 0.0;
}

void PrintServeRequest( const Serve_Request& q )
{
    printf( "%" PRIu64 "\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%" PRId64 "\t%.3f\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%s", q.id,
        Ms( q.queue_ns ), Ms( q.prefill_ns ), Ms( q.ttft_ns ), Ms( q.decode_ns ), Ms( q.media_ns ), q.media_tokens,
        ServeTokensPerSecond( q ), q.prompt, q.cached, q.output, q.reason.c_str() );
}

void Requests( Reader& r, const Options& o )
{
    std::vector<Serve_Request> rows = ReadServeRequests( r.worker );
    AddServeMedia( r, rows );
    std::vector<int64_t> queue, prefill, ttft, decode, media;
    for( auto& q : rows )
    {
        queue.push_back( q.queue_ns );
        prefill.push_back( q.prefill_ns );
        ttft.push_back( q.ttft_ns );
        decode.push_back( q.decode_ns );
        media.push_back( q.media_ns );
    }
    auto percentile = []( std::vector<int64_t> v, int p ) { std::sort( v.begin(), v.end() ); return Rank( v, p ); };
    const int64_t p50[] = { percentile( queue, 50 ), percentile( prefill, 50 ), percentile( ttft, 50 ), percentile( decode, 50 ), percentile( media, 50 ) };
    const int64_t p95[] = { percentile( queue, 95 ), percentile( prefill, 95 ), percentile( ttft, 95 ), percentile( decode, 95 ), percentile( media, 95 ) };
    if( o.json )
    {
        printf( "{\"requests\":[" );
        for( size_t i = 0; i < rows.size(); i++ )
        {
            auto& q = rows[i];
            printf( "%s{\"id\":%" PRIu64 ",\"queue_ms\":%.6f,\"prefill_ms\":%.6f,\"ttft_ms\":%.6f,\"decode_ms\":%.6f,"
                    "\"media_ms\":%.6f,\"media_tokens\":%" PRId64 ",\"media_decode_ms\":%.6f,\"media_resample_ms\":%.6f,"
                    "\"media_mel_ms\":%.6f,\"media_encoder_ms\":%.6f,"
                    "\"tokens_s\":%.6f,\"prompt\":%" PRId64 ",\"cached\":%" PRId64 ",\"output\":%" PRId64 ",\"reason\":%s}",
                i ? "," : "", q.id, Ms( q.queue_ns ), Ms( q.prefill_ns ), Ms( q.ttft_ns ), Ms( q.decode_ns ),
                Ms( q.media_ns ), q.media_tokens, Ms( q.media_decode_ns ), Ms( q.media_resample_ns ), Ms( q.media_mel_ns ), Ms( q.media_encoder_ns ),
                ServeTokensPerSecond( q ), q.prompt, q.cached, q.output, Json( q.reason ).c_str() );
        }
        printf( "],\"p50\":{\"queue_ms\":%.6f,\"prefill_ms\":%.6f,\"ttft_ms\":%.6f,\"decode_ms\":%.6f,\"media_ms\":%.6f},"
                "\"p95\":{\"queue_ms\":%.6f,\"prefill_ms\":%.6f,\"ttft_ms\":%.6f,\"decode_ms\":%.6f,\"media_ms\":%.6f}}\n",
            Ms( p50[0] ), Ms( p50[1] ), Ms( p50[2] ), Ms( p50[3] ), Ms( p50[4] ),
            Ms( p95[0] ), Ms( p95[1] ), Ms( p95[2] ), Ms( p95[3] ), Ms( p95[4] ) );
    }
    else
    {
        puts( "id\tqueue_ms\tprefill_ms\tttft_ms\tdecode_ms\tmedia_ms\tmedia_tokens\ttokens_s\tprompt\tcached\toutput\treason" );
        for( auto& q : rows )
        {
            PrintServeRequest( q );
            putchar( '\n' );
        }
        printf( "p50\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t\t\t\t\t\t\n", Ms( p50[0] ), Ms( p50[1] ), Ms( p50[2] ), Ms( p50[3] ), Ms( p50[4] ) );
        printf( "p95\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t\t\t\t\t\t\n", Ms( p95[0] ), Ms( p95[1] ), Ms( p95[2] ), Ms( p95[3] ), Ms( p95[4] ) );
    }
    Warn( r.worker, r.openZones );
}

struct Stat
{
    std::string name, group;
    std::vector<int64_t> durations;
    double total = 0, self = 0, attr = 0, bytes = 0, part = 0; // part: the dispatches with bytes, clipped ones in part
    Intervals ran;               // of the dispatches with bytes
    int64_t time = 0;            // in which at least one of them runs
    std::set<uint64_t> threads;

    void Add( int64_t duration )
    {
        durations.push_back( duration );
        total += duration;
    }
    double Percentile( int p ) const { return Rank( durations, p ); }
};

struct Leaf
{
    int64_t start, end;
    Stat* stat;
};

// A depth-0 GPU zone: one submitted command buffer.
struct Parent
{
    int64_t start, end, emitted, duration; // start and end are not clipped
    uint64_t tid;
    size_t kids;
    const Record* record = nullptr;
    const Batch* batch = nullptr;
};

struct Context
{
    std::vector<Leaf> leaves;
    std::vector<Parent> parents;
    Intervals occupied; // buffers and dispatches inside the windows
    int64_t first = INT64_MAX, last = INT64_MIN, busy = 0, occupiedTime = 0;
    int64_t longestBuffer = 0, longestBatch = 0;
    size_t buffers = 0, batches = 0;
    std::vector<int64_t> delays, outstanding;
};

struct Gap
{
    int64_t start, duration, queued; // queued: -1 unknown
    size_t context;
    uint64_t tid;
    std::vector<std::pair<std::string, int64_t>> cpu;
    const char* State() const { return queued < 0 ? "unknown" : queued == 0 ? "not-submitted" : queued == duration ? "waiting" : "partly"; }
};

// Gives each moment in equal parts to the leaf zones that run at that moment, so
// the attributed times add up to the busy time.
void Sweep( Context& c )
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
    double share = 0;
    int64_t now = 0;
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
            begin[e.leaf] = share;
            active++;
        }
        else
        {
            leaf.stat->attr += share - begin[e.leaf];
            active--;
        }
    }
}

// The times with no buffer on the lane, and for each if work was submitted.
void Gaps( const Context& c, size_t index, const Intervals& windows, std::vector<Gap>& gaps )
{
    if( c.occupied.empty() ) return;
    // next[i]: the buffer with the first submit among those from i on, by start.
    std::vector<const Parent*> sorted, next;
    for( auto& p : c.parents ) sorted.push_back( &p );
    std::sort( sorted.begin(), sorted.end(), []( auto* a, auto* b ) { return a->start < b->start; } );
    next.resize( sorted.size() + 1 );
    for( size_t i = sorted.size(); i-- > 0; )
    {
        next[i] = next[i + 1];
        if( sorted[i]->batch && ( !next[i] || sorted[i]->batch->time < next[i]->batch->time ) ) next[i] = sorted[i];
    }
    auto add = [&]( int64_t s, int64_t e ) {
        if( e <= s ) return;
        const auto at = std::lower_bound( sorted.begin(), sorted.end(), e, []( auto* p, int64_t t ) { return p->start < t; } ) - sorted.begin();
        const Parent* p = next[at];
        const int64_t queued = p ? std::max<int64_t>( 0, e - std::max( s, p->batch->time ) ) : -1;
        const uint64_t tid = p ? p->batch->tid : sorted.empty() ? 0 : sorted[std::min<size_t>( at, sorted.size() - 1 )]->tid;
        gaps.push_back( { s, e - s, queued, index, tid, {} } );
    };
    const Intervals whole = windows.empty() ? Intervals { { c.first, c.last } } : windows;
    auto it = c.occupied.begin();
    for( auto& [from, to] : whole )
    {
        int64_t now = from;
        for( ; it != c.occupied.end() && it->first < to; ++it )
        {
            add( now, it->first );
            now = std::max( now, it->second );
        }
        add( now, to );
    }
}

struct Coverage
{
    int64_t buffers = 0, zones = 0, untimed = 0, missing = 0;
    void Add( const Record& r )
    {
        buffers++;
        zones += r.zones;
        untimed += r.untimed;
        missing += r.missing;
    }
    std::string Json() const
    {
        char b[160];
        snprintf( b, sizeof( b ), "\"buffers\":%" PRId64 ",\"zones\":%" PRId64 ",\"untimed\":%" PRId64 ",\"missing\":%" PRId64, buffers, zones, untimed, missing );
        return b;
    }
    void Print( const char* label ) const
    {
        printf( "%s buffers=%" PRId64 " zones=%" PRId64 " untimed=%" PRId64 " missing=%" PRId64, label, buffers, zones, untimed, missing );
    }
};

// Copies, fills and updates are not kernels: the memory peak does not apply.
bool Transfer( const std::string& name )
{
    return name.compare( 0, 5, "copy." ) == 0 || name == "copy" || name == "fill" || name == "update";
}

// Rates, shares and headroom use one time: time_ms of the row, in which at least
// one of its dispatches runs. It counts an overlap in the row once and does not
// divide it with other rows, so a rate cannot be above the real one. All rates are for each ns, thus bytes give
// GB/s and FLOPs give GFLOP/s. 0: not known.
double Rate( const Stat& s ) { return s.part > 0 && s.time > 0 && !Transfer( s.name ) ? s.bytes / s.time : 0; }

// 2 * rows * cols * batch of all dispatches, matrix kernels only. A fused gate and
// up kernel does two matrices. -1: not a matrix kernel or not known.
double Flops( const Stat& s )
{
    if( s.name.find( "gemm" ) == std::string::npos && s.name.find( "gemv" ) == std::string::npos && s.name.find( "fitq_hc_" ) == std::string::npos ) return -1;
    const std::string shape = " " + s.group;
    const double rows = atof( Field( shape, "rows" ).c_str() ), cols = atof( Field( shape, "cols" ).c_str() );
    const double batch = atof( Field( shape, "batch" ).c_str() );
    if( !rows || !cols || !batch || s.part <= 0 ) return -1;
    return 2 * rows * cols * batch * ( s.name.find( "gate_up" ) != std::string::npos ? 2 : 1 ) * s.part;
}

struct Peaks
{
    double gbs = 0, gflops = 0;
};

// The time in ns above the longer of the memory time and the compute time at the
// peaks. -1: not known.
double Headroom( const Stat& s, const Peaks& p )
{
    if( Rate( s ) <= 0 || p.gbs <= 0 ) return -1;
    const double flops = Flops( s );
    return std::max( 0.0, s.time - std::max( s.bytes / p.gbs, flops > 0 && p.gflops > 0 ? flops / p.gflops : 0 ) );
}

const char* Limit( const Stat& s, const Peaks& p )
{
    const double flops = Flops( s );
    if( Rate( s ) <= 0 || flops < 0 || p.gbs <= 0 || p.gflops <= 0 ) return "n/a";
    return s.bytes / p.gbs >= flops / p.gflops ? "memory" : "compute";
}

// A zone in which the thread waits for the GPU or for other threads.
bool Waits( const std::string& name )
{
    for( const std::string end : { ".wait", "_wait", ".join" } )
    {
        if( EndsWith( name, end ) ) return true;
    }
    return false;
}

void Summary( Reader& r, const std::string& path, const std::string& within, const Options& o )
{
    const Records records = ReadRecords( r.worker );
    std::map<std::string, GpuStat> gpu_state;
    Plots( r.worker, [&]( const std::string& name, int64_t time, double value ) {
        bool wanted = false;
        for( const char* item : GPU_STATE_NAMES ) wanted |= name == item;
        if( !wanted ) return;
        if( !r.windows.empty() && Clip( r.windows, time, time ).empty() ) return;
        gpu_state[name].Add( value );
    } );
    std::map<std::string, Stat> kernels, cpu;
    std::vector<Context> ctx( r.worker.GetGpuData().size() );
    std::vector<std::vector<Parent>> parents( ctx.size() );
    size_t untimedZones = 0, skipped = 0, lostShapes = 0;
    double skippedTime = 0;
    int64_t nonfinite = 0, nonfiniteFirst = -1;
    r.Walk( [&]( const Zone& z ) {
        if( !z.gpu )
        {
            if( z.name == "sample" )
            {
                const std::string value = Field( " " + z.text, "nonfinite" );
                if( !value.empty() )
                {
                    const int64_t count = atoll( value.c_str() );
                    if( count > 0 )
                    {
                        nonfinite += count;
                        if( nonfiniteFirst < 0 || z.rawStart < nonfiniteFirst ) nonfiniteFirst = z.rawStart;
                    }
                }
            }
            auto& s = cpu[z.name];
            s.name = z.name;
            s.Add( z.duration );
            s.self += z.self;
            s.threads.insert( z.tid );
            return;
        }
        // All buffers, also those outside the windows: the records match by order.
        if( z.depth == 0 ) parents[z.context].push_back( { z.rawStart, z.rawEnd, z.emitted, z.duration, z.tid, z.kids } );
        if( z.rawStart < 0 || z.rawEnd < z.rawStart )
        {
            untimedZones++;
            return;
        }
        if( z.pieces.empty() ) return;
        auto& c = ctx[z.context];
        c.first = std::min( c.first, z.start );
        c.last = std::max( c.last, z.pieces.back().second );
        c.occupied.insert( c.occupied.end(), z.pieces.begin(), z.pieces.end() );
        // A buffer with no dispatch zone is not a kernel.
        if( z.depth == 0 || !z.leaf ) return;
        if( Skipped( z ) )
        {
            skipped++;
            skippedTime += z.duration;
            return;
        }
        const std::string group = o.by == "phase" ? z.function : o.by == "shape" ? ( z.file.size() > 4 ? z.file.substr( 4 ) : "" )
            : o.by == "layer" && z.layer >= 0 ? std::to_string( z.layer ) : "";
        auto& s = kernels[z.name + '\t' + group];
        s.name = z.name;
        s.group = group;
        s.Add( z.duration );
        const auto bytes = Field( z.file, "bytes" );
        if( !bytes.empty() )
        {
            const double part = z.rawEnd > z.rawStart ? double( z.duration ) / ( z.rawEnd - z.rawStart ) : 1;
            s.bytes += atof( bytes.c_str() ) * part;
            s.part += part;
            s.ran.insert( s.ran.end(), z.pieces.begin(), z.pieces.end() );
        }
        if( Field( z.file, "shape" ) == "lost" ) lostShapes++;
        for( auto& [from, to] : z.pieces ) c.leaves.push_back( { from, to, &s } );
    } );

    Coverage total, window;
    std::vector<std::string> unknown;
    std::set<std::string> lanes;
    for( size_t i = 0; i < ctx.size(); i++ )
    {
        auto& c = ctx[i];
        const auto& lane = r.contexts[i];
        lanes.insert( lane );
        std::stable_sort( parents[i].begin(), parents[i].end(), []( auto& a, auto& b ) { return a.emitted < b.emitted; } );
        const auto buffers = records.buffers.find( lane );
        const auto batches = records.batches.find( lane );
        size_t k = 0, mismatch = 0;
        if( buffers != records.buffers.end() ) for( auto& rec : buffers->second )
        {
            if( !rec.parent ) continue;
            if( k < parents[i].size() )
            {
                parents[i][k].record = &rec;
                if( int64_t( parents[i][k].kids ) != rec.zones ) mismatch++;
            }
            k++;
        }
        if( k != parents[i].size() || mismatch ) unknown.push_back( lane + ": " + std::to_string( k ) + " buffer records for " + std::to_string( parents[i].size() ) + " buffers, " + std::to_string( mismatch ) + " with other zone counts" );
        std::map<std::string, std::pair<int64_t, int64_t>> spans;
        for( auto& p : parents[i] )
        {
            if( p.record && batches != records.batches.end() )
            {
                const auto at = batches->second.find( p.record->batch );
                if( at != batches->second.end() ) p.batch = &at->second;
            }
            if( p.start < 0 || p.end < p.start ) continue;
            if( p.record )
            {
                auto [it, added] = spans.try_emplace( p.record->batch, p.start, p.end );
                it->second = { std::min( it->second.first, p.start ), std::max( it->second.second, p.end ) };
            }
            if( Clip( r.windows, p.start, p.end ).empty() ) continue;
            if( p.record ) window.Add( *p.record );
            c.buffers++;
            c.longestBuffer = std::max( c.longestBuffer, p.end - p.start );
        }
        // The submit and end times of the batches, to count those in flight.
        std::vector<int64_t> submits, ends;
        for( auto& [id, span] : spans )
        {
            const Batch* batch = nullptr;
            if( batches != records.batches.end() )
            {
                const auto at = batches->second.find( id );
                if( at != batches->second.end() ) batch = &at->second;
            }
            if( batch )
            {
                submits.push_back( batch->time );
                ends.push_back( span.second );
            }
            if( Clip( r.windows, span.first, span.second ).empty() ) continue;
            c.batches++;
            c.longestBatch = std::max( c.longestBatch, span.second - span.first );
            if( batch ) c.delays.push_back( span.first - batch->time );
        }
        std::sort( submits.begin(), submits.end() );
        std::sort( ends.begin(), ends.end() );
        for( size_t j = 0; j < submits.size(); j++ )
        {
            if( Clip( r.windows, submits[j], submits[j] ).empty() ) continue;
            c.outstanding.push_back( int64_t( j + 1 ) - ( std::upper_bound( ends.begin(), ends.end(), submits[j] ) - ends.begin() ) );
        }
        std::sort( c.delays.begin(), c.delays.end() );
        std::sort( c.outstanding.begin(), c.outstanding.end() );
        c.parents = std::move( parents[i] );
    }
    for( auto& [lane, list] : records.buffers )
    {
        for( auto& rec : list )
        {
            total.Add( rec );
            if( rec.parent )
            {
                if( !lanes.count( lane ) ) unknown.push_back( lane + ": buffer records with no context" );
                continue;
            }
            // A buffer with no zone is in a window if its submit is.
            int64_t at = rec.time;
            const auto batches = records.batches.find( lane );
            if( batches != records.batches.end() )
            {
                const auto b = batches->second.find( rec.batch );
                if( b != batches->second.end() ) at = b->second.time;
            }
            if( !Clip( r.windows, at, at ).empty() ) window.Add( rec );
        }
    }
    if( records.buffers.empty() && !ctx.empty() ) unknown.push_back( "no gpu.buffer records (older build)" );
    const auto incomplete = Incomplete( records, r.openZones );

    std::vector<Gap> gaps;
    double busy = 0;
    const size_t gapLimit = o.top ? std::min<size_t>( o.top, 5 ) : 5;
    for( size_t i = 0; i < ctx.size(); i++ )
    {
        ctx[i].occupied = Merge( std::move( ctx[i].occupied ) );
        ctx[i].occupiedTime = Total( ctx[i].occupied );
        Sweep( ctx[i] );
        busy += ctx[i].busy;
        std::vector<Gap> lane;
        Gaps( ctx[i], i, r.windows, lane );
        std::stable_sort( lane.begin(), lane.end(), []( const Gap& a, const Gap& b ) { return a.duration > b.duration; } );
        if( lane.size() > gapLimit ) lane.resize( gapLimit );
        gaps.insert( gaps.end(), lane.begin(), lane.end() );
    }
    const int64_t windowTime = Total( r.windows );
    auto Wall = [&]( const Context& x ) { return !r.windows.empty() ? windowTime : x.last > x.first ? x.last - x.first : 0; };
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
    for( auto& [time, text] : records.untimed )
    {
        if( !Clip( r.windows, time, time ).empty() ) untimedCounts[text]++;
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
    const bool shapes = o.by == "shape";
    for( auto* s : k ) s->time = Total( Merge( std::move( s->ran ) ) );
    Peaks peak { o.peak, o.peakGflops };
    double withBytes = 0, kernelBytes = 0;
    for( auto* s : k )
    {
        if( !o.peak ) peak.gbs = std::max( peak.gbs, Rate( *s ) );
        if( !o.peakGflops && Rate( *s ) > 0 ) peak.gflops = std::max( peak.gflops, Flops( *s ) / s->time );
        if( s->part > 0 ) withBytes += s->attr;
        if( Rate( *s ) > 0 ) kernelBytes += s->attr;
    }
    if( o.headroom ) std::stable_sort( k.begin(), k.end(), [&peak]( Stat* a, Stat* b ) { return Headroom( *a, peak ) > Headroom( *b, peak ); } );
    auto c = sorted( cpu, &Stat::self );
    // Text output is short by default. JSON is complete unless --top is given.
    const size_t top = o.top ? o.top : o.json ? SIZE_MAX : 12;
    const size_t kn = std::min( top, k.size() ), cn = std::min( top, c.size() );
    const size_t un = std::min( o.top ? o.top : o.json ? SIZE_MAX : 5, untimed.size() );

    auto clock = [&]( const std::string& lane ) {
        const auto at = records.clocks.find( lane );
        return at == records.clocks.end() ? std::string( "-" ) : at->second;
    };
    if( o.json )
    {
        printf( "{\"trace\":%s,\"incomplete\":[", Json( path ).c_str() );
        for( size_t i = 0; i < incomplete.size(); i++ ) printf( "%s%s", i ? "," : "", Json( incomplete[i] ).c_str() );
        printf( "]," );
        printf( "\"nonfinite\":{\"count\":%" PRId64 ",\"first_ms\":%.6f},", nonfinite, Ms( nonfiniteFirst < 0 ? 0 : nonfiniteFirst ) );
        if( !r.windows.empty() ) printf( "\"within\":{\"name\":%s,\"windows\":%zu,\"ms\":%.6f},", Json( within ).c_str(), r.windows.size(), Ms( windowTime ) );
        printf( "\"coverage\":{%s,\"window\":{%s},\"unknown\":[", total.Json().c_str(), window.Json().c_str() );
        for( size_t i = 0; i < unknown.size(); i++ ) printf( "%s%s", i ? "," : "", Json( unknown[i] ).c_str() );
        printf( "],\"lost\":[" );
        size_t n = 0;
        for( auto& l : records.lost ) printf( "%s%s", n++ ? "," : "", Json( l ).c_str() );
        printf( "]},\"run\":" );
        PrintRunJson( records.run );
        printf( ",\"gpu_state\":" );
        PrintGpuStateJson( gpu_state );
        printf( ",\"contexts\":[" );
        for( size_t i = 0; i < ctx.size(); i++ )
        {
            auto& x = ctx[i];
            const auto wall = Wall( x );
            printf( "%s{\"name\":%s,\"wall_ms\":%.6f,\"busy_ms\":%.6f,\"uncovered_ms\":%.6f,\"idle_ms\":%.6f,\"buffers\":%zu,\"batches\":%zu,\"longest_buffer_ms\":%.6f,\"longest_batch_ms\":%.6f,"
                    "\"submit_to_start_p50_ms\":%.6f,\"submit_to_start_p95_ms\":%.6f,\"outstanding_batches_p50\":%" PRId64 ",\"outstanding_batches_max\":%" PRId64 ",\"clock\":%s}",
                i ? "," : "", Json( r.contexts[i] ).c_str(), Ms( wall ), Ms( x.busy ), Ms( x.occupiedTime - x.busy ), Ms( wall - x.occupiedTime ), x.buffers, x.batches,
                Ms( x.longestBuffer ), Ms( x.longestBatch ), Ms( Rank( x.delays, 50 ) ), Ms( Rank( x.delays, 95 ) ), Rank( x.outstanding, 50 ), Rank( x.outstanding, 100 ),
                Json( clock( r.contexts[i] ) ).c_str() );
        }
        printf( "]," );
        if( shapes ) printf( "\"peak\":{\"gb_s\":%.3f,\"source\":\"%s\",\"gflops\":%.3f,\"gflops_source\":\"%s\",\"time\":\"time_ms\"},\"bytes_busy_share\":%.6f,\"kernel_bytes_busy_share\":%.6f,", peak.gbs, o.peak ? "given" : "best seen", peak.gflops, o.peakGflops ? "given" : "best seen", busy ? withBytes / busy : 0, busy ? kernelBytes / busy : 0 );
        printf( "\"lost_shapes\":%zu,", lostShapes );
        printf( "\"skipped\":{\"dispatches\":%zu,\"ms\":%.6f},\"kernels\":[", skipped, Ms( skippedTime ) );
        for( size_t i = 0; i < kn; i++ )
        {
            auto& s = *k[i];
            auto group = o.by == "kernel" ? std::string() : ",\"" + o.by + "\":" + Json( s.group );
            if( shapes && s.part > 0 && s.time > 0 ) group += ",\"time_ms\":" + std::to_string( Ms( s.time ) ) + ",\"logical_gb_s\":" + std::to_string( s.bytes / s.time );
            if( shapes && Headroom( s, peak ) >= 0 ) group += ",\"peak_share\":" + std::to_string( 100 * Rate( s ) / peak.gbs ) + ",\"headroom_ms\":" + std::to_string( Ms( Headroom( s, peak ) ) ) + ",\"limit\":" + Json( Limit( s, peak ) );
            if( shapes && Flops( s ) >= 0 && s.time > 0 ) group += ",\"flops_per_byte\":" + std::to_string( Flops( s ) / s.bytes ) + ",\"gflops\":" + std::to_string( Flops( s ) / s.time );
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
            printf( "%s{\"context\":%s,\"start_ms\":%.6f,\"ms\":%.6f,\"state\":\"%s\",\"queued_ms\":%.6f,\"thread\":%s,\"cpu\":[", i ? "," : "",
                Json( r.contexts[g.context] ).c_str(), Ms( g.start ), Ms( g.duration ), g.State(), Ms( std::max<int64_t>( 0, g.queued ) ), Json( r.worker.GetThreadName( g.tid ) ).c_str() );
            for( size_t j = 0; j < g.cpu.size(); j++ ) printf( "%s{\"name\":%s,\"ms\":%.6f}", j ? "," : "", Json( g.cpu[j].first ).c_str(), Ms( g.cpu[j].second ) );
            printf( "]}" );
        }
        printf( "],\"untimed\":[" );
        for( size_t i = 0; i < un; i++ ) printf( "%s{\"text\":%s,\"count\":%zu}", i ? "," : "", Json( untimed[i].first ).c_str(), untimed[i].second );
        printf( "],\"gpu_zones_without_times\":%zu}\n", untimedZones );
        return;
    }

    if( !incomplete.empty() )
    {
        printf( "INCOMPLETE:" );
        for( size_t i = 0; i < incomplete.size(); i++ ) printf( "%s %s", i ? ";" : "", incomplete[i].c_str() );
        putchar( '\n' );
    }
    if( nonfinite > 0 ) printf( "WARNING: %" PRId64 " non-finite logits ignored by the sampler; first at %.3f ms\n", nonfinite, Ms( nonfiniteFirst ) );
    if( !r.windows.empty() ) printf( "Within %s: %zu windows, %.3f ms. All times are clipped to them, but not the longest buffer and batch.\n", within.c_str(), r.windows.size(), Ms( windowTime ) );
    else if( cpu.count( "bench.prefill" ) && cpu.count( "bench.decode" ) ) puts( "Add --within bench.prefill or --within bench.decode to see one timed part of bench." );
    if( records.run.present )
    {
        printf( "Run:" );
        for( auto& [key, value] : records.run.fields ) printf( " %s=%s", key.c_str(), value.c_str() );
        putchar( '\n' );
    }
    if( !gpu_state.empty() )
    {
        printf( "GPU state:" );
        bool first = true;
        for( const char* name : GPU_STATE_NAMES )
        {
            const auto at = gpu_state.find( name );
            if( at == gpu_state.end() || !at->second.count ) continue;
            printf( "%s %s min=%.3f mean=%.3f max=%.3f", first ? "" : ";", name, at->second.min, at->second.Mean(), at->second.max );
            first = false;
        }
        putchar( '\n' );
    }
    if( ctx.empty() ) puts( "GPU: the trace has no GPU context" );
    else puts( "GPU context\twall_ms\tbusy_ms\tuncovered_ms\tidle_ms\tbuffers\tbatches\tlongest_buffer_ms\tlongest_batch_ms\tstart_delay_p50_ms\tp95_ms\tin_flight_p50\tmax\tclock" );
    for( size_t i = 0; i < ctx.size(); i++ )
    {
        auto& x = ctx[i];
        const auto wall = Wall( x );
        printf( "%s\t%.3f\t%.3f\t%.3f\t%.3f\t%zu\t%zu\t%.3f\t%.3f\t%.3f\t%.3f\t%" PRId64 "\t%" PRId64 "\t%s\n", r.contexts[i].c_str(), Ms( wall ), Ms( x.busy ),
            Ms( x.occupiedTime - x.busy ), Ms( wall - x.occupiedTime ), x.buffers, x.batches, Ms( x.longestBuffer ), Ms( x.longestBatch ),
            Ms( Rank( x.delays, 50 ) ), Ms( Rank( x.delays, 95 ) ), Rank( x.outstanding, 50 ), Rank( x.outstanding, 100 ), clock( r.contexts[i] ).c_str() );
    }
    if( !ctx.empty() )
    {
        total.Print( "Coverage:" );
        if( !r.windows.empty() ) window.Print( " | within:" );
        printf( " lost=%zu\n", records.lost.size() );
        for( auto& u : unknown ) printf( "Coverage UNKNOWN: %s\n", u.c_str() );
        for( auto& l : records.lost ) printf( "Lost: %s\n", l.c_str() );
    }
    if( lostShapes ) printf( "Lost shapes: %zu dispatches have no shape and no bytes: the trace reached the limit of source locations.\n", lostShapes );
    if( skipped ) printf( "Skipped: %zu dispatches in conditional blocks that did not run, %.3f ms of zones (in uncovered_ms; their timestamp writes and barriers are also in uncovered_ms)\n", skipped, Ms( skippedTime ) );
    if( !k.empty() )
    {
        if( shapes ) printf( "\nPeaks: %.1f GB/s (%s), %.1f GFLOP/s (%s). Rates and headroom_ms use time_ms. Bytes: %.1f%% of busy_ms, %.1f%% in kernels without copies.\n", peak.gbs, o.peak ? "given" : "best seen", peak.gflops, o.peakGflops ? "given" : "best seen", busy ? 100 * withBytes / busy : 0, busy ? 100 * kernelBytes / busy : 0 );
        printf( "\nGPU kernels (%zu of %zu, by %s)\nattr_ms\tshare%%\tsum_ms\tcount\tmean_ms\tp50_ms\tp95_ms\tmax_ms\tname%s\n",
            kn, k.size(), o.headroom ? "headroom_ms" : "attr_ms", o.by == "kernel" ? "" : ( "\t" + o.by + ( shapes ? "\ttime_ms\tlogical_GB/s\tpeak%\tflops/B\tGFLOP/s\theadroom_ms\tlimit" : "" ) ).c_str() );
        for( size_t i = 0; i < kn; i++ )
        {
            auto& s = *k[i];
            printf( "%.3f\t%.1f\t%.3f\t%zu\t%.4f\t%.4f\t%.4f\t%.4f\t%s%s%s", Ms( s.attr ), busy ? 100 * s.attr / busy : 0, Ms( s.total ),
                s.durations.size(), Ms( s.total / s.durations.size() ), Ms( s.Percentile( 50 ) ), Ms( s.Percentile( 95 ) ), Ms( s.durations.back() ),
                s.name.c_str(), o.by == "kernel" ? "" : "\t", s.group.c_str() );
            if( shapes )
            {
                const double room = Headroom( s, peak ), flops = Flops( s );
                if( s.part > 0 && s.time > 0 ) printf( "\t%.3f\t%.3f", Ms( s.time ), s.bytes / s.time );
                else printf( "\t\t" );
                if( room >= 0 ) printf( "\t%.1f", 100 * Rate( s ) / peak.gbs );
                else putchar( '\t' );
                if( flops >= 0 && s.time > 0 ) printf( "\t%.3f\t%.1f", flops / s.bytes, flops / s.time );
                else printf( "\tn/a\tn/a" );
                if( room >= 0 ) printf( "\t%.3f\t%s", Ms( room ), Limit( s, peak ) );
                else printf( "\t\t" );
            }
            putchar( '\n' );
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
        puts( "\nLargest idle gaps of each lane (queued_ms: work was submitted and did not run; cpu: self time of the submitting thread)\nms\tat_ms\tcontext\tstate\tqueued_ms\tthread\tcpu" );
        for( auto& g : gaps )
        {
            printf( "%.3f\t%.3f\t%s\t%s\t%.3f\t%s\t", Ms( g.duration ), Ms( g.start ), r.contexts[g.context].c_str(), g.State(), Ms( std::max<int64_t>( 0, g.queued ) ), r.worker.GetThreadName( g.tid ) );
            if( g.cpu.empty() ) printf( "(no CPU zone)" );
            for( size_t j = 0; j < g.cpu.size(); j++ ) printf( "%s%s %.3f", j ? ", " : "", g.cpu[j].first.c_str(), Ms( g.cpu[j].second ) );
            putchar( '\n' );
        }
    }
    printf( "\nNot in the trace: %zu GPU zones without times, %zu kinds of untimed work\n", untimedZones, untimed.size() );
    for( size_t i = 0; i < un; i++ ) printf( "%zu x %s\n", untimed[i].second, untimed[i].first.c_str() );
}

// The memory and transfer reports. The engine sends the mem.* and decode.tokens
// messages, the mem.* plots and the "bytes=N" texts that they read.

// Groups the GPU idle gaps of the busiest lane by the CPU zone of the submitting
// thread with the most self time in the gap. This shows what the host does while
// the GPU waits.
void Idle( Reader& r, const Options& o )
{
    const Records records = ReadRecords( r.worker );
    std::vector<Context> ctx( r.worker.GetGpuData().size() );
    std::vector<std::vector<Parent>> parents( ctx.size() );
    r.Walk( [&]( const Zone& z ) {
        if( !z.gpu || z.rawStart < 0 || z.rawEnd < z.rawStart || z.pieces.empty() ) return;
        if( z.depth == 0 ) parents[z.context].push_back( { z.rawStart, z.rawEnd, z.emitted, z.duration, z.tid, z.kids } );
        auto& c = ctx[z.context];
        c.first = std::min( c.first, z.start );
        c.last = std::max( c.last, z.pieces.back().second );
        c.occupied.insert( c.occupied.end(), z.pieces.begin(), z.pieces.end() );
    } );
    for( size_t i = 0; i < ctx.size(); i++ )
    {
        auto& c = ctx[i];
        c.occupied = Merge( std::move( c.occupied ) );
        const auto& lane = r.contexts[i];
        const auto buffers = records.buffers.find( lane );
        const auto batches = records.batches.find( lane );
        std::stable_sort( parents[i].begin(), parents[i].end(), []( auto& a, auto& b ) { return a.emitted < b.emitted; } );
        size_t k = 0;
        if( buffers != records.buffers.end() ) for( auto& rec : buffers->second )
        {
            if( !rec.parent ) continue;
            if( k < parents[i].size() )
            {
                parents[i][k].record = &rec;
                if( batches != records.batches.end() )
                {
                    const auto at = batches->second.find( rec.batch );
                    if( at != batches->second.end() ) parents[i][k].batch = &at->second;
                }
            }
            k++;
        }
        c.parents = std::move( parents[i] );
    }

    struct Row
    {
        std::vector<int64_t> durations;
        int64_t total = 0;
    };
    std::map<std::string, Row> rows;
    size_t lane = 0;
    for( size_t i = 1; i < ctx.size(); i++ )
    {
        if( Total( ctx[i].occupied ) > Total( ctx[lane].occupied ) ) lane = i;
    }
    double wall = 0;
    {
        std::vector<Gap> gaps;
        if( !ctx.empty() ) Gaps( ctx[lane], lane, r.windows, gaps );
        for( auto& g : gaps )
        {
            std::map<std::string, int64_t> names;
            for( auto& td : r.worker.GetThreadData() )
            {
                if( td->id == g.tid ) r.Overlap( td->timeline, g.start, g.start + g.duration, names );
            }
            std::string cause = "(no CPU zone)";
            int64_t best = 0;
            for( auto& [name, ns] : names )
            {
                if( ns > best ) { best = ns; cause = name; }
            }
            auto& row = rows[cause];
            row.durations.push_back( g.duration );
            row.total += g.duration;
        }
    }
    const int64_t span = !r.windows.empty() ? Total( r.windows ) : !ctx.empty() ? ctx[lane].last - ctx[lane].first : 0;
    wall = Ms( span );
    struct Stat
    {
        const std::string* name;
        Row* row;
        int64_t p50, p95, max;
    };
    std::vector<Stat> stats;
    for( auto& [name, row] : rows )
    {
        std::sort( row.durations.begin(), row.durations.end() );
        stats.push_back( { &name, &row, Rank( row.durations, 50 ), Rank( row.durations, 95 ), row.durations.back() } );
    }
    std::stable_sort( stats.begin(), stats.end(), []( const Stat& a, const Stat& b ) { return a.row->total > b.row->total; } );
    const size_t top = o.top ? o.top : o.json ? SIZE_MAX : 12;
    if( stats.size() > top ) stats.resize( top );
    if( o.json )
    {
        printf( "{\"wall_ms\":%.6f,\"gaps\":[", wall );
        for( size_t i = 0; i < stats.size(); i++ )
        {
            const auto& s = stats[i];
            printf( "%s{\"cause\":%s,\"count\":%zu,\"total_ms\":%.6f,\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"max_ms\":%.6f}",
                i ? "," : "", Json( *s.name ).c_str(), s.row->durations.size(), Ms( s.row->total ), Ms( s.p50 ), Ms( s.p95 ), Ms( s.max ) );
        }
        puts( "]}" );
    }
    else
    {
        printf( "GPU idle gaps by CPU zone (%.3f ms of wall)\ncause\tcount\ttotal_ms\tp50_ms\tp95_ms\tmax_ms\n", wall );
        for( auto& s : stats )
        {
            printf( "%s\t%zu\t%.3f\t%.3f\t%.3f\t%.3f\n", s.name->c_str(), s.row->durations.size(), Ms( s.row->total ), Ms( s.p50 ), Ms( s.p95 ), Ms( s.max ) );
        }
    }
    Warn( r.worker, r.openZones );
}

struct Message
{
    int64_t time;
    std::string text;
};

std::vector<Message> Messages( tracy::Worker& worker, const std::string& kind )
{
    std::vector<Message> r;
    for( auto& m : worker.GetMessages() )
    {
        std::string text = Clean( worker.GetString( m->ref ) );
        if( text.compare( 0, kind.size() + 1, kind + " " ) == 0 ) r.push_back( { m->time, std::move( text ) } );
    }
    return r;
}

bool InPrefill( const std::string& name ) { return name == "bench.prefill" || name == "serve.prefill" || PrefillWindow( name ); }
bool InDecode( const std::string& name ) { return name == "bench.decode" || name == "serve.decode_token"; }

struct Allocation
{
    std::string pool, zone;
    int64_t size, start, end; // end -1: not freed
    uint64_t tid;
    int64_t zoneTime = INT64_MAX;
};

struct MemoryPool
{
    int64_t before = 0, peak = 0, peakAt = 0, final = 0, allocs = 0, frees = 0;
    int64_t atUse = 0, useSum = 0, useAt = -1; // at the largest sum of mem.use
    std::map<std::string, int64_t> use;
    std::vector<std::pair<int64_t, int64_t>> sizes; // time, size from then on
    int64_t At( int64_t time ) const
    {
        auto it = std::upper_bound( sizes.begin(), sizes.end(), std::make_pair( time, INT64_MAX ) );
        return it == sizes.begin() ? before : ( it - 1 )->second;
    }
};

struct Phase
{
    const char* name;
    Intervals windows;
    double ms = 0, rssEnd = 0, rssPeak = 0, major = 0, minor = 0;
};


void Memory( Reader& r, const Options& o )
{
    auto& worker = r.worker;
    std::map<std::string, MemoryPool> pools;
    std::vector<Allocation> allocations;
    for( auto& [name, data] : worker.GetMemNameMap() )
    {
        if( name == 0 ) continue;
        const std::string pool = Clean( worker.GetString( name ) );
        for( auto& ev : data->data )
        {
            allocations.push_back( { pool, "-", int64_t( ev.Size() ), ev.TimeAlloc(), ev.TimeFree(), worker.DecompressThread( ev.ThreadAlloc() ) } );
        }
    }
    for( auto& m : Messages( worker, "mem.before" ) ) pools[Field( m.text, "pool" )].before = atoll( Field( m.text, "bytes" ).c_str() );
    std::map<std::string, std::vector<std::pair<int64_t, int64_t>>> changes;
    for( auto& a : allocations )
    {
        auto& p = pools[a.pool];
        p.allocs++;
        changes[a.pool].emplace_back( a.start, a.size );
        if( a.end >= 0 )
        {
            p.frees++;
            changes[a.pool].emplace_back( a.end, -a.size );
        }
    }
    for( auto& [name, p] : pools )
    {
        auto& list = changes[name];
        // At one time, frees go first.
        std::sort( list.begin(), list.end() );
        p.peak = p.final = p.before;
        for( auto& [time, delta] : list )
        {
            p.final += delta;
            p.sizes.emplace_back( time, p.final );
            if( p.final > p.peak ) { p.peak = p.final; p.peakAt = time; }
        }
    }

    // One sample of the engine sends its mem.use messages together.
    const auto uses = Messages( worker, "mem.use" );
    std::map<std::string, std::map<std::string, int64_t>> state;
    for( size_t i = 0; i < uses.size(); i++ )
    {
        state[Field( uses[i].text, "pool" )][Field( uses[i].text, "what" )] = atoll( Field( uses[i].text, "bytes" ).c_str() );
        if( i + 1 < uses.size() && uses[i + 1].time - uses[i].time < 100000 ) continue;
        for( auto& [name, what] : state )
        {
            auto& p = pools[name];
            int64_t sum = 0;
            for( auto& [_, bytes] : what ) sum += bytes;
            if( p.useAt >= 0 && sum <= p.useSum ) continue;
            p.useSum = sum;
            p.useAt = uses[i].time;
            p.atUse = p.At( uses[i].time );
            p.use = what;
        }
    }

    const size_t top = std::min( o.top ? o.top : 10, allocations.size() );
    std::partial_sort( allocations.begin(), allocations.begin() + top, allocations.end(), []( auto& a, auto& b ) { return a.size != b.size ? a.size > b.size : a.start < b.start; } );
    allocations.resize( top );
    Phase phases[3] = { { "before_first_prefill", {} }, { "prefill", {} }, { "decode", {} } };
    r.Walk( [&]( const Zone& z ) {
        if( z.gpu ) return;
        if( InPrefill( z.name ) ) phases[1].windows.emplace_back( z.rawStart, z.rawEnd );
        if( InDecode( z.name ) ) phases[2].windows.emplace_back( z.rawStart, z.rawEnd );
        // The innermost zone of the thread at the time of the allocation.
        for( auto& a : allocations )
        {
            if( z.tid == a.tid && z.rawStart <= a.start && a.start < z.rawEnd && z.rawEnd - z.rawStart < a.zoneTime )
            {
                a.zone = z.name;
                a.zoneTime = z.rawEnd - z.rawStart;
            }
        }
    } );
    std::map<std::string, std::vector<std::pair<int64_t, double>>> plots;
    Plots( worker, [&]( const std::string& name, int64_t time, double value ) {
        if( name.compare( 0, 4, "mem." ) == 0 ) plots[name].emplace_back( time, value );
    } );
    // A plot has a sample only when the value changes. The sample at the start of
    // a zone comes a moment after the start.
    auto at = [&]( const char* name, int64_t time ) {
        double value = 0;
        for( auto& [t, v] : plots[name] )
        {
            if( t > time ) break;
            value = v;
        }
        return value;
    };
    double card = 0;
    for( auto& [_, v] : plots["mem.vram_card_bytes"] ) card = std::max( card, v );
    for( auto& p : phases ) p.windows = Merge( std::move( p.windows ) );
    if( !phases[1].windows.empty() ) phases[0].windows = { { 0, phases[1].windows.front().first } };
    for( auto& p : phases )
    {
        for( auto& [s, e] : p.windows )
        {
            const bool load = &p == &phases[0];
            const int64_t from = load ? 0 : s + 100000;
            p.ms += Ms( e - s );
            p.major += at( "mem.page_faults_major", e + ( load ? 100000 : 0 ) ) - ( load ? 0 : at( "mem.page_faults_major", from ) );
            p.minor += at( "mem.page_faults_minor", e + ( load ? 100000 : 0 ) ) - ( load ? 0 : at( "mem.page_faults_minor", from ) );
            p.rssEnd = at( "mem.rss_bytes", e + ( load ? 100000 : 0 ) );
            p.rssPeak = std::max( p.rssPeak, p.rssEnd );
            for( auto& [t, v] : plots["mem.rss_bytes"] ) if( t >= s && t < e ) p.rssPeak = std::max( p.rssPeak, v );
        }
    }

    if( o.json )
    {
        printf( "{\"pools\":[" );
        size_t n = 0;
        for( auto& [name, p] : pools )
        {
            printf( "%s{\"name\":%s,\"peak_bytes\":%" PRId64 ",\"final_bytes\":%" PRId64 ",\"before_connection_bytes\":%" PRId64 ",\"allocs\":%" PRId64 ",\"frees\":%" PRId64 ",\"at_use_bytes\":%" PRId64 ",\"unnamed_bytes\":%" PRId64 ",\"use\":{",
                n++ ? "," : "", Json( name ).c_str(), p.peak, p.final, p.before, p.allocs, p.frees, p.atUse, p.atUse - p.useSum );
            size_t u = 0;
            for( auto& [what, bytes] : p.use ) printf( "%s%s:%" PRId64, u++ ? "," : "", Json( what ).c_str(), bytes );
            printf( "}}" );
        }
        printf( "],\"card_peak_bytes\":%.0f,\"largest\":[", card );
        for( size_t i = 0; i < allocations.size(); i++ )
        {
            auto& a = allocations[i];
            printf( "%s{\"pool\":%s,\"bytes\":%" PRId64 ",\"at_ms\":%.3f,\"freed_ms\":%.3f,\"zone\":%s}", i ? "," : "", Json( a.pool ).c_str(), a.size, Ms( a.start ), a.end < 0 ? -1 : Ms( a.end ), Json( a.zone ).c_str() );
        }
        printf( "],\"phases\":[" );
        n = 0;
        for( auto& p : phases )
        {
            if( p.windows.empty() ) continue;
            printf( "%s{\"name\":\"%s\",\"ms\":%.3f,\"rss_end_bytes\":%.0f,\"rss_peak_bytes\":%.0f,\"major_faults\":%.0f,\"minor_faults\":%.0f}", n++ ? "," : "", p.name, p.ms, p.rssEnd, p.rssPeak, p.major, p.minor );
        }
        printf( "]}\n" );
        return;
    }
    if( pools.empty() ) puts( "The trace has no memory event (no Vulkan allocation, or an older build)." );
    else puts( "pool\tpeak_MiB\tat_ms\tfinal_MiB\tbefore_connection_MiB\tallocs\tfrees" );
    for( auto& [name, p] : pools ) printf( "%s\t%.2f\t%.1f\t%.2f\t%.2f\t%" PRId64 "\t%" PRId64 "\n", name.c_str(), MiB( p.peak ), Ms( p.peakAt ), MiB( p.final ), MiB( p.before ), p.allocs, p.frees );
    if( card > 0 ) printf( "Card (all processes), largest sample: %.2f MiB\n", MiB( card ) );
    if( double evicted = 0; !plots["mem.vram_evicted_bytes"].empty() )
    {
        for( auto& [_, v] : plots["mem.vram_evicted_bytes"] ) evicted = std::max( evicted, v );
        printf( "VRAM of the process that the kernel moved to system memory, largest sample: %.2f MiB\n", MiB( evicted ) );
    }
    for( auto& m : Messages( worker, "expert.cache" ) ) printf( "%s\n", m.text.c_str() );
    puts( "\nUse by purpose, at the largest sum of mem.use (share: of the pool at that time)\npool\tuse\tMiB\tshare%" );
    for( auto& [name, p] : pools )
    {
        std::vector<std::pair<std::string, int64_t>> rows( p.use.begin(), p.use.end() );
        std::stable_sort( rows.begin(), rows.end(), []( auto& a, auto& b ) { return a.second > b.second; } );
        rows.emplace_back( "(no name)", p.atUse - p.useSum );
        for( auto& [what, bytes] : rows )
        {
            if( bytes == 0 && what != "(no name)" ) continue;
            printf( "%s\t%s\t%.2f\t%.1f\n", name.c_str(), what.c_str(), MiB( bytes ), p.atUse ? 100.0 * bytes / p.atUse : 0 );
        }
        if( p.useAt >= 0 ) printf( "%s\ttotal at %.1f ms\t%.2f\t100.0\n", name.c_str(), Ms( p.useAt ), MiB( p.atUse ) );
    }
    puts( "\nLargest allocations (freed_ms -1: not freed; zone: of the CPU)\nMiB\tpool\tat_ms\tfreed_ms\tzone" );
    for( auto& a : allocations ) printf( "%.2f\t%s\t%.1f\t%.1f\t%s\n", MiB( a.size ), a.pool.c_str(), Ms( a.start ), a.end < 0 ? -1 : Ms( a.end ), a.zone.c_str() );
    puts( "\nProcess (page faults in the phase; before_first_prefill holds the load and the warm-up)\nphase\tms\trss_end_MiB\trss_peak_MiB\tmajor_faults\tminor_faults" );
    for( auto& p : phases )
    {
        if( !p.windows.empty() ) printf( "%s\t%.1f\t%.1f\t%.1f\t%.0f\t%.0f\n", p.name, p.ms, MiB( p.rssEnd ), MiB( p.rssPeak ), p.major, p.minor );
    }
}

// The direction of a GPU copy comes from its name.
const char* CopyDirection( const std::string& name )
{
    if( name == "fill" ) return "GPU fill";
    if( EndsWith( name, "upload" ) || name == "copy.patch" || name == "update" ) return "host->GPU";
    if( EndsWith( name, "readback" ) || name == "copy.logits" || name == "copy.readout" || name == "copy.hidden" ) return "GPU->host";
    if( name == "copy" ) return "unknown";
    return "GPU->GPU";
}

struct Flow
{
    bool gpu;
    Intervals pieces;
    int64_t bytes, time;
    bool decode = false;
};

struct FlowStat
{
    int64_t count = 0, bytes = 0, time = 0, overlap = 0, decodeBytes = 0;
};

struct TierMove
{
    std::string move, purpose, mechanism, label;
    int64_t bytes = 0, qd = 1, hit = -1, cpuNs = 0, faults = 0, duration = 0;
    int64_t rep = 0; // tier-bench repetition, -1 when the trace has no rep
};

struct TierStat
{
    int64_t count = 0, bytes = 0, time = 0, qdSum = 0, qdMax = 0, waits = 0, hits = 0, misses = 0, cpuNs = 0, faults = 0;
    std::vector<int64_t> latency;
    std::map<int64_t, std::vector<int64_t>> bySize;
};

// A size class is the byte count rounded to a power-of-two ceiling, for
// example 72 B, 4 KiB, 1 MiB, 64 MiB. Transfers of different sizes do not
// share a latency sample.
std::string SizeClass( int64_t bytes )
{
    if( bytes <= 0 ) return "0 B";
    int64_t unit = 1;
    const char* suffix = " B";
    if( bytes >= 1 << 20 ) { unit = 1 << 20; suffix = " MiB"; }
    else if( bytes >= 1 << 10 ) { unit = 1 << 10; suffix = " KiB"; }
    int64_t rounded = unit;
    while( rounded < bytes ) rounded <<= 1;
    char b[48];
    snprintf( b, sizeof( b ), "%" PRId64 "%s", rounded / unit, suffix );
    return b;
}

// The mechanism is a system call request only when its zone covers the call
// and not the transfer. MADV_WILLNEED returns when the request is queued, so
// its duration is the system call and not a speed.
bool RequestOnly( const std::string& mechanism )
{
    return mechanism == "madvise" || mechanism == "madvise_request";
}

struct DiskFile
{
    std::string label, path;
    int64_t bytes = 0, allocated = 0;
};

using TierKey = std::tuple<std::string, std::string, std::string, std::string, std::string>;

void Transfers( Reader& r, const Options& o )
{
    std::map<std::pair<std::string, std::string>, std::vector<Flow>> flows; // direction, purpose
    std::vector<TierMove> tierMoves;
    std::vector<std::pair<TierKey, int64_t>> tierWaits;
    std::vector<DiskFile> diskFiles;
    Intervals compute, decode;
    size_t decodeZones = 0, noBytes = 0;
    r.Walk( [&]( const Zone& z ) {
        if( z.pieces.empty() ) return;
        if( !z.gpu )
        {
            if( z.name == "tier.move" )
            {
                const auto& t = z.text;
                TierMove m;
                m.move = Field( " " + t, "move" );
                m.purpose = Field( " " + t, "purpose" );
                m.mechanism = Field( " " + t, "mechanism" );
                m.label = Field( " " + t, "label" );
                m.bytes = atoll( Field( " " + t, "bytes" ).c_str() );
                const auto qd = Field( " " + t, "qd" );
                m.qd = qd.empty() ? 1 : atoll( qd.c_str() );
                const auto hit = Field( " " + t, "hit" );
                m.hit = hit.empty() ? -1 : atoll( hit.c_str() );
                m.cpuNs = atoll( Field( " " + t, "cpu_ns" ).c_str() );
                m.faults = atoll( Field( " " + t, "faults" ).c_str() );
                const auto rep = Field( " " + t, "rep" );
                m.rep = rep.empty() ? -1 : atoll( rep.c_str() );
                m.duration = z.duration;
                tierMoves.push_back( std::move( m ) );
                return;
            }
            if( z.name == "tier.wait" )
            {
                const auto& t = z.text;
                TierKey key { Field( " " + t, "move" ), Field( " " + t, "purpose" ), Field( " " + t, "mechanism" ), Field( " " + t, "label" ), "" };
                tierWaits.emplace_back( std::move( key ), z.duration );
                return;
            }
            if( InDecode( z.name ) )
            {
                decode.insert( decode.end(), z.pieces.begin(), z.pieces.end() );
                if( z.name == "serve.decode_token" ) decodeZones++;
            }
            const auto bytes = Field( " " + z.text, "bytes" );
            if( bytes.empty() ) return;
            const char* direction = z.name.compare( 0, 5, "load." ) == 0 || z.name == "io.expert_read" || z.name == "io.ple_read" || z.name == "io.kv_read" ? "file->host"
                : z.name == "io.kv_write" ? "host->file"
                : z.name == "io.cold_expert" ? "file or RAM->host" : "host->host";
            flows[{ direction, z.name }].push_back( { false, z.pieces, atoll( bytes.c_str() ), z.duration } );
            return;
        }
        // A depth-0 GPU zone is a command buffer.
        if( z.depth == 0 ) return;
        if( z.name.compare( 0, 4, "copy" ) == 0 || z.name == "fill" || z.name == "update" )
        {
            const auto bytes = Field( z.file, "bytes" );
            if( bytes.empty() ) noBytes++;
            flows[{ CopyDirection( z.name ), z.name }].push_back( { true, z.pieces, atoll( bytes.c_str() ), z.duration } );
        }
        else if( z.leaf ) compute.insert( compute.end(), z.pieces.begin(), z.pieces.end() );
    } );
    for( auto& m : Messages( r.worker, "tier.disk" ) )
    {
        DiskFile f;
        f.label = Field( m.text, "label" );
        f.path = Field( m.text, "path" );
        f.bytes = atoll( Field( m.text, "bytes" ).c_str() );
        f.allocated = atoll( Field( m.text, "allocated" ).c_str() );
        diskFiles.push_back( std::move( f ) );
    }
    std::map<TierKey, TierStat> tiers;
    for( auto& m : tierMoves )
    {
        const char* outcome = m.hit == 1 ? "hit" : m.hit == 0 ? "miss" : "";
        auto& s = tiers[TierKey { m.move, m.purpose, m.mechanism, m.label, outcome }];
        s.count += 1;
        s.bytes += m.bytes;
        s.time += m.duration;
        s.latency.push_back( m.duration );
        s.bySize[m.bytes].push_back( m.duration );
        s.qdSum += m.qd;
        s.qdMax = std::max( s.qdMax, m.qd );
        s.cpuNs += m.cpuNs;
        s.faults += m.faults;
        if( m.hit == 1 ) s.hits += 1;
        else if( m.hit == 0 ) s.misses += 1;
    }
    for( auto& [key, duration] : tierWaits )
    {
        auto [move, purpose, mechanism, label, outcome] = key;
        for( auto& [groupKey, s] : tiers )
        {
            auto [gm, gp, gmech, glabel, goutcome] = groupKey;
            if( gm != move || gp != purpose ) continue;
            if( !mechanism.empty() && mechanism != gmech ) continue;
            if( !label.empty() && label != glabel ) continue;
            s.waits += duration;
        }
    }
    compute = Merge( std::move( compute ) );
    decode = Merge( std::move( decode ) );
    int64_t tokens = 0;
    for( auto& m : Messages( r.worker, "decode.tokens" ) )
    {
        if( !Clip( decode, m.time, m.time ).empty() && !decode.empty() ) tokens += atoll( Field( m.text, "n" ).c_str() );
    }
    if( tokens == 0 ) tokens = decodeZones;

    int64_t readTotal = 0, copyTotal = 0, readDecode = 0, copyDecode = 0;
    Plots( r.worker, [&]( const std::string& name, int64_t time, double value ) {
        if( name != "io.read_bytes" && name != "host.copy_bytes" ) return;
        const bool inside = !decode.empty() && !Clip( decode, time, time ).empty();
        if( name == "io.read_bytes" )
        {
            readTotal += int64_t( value );
            if( inside ) readDecode += int64_t( value );
        }
        else
        {
            copyTotal += int64_t( value );
            if( inside ) copyDecode += int64_t( value );
        }
    } );

    std::vector<std::pair<std::pair<std::string, std::string>, FlowStat>> rows;
    for( auto& [key, list] : flows )
    {
        FlowStat s;
        for( auto& f : list )
        {
            s.count++;
            s.bytes += f.bytes;
            s.time += f.time;
            for( auto& [from, to] : f.pieces ) s.overlap += Covered( compute, from, to );
            if( !decode.empty() && !Clip( decode, f.pieces.front().first, f.pieces.front().first ).empty() ) s.decodeBytes += f.bytes;
        }
        rows.emplace_back( key, s );
    }
    // The time with no compute work can delay the run.
    std::stable_sort( rows.begin(), rows.end(), []( auto& a, auto& b ) { return a.second.time - a.second.overlap > b.second.time - b.second.overlap; } );
    // A load zone maps its file and does not read it, thus it has no rate.
    auto rate = []( const std::string& purpose, const FlowStat& s ) { return purpose.compare( 0, 5, "load." ) == 0 || !s.time ? 0.0 : double( s.bytes ) / s.time; };
    if( o.json )
    {
        printf( "{\"decode_tokens\":%" PRId64 ",\"gpu_copies_without_bytes\":%zu,\"io_read_bytes\":%" PRId64 ",\"host_copy_bytes\":%" PRId64
                ",\"io_read_bytes_per_token\":%.0f,\"host_copy_bytes_per_token\":%.0f,\"transfers\":[",
            tokens, noBytes, readTotal, copyTotal, tokens ? double( readDecode ) / tokens : 0, tokens ? double( copyDecode ) / tokens : 0 );
        for( size_t i = 0; i < rows.size(); i++ )
        {
            auto& [key, s] = rows[i];
            printf( "%s{\"direction\":%s,\"purpose\":%s,\"count\":%" PRId64 ",\"bytes\":%" PRId64 ",\"ms\":%.6f,\"gb_s\":%.3f,\"decode_bytes_per_token\":%.0f,\"overlap_ms\":%.6f,\"alone_ms\":%.6f}",
                i ? "," : "", Json( key.first ).c_str(), Json( key.second ).c_str(), s.count, s.bytes, Ms( s.time ), rate( key.second, s ),
                tokens ? double( s.decodeBytes ) / tokens : 0, Ms( s.overlap ), Ms( s.time - s.overlap ) );
        }
        printf( "],\"tier_moves\":[" );
        bool first = true;
        for( auto& [key, s] : tiers )
        {
        auto [move, purpose, mechanism, label, outcome] = key;
            std::vector<int64_t> latency = s.latency;
            std::sort( latency.begin(), latency.end() );
            printf( "%s{\"move\":%s,\"purpose\":%s,\"mechanism\":%s,\"label\":%s,\"count\":%" PRId64 ",\"bytes\":%" PRId64
                    ",\"ms\":%.6f,\"gb_s\":%.3f,\"request_only\":%s,\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"p99_ms\":%.6f,\"max_ms\":%.6f"
                    ",\"qd_mean\":%.3f,\"qd_max\":%" PRId64 ",\"wait_ms\":%.6f,\"hits\":%" PRId64 ",\"misses\":%" PRId64
                    ",\"cpu_ms\":%.6f,\"faults\":%" PRId64 ",\"outcome\":%s,\"sizes\":[",
                first ? "" : ",", Json( move ).c_str(), Json( purpose ).c_str(), Json( mechanism ).c_str(), Json( label ).c_str(),
                s.count, s.bytes, Ms( s.time ), s.time && !RequestOnly( mechanism ) ? double( s.bytes ) / s.time : 0.0,
                RequestOnly( mechanism ) ? "true" : "false",
                Ms( Rank( latency, 50 ) ), Ms( Rank( latency, 95 ) ), Ms( Rank( latency, 99 ) ), Ms( latency.empty() ? 0 : latency.back() ),
                s.count ? double( s.qdSum ) / s.count : 0.0, s.qdMax, Ms( s.waits ), s.hits, s.misses, Ms( s.cpuNs ), s.faults,
                Json( outcome ).c_str() );
            bool sizeFirst = true;
            for( auto& [bytes, samples] : s.bySize )
            {
                auto sorted = samples;
                std::sort( sorted.begin(), sorted.end() );
                int64_t total = 0;
                for( auto v : sorted ) total += v;
                printf( "%s{\"bytes\":%" PRId64 ",\"class\":%s,\"count\":%zu,\"ms\":%.6f,\"gb_s\":%.3f,\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"max_ms\":%.6f}",
                    sizeFirst ? "" : ",", bytes, Json( SizeClass( bytes ) ).c_str(), sorted.size(), Ms( total ),
                    total && !RequestOnly( mechanism ) ? double( bytes ) * sorted.size() / total : 0.0,
                    Ms( Rank( sorted, 50 ) ), Ms( Rank( sorted, 95 ) ), Ms( sorted.empty() ? 0 : sorted.back() ) );
                sizeFirst = false;
            }
            printf( "]}" );
            first = false;
        }
        printf( "],\"disk_files\":[" );
        for( size_t i = 0; i < diskFiles.size(); i++ )
        {
            auto& f = diskFiles[i];
            printf( "%s{\"label\":%s,\"path\":%s,\"bytes\":%" PRId64 ",\"allocated\":%" PRId64 "}",
                i ? "," : "", Json( f.label ).c_str(), Json( f.path ).c_str(), f.bytes, f.allocated );
        }
        printf( "]}\n" );
        return;
    }
    printf( "Transfers by alone_ms: the time with no GPU compute work, a possible delay. overlap_ms: during compute. decode tokens: %" PRId64 "\n", tokens );
    printf( "io.read_bytes total %" PRId64 " bytes (%.2f MiB), ", readTotal, MiB( readTotal ) );
    if( tokens ) printf( "%.1f KiB/decode token\n", readDecode / 1024.0 / tokens ); else puts( "-" );
    printf( "host.copy_bytes total %" PRId64 " bytes (%.2f MiB), ", copyTotal, MiB( copyTotal ) );
    if( tokens ) printf( "%.1f KiB/decode token\n", copyDecode / 1024.0 / tokens ); else puts( "-" );
    puts( "direction\tpurpose\tcount\tMiB\tms\tGB/s\tdecode_KiB/token\toverlap_ms\talone_ms" );
    for( auto& [key, s] : rows )
    {
        printf( "%s\t%s\t%" PRId64 "\t%.2f\t%.3f\t", key.first.c_str(), key.second.c_str(), s.count, MiB( s.bytes ), Ms( s.time ) );
        if( const double v = rate( key.second, s ); v > 0 ) printf( "%.3f\t", v ); else printf( "-\t" );
        if( tokens ) printf( "%.1f\t", s.decodeBytes / 1024.0 / tokens ); else printf( "-\t" );
        printf( "%.3f\t%.3f\n", Ms( s.overlap ), Ms( s.time - s.overlap ) );
    }
    if( !tiers.empty() )
    {
        puts( "move\tpurpose\tmechanism\tlabel\tcount\tMiB\tGB/s\tms\tp50_ms\tp95_ms\tp99_ms\tmax_ms\tqd_mean\tqd_max\twait_ms\thits\tmisses\tcpu_ms\tfaults\toutcome" );
        for( auto& [key, s] : tiers )
        {
            auto [move, purpose, mechanism, label, outcome] = key;
            std::vector<int64_t> latency = s.latency;
            std::sort( latency.begin(), latency.end() );
            const bool request = RequestOnly( mechanism );
            if( request ) printf( "%s\t%s\t%s\t%s\t%" PRId64 "\t%.2f\t-\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%" PRId64 "\t%.3f\t%" PRId64 "\t%" PRId64 "\t%.3f\t%" PRId64 "\t%s\n",
                move.c_str(), purpose.c_str(), mechanism.c_str(), label.c_str(), s.count, MiB( s.bytes ),
                Ms( s.time ),
                Ms( Rank( latency, 50 ) ), Ms( Rank( latency, 95 ) ), Ms( Rank( latency, 99 ) ), Ms( latency.empty() ? 0 : latency.back() ),
                s.count ? double( s.qdSum ) / s.count : 0.0, s.qdMax, Ms( s.waits ), s.hits, s.misses, Ms( s.cpuNs ), s.faults, outcome.c_str() );
            else printf( "%s\t%s\t%s\t%s\t%" PRId64 "\t%.2f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%" PRId64 "\t%.3f\t%" PRId64 "\t%" PRId64 "\t%.3f\t%" PRId64 "\t%s\n",
                move.c_str(), purpose.c_str(), mechanism.c_str(), label.c_str(), s.count, MiB( s.bytes ),
                s.time ? double( s.bytes ) / s.time : 0.0, Ms( s.time ),
                Ms( Rank( latency, 50 ) ), Ms( Rank( latency, 95 ) ), Ms( Rank( latency, 99 ) ), Ms( latency.empty() ? 0 : latency.back() ),
                s.count ? double( s.qdSum ) / s.count : 0.0, s.qdMax, Ms( s.waits ), s.hits, s.misses, Ms( s.cpuNs ), s.faults, outcome.c_str() );
        }
        puts( "\nBy size class: each transfer size has its own latency sample; a request-only mechanism has no GB/s." );
        puts( "move\tpurpose\tmechanism\tlabel\tsize\tclass\tcount\tMiB\tGB/s\tp50_ms\tp95_ms\tmax_ms\toutcome" );
        for( auto& [key, s] : tiers )
        {
            auto [move, purpose, mechanism, label, outcome] = key;
            const bool request = RequestOnly( mechanism );
            for( auto& [bytes, samples] : s.bySize )
            {
                auto sorted = samples;
                std::sort( sorted.begin(), sorted.end() );
                int64_t total = 0;
                for( auto v : sorted ) total += v;
                printf( "%s\t%s\t%s\t%s\t%" PRId64 "\t%s\t%zu\t%.2f\t",
                    move.c_str(), purpose.c_str(), mechanism.c_str(), label.c_str(), bytes,
                    SizeClass( bytes ).c_str(), sorted.size(), MiB( double( bytes ) * sorted.size() ) );
                if( request ) printf( "-\t" ); else printf( "%.3f\t", total ? double( bytes ) * sorted.size() / total : 0.0 );
                printf( "%.3f\t%.3f\t%.3f\t%s\n",
                    Ms( Rank( sorted, 50 ) ), Ms( Rank( sorted, 95 ) ), Ms( sorted.empty() ? 0 : sorted.back() ), outcome.c_str() );
            }
        }
    }
    if( !diskFiles.empty() )
    {
        puts( "label\tpath\tMiB\tallocated_MiB" );
        for( auto& f : diskFiles )
            printf( "%s\t%s\t%.2f\t%.2f\n", f.label.c_str(), f.path.c_str(), MiB( f.bytes ), MiB( f.allocated ) );
    }
    if( noBytes ) printf( "%zu GPU copies have no size.\n", noBytes );
}

// The part of the intervals a that is not in b. Both are sorted and disjoint.
Intervals Minus( const Intervals& a, const Intervals& b );

// The parts of [s, e) that the sorted, disjoint intervals cover.
Intervals Inside( const Intervals& v, int64_t s, int64_t e )
{
    return v.empty() ? Intervals {} : Clip( v, s, e );
}

// One decode step: a plain token, a speculative round or an LFM3 chain.
struct Step
{
    int64_t start, end, tokens;
    uint64_t tid;
};

struct Decode
{
    const char* kind = "";
    std::vector<Step> steps;
    // For each thread: the parts of the gpu.wait zones, and the self time of
    // the CPU zones with the name that the time has.
    std::map<uint64_t, Intervals> waits;
    std::map<uint64_t, std::map<std::string, Intervals>> work;
    Intervals compute, load;
    std::vector<std::pair<int64_t, int64_t>> read, upload; // time, bytes

    int64_t Tokens() const
    {
        int64_t n = 0;
        for( auto& s : steps ) n += s.tokens;
        return n;
    }
    int64_t Time() const
    {
        int64_t n = 0;
        for( auto& s : steps ) n += s.end - s.start;
        return n;
    }
};

// The zones of one plain decode step, the first that the trace has wins.
const char* const STEP_ZONES[] = { "serve.decode_token", "qwen4.vk_token", "inkling2.step", "lfm3.step", "qwen4.token", "lfm3.forward" };

// Zones that hold a whole step. Their own time has no name.
bool Container( const std::string& name )
{
    for( const char* zone : STEP_ZONES ) if( name == zone ) return true;
    return Window( name ) || name == "bench.decode" || name == "serve.run" || name == "lfm3.chain" || name == "qwen4.spec_round" || name == "lfm3.spec_round";
}

// The decode steps in --within, else in bench.decode, else in the whole trace.
// In a window, a step lasts to the start of the next step, thus the steps of a
// window add up to its wall time.
Decode ReadDecode( Reader& r )
{
    Decode d;
    Intervals windows = std::move( r.windows ), bench;
    r.windows.clear();
    std::map<std::string, std::vector<Step>> zones;
    std::vector<std::string> names; // the name that the time of each open zone has
    r.Walk( [&]( const Zone& z ) {
        if( z.pieces.empty() ) return;
        if( z.gpu )
        {
            if( z.depth == 0 || !z.leaf || Skipped( z ) ) return;
            const bool copy = z.name.compare( 0, 4, "copy" ) == 0;
            if( !copy && z.name != "fill" && z.name != "update" ) d.compute.emplace_back( z.rawStart, z.rawEnd );
            else if( copy && EndsWith( z.name, "upload" ) )
            {
                d.load.emplace_back( z.rawStart, z.rawEnd );
                d.upload.emplace_back( z.rawStart, atoll( Field( z.file, "bytes" ).c_str() ) );
            }
            return;
        }
        std::string name = z.depth > 0 ? names[z.depth - 1] : "";
        if( name.empty() ? !Container( z.name ) && z.name != "gpu.wait" : !Container( z.name ) && z.name != "gpu.wait" && z.name.compare( 0, 5, "pool." ) != 0 ) name = z.name;
        names.resize( z.depth );
        names.push_back( name );
        if( z.name == "gpu.wait" ) d.waits[z.tid].emplace_back( z.rawStart, z.rawEnd );
        else if( !name.empty() )
        {
            auto& list = d.work[z.tid][name];
            for( auto& part : Minus( { { z.rawStart, z.rawEnd } }, z.children ) ) list.push_back( part );
        }
        if( z.name == "io.expert_read" || z.name == "io.cold_expert" )
        {
            d.load.emplace_back( z.rawStart, z.rawEnd );
            d.read.emplace_back( z.rawStart, atoll( Field( " " + z.text, "bytes" ).c_str() ) );
        }
        if( z.name == "bench.decode" ) bench.emplace_back( z.rawStart, z.rawEnd );
        else if( Container( z.name ) ) zones[z.name].push_back( { z.rawStart, z.rawEnd, 1, z.tid } );
    } );
    d.compute = Merge( std::move( d.compute ) );
    d.load = Merge( std::move( d.load ) );
    for( auto& [_, v] : d.waits ) v = Merge( std::move( v ) );
    for( auto& [_, list] : d.work ) for( auto& [__, v] : list ) v = Merge( std::move( v ) );
    if( windows.empty() ) windows = Merge( std::move( bench ) );
    r.windows = windows;

    for( auto& row : ReadSpec( r ) ) d.steps.push_back( { row.start, row.end, row.emitted, row.tid } );
    if( !d.steps.empty() ) d.kind = "speculative round";
    else if( !zones["lfm3.chain"].empty() )
    {
        // A chain zone holds several submissions. One ends with the wait that
        // follows its message.
        d.kind = "LFM3 chain";
        for( auto& m : r.worker.GetMessages() )
        {
            const std::string text = Clean( r.worker.GetString( m->ref ) );
            if( text.rfind( "lfm3.chain ", 0 ) != 0 || Inside( windows, m->time, m->time + 1 ).empty() && !windows.empty() ) continue;
            const auto tid = r.worker.DecompressThread( m->thread );
            auto& waits = d.waits[tid];
            const auto at = std::partition_point( waits.begin(), waits.end(), [&]( auto& w ) { return w.second <= m->time; } );
            const int64_t end = at == waits.end() ? m->time : at->second;
            int64_t start = d.steps.empty() ? INT64_MIN : d.steps.back().end;
            for( auto& z : zones["lfm3.chain"] ) if( z.tid == tid && z.start <= m->time && m->time <= z.end ) start = std::max( start, z.start );
            d.steps.push_back( { start, end, std::max<int64_t>( 1, atoll( Field( text, "steps" ).c_str() ) ), tid } );
        }
    }
    else
    {
        d.kind = "plain token";
        for( const char* name : STEP_ZONES )
        {
            for( auto& z : zones[name] ) if( windows.empty() || !Inside( windows, z.start, z.start + 1 ).empty() ) d.steps.push_back( z );
            if( !d.steps.empty() ) break;
        }
    }
    std::stable_sort( d.steps.begin(), d.steps.end(), []( auto& a, auto& b ) { return a.start < b.start; } );
    for( auto& [from, to] : windows )
    {
        const auto first = std::partition_point( d.steps.begin(), d.steps.end(), [from = from]( auto& s ) { return s.end <= from; } );
        for( auto it = first; it != d.steps.end() && it->start < to; ++it )
        {
            if( it == first ) it->start = from;
            const auto next = it + 1;
            it->end = next != d.steps.end() && next->start < to ? next->start : to;
        }
    }
    return d;
}

// The time of one step in each part. The parts do not overlap.
struct StepParts
{
    Step step;
    int64_t gpu = 0, load = 0, wait = 0, other = 0; // other: no name
    std::map<std::string, int64_t> cpu;
    double misses = 0;
    int64_t read = 0, upload = 0;
    std::vector<int64_t> parts; // in the order of the printed parts
};

StepParts Divide( const Decode& d, const Step& step )
{
    StepParts p;
    p.step = step;
    const auto s = step.start, e = step.end;
    auto taken = Inside( d.compute, s, e );
    p.gpu = Total( taken );
    auto take = [&]( const Intervals& v ) {
        const auto add = Minus( Inside( v, s, e ), taken );
        const auto n = Total( add );
        taken.insert( taken.end(), add.begin(), add.end() );
        taken = Merge( std::move( taken ) );
        return n;
    };
    p.load = take( d.load );
    if( const auto at = d.waits.find( step.tid ); at != d.waits.end() ) p.wait = take( at->second );
    const auto rest = Minus( { { s, e } }, taken );
    p.other = Total( rest );
    if( const auto at = d.work.find( step.tid ); at != d.work.end() ) for( auto& [name, list] : at->second )
    {
        int64_t n = 0;
        for( auto& [from, to] : rest ) n += Covered( list, from, to );
        if( n ) p.cpu[name] = n;
        p.other -= n;
    }
    return p;
}

void Latency( Reader& r, const Options& o )
{
    const Decode d = ReadDecode( r );
    if( d.steps.empty() )
    {
        fprintf( stderr, "tracy-report: no decode step in the trace\n" );
        return;
    }
    std::vector<StepParts> steps;
    std::map<std::string, int64_t> cpu;
    for( auto& s : d.steps )
    {
        steps.push_back( Divide( d, s ) );
        for( auto& [name, ns] : steps.back().cpu ) cpu[name] += ns;
    }
    bool misses = false;
    auto sumIn = [&]( const std::vector<std::pair<int64_t, int64_t>>& v, const Step& s ) {
        int64_t n = 0;
        for( auto& [time, bytes] : v ) if( time >= s.start && time < s.end ) n += bytes;
        return n;
    };
    for( auto& p : steps )
    {
        p.read = sumIn( d.read, p.step );
        p.upload = sumIn( d.upload, p.step );
    }
    Plots( r.worker, [&]( const std::string& name, int64_t time, double value ) {
        if( name != "moe.misses" ) return;
        misses = true;
        for( auto& p : steps ) if( time >= p.step.start && time < p.step.end ) p.misses += value;
    } );
    // The largest CPU names get a part, the others are one part.
    std::vector<std::pair<int64_t, std::string>> names;
    for( auto& [name, ns] : cpu ) names.emplace_back( -ns, name );
    std::sort( names.begin(), names.end() );
    constexpr size_t MaxNames = 8;
    std::vector<std::string> parts { "gpu_busy", "expert_load", "gpu_wait" };
    for( size_t i = 0; i < std::min( names.size(), MaxNames ); i++ ) parts.push_back( "cpu:" + names[i].second );
    if( names.size() > MaxNames ) parts.push_back( "cpu:other" );
    parts.push_back( "no_name" );
    for( auto& p : steps )
    {
        p.parts = { p.gpu, p.load, p.wait };
        int64_t named = 0;
        for( size_t i = 0; i < std::min( names.size(), MaxNames ); i++ )
        {
            const int64_t ns = p.cpu.count( names[i].second ) ? p.cpu[names[i].second] : 0;
            p.parts.push_back( ns );
            named += ns;
        }
        if( names.size() > MaxNames )
        {
            int64_t all = 0;
            for( auto& [_, ns] : p.cpu ) all += ns;
            p.parts.push_back( all - named );
        }
        p.parts.push_back( p.other );
    }

    const size_t n = steps.size();
    const int64_t wall = d.Time(), tokens = d.Tokens();
    struct Row
    {
        std::string name;
        int64_t total = 0, p50 = 0, p95 = 0, p99 = 0;
    };
    std::vector<Row> rows;
    for( size_t i = 0; i <= parts.size(); i++ )
    {
        Row row { i < parts.size() ? parts[i] : "total" };
        std::vector<int64_t> v;
        for( auto& p : steps )
        {
            v.push_back( i < parts.size() ? p.parts[i] : p.step.end - p.step.start );
            row.total += v.back();
        }
        std::sort( v.begin(), v.end() );
        row.p50 = Rank( v, 50 );
        row.p95 = Rank( v, 95 );
        row.p99 = Rank( v, 99 );
        rows.push_back( row );
    }

    // The slowest 10% of the steps, and as many steps around the median.
    std::vector<size_t> order( n );
    for( size_t i = 0; i < n; i++ ) order[i] = i;
    auto time = [&]( size_t i ) { return steps[i].step.end - steps[i].step.start; };
    std::stable_sort( order.begin(), order.end(), [&]( size_t a, size_t b ) { return time( a ) < time( b ); } );
    const size_t k = ( n + 9 ) / 10;
    struct Group
    {
        double ms = 0, tokens = 0, misses = 0, read = 0, upload = 0;
        std::vector<double> parts;
    };
    auto group = [&]( size_t from ) {
        Group g;
        g.parts.resize( parts.size() );
        for( size_t j = from; j < from + k; j++ )
        {
            const auto& p = steps[order[j]];
            g.ms += Ms( time( order[j] ) ) / k;
            g.tokens += double( p.step.tokens ) / k;
            g.misses += p.misses / k;
            g.read += double( p.read ) / k;
            g.upload += double( p.upload ) / k;
            for( size_t i = 0; i < parts.size(); i++ ) g.parts[i] += Ms( p.parts[i] ) / k;
        }
        return g;
    };
    const Group median = group( ( n - k ) / 2 ), slow = group( n - k );
    const size_t top = std::min( n, o.top ? o.top : 5 );

    if( o.json )
    {
        printf( "{\"step_kind\":%s,\"steps\":%zu,\"tokens\":%" PRId64 ",\"wall_ms\":%.6f,\"ms_per_token\":%.6f,\"parts\":[", Json( d.kind ).c_str(), n, tokens, Ms( wall ), Ms( wall ) / tokens );
        for( size_t i = 0; i < parts.size(); i++ )
        {
            auto& row = rows[i];
            printf( "%s{\"name\":%s,\"total_ms\":%.6f,\"ms_per_step\":%.6f,\"ms_per_token\":%.6f,\"p50_ms\":%.6f,\"p95_ms\":%.6f,\"p99_ms\":%.6f,\"share_percent\":%.3f}", i ? "," : "",
                Json( row.name ).c_str(), Ms( row.total ), Ms( row.total ) / n, Ms( row.total ) / tokens, Ms( row.p50 ), Ms( row.p95 ), Ms( row.p99 ), wall ? 100.0 * row.total / wall : 0 );
        }
        printf( "],\"compare_steps\":%zu", k );
        for( auto& [name, g] : { std::make_pair( "median", &median ), std::make_pair( "slowest", &slow ) } )
        {
            printf( ",\"%s\":{\"ms\":%.6f,\"tokens\":%.3f,\"expert_misses\":%s,\"read_bytes\":%.0f,\"upload_bytes\":%.0f,\"parts_ms\":{", name, g->ms, g->tokens,
                misses ? std::to_string( g->misses ).c_str() : "null", g->read, g->upload );
            for( size_t i = 0; i < parts.size(); i++ ) printf( "%s%s:%.6f", i ? "," : "", Json( parts[i] ).c_str(), g->parts[i] );
            printf( "}}" );
        }
        printf( ",\"slowest_steps\":[" );
        for( size_t j = 0; j < top; j++ )
        {
            const size_t i = order[n - 1 - j];
            const auto& p = steps[i];
            printf( "%s{\"step\":%zu,\"from_ns\":%" PRId64 ",\"to_ns\":%" PRId64 ",\"ms\":%.6f,\"tokens\":%" PRId64 ",\"expert_misses\":%s,\"read_bytes\":%" PRId64 ",\"upload_bytes\":%" PRId64 ",\"parts_ms\":{",
                j ? "," : "", i, p.step.start, p.step.end, Ms( time( i ) ), p.step.tokens, misses ? std::to_string( p.misses ).c_str() : "null", p.read, p.upload );
            for( size_t q = 0; q < parts.size(); q++ ) printf( "%s%s:%.6f", q ? "," : "", Json( parts[q] ).c_str(), Ms( p.parts[q] ) );
            printf( "}}" );
        }
        printf( "]}\n" );
        Warn( r.worker, r.openZones );
        return;
    }
    printf( "Step: %s. %zu steps, %" PRId64 " tokens, %.3f ms, %.3f ms/token, %.2f tok/s\n\n", d.kind, n, tokens, Ms( wall ), Ms( wall ) / tokens, wall ? tokens * 1e9 / wall : 0 );
    puts( "part\tms/step\tms/token\tp50_ms\tp95_ms\tp99_ms\tshare%" );
    for( auto& row : rows )
        printf( "%s\t%.3f\t%.3f\t%.3f\t%.3f\t%.3f\t%.1f\n", row.name.c_str(), Ms( row.total ) / n, Ms( row.total ) / tokens, Ms( row.p50 ), Ms( row.p95 ), Ms( row.p99 ), wall ? 100.0 * row.total / wall : 0 );
    printf( "\nMean of the %zu slowest steps against the %zu median steps\n", k, k );
    puts( "part\tmedian\tslowest\tmore" );
    auto line = [&]( const char* name, double a, double b ) { printf( "%s\t%.3f\t%.3f\t%.3f\n", name, a, b, b - a ); };
    line( "ms", median.ms, slow.ms );
    for( size_t i = 0; i < parts.size(); i++ ) line( ( parts[i] + "_ms" ).c_str(), median.parts[i], slow.parts[i] );
    line( "tokens", median.tokens, slow.tokens );
    if( misses ) line( "expert_misses", median.misses, slow.misses );
    line( "read_MiB", MiB( median.read ), MiB( slow.read ) );
    line( "upload_MiB", MiB( median.upload ), MiB( slow.upload ) );
    printf( "\nThe %zu slowest steps (zones --from FROM --to TO shows one)\n", top );
    puts( "step\tfrom_ns\tto_ns\tms\ttokens\texpert_misses\tread_MiB\tupload_MiB\tlargest_parts_ms" );
    for( size_t j = 0; j < top; j++ )
    {
        const size_t i = order[n - 1 - j];
        const auto& p = steps[i];
        printf( "%zu\t%" PRId64 "\t%" PRId64 "\t%.3f\t%" PRId64 "\t%s\t%.2f\t%.2f\t", i, p.step.start, p.step.end, Ms( time( i ) ), p.step.tokens,
            misses ? std::to_string( int64_t( p.misses ) ).c_str() : "-", MiB( p.read ), MiB( p.upload ) );
        std::vector<std::pair<int64_t, size_t>> largest;
        for( size_t q = 0; q < parts.size(); q++ ) largest.emplace_back( -p.parts[q], q );
        std::sort( largest.begin(), largest.end() );
        for( size_t q = 0; q < 3 && largest[q].first < 0; q++ ) printf( "%s%s=%.3f", q ? " " : "", parts[largest[q].second].c_str(), Ms( -largest[q].first ) );
        putchar( '\n' );
    }
    Warn( r.worker, r.openZones );
}

// Compares two traces: totals, GPU kernels, CPU zones, memory, transfers and
// run identity. One trace is read at a time.
struct Snapshot
{
    int64_t wall = 0, busy = 0, uncovered = 0, idle = 0, submissions = 0, buffers = 0;
    std::map<std::string, Stat> kernels, cpu;
    bool tokensKnown = false;
    int64_t tokens = 0, tokenNs = 0;
    std::vector<std::string> incomplete;
    bool hasMemory = false;
    std::map<std::string, int64_t> memoryPeaks;
    bool hasTransfers = false;
    std::map<std::string, int64_t> transferBytes;
    int64_t transferTotal = 0;
    bool hasInfo = false, hasPrompt = false;
    std::map<std::string, std::string> info;
    std::vector<std::map<std::string, std::string>> prompts;
};

std::map<std::string, std::string> Pairs( const std::string& text )
{
    std::map<std::string, std::string> r;
    size_t pos = text.find( ' ' );
    while( pos != std::string::npos )
    {
        while( pos < text.size() && text[pos] == ' ' ) pos++;
        if( pos >= text.size() ) break;
        const size_t end = text.find( ' ', pos );
        const std::string token = text.substr( pos, end == std::string::npos ? std::string::npos : end - pos );
        const size_t eq = token.find( '=' );
        if( eq != std::string::npos ) r[token.substr( 0, eq )] = token.substr( eq + 1 );
        pos = end;
    }
    return r;
}

int ReadSnapshot( const std::string& path, const std::string& within, Snapshot& snap )
{
    try
    {
        std::unique_ptr<tracy::FileRead> file( tracy::FileRead::Open( path.c_str() ) );
        if( !file )
        {
            fprintf( stderr, "tracy-report: cannot open %s\n", path.c_str() );
            return 1;
        }
        auto worker = std::make_unique<tracy::Worker>( *file, tracy::EventType::Type( tracy::EventType::Messages | tracy::EventType::Plots | tracy::EventType::Memory ), false );
        Reader r { *worker, {}, {} };
        if( !within.empty() && !r.Within( within ) ) return 1;
        const Records records = ReadRecords( *worker );
        std::map<std::string, Stat> kernels, cpu;
        {
            Reader decode { *worker, {}, r.windows };
            const Decode d = ReadDecode( decode );
            snap.tokensKnown = !d.steps.empty();
            snap.tokens = d.Tokens();
            snap.tokenNs = d.Time();
        }
        std::vector<Context> ctx( worker->GetGpuData().size() );
        std::vector<std::vector<Parent>> parents( ctx.size() );
        std::map<std::string, int64_t> transferBytes;
        int64_t transferTotal = 0;
        bool sawTransfer = false;
        auto addTransfer = [&]( const std::string& direction, const std::string& purpose, int64_t bytes ) {
            transferBytes[direction + "/" + purpose] += bytes;
            transferTotal += bytes;
            sawTransfer = true;
        };
        r.Walk( [&]( const Zone& z ) {
            if( !z.gpu )
            {
                auto& s = cpu[z.name];
                s.name = z.name;
                s.Add( z.duration );
                const auto bytes = Field( " " + z.text, "bytes" );
                if( !bytes.empty() )
                {
                    const char* direction = z.name.compare( 0, 5, "load." ) == 0 || z.name == "io.expert_read" || z.name == "io.ple_read" || z.name == "io.kv_read" ? "file->host"
                        : z.name == "io.kv_write" ? "host->file"
                        : z.name == "io.cold_expert" ? "file or RAM->host" : "host->host";
                    addTransfer( direction, z.name, atoll( bytes.c_str() ) );
                }
                return;
            }
            if( z.depth == 0 ) parents[z.context].push_back( { z.rawStart, z.rawEnd, z.emitted, z.duration, z.tid, z.kids } );
            if( z.rawStart < 0 || z.rawEnd < z.rawStart ) return;
            if( z.pieces.empty() ) return;
            auto& c = ctx[z.context];
            c.first = std::min( c.first, z.start );
            c.last = std::max( c.last, z.pieces.back().second );
            c.occupied.insert( c.occupied.end(), z.pieces.begin(), z.pieces.end() );
            if( z.depth > 0 && ( z.name.compare( 0, 4, "copy" ) == 0 || z.name == "fill" || z.name == "update" ) )
            {
                const auto bytes = Field( z.file, "bytes" );
                addTransfer( CopyDirection( z.name ), z.name, bytes.empty() ? 0 : atoll( bytes.c_str() ) );
            }
            if( z.depth == 0 || !z.leaf ) return;
            if( Skipped( z ) ) return;
            auto& s = kernels[z.name];
            s.name = z.name;
            s.Add( z.duration );
            for( auto& [from, to] : z.pieces ) c.leaves.push_back( { from, to, &s } );
        } );

        for( size_t i = 0; i < ctx.size(); i++ )
        {
            auto& c = ctx[i];
            const auto& lane = r.contexts[i];
            std::stable_sort( parents[i].begin(), parents[i].end(), []( auto& a, auto& b ) { return a.emitted < b.emitted; } );
            const auto batchRecords = records.batches.find( lane );
            const auto bufferRecords = records.buffers.find( lane );
            size_t k = 0;
            if( bufferRecords != records.buffers.end() ) for( auto& rec : bufferRecords->second )
            {
                if( !rec.parent ) continue;
                if( k < parents[i].size() ) parents[i][k].record = &rec;
                k++;
            }
            std::map<std::string, std::pair<int64_t, int64_t>> spans;
            for( auto& p : parents[i] )
            {
                if( p.record && batchRecords != records.batches.end() )
                {
                    const auto at = batchRecords->second.find( p.record->batch );
                    if( at != batchRecords->second.end() ) p.batch = &at->second;
                }
                if( p.start < 0 || p.end < p.start ) continue;
                if( p.record )
                {
                    auto [it, added] = spans.try_emplace( p.record->batch, p.start, p.end );
                    it->second = { std::min( it->second.first, p.start ), std::max( it->second.second, p.end ) };
                }
                if( Clip( r.windows, p.start, p.end ).empty() ) continue;
                c.buffers++;
            }
            for( auto& [id, span] : spans )
            {
                if( Clip( r.windows, span.first, span.second ).empty() ) continue;
                c.batches++;
            }
            c.occupied = Merge( std::move( c.occupied ) );
            c.occupiedTime = Total( c.occupied );
            Sweep( c );
            const int64_t windowTime = Total( r.windows );
            const int64_t wall = !r.windows.empty() ? windowTime : c.last > c.first ? c.last - c.first : 0;
            snap.wall += wall;
            snap.busy += c.busy;
            snap.uncovered += c.occupiedTime - c.busy;
            snap.idle += wall - c.occupiedTime;
            snap.submissions += c.batches;
            snap.buffers += c.buffers;
        }
        for( auto& [_, s] : kernels ) std::sort( s.durations.begin(), s.durations.end() );
        for( auto& [_, s] : cpu ) std::sort( s.durations.begin(), s.durations.end() );
        snap.kernels = std::move( kernels );
        snap.cpu = std::move( cpu );

        snap.incomplete = Incomplete( records, r.openZones );
        snap.hasTransfers = sawTransfer;
        snap.transferBytes = std::move( transferBytes );
        snap.transferTotal = transferTotal;

        std::map<std::string, MemoryPool> pools;
        std::map<std::string, std::vector<std::pair<int64_t, int64_t>>> changes;
        bool anyAlloc = false;
        for( auto& [name, data] : worker->GetMemNameMap() )
        {
            if( name == 0 ) continue;
            const std::string pool = Clean( worker->GetString( name ) );
            for( auto& ev : data->data )
            {
                anyAlloc = true;
                auto& p = pools[pool];
                p.allocs++;
                changes[pool].emplace_back( ev.TimeAlloc(), int64_t( ev.Size() ) );
                if( ev.TimeFree() >= 0 )
                {
                    p.frees++;
                    changes[pool].emplace_back( ev.TimeFree(), -int64_t( ev.Size() ) );
                }
            }
        }
        const auto befores = Messages( *worker, "mem.before" );
        for( auto& m : befores ) pools[Field( m.text, "pool" )].before = atoll( Field( m.text, "bytes" ).c_str() );
        for( auto& [name, p] : pools )
        {
            auto& list = changes[name];
            std::sort( list.begin(), list.end() );
            p.peak = p.final = p.before;
            for( auto& [time, delta] : list )
            {
                p.final += delta;
                p.sizes.emplace_back( time, p.final );
                if( p.final > p.peak ) { p.peak = p.final; p.peakAt = time; }
            }
        }
        bool anyMemPlot = false;
        double card = 0;
        Plots( *worker, [&]( const std::string& name, int64_t, double value ) {
            if( name.rfind( "mem.", 0 ) == 0 ) anyMemPlot = true;
            if( name == "mem.vram_card_bytes" ) card = std::max( card, value );
        } );
        const auto uses = Messages( *worker, "mem.use" );
        snap.hasMemory = anyAlloc || !pools.empty() || !befores.empty() || !uses.empty() || anyMemPlot;
        std::map<std::string, std::map<std::string, int64_t>> state;
        for( size_t i = 0; i < uses.size(); i++ )
        {
            const std::string pool = Field( uses[i].text, "pool" );
            const std::string what = Field( uses[i].text, "what" );
            const int64_t bytes = atoll( Field( uses[i].text, "bytes" ).c_str() );
            state[pool][what] = bytes;
            if( i + 1 < uses.size() && uses[i + 1].time - uses[i].time < 100000 ) continue;
            for( auto& [pname, values] : state )
            {
                int64_t sum = 0;
                for( auto& [w, b] : values )
                {
                    sum += b;
                    const std::string key = "use " + ( pname.empty() ? w : pname + " " + w );
                    auto [it, added] = snap.memoryPeaks.try_emplace( key, b );
                    if( !added ) it->second = std::max( it->second, b );
                }
                if( !pname.empty() && pools.count( pname ) )
                {
                    const int64_t unnamed = pools[pname].At( uses[i].time ) - sum;
                    if( unnamed > 0 )
                    {
                        const std::string key = "unnamed " + pname;
                        auto [it, added] = snap.memoryPeaks.try_emplace( key, unnamed );
                        if( !added ) it->second = std::max( it->second, unnamed );
                    }
                }
            }
        }
        for( auto& [name, p] : pools )
        {
            if( name.empty() ) continue;
            auto [it, added] = snap.memoryPeaks.try_emplace( "pool " + name, p.peak );
            if( !added ) it->second = std::max( it->second, p.peak );
        }
        if( card > 0 ) snap.memoryPeaks["card"] = int64_t( card );

        for( auto& m : worker->GetMessages() )
        {
            const std::string text = Clean( worker->GetString( m->ref ) );
            const std::string kind = text.substr( 0, text.find( ' ' ) );
            if( kind == "run.info" ) { snap.hasInfo = true; snap.info = Pairs( text ); }
            else if( kind == "run.prompt" ) { snap.hasPrompt = true; snap.prompts.push_back( Pairs( text ) ); }
        }
    }
    catch( ... )
    {
        fprintf( stderr, "tracy-report: %s is not a trace that Tracy 0.15.1 can read\n", path.c_str() );
        return 1;
    }
    return 0;
}

struct Metric
{
    std::string name;
    bool ka = true, kb = true;
    double a = 0, b = 0;
    bool integer = false;
};

double ChangePercent( double a, double b )
{
    return a != 0 ? 100.0 * ( b - a ) / a : ( b == 0 ? 0.0 : NAN );
}

struct DiffStat
{
    std::string name, mark;
    int64_t ca = 0, cb = 0;
    double ta = 0, tb = 0, ma = 0, mb = 0, p50a = 0, p95a = 0, p50b = 0, p95b = 0;
    double fromCalls = 0, fromCall = 0;
};

DiffStat MakeDiffStat( const std::string& name, const Stat* a, const Stat* b )
{
    DiffStat r;
    r.name = name;
    if( a )
    {
        r.ca = int64_t( a->durations.size() );
        r.ta = a->total;
        r.ma = r.ca ? r.ta / r.ca : 0;
        r.p50a = a->Percentile( 50 );
        r.p95a = a->Percentile( 95 );
    }
    if( b )
    {
        r.cb = int64_t( b->durations.size() );
        r.tb = b->total;
        r.mb = r.cb ? r.tb / r.cb : 0;
        r.p50b = b->Percentile( 50 );
        r.p95b = b->Percentile( 95 );
    }
    const double delta = r.tb - r.ta;
    if( !a ) r.mark = "only_after";
    else if( !b ) r.mark = "only_before";
    if( a && b )
    {
        r.fromCalls = double( r.cb - r.ca ) * ( r.ma + r.mb ) / 2.0;
        r.fromCall = double( r.ca + r.cb ) / 2.0 * ( r.mb - r.ma );
        // The spread of the calls alone would hide a real change: one name has many shapes.
        const auto error2 = []( const Stat& x, double mean ) {
            double sum = 0;
            for( auto d : x.durations ) sum += ( d - mean ) * ( d - mean );
            const double n = double( x.durations.size() );
            return n > 1 ? sum / ( n - 1 ) / n : 0.0;
        };
        const double limit = std::max( 0.03 * r.ma, 3 * std::sqrt( error2( *a, r.ma ) + error2( *b, r.mb ) ) );
        const double change = std::fabs( r.mb - r.ma );
        if( change > 0 && change < limit ) r.mark = "noise";
    }
    else
    {
        r.fromCalls = delta;
        r.fromCall = 0;
    }
    return r;
}

std::vector<DiffStat> JoinStats( const std::map<std::string, Stat>& a, const std::map<std::string, Stat>& b )
{
    std::set<std::string> names;
    for( auto& [name, _] : a ) names.insert( name );
    for( auto& [name, _] : b ) names.insert( name );
    std::vector<DiffStat> rows;
    for( auto& name : names )
    {
        const auto ia = a.find( name ), ib = b.find( name );
        rows.push_back( MakeDiffStat( name, ia == a.end() ? nullptr : &ia->second, ib == b.end() ? nullptr : &ib->second ) );
    }
    std::stable_sort( rows.begin(), rows.end(), []( auto& x, auto& y ) {
        const double dx = std::fabs( x.tb - x.ta ), dy = std::fabs( y.tb - y.ta );
        return dx != dy ? dx > dy : x.name < y.name;
    } );
    return rows;
}

struct BytesRow
{
    std::string name;
    int64_t a = 0, b = 0;
};

std::vector<BytesRow> JoinBytes( const std::map<std::string, int64_t>& a, const std::map<std::string, int64_t>& b )
{
    std::set<std::string> names;
    for( auto& [name, _] : a ) names.insert( name );
    for( auto& [name, _] : b ) names.insert( name );
    std::vector<BytesRow> rows;
    for( auto& name : names )
    {
        const auto ia = a.find( name ), ib = b.find( name );
        rows.push_back( { name, ia == a.end() ? 0 : ia->second, ib == b.end() ? 0 : ib->second } );
    }
    std::stable_sort( rows.begin(), rows.end(), []( auto& x, auto& y ) {
        const int64_t dx = std::llabs( x.b - x.a ), dy = std::llabs( y.b - y.a );
        return dx != dy ? dx > dy : x.name < y.name;
    } );
    return rows;
}

struct RunDiff
{
    std::string label, before, after;
};

int Diff( const std::string& beforePath, const std::string& afterPath, const std::string& within, const Options& o )
{
    Snapshot before, after;
    if( ReadSnapshot( beforePath, within, before ) ) return 1;
    if( ReadSnapshot( afterPath, within, after ) ) return 1;

    std::vector<std::string> warnings;
    if( !before.incomplete.empty() )
    {
        std::string line = "INCOMPLETE before:";
        for( size_t i = 0; i < before.incomplete.size(); i++ ) line += ( i ? "; " : " " ) + before.incomplete[i];
        warnings.push_back( line );
    }
    if( !after.incomplete.empty() )
    {
        std::string line = "INCOMPLETE after:";
        for( size_t i = 0; i < after.incomplete.size(); i++ ) line += ( i ? "; " : " " ) + after.incomplete[i];
        warnings.push_back( line );
    }
    if( before.tokensKnown && after.tokensKnown && before.tokens != after.tokens )
        warnings.push_back( "different number of tokens: before=" + std::to_string( before.tokens ) + " after=" + std::to_string( after.tokens ) );

    std::vector<RunDiff> runDiffs;
    if( before.hasInfo && after.hasInfo )
    {
        std::set<std::string> keys;
        for( auto& [k, _] : before.info ) keys.insert( k );
        for( auto& [k, _] : after.info ) keys.insert( k );
        for( auto& key : keys )
        {
            const auto ia = before.info.find( key ), ib = after.info.find( key );
            const std::string va = ia == before.info.end() ? "(missing)" : ia->second;
            const std::string vb = ib == after.info.end() ? "(missing)" : ib->second;
            if( va != vb ) runDiffs.push_back( { "run.info." + key, va, vb } );
        }
    }
    if( before.hasPrompt && after.hasPrompt )
    {
        if( before.prompts.size() != after.prompts.size() )
            runDiffs.push_back( { "run.prompt.count", std::to_string( before.prompts.size() ), std::to_string( after.prompts.size() ) } );
        for( size_t i = 0; i < std::min( before.prompts.size(), after.prompts.size() ); i++ )
        {
            std::set<std::string> keys;
            for( auto& [k, _] : before.prompts[i] ) keys.insert( k );
            for( auto& [k, _] : after.prompts[i] ) keys.insert( k );
            for( auto& key : keys )
            {
                const auto ia = before.prompts[i].find( key ), ib = after.prompts[i].find( key );
                const std::string va = ia == before.prompts[i].end() ? "(missing)" : ia->second;
                const std::string vb = ib == after.prompts[i].end() ? "(missing)" : ib->second;
                if( va != vb ) runDiffs.push_back( { "run.prompt[" + std::to_string( i ) + "]." + key, va, vb } );
            }
        }
    }

    const double perA = before.tokens ? double( before.tokenNs ) / before.tokens : 0;
    const double perB = after.tokens ? double( after.tokenNs ) / after.tokens : 0;
    std::vector<Metric> totals {
        { "wall_ms", true, true, Ms( before.wall ), Ms( after.wall ), false },
        { "gpu_busy_ms", true, true, Ms( before.busy ), Ms( after.busy ), false },
        { "uncovered_ms", true, true, Ms( before.uncovered ), Ms( after.uncovered ), false },
        { "idle_ms", true, true, Ms( before.idle ), Ms( after.idle ), false },
        { "submissions", true, true, double( before.submissions ), double( after.submissions ), true },
        { "tokens", before.tokensKnown, after.tokensKnown, double( before.tokens ), double( after.tokens ), true },
        { "ms_per_token", before.tokens > 0, after.tokens > 0, Ms( perA ), Ms( perB ), false },
    };

    auto allKernels = JoinStats( before.kernels, after.kernels );
    auto allCpu = JoinStats( before.cpu, after.cpu );
    std::vector<BytesRow> memoryRows, transferRows;
    const bool bothMemory = before.hasMemory && after.hasMemory;
    const bool bothTransfers = before.hasTransfers && after.hasTransfers;
    if( bothMemory ) memoryRows = JoinBytes( before.memoryPeaks, after.memoryPeaks );
    if( bothTransfers ) transferRows = JoinBytes( before.transferBytes, after.transferBytes );
    const size_t top = o.top ? o.top : o.json ? SIZE_MAX : 12;
    if( allKernels.size() > top ) allKernels.resize( top );
    if( allCpu.size() > top ) allCpu.resize( top );
    if( memoryRows.size() > top ) memoryRows.resize( top );
    if( transferRows.size() > top ) transferRows.resize( top );

    auto printInteger = []( bool known, double v ) {
        if( !known ) fputs( "null", stdout );
        else printf( "%" PRId64, int64_t( v ) );
    };
    auto printDouble = []( bool known, double v ) {
        if( !known || !std::isfinite( v ) ) fputs( "null", stdout );
        else printf( "%.6f", v );
    };
    auto printMetricJson = [&]( const Metric& m ) {
        printf( "{\"before\":" );
        ( m.integer ? printInteger( m.ka, m.a ) : printDouble( m.ka, m.a ) );
        fputs( ",\"after\":", stdout );
        ( m.integer ? printInteger( m.kb, m.b ) : printDouble( m.kb, m.b ) );
        const bool change = m.ka && m.kb;
        fputs( ",\"change\":", stdout );
        ( m.integer ? printInteger( change, m.b - m.a ) : printDouble( change, m.b - m.a ) );
        fputs( ",\"percent\":", stdout );
        const bool pct = change && ( m.a != 0 || m.b == 0 );
        printDouble( pct, pct ? ChangePercent( m.a, m.b ) : NAN );
        putchar( '}' );
    };
    auto printBytesJson = [&]( const BytesRow& r ) {
        printf( "{\"name\":%s,\"before_bytes\":%" PRId64 ",\"after_bytes\":%" PRId64 ",\"change_bytes\":%" PRId64 ",\"percent\":",
            Json( r.name ).c_str(), r.a, r.b, r.b - r.a );
        const bool pct = r.a != 0 || r.b == 0;
        printDouble( pct, pct ? ChangePercent( r.a, r.b ) : NAN );
        putchar( '}' );
    };

    if( o.json )
    {
        printf( "{\"before\":%s,\"after\":%s,\"within\":%s,\"caveat\":\"One pair of traces is not a statistical proof.\",",
            Json( beforePath ).c_str(), Json( afterPath ).c_str(), within.empty() ? "null" : Json( within ).c_str() );
        fputs( "\"warnings\":[", stdout );
        for( size_t i = 0; i < warnings.size(); i++ ) printf( "%s%s", i ? "," : "", Json( warnings[i] ).c_str() );
        fputs( "],\"incomplete\":{\"before\":[", stdout );
        for( size_t i = 0; i < before.incomplete.size(); i++ ) printf( "%s%s", i ? "," : "", Json( before.incomplete[i] ).c_str() );
        fputs( "],\"after\":[", stdout );
        for( size_t i = 0; i < after.incomplete.size(); i++ ) printf( "%s%s", i ? "," : "", Json( after.incomplete[i] ).c_str() );
        fputs( "]},\"totals\":{", stdout );
        for( size_t i = 0; i < totals.size(); i++ )
        {
            printf( "%s%s:", i ? "," : "", Json( totals[i].name ).c_str() );
            printMetricJson( totals[i] );
        }
        fputs( "},\"kernels\":[", stdout );
        auto printStatJson = [&]( const DiffStat& r ) {
            printf( "{\"name\":%s,\"calls_before\":%" PRId64 ",\"calls_after\":%" PRId64 ",\"calls_change\":%" PRId64
                ",\"total_ms_before\":%.6f,\"total_ms_after\":%.6f,\"total_ms_change\":%.6f,\"total_ms_percent\":",
                Json( r.name ).c_str(), r.ca, r.cb, r.cb - r.ca, Ms( r.ta ), Ms( r.tb ), Ms( r.tb - r.ta ) );
            const bool pct = r.ta != 0 || r.tb == 0;
            printDouble( pct, pct ? ChangePercent( r.ta, r.tb ) : NAN );
            printf( ",\"ms_call_before\":%.6f,\"ms_call_after\":%.6f,\"ms_call_change\":%.6f,\"from_calls_ms\":%.6f,\"from_call_ms\":%.6f,\"mark\":%s}",
                Ms( r.ma ), Ms( r.mb ), Ms( r.mb - r.ma ), Ms( r.fromCalls ), Ms( r.fromCall ), Json( r.mark ).c_str() );
        };
        for( size_t i = 0; i < allKernels.size(); i++ )
        {
            if( i ) putchar( ',' );
            printStatJson( allKernels[i] );
        }
        fputs( "],\"cpu\":[", stdout );
        for( size_t i = 0; i < allCpu.size(); i++ )
        {
            if( i ) putchar( ',' );
            printStatJson( allCpu[i] );
        }
        fputs( "],\"memory\":", stdout );
        if( !bothMemory ) fputs( "null", stdout );
        else
        {
            putchar( '[' );
            for( size_t i = 0; i < memoryRows.size(); i++ )
            {
                if( i ) putchar( ',' );
                printBytesJson( memoryRows[i] );
            }
            putchar( ']' );
        }
        fputs( ",\"transfers\":", stdout );
        if( !bothTransfers ) fputs( "null", stdout );
        else
        {
            fputs( "{\"total\":{\"before_bytes\":", stdout );
            printf( "%" PRId64 ",\"after_bytes\":%" PRId64 ",\"change_bytes\":%" PRId64 ",\"percent\":",
                before.transferTotal, after.transferTotal, after.transferTotal - before.transferTotal );
            const bool pct = before.transferTotal != 0 || after.transferTotal == 0;
            printDouble( pct, pct ? ChangePercent( double( before.transferTotal ), double( after.transferTotal ) ) : NAN );
            fputs( "},\"rows\":[", stdout );
            for( size_t i = 0; i < transferRows.size(); i++ )
            {
                if( i ) putchar( ',' );
                printBytesJson( transferRows[i] );
            }
            fputs( "]}", stdout );
        }
        fputs( ",\"run\":{\"info\":[", stdout );
        size_t infoN = 0;
        for( auto& d : runDiffs )
        {
            if( d.label.rfind( "run.info.", 0 ) != 0 ) continue;
            printf( "%s{\"key\":%s,\"before\":%s,\"after\":%s}", infoN++ ? "," : "", Json( d.label.substr( 9 ) ).c_str(), Json( d.before ).c_str(), Json( d.after ).c_str() );
        }
        fputs( "],\"prompt\":[", stdout );
        size_t promptN = 0;
        for( auto& d : runDiffs )
        {
            if( d.label.rfind( "run.prompt", 0 ) != 0 ) continue;
            printf( "%s{\"key\":%s,\"before\":%s,\"after\":%s}", promptN++ ? "," : "", Json( d.label ).c_str(), Json( d.before ).c_str(), Json( d.after ).c_str() );
        }
        fputs( "]}}\n", stdout );
        return 0;
    }

    puts( "One pair of traces is not a statistical proof." );
    if( !within.empty() ) printf( "Within %s.\n", within.c_str() );
    puts( "Warnings" );
    if( warnings.empty() && runDiffs.empty() ) puts( "none" );
    for( auto& w : warnings ) puts( w.c_str() );
    for( auto& d : runDiffs ) printf( "%s: %s -> %s\n", d.label.c_str(), d.before.c_str(), d.after.c_str() );
    puts( "\nTotals\nmetric\tbefore\tafter\tchange\tpercent" );
    for( auto& m : totals )
    {
        printf( "%s\t", m.name.c_str() );
        auto printCell = [&]( bool known, double v ) {
            if( !known ) fputs( "-", stdout );
            else if( m.integer ) printf( "%" PRId64, int64_t( v ) );
            else printf( "%.4f", v );
        };
        printCell( m.ka, m.a );
        putchar( '\t' );
        printCell( m.kb, m.b );
        putchar( '\t' );
        const bool change = m.ka && m.kb;
        printCell( change, m.b - m.a );
        putchar( '\t' );
        const bool pct = change && ( m.a != 0 || m.b == 0 );
        if( pct ) printf( "%.2f", ChangePercent( m.a, m.b ) );
        else fputs( "-", stdout );
        putchar( '\n' );
    }
    auto printStatText = [&]( const std::vector<DiffStat>& rows, const char* title ) {
        printf( "\n%s\nname\tcalls_before\tcalls_after\tdcalls\ttotal_ms_before\ttotal_ms_after\tdtotal_ms\tdtotal_pct\tms_call_before\tms_call_after\tdms_call\tfrom_calls_ms\tfrom_call_ms\tmark\n", title );
        for( auto& r : rows )
        {
            printf( "%s\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t%.4f\t%.4f\t%.4f\t", r.name.c_str(), r.ca, r.cb, r.cb - r.ca, Ms( r.ta ), Ms( r.tb ), Ms( r.tb - r.ta ) );
            const bool pct = r.ta != 0 || r.tb == 0;
            if( pct ) printf( "%.2f", ChangePercent( r.ta, r.tb ) ); else fputs( "-", stdout );
            printf( "\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%s\n", Ms( r.ma ), Ms( r.mb ), Ms( r.mb - r.ma ), Ms( r.fromCalls ), Ms( r.fromCall ), r.mark.c_str() );
        }
    };
    printStatText( allKernels, "GPU kernels (sorted by |change of total_ms|)" );
    printStatText( allCpu, "CPU zones (sorted by |change of total_ms|)" );
    auto printBytesText = [&]( const std::vector<BytesRow>& rows, const char* title ) {
        printf( "\n%s\nname\tbefore_bytes\tafter_bytes\tchange_bytes\tpercent\n", title );
        for( auto& r : rows )
        {
            printf( "%s\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t", r.name.c_str(), r.a, r.b, r.b - r.a );
            const bool pct = r.a != 0 || r.b == 0;
            if( pct ) printf( "%.2f\n", ChangePercent( r.a, r.b ) ); else puts( "-" );
        }
    };
    if( bothMemory ) printBytesText( memoryRows, "Memory peaks (bytes, sorted by |change|)" );
    else puts( "\nMemory: not in both traces." );
    if( bothTransfers )
    {
        printf( "\nTransfers (bytes, total %" PRId64 " -> %" PRId64 ", change %" PRId64 ")\n", before.transferTotal, after.transferTotal, after.transferTotal - before.transferTotal );
        puts( "name\tbefore_bytes\tafter_bytes\tchange_bytes\tpercent" );
        for( auto& r : transferRows )
        {
            printf( "%s\t%" PRId64 "\t%" PRId64 "\t%" PRId64 "\t", r.name.c_str(), r.a, r.b, r.b - r.a );
            const bool pct = r.a != 0 || r.b == 0;
            if( pct ) printf( "%.2f\n", ChangePercent( r.a, r.b ) ); else puts( "-" );
        }
    }
    else puts( "\nTransfers: not in both traces." );
    return 0;
}

// The time and the tokens of decode with no speculation.
struct PlainRate
{
    int64_t steps = 0, tokens = 0, ns = 0;
    std::string source, problem;
    RunRecord run;
    double PerToken() const { return tokens ? double( ns ) / tokens : 0; }
};

// Fewer plain steps than this give no verdict.
constexpr int64_t MinPlainSteps = 8;

// Reads the plain decode of a trace with no speculation: the time of bench.decode,
// else of the zones that only decode has.
PlainRate ReadPlain( const std::string& path )
{
    PlainRate p;
    p.source = path;
    std::unique_ptr<tracy::FileRead> file( tracy::FileRead::Open( path.c_str() ) );
    if( !file ) { p.problem = "cannot open " + path; return p; }
    auto worker = std::make_unique<tracy::Worker>( *file, tracy::EventType::Messages, false );
    Reader r { *worker, {}, {} };
    p.run = ReadRecords( *worker ).run;
    if( !ReadSpec( r ).empty() ) { p.problem = path + " has speculation records"; return p; }
    Intervals bench, chains, tokens, steps;
    r.Walk( [&]( const Zone& z ) {
        if( z.gpu ) return;
        if( z.name == "bench.decode" ) bench.emplace_back( z.rawStart, z.rawEnd );
        else if( z.name == "lfm3.chain" ) chains.emplace_back( z.rawStart, z.rawEnd );
        else if( z.name == "qwen4.vk_token" ) tokens.emplace_back( z.rawStart, z.rawEnd );
        else if( z.name == "inkling2.step" || z.name == "lfm3.step" ) steps.emplace_back( z.rawStart, z.rawEnd );
    } );
    if( const auto why = Incomplete( ReadRecords( *worker ), r.openZones ); !why.empty() ) fprintf( stderr, "INCOMPLETE: %s: %s\n", path.c_str(), why[0].c_str() );
    bench = Merge( std::move( bench ) );
    auto inside = [&]( int64_t t ) { return bench.empty() || !Clip( bench, t, t ).empty(); };
    if( !chains.empty() )
    {
        for( auto& m : worker->GetMessages() )
        {
            const std::string text = Clean( worker->GetString( m->ref ) );
            if( text.rfind( "lfm3.chain ", 0 ) != 0 || !inside( m->time ) ) continue;
            p.steps++;
            p.tokens += atoll( Field( text, "steps" ).c_str() );
        }
        p.ns = Total( Merge( chains ) );
    }
    else
    {
        // A prefill also has these step zones, thus they need bench.decode.
        if( tokens.empty() && !bench.empty() ) tokens = steps;
        for( auto& [s, e] : tokens ) if( inside( s ) ) p.tokens++;
        p.steps = p.tokens;
        p.ns = Total( Merge( tokens ) );
    }
    if( !bench.empty() ) p.ns = Total( bench );
    if( p.steps < MinPlainSteps ) p.problem = path + " has only " + std::to_string( p.steps ) + " plain decode steps";
    return p;
}

// The part of the intervals a that is not in b. Both are sorted and disjoint.
Intervals Minus( const Intervals& a, const Intervals& b )
{
    Intervals r;
    for( auto [s, e] : a )
    {
        if( s == e ) continue;
        for( auto& [from, to] : Clip( b.empty() ? Intervals { { s, s } } : b, s, e ) )
        {
            if( from > s ) r.emplace_back( s, from );
            s = std::max( s, to );
        }
        if( e > s ) r.emplace_back( s, e );
    }
    return r;
}

// What the depth gate expected of one draft length, from the spec.gate messages.
struct SpecChoice
{
    size_t decisions = 0, chosen = 0;
    double tokens = 0, cost = 0, last = 0, gain = 0; // sums, except last; gain: speed against no draft
};

// The choices of the gate for each kind and draft length.
std::map<std::string, std::map<int, SpecChoice>> ReadGate( const Reader& r )
{
    std::map<std::string, std::map<int, SpecChoice>> kinds;
    for( auto& m : r.worker.GetMessages() )
    {
        const std::string text = Clean( r.worker.GetString( m->ref ) );
        if( text.rfind( "spec.gate ", 0 ) != 0 || Clip( r.windows, m->time, m->time ).empty() ) continue;
        const double plain = atof( Field( text, "cost0_ns" ).c_str() );
        for( int k = 0; plain > 0; k++ )
        {
            const auto n = std::to_string( k );
            const double cost = atof( Field( text, "cost" + n + "_ns" ).c_str() ), tokens = atof( Field( text, "tokens" + n ).c_str() );
            if( cost <= 0 ) break;
            auto& c = kinds[Field( text, "kind" )][k];
            c.decisions++;
            c.chosen += Field( text, "chosen" ) == n;
            c.tokens += tokens;
            c.cost += cost;
            c.last = cost;
            c.gain += tokens * plain / cost;
        }
    }
    return kinds;
}

struct SpecTime
{
    const char* name;
    size_t rounds = 0; // rounds that have this time
    double mean = 0;   // over all rounds of the group
    int64_t p95 = 0;
};

struct SpecGroup
{
    std::string by;
    int64_t value;
    std::vector<const SpecRow*> rows;

    int64_t Sum( int64_t SpecRow::*key ) const
    {
        int64_t sum = 0;
        for( auto* r : rows ) sum += std::max<int64_t>( 0, r->*key );
        return sum;
    }
    double Mean( int64_t SpecRow::*key ) const { return rows.empty() ? 0 : double( Sum( key ) ) / rows.size(); }
    std::vector<SpecTime> Times() const
    {
        std::vector<SpecTime> r;
        auto add = [&]( const char* name, auto&& get ) {
            SpecTime t { name };
            std::vector<int64_t> v;
            for( auto* row : rows )
            {
                const int64_t ns = get( *row );
                if( ns >= 0 ) t.rounds++;
                v.push_back( std::max<int64_t>( 0, ns ) );
                t.mean += double( v.back() ) / rows.size();
            }
            std::sort( v.begin(), v.end() );
            t.p95 = Rank( v, 95 );
            r.push_back( t );
        };
        add( "total", []( auto& x ) { return x.total; } );
        add( "draft", []( auto& x ) { return x.draft; } );
        add( "verify", []( auto& x ) { return x.verify; } );
        add( "commit", []( auto& x ) { return x.commit; } );
        add( "trunk", []( auto& x ) { return x.trunk; } );
        add( "rest", []( auto& x ) { return std::max<int64_t>( 0, x.Rest() ); } );
        return r;
    }
};

struct SpecGpu
{
    size_t rounds = 0; // rounds with a zone of this part
    int64_t busy = 0, uncovered = 0, idle = 0;
};

// Tells for each kind of drafter if its rounds are faster than plain steps, and why.
void Spec( Reader& r, const std::string& path, const std::string& within, const Options& o )
{
    const auto rows = ReadSpec( r );
    auto gate = ReadGate( r );
    // The CPU zones of the parts of a round, by thread.
    std::map<uint64_t, Intervals> zones[3];
    Intervals busy, occupied;
    bool bench = false;
    r.Walk( [&]( const Zone& z ) {
        if( z.rawStart < 0 ) return;
        if( z.gpu )
        {
            occupied.emplace_back( z.rawStart, z.rawEnd );
            if( z.depth > 0 ) busy.emplace_back( z.rawStart, z.rawEnd );
            return;
        }
        bench |= z.name == "bench.decode";
        const int part = EndsWith( z.name, "_draft" ) || EndsWith( z.name, ".draft" ) ? 0
            : EndsWith( z.name, "_verify" ) || EndsWith( z.name, ".verify" ) || z.name == "inkling2.step" ? 1
            : EndsWith( z.name, "_commit" ) || EndsWith( z.name, ".commit" ) || EndsWith( z.name, "_accept" ) ? 2 : -1;
        if( part >= 0 ) zones[part][z.tid].emplace_back( z.rawStart, z.rawEnd );
    } );
    busy = Merge( std::move( busy ) );
    occupied = Merge( std::move( occupied ) );
    for( auto& part : zones ) for( auto& [_, v] : part ) v = Merge( std::move( v ) );
    const auto records = ReadRecords( r.worker );
    const auto incomplete = Incomplete( records, r.openZones );

    PlainRate own;
    std::map<std::string, PlainRate> reasons;
    size_t afterRound = 0;
    std::map<uint64_t, bool> lastRound;
    std::map<std::string, std::vector<const SpecRow*>> kinds;
    for( auto& row : rows )
    {
        if( row.round ) kinds[row.kind].push_back( &row );
        else
        {
            for( auto* p : { &own, &reasons[row.reason] } )
            {
                p->steps++;
                p->tokens += row.emitted;
                p->ns += row.total;
            }
            if( lastRound[row.tid] ) afterRound++;
        }
        lastRound[row.tid] = row.round;
    }
    // The plain step of a round that did not verify its draft is also a plain step.
    PlainRate trunk;
    for( auto& row : rows ) if( row.round && row.trunk > 0 )
    {
        trunk.steps++;
        trunk.tokens += row.emitted;
        trunk.ns += row.trunk;
    }
    PlainRate inside = own;
    inside.steps += trunk.steps;
    inside.tokens += trunk.tokens;
    inside.ns += trunk.ns;
    inside.source = "the plain steps of this trace";
    if( inside.steps < MinPlainSteps ) inside.problem = "only " + std::to_string( inside.steps ) + " plain steps in this trace (" + std::to_string( MinPlainSteps ) + " are necessary)";
    PlainRate plain = inside;
    if( !o.plain.empty() )
    {
        try { plain = ReadPlain( o.plain ); }
        catch( ... ) { plain = {}; plain.problem = o.plain + " is not a trace that this reader can read"; }
    }
    const bool known = plain.problem.empty() && plain.tokens > 0;
    const double P = known ? plain.PerToken() : 0;
    // A second trace can come from a machine with another load. The steps of this trace show it.
    const bool compare = known && !o.plain.empty() && inside.tokens > 0;
    const double difference = compare ? 100 * ( P / inside.PerToken() - 1 ) : 0;
    std::vector<std::string> warnings;
    CompareRun( records.run, plain.run, warnings );

    const bool weak = difference > 10 || difference < -10;

    if( o.json )
    {
        printf( "{\"trace\":%s,\"incomplete\":[", Json( path ).c_str() );
        for( size_t i = 0; i < incomplete.size(); i++ ) printf( "%s%s", i ? "," : "", Json( incomplete[i] ).c_str() );
        printf( "],\"within\":%s,\"plain_steps\":{\"steps\":%" PRId64 ",\"tokens\":%" PRId64 ",\"directly_after_a_round\":%zu,\"ms_per_token\":%s,\"not_verified_steps\":%" PRId64 ",\"not_verified_ms_per_token\":%s,\"reasons\":[", within.empty() ? "null" : Json( within ).c_str(),
            own.steps, own.tokens, afterRound, own.tokens ? std::to_string( Ms( own.PerToken() ) ).c_str() : "null", trunk.steps, trunk.tokens ? std::to_string( Ms( trunk.PerToken() ) ).c_str() : "null" );
        size_t n = 0;
        for( auto& [reason, p] : reasons ) printf( "%s{\"reason\":%s,\"steps\":%" PRId64 ",\"tokens\":%" PRId64 ",\"ms_per_token\":%.6f}", n++ ? "," : "", Json( reason ).c_str(), p.steps, p.tokens, Ms( p.PerToken() ) );
        printf( "]},\"baseline\":{\"source\":%s,\"steps\":%" PRId64 ",\"tokens\":%" PRId64 ",\"ms_per_token\":%s,\"problem\":%s,\"difference_to_this_trace_percent\":%s},\"warnings\":[", Json( plain.source ).c_str(), plain.steps, plain.tokens,
            known ? std::to_string( Ms( P ) ).c_str() : "null", known ? "null" : Json( plain.problem ).c_str(), compare ? std::to_string( difference ).c_str() : "null" );
        for( size_t i = 0; i < warnings.size(); i++ ) printf( "%s%s", i ? "," : "", Json( warnings[i] ).c_str() );
        printf( "],\"kinds\":[" );
    }
    else
    {
        for( auto& why : incomplete ) printf( "INCOMPLETE: %s\n", why.c_str() );
        for( auto& warning : warnings ) printf( "%s\n", warning.c_str() );
        if( within.empty() && bench ) puts( "Add --within bench.decode to leave out the warm-up of bench." );
        printf( "Plain steps in this trace: %" PRId64 " steps, %" PRId64 " tokens", own.steps, own.tokens );
        if( own.tokens ) printf( ", %.3f ms/token, %zu directly after a round", Ms( own.PerToken() ), afterRound );
        putchar( '\n' );
        for( auto& [reason, p] : reasons ) printf( "  %s: %" PRId64 " steps, %" PRId64 " tokens, %.3f ms/token\n", reason.c_str(), p.steps, p.tokens, Ms( p.PerToken() ) );
        if( trunk.steps ) printf( "  in rounds that did not verify their draft: %" PRId64 " more steps, %.3f ms/token\n", trunk.steps, Ms( trunk.PerToken() ) );
        const char* check = o.plain.empty() ? "" : "; the reader cannot check that it is the same model and prompt";
        if( !o.plain.empty() && records.run.present && plain.run.present ) check = warnings.empty() ? "; the run records agree" : "; the run records differ";
        if( known ) printf( "Baseline: %.3f ms/token from %s (%" PRId64 " steps, %" PRId64 " tokens)%s\n", Ms( P ), plain.source.c_str(), plain.steps, plain.tokens, check );
        else printf( "Baseline: none. %s.%s\n", plain.problem.c_str(), o.plain.empty() ? " Give a trace with no speculation: --plain FILE" : "" );
        if( weak )
            printf( "WEAK BASELINE: it is %+.1f%% from the %" PRId64 " plain steps of this trace (%.3f ms/token). The load of the machine can differ between the runs, or plain steps next to rounds can be slower; do not trust a small gain.\n", difference, inside.steps, Ms( inside.PerToken() ) );
        if( kinds.empty() ) puts( "No spec.round record in the trace" );
    }

    size_t kindIndex = 0;
    for( auto& [kind, list] : kinds )
    {
        const SpecGroup all { "all", 0, list };
        std::vector<SpecGroup> groups { all };
        SpecGroup skipped { "not_verified", 0, {} };
        std::map<int64_t, SpecGroup> depths, accepts;
        std::vector<std::pair<int64_t, int64_t>> positions; // accepted, drafted
        SpecGpu gpu[3];
        int64_t zeroCount = 0, zeroTime = 0, zeroTokens = 0, verifiedDrafts = 0;
        double rejected = 0;
        for( auto* row : list )
        {
            if( row->accepted == 0 )
            {
                zeroCount++;
                zeroTime += row->total;
                zeroTokens += row->emitted;
            }
            if( row->draft > 0 && row->drafted > 0 ) rejected += double( row->draft ) * ( row->drafted - row->accepted ) / row->drafted;
            if( row->Verified() )
            {
                verifiedDrafts += row->drafted;
                depths.try_emplace( row->depth, SpecGroup { "depth", row->depth, {} } ).first->second.rows.push_back( row );
                accepts.try_emplace( row->accepted, SpecGroup { "accepted", row->accepted, {} } ).first->second.rows.push_back( row );
                if( int64_t( positions.size() ) < row->drafted ) positions.resize( row->drafted );
                for( int64_t i = 0; i < row->drafted; i++ )
                {
                    positions[i].second++;
                    if( row->accepted > i ) positions[i].first++;
                }
            }
            else skipped.rows.push_back( row );
            const Intervals whole { { row->start, row->end } };
            auto part = [&]( int i ) {
                const auto& v = zones[i][row->tid];
                return v.empty() ? Intervals() : Clip( v, row->start, row->end );
            };
            const Intervals parts[3] = { part( 0 ), Minus( part( 1 ), part( 2 ) ), whole };
            for( int i = 0; i < 3; i++ )
            {
                if( Total( parts[i] ) == 0 ) continue;
                gpu[i].rounds++;
                for( auto& [s, e] : parts[i] )
                {
                    const auto run = Covered( busy, s, e ), used = Covered( occupied, s, e );
                    gpu[i].busy += run;
                    gpu[i].uncovered += used - run;
                    gpu[i].idle += e - s - used;
                }
            }
        }
        for( auto& [_, g] : depths ) groups.push_back( g );
        for( auto& [_, g] : accepts ) groups.push_back( g );
        if( !skipped.rows.empty() ) groups.push_back( skipped );

        const auto drafted = all.Sum( &SpecRow::drafted ), accepted = all.Sum( &SpecRow::accepted ), emitted = all.Sum( &SpecRow::emitted ), total = all.Sum( &SpecRow::total );
        const double perToken = double( total ) / emitted;
        const double gain = known ? 100 * ( P / perToken - 1 ) : 0;
        const double runPerToken = double( total + own.ns ) / ( emitted + own.tokens );
        const char* verdict = !known ? "unknown" : gain > 2 ? "gain" : gain < -2 ? "overhead" : "even";
        const auto times = all.Times();
        // A round costs more than one plain token by these parts.
        struct Extra { const char* name; double ns; };
        const std::vector<Extra> extra { { "draft", times[1].mean }, { "verify", times[2].mean + times[4].mean - P }, { "commit", times[3].mean }, { "rest", times[5].mean } };
        const auto largest = std::max_element( extra.begin(), extra.end(), []( auto& a, auto& b ) { return a.ns < b.ns; } );
        const double saved = P * ( double( emitted ) / list.size() - 1 );
        auto needed = [&]( const SpecGroup& g ) { return std::max( 0.0, g.Mean( &SpecRow::total ) / P - 1 ) / std::max( 1e-9, g.Mean( &SpecRow::drafted ) ); };
        auto rate = []( const SpecGroup& g ) { return double( g.Sum( &SpecRow::accepted ) ) / std::max<int64_t>( 1, g.Sum( &SpecRow::drafted ) ); };
        const char* const partNames[3] = { "draft", "verify", "round" };

        if( o.json )
        {
            printf( "%s{\"kind\":%s,\"rounds\":%zu,\"not_verified\":%zu,\"drafted\":%" PRId64 ",\"verified_drafts\":%" PRId64 ",\"accepted\":%" PRId64 ",\"nodes\":%" PRId64 ",\"emitted\":%" PRId64 ",\"acceptance\":%.6f,\"tokens_per_round\":%.6f,\"positions\":[",
                kindIndex++ ? "," : "", Json( kind ).c_str(), list.size(), skipped.rows.size(), drafted, verifiedDrafts, accepted, all.Sum( &SpecRow::nodes ), emitted, rate( all ), double( emitted ) / list.size() );
            for( size_t i = 0; i < positions.size(); i++ ) printf( "%s{\"accepted\":%" PRId64 ",\"drafted\":%" PRId64 "}", i ? "," : "", positions[i].first, positions[i].second );
            printf( "],\"cost\":[" );
            for( size_t i = 0; i < groups.size(); i++ )
            {
                auto& g = groups[i];
                printf( "%s{\"by\":\"%s\",\"value\":%" PRId64 ",\"rounds\":%zu,\"tokens_per_round\":%.6f", i ? "," : "", g.by.c_str(), g.value, g.rows.size(), g.Mean( &SpecRow::emitted ) );
                for( auto& t : g.Times() )
                {
                    if( t.rounds ) printf( ",\"%s_mean_ms\":%.6f,\"%s_p95_ms\":%.6f", t.name, Ms( t.mean ), t.name, Ms( t.p95 ) );
                    else printf( ",\"%s_mean_ms\":null,\"%s_p95_ms\":null", t.name, t.name );
                }
                putchar( '}' );
            }
            printf( "],\"gate\":[" );
            for( auto& [k, c] : gate[kind] )
                printf( "%s{\"drafts\":%d,\"decisions\":%zu,\"chosen\":%zu,\"expected_tokens\":%.6f,\"expected_ms\":%.6f,\"last_expected_ms\":%.6f,\"expected_gain_percent\":%.3f}", k ? "," : "", k, c.decisions, c.chosen, c.tokens / c.decisions, Ms( c.cost / c.decisions ), Ms( c.last ), 100 * ( c.gain / c.decisions - 1 ) );
            printf( "],\"gpu\":[" );
            for( int i = 0, n = 0; i < 3; i++ ) if( gpu[i].rounds && !occupied.empty() ) printf( "%s{\"part\":\"%s\",\"rounds\":%zu,\"busy_ms\":%.6f,\"uncovered_ms\":%.6f,\"idle_ms\":%.6f}", n++ ? "," : "", partNames[i], gpu[i].rounds, Ms( gpu[i].busy ), Ms( gpu[i].uncovered ), Ms( gpu[i].idle ) );
            printf( "],\"waste\":{\"zero_rounds\":%" PRId64 ",\"zero_ms\":%.6f,\"zero_above_plain_ms\":%s,\"rejected_draft_ms\":%.6f},", zeroCount, Ms( zeroTime ), known ? std::to_string( Ms( zeroTime - P * zeroTokens ) ).c_str() : "null", Ms( rejected ) );
            printf( "\"verdict\":{\"result\":\"%s\",\"weak\":%s,\"ms_per_token\":%.6f", verdict, weak ? "true" : "false", Ms( perToken ) );
            if( known )
            {
                printf( ",\"plain_ms_per_token\":%.6f,\"gain_percent\":%.3f,\"run_ms_per_token\":%.6f,\"run_gain_percent\":%.3f,\"saved_ms_per_round\":%.6f,\"extra_ms_per_round\":{", Ms( P ), gain, Ms( runPerToken ), 100 * ( P / runPerToken - 1 ), Ms( saved ) );
                for( size_t i = 0; i < extra.size(); i++ ) printf( "%s\"%s\":%.6f", i ? "," : "", extra[i].name, Ms( extra[i].ns ) );
                printf( "},\"largest_extra\":\"%s\",\"break_even\":[", largest->name );
                size_t n = 0;
                for( auto& [depth, g] : depths ) printf( "%s{\"depth\":%" PRId64 ",\"rounds\":%zu,\"acceptance\":%.6f,\"necessary\":%.6f}", n++ ? "," : "", depth, g.rows.size(), rate( g ), needed( g ) );
                putchar( ']' );
            }
            printf( "}}" );
            continue;
        }

        printf( "\n== %s ==\n", kind.c_str() );
        if( known )
        {
            printf( "Verdict%s: %s. %.3f ms/token in rounds, %.3f plain: %+.1f%% speed. All steps of the run, plain ones included: %.3f ms/token, %+.1f%%.\n", weak ? " (weak)" : "", verdict, Ms( perToken ), Ms( P ), gain, Ms( runPerToken ), 100 * ( P / runPerToken - 1 ) );
            printf( "A round against one plain token: " );
            for( auto& e : extra ) printf( "%s %+.3f, ", e.name, Ms( e.ns ) );
            printf( "tokens saved %.3f ms. Largest extra cost: %s.\n", Ms( saved ), largest->name );
        }
        else printf( "Verdict: unknown, there is no baseline. %.3f ms/token in rounds.\n", Ms( perToken ) );
        if( list.size() < size_t( MinPlainSteps ) ) printf( "Only %zu rounds: the numbers are weak.\n", list.size() );
        printf( "rounds=%zu drafted=%" PRId64 " accepted=%" PRId64 " acceptance=%.1f%% emitted=%" PRId64 " tokens/round=%.2f", list.size(), drafted, accepted, 100 * rate( all ), emitted, double( emitted ) / list.size() );
        if( all.Sum( &SpecRow::nodes ) ) printf( " nodes=%" PRId64 " (drafted and depth: longest path and permitted nodes)", all.Sum( &SpecRow::nodes ) );
        if( !skipped.rows.empty() ) printf( " not_verified=%zu (drafted, then a plain step; not in the positions)", skipped.rows.size() );
        printf( "\nacceptance by position:" );
        for( size_t i = 0; i < positions.size(); i++ ) printf( " %zu: %.1f%% (%" PRId64 "/%" PRId64 ")", i, 100.0 * positions[i].first / positions[i].second, positions[i].first, positions[i].second );
        puts( "\n\nms for each round, mean/p95 (trunk: plain step after a draft that was not verified; rest: no name)\ngroup\trounds\ttokens/round\ttotal\tdraft\tverify\tcommit\ttrunk\trest" );
        for( auto& g : groups )
        {
            printf( "%s", g.by.c_str() );
            if( g.by == "depth" || g.by == "accepted" ) printf( "=%" PRId64, g.value );
            printf( "\t%zu\t%.2f", g.rows.size(), g.Mean( &SpecRow::emitted ) );
            for( auto& t : g.Times() )
            {
                if( t.rounds ) printf( "\t%.3f/%.3f", Ms( t.mean ), Ms( t.p95 ) );
                else printf( "\t-" );
            }
            putchar( '\n' );
        }
        if( !gate[kind].empty() )
        {
            puts( "\nDepth gate: what it expected of a round, mean of all decisions (gain: speed against no draft)\ndrafts\tchosen\ttokens\tms\tlast_ms\tgain" );
            for( auto& [k, c] : gate[kind] )
                printf( "%d\t%zu\t%.2f\t%.3f\t%.3f\t%+.1f%%\n", k, c.chosen, c.tokens / c.decisions, Ms( c.cost / c.decisions ), Ms( c.last ), 100 * ( c.gain / c.decisions - 1 ) );
        }
        if( occupied.empty() ) puts( "\nGPU: the trace has no GPU zone here" );
        else
        {
            puts( "\nGPU ms for each round\npart\trounds\tbusy\tuncovered\tidle" );
            for( int i = 0; i < 3; i++ )
            {
                const double n = gpu[i].rounds;
                if( n ) printf( "%s\t%zu\t%.3f\t%.3f\t%.3f\n", partNames[i], gpu[i].rounds, Ms( gpu[i].busy / n ), Ms( gpu[i].uncovered / n ), Ms( gpu[i].idle / n ) );
                else printf( "%s\t0\t-\t-\t-\t(no CPU zone marks this part)\n", partNames[i] );
            }
        }
        if( known )
        {
            puts( "\nBreak-even\ndepth\trounds\tacceptance\tnecessary" );
            for( auto& [depth, g] : depths ) printf( "%" PRId64 "\t%zu\t%.1f%%\t%.1f%%%s\n", depth, g.rows.size(), 100 * rate( g ), 100 * needed( g ), needed( g ) > 1 ? " (not possible)" : "" );
        }
        printf( "\nWaste: %" PRId64 " rounds accepted nothing, %.3f ms (%.1f%% of the round time)", zeroCount, Ms( zeroTime ), 100.0 * zeroTime / total );
        if( known ) printf( ", %.3f ms above plain steps", Ms( zeroTime - P * zeroTokens ) );
        printf( "; draft time of rejected tokens %.3f ms (in proportion to their count)\n", Ms( rejected ) );
    }
    if( o.json ) puts( "]}" );
}

}

// "cpu::[matmul.odin]::dot:proc(a:int)" gives "cpu::dot".
std::string FunctionName( std::string name )
{
    if( const auto at = name.find( ":proc" ); at != std::string::npos ) name.resize( at );
    const auto from = name.find( "[" ), to = name.find( ".odin]::" );
    if( from != std::string::npos && to != std::string::npos && from < to ) name.erase( from, to + 8 - from );
    return name;
}

// The path from src/, or from core/ and base/ of Odin.
std::string SourcePath( const std::string& path )
{
    for( const char* dir : { "/src/", "/core/", "/base/" } )
    {
        if( const auto at = path.rfind( dir ); at != std::string::npos ) return path.substr( at + 1 );
    }
    return path;
}

// The CPU samples of `mise run trace --sample`. A function is a symbol of the
// binary: inlined code counts for the function that holds it, and the source
// lines show it. Odin keeps no frame pointers in an optimized build, thus the
// stacks have no callers: the zones give the inclusive times.
void CpuSamples( Reader& r, const Options& o )
{
    enum { Cycles, Retired, CacheRef, CacheMiss, Branches, BranchMiss, Counters };
    struct Row
    {
        size_t self = 0, total = 0, hw[Counters] {};
        std::string where;
    };
    struct Thread
    {
        size_t samples = 0;
        std::map<std::string, size_t> self;
    };
    using Rows = std::map<std::string, Row>;
    auto& worker = r.worker;
    auto inside = [&]( int64_t t ) { return r.windows.empty() || !Clip( r.windows, t, t ).empty(); };
    Rows functions, lines, zones;
    std::map<std::string, Thread> threads;
    size_t count = 0;
    // Gives the samples of a thread to its zones. `open` has the names around `v`.
    // Returns the number of samples in the zones of `v`.
    auto divide = [&]( auto& self, const tracy::Vector<tracy::short_ptr<ZoneEvent>>& v, const std::vector<int64_t>& times, std::set<std::string>& open ) -> size_t {
        size_t sum = 0;
        Each( v, [&]( const ZoneEvent& ev ) {
            const auto end = ev.IsEndValid() ? ev.End() : worker.GetLastTime();
            const size_t n = std::lower_bound( times.begin(), times.end(), end ) - std::lower_bound( times.begin(), times.end(), ev.Start() );
            if( n == 0 ) return;
            sum += n;
            const std::string name = Clean( worker.GetZoneName( ev ) );
            const bool first = open.insert( name ).second;
            const size_t children = ev.HasChildren() ? self( self, worker.GetZoneChildren( ev.Child() ), times, open ) : 0;
            if( first ) open.erase( name );
            auto& z = zones[name];
            z.self += n - std::min( n, children );
            if( first ) z.total += n;
        } );
        return sum;
    };
    for( auto& td : worker.GetThreadData() )
    {
        const std::string thread = Clean( worker.GetThreadName( td->id ) );
        // The threads of the profiler are its overhead, not work of the engine.
        const bool profiler = thread.rfind( "Tracy ", 0 ) == 0;
        if( !o.name.empty() && thread.find( o.name ) == std::string::npos ) continue;
        std::vector<int64_t> times;
        for( auto& sample : td->samples )
        {
            if( !inside( sample.time.Val() ) ) continue;
            auto& t = threads[thread];
            t.samples++;
            if( profiler ) continue;
            times.push_back( sample.time.Val() );
            const auto address = worker.GetCallstack( sample.callstack.Val() )[0];
            std::string name = "[kernel]", where;
            if( !( worker.GetCanonicalPointer( address ) >> 63 ) )
            {
                name = "[unknown]";
                if( auto frame = worker.GetCallstackFrame( address ) )
                {
                    // The inlined functions come first, from the innermost, then the symbol.
                    auto& symbol = frame->data[frame->size - 1];
                    name = FunctionName( Clean( worker.GetString( symbol.name ) ) );
                    auto data = worker.GetSymbolData( symbol.symAddr );
                    where = data && data->line ? SourcePath( Clean( worker.GetString( data->file ) ) ) + ":" + std::to_string( data->line ) : Clean( worker.GetString( frame->imageName ) );
                    // The line of the engine is more useful than that of an intrinsic in core.
                    const tracy::CallstackFrame* line = &frame->data[0];
                    for( int i = 0; i < frame->size; i++ )
                    {
                        if( SourcePath( worker.GetString( frame->data[i].file ) ).rfind( "src/", 0 ) ) continue;
                        line = &frame->data[i];
                        break;
                    }
                    if( line->line > 0 )
                    {
                        auto& l = lines[SourcePath( Clean( worker.GetString( line->file ) ) ) + ":" + std::to_string( line->line )];
                        l.self++;
                        l.where = FunctionName( Clean( worker.GetString( line->name ) ) );
                    }
                }
            }
            auto& f = functions[name];
            f.where = where;
            f.self++;
            t.self[name]++;
        }
        count += times.size();
        std::sort( times.begin(), times.end() );
        std::set<std::string> open;
        const size_t named = divide( divide, td->timeline, times, open );
        if( named < times.size() )
        {
            auto& z = zones["(no zone)"];
            z.self += times.size() - named;
            z.total += times.size() - named;
        }
    }
    if( threads.empty() )
    {
        fprintf( stderr, "tracy-report: no CPU samples here. Record the trace with --sample.\n" );
        if( o.json ) puts( "{\"samples\":0,\"threads\":[],\"functions\":[],\"lines\":[],\"zones\":[]}" );
        return;
    }
    // A hardware sample has an address and a time, but no thread.
    Row all;
    if( o.name.empty() )
    {
        for( auto& [address, data] : WorkerData( worker )->hwSamples )
        {
            size_t n[Counters] {}, sum = 0;
            const tracy::SortedVector<tracy::Int48, tracy::Int48Sort>* const lists[Counters] = { &data.cycles, &data.retired, &data.cacheRef, &data.cacheMiss, &data.branchRetired, &data.branchMiss };
            for( int c = 0; c < Counters; c++ )
            {
                for( auto& t : *lists[c] ) if( inside( t.Val() ) ) n[c]++;
                all.hw[c] += n[c];
                sum += n[c];
            }
            auto symbol = sum ? worker.GetSymbolData( worker.GetSymbolForAddress( address ) ) : nullptr;
            if( !symbol ) continue;
            const auto at = functions.find( FunctionName( Clean( worker.GetString( symbol->name ) ) ) );
            if( at != functions.end() ) for( int c = 0; c < Counters; c++ ) at->second.hw[c] += n[c];
        }
    }
    const double ms = Ms( worker.GetSamplingPeriod() );
    auto share = [&]( size_t n ) { return count ? 100.0 * n / count : 0; };
    // IPC, cache miss % and branch miss %. Few samples of the divisor give no rate.
    auto rates = [&]( const Row& row, const char* separator, const char* none ) {
        std::string text;
        const struct { int part, whole; double scale; } list[] = { { Retired, Cycles, 1 }, { CacheMiss, CacheRef, 100 }, { BranchMiss, Branches, 100 } };
        for( auto& e : list )
        {
            char b[32];
            snprintf( b, sizeof( b ), "%.2f", row.hw[e.whole] ? e.scale * row.hw[e.part] / row.hw[e.whole] : 0 );
            if( &e != list ) text += separator;
            text += row.hw[e.whole] < 100 ? none : b;
        }
        return text;
    };
    auto sorted = [&]( const Rows& rows, bool total ) {
        std::vector<std::pair<std::string, const Row*>> v;
        for( auto& [name, row] : rows ) v.emplace_back( name, &row );
        std::stable_sort( v.begin(), v.end(), [&]( auto& a, auto& b ) { return total ? a.second->total > b.second->total : a.second->self > b.second->self; } );
        v.resize( std::min( v.size(), o.top ? o.top : 20 ) );
        return v;
    };
    std::vector<std::pair<std::string, const Thread*>> busy;
    for( auto& [name, t] : threads ) busy.emplace_back( name, &t );
    std::stable_sort( busy.begin(), busy.end(), []( auto& a, auto& b ) { return a.second->samples > b.second->samples; } );
    auto hottest = []( const Thread& t ) {
        auto at = std::max_element( t.self.begin(), t.self.end(), []( auto& a, auto& b ) { return a.second < b.second; } );
        return at == t.self.end() ? std::make_pair( std::string( "-" ), size_t( 0 ) ) : std::make_pair( at->first, at->second );
    };
    if( o.json )
    {
        printf( "{\"samples\":%zu,\"sample_ms\":%.6f,\"ipc_cache_branch\":[%s],\"threads\":[", count, ms, rates( all, ",", "null" ).c_str() );
        size_t n = 0;
        for( auto& [name, t] : busy ) printf( "%s{\"name\":%s,\"samples\":%zu,\"hottest\":%s}", n++ ? "," : "", Json( name ).c_str(), t->samples, Json( hottest( *t ).first ).c_str() );
        printf( "],\"functions\":[" );
        n = 0;
        for( auto& [name, f] : sorted( functions, false ) ) printf( "%s{\"name\":%s,\"self\":%zu,\"ipc_cache_branch\":[%s],\"where\":%s}", n++ ? "," : "", Json( name ).c_str(), f->self, rates( *f, ",", "null" ).c_str(), Json( f->where ).c_str() );
        printf( "],\"lines\":[" );
        n = 0;
        for( auto& [name, l] : sorted( lines, false ) ) printf( "%s{\"line\":%s,\"self\":%zu,\"function\":%s}", n++ ? "," : "", Json( name ).c_str(), l->self, Json( l->where ).c_str() );
        printf( "],\"zones\":[" );
        n = 0;
        for( auto& [name, z] : sorted( zones, true ) ) printf( "%s{\"name\":%s,\"self\":%zu,\"total\":%zu}", n++ ? "," : "", Json( name ).c_str(), z->self, z->total );
        printf( "]}\n" );
        return;
    }
    printf( "%zu samples of %.3f ms of CPU time: %.1f ms\nipc\tcache_miss%%\tbranch_miss%%\n%s\n", count, ms, count * ms, rates( all, "\t", "-" ).c_str() );
    puts( "\nThreads\ncpu_ms\tthread\thottest\tits_share%" );
    for( auto& [name, t] : busy )
    {
        const auto [function, n] = hottest( *t );
        printf( "%.1f\t%s\t%s\t%.1f\n", t->samples * ms, name.c_str(), function.c_str(), 100.0 * n / t->samples );
    }
    puts( "\nFunctions\nself%\tself_ms\tipc\tcache_miss%\tbranch_miss%\tfunction\twhere" );
    for( auto& [name, f] : sorted( functions, false ) ) printf( "%.1f\t%.1f\t%s\t%s\t%s\n", share( f->self ), f->self * ms, rates( *f, "\t", "-" ).c_str(), name.c_str(), f->where.c_str() );
    puts( "\nSource lines (function: the innermost of src/, also when it is inlined)\nself%\tself_ms\tline\tfunction" );
    for( auto& [name, l] : sorted( lines, false ) ) printf( "%.1f\t%.1f\t%s\t%s\n", share( l->self ), l->self * ms, name.c_str(), l->where.c_str() );
    puts( "\nCPU zones (total: with the zones inside)\ntotal%\ttotal_ms\tself_ms\tzone" );
    for( auto& [name, z] : sorted( zones, true ) ) printf( "%.1f\t%.1f\t%.1f\t%s\n", share( z->total ), z->total * ms, z->self * ms, name.c_str() );
}

int main( int argc, char** argv )
{
    const std::string command = argc < 3 ? "" : argv[1];
    const bool summary = command == "summary";
    const bool diff = command == "diff";
    const bool memory = command == "memory", spec = command == "spec", requests = command == "requests";
    const bool shaders = command == "shaders", latency = command == "latency", samples = command == "samples";
    const bool idle = command == "idle";
    const bool report = latency || samples || memory || spec || requests || shaders || idle || command == "experts" || command == "pool" || command == "transfers";
    if( !summary && !diff && !report && command != "zones" && command != "plots" && command != "tokens" )
    {
        fputs( usage, stderr );
        return 2;
    }
    if( diff && argc < 4 )
    {
        fputs( usage, stderr );
        return 2;
    }
    Options o;
    for( int i = diff ? 4 : 3; i < argc; i++ )
    {
        const std::string a = argv[i];
        if( ( summary || report || diff ) && a == "--json" ) { o.json = true; continue; }
        const char* v = i + 1 < argc ? argv[++i] : nullptr;
        if( v && !summary && ( !report || samples ) && !diff && a == "--name" ) o.name = v;
        else if( v && !summary && !report && !diff && a == "--from" ) o.from = atoll( v );
        else if( v && !summary && !report && !diff && a == "--to" ) o.to = atoll( v );
        else if( v && *v && spec && a == "--plain" ) o.plain = v;
        else if( v && summary && a == "--peak" && atof( v ) > 0 ) o.peak = atof( v );
        else if( v && summary && a == "--peak-gflops" && atof( v ) > 0 ) o.peakGflops = atof( v );
        else if( v && summary && a == "--sort" && !strcmp( v, "headroom" ) ) o.headroom = true;
        else if( v && *v && a == "--within" && !memory && !requests && !shaders && ( summary || o.within.empty() ) ) o.within.push_back( v );
        else if( v && ( summary || memory || diff || shaders || latency || samples || idle ) && a == "--top" && atoll( v ) > 0 ) o.top = atoll( v );
        else if( v && summary && a == "--by" && ( !strcmp( v, "kernel" ) || !strcmp( v, "phase" ) || !strcmp( v, "layer" ) || !strcmp( v, "shape" ) ) ) o.by = v;
        else
        {
            fputs( usage, stderr );
            return 2;
        }
    }
    if( ( o.peak || o.peakGflops || o.headroom ) && o.by != "shape" )
    {
        fputs( usage, stderr );
        return 2;
    }
    if( diff )
    {
        const std::string within = o.within.empty() ? "" : o.within[0];
        return Diff( argv[2], argv[3], within, o );
    }
    try
    {
        std::unique_ptr<tracy::FileRead> file( tracy::FileRead::Open( argv[2] ) );
        if( !file )
        {
            fprintf( stderr, "tracy-report: cannot open %s\n", argv[2] );
            return 1;
        }
        const bool plots = command == "plots" || command == "tokens" || ( report && !shaders && !samples ) || summary;
        const auto events = tracy::EventType::Type( tracy::EventType::Messages | ( plots ? tracy::EventType::Plots : 0 ) | ( memory ? tracy::EventType::Memory : 0 ) | ( samples ? tracy::EventType::Samples : 0 ) );
        auto worker = std::make_unique<tracy::Worker>( *file, events, false );
        Reader reader { *worker, {}, {} };
        // One summary for each --within, so that the file is read only once.
        for( size_t i = 0; i < std::max<size_t>( 1, o.within.size() ); i++ )
        {
            const std::string within = o.within.empty() ? "" : o.within[i];
            if( !within.empty() )
            {
                if( !reader.Within( within ) ) return 1;
                if( !summary ) fprintf( stderr, "within %s: %zu windows, %.3f ms\n", within.c_str(), reader.windows.size(), Ms( Total( reader.windows ) ) );
            }
            if( summary ) Summary( reader, argv[2], within, o );
            else if( shaders ) Shaders( reader, o );
            else if( spec ) Spec( reader, argv[2], within, o );
            else if( latency ) Latency( reader, o );
            else if( idle ) Idle( reader, o );
            else if( samples ) CpuSamples( reader, o );
            else if( requests ) Requests( reader, o );
            else if( command == "zones" ) Zones( reader, o );
            else if( command == "plots" ) PrintPlots( reader, o );
            else if( command == "experts" ) Experts( reader, o );
            else if( command == "pool" ) Pool( reader, o );
            else if( command == "memory" || command == "transfers" )
            {
                memory ? Memory( reader, o ) : Transfers( reader, o );
                Warn( reader.worker, reader.openZones );
            }
            else Tokens( reader, o );
        }
    }
    catch( ... )
    {
        fprintf( stderr, "tracy-report: %s is not a trace that Tracy 0.15.1 can read\n", argv[2] );
        return 1;
    }
    return 0;
}
