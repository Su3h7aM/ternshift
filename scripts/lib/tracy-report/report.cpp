// Reads a .tracy file: "zones", "plots" and "tokens" print TSV rows, "summary"
// prints the totals. All times are on the one clock of the trace. The engine
// sends the gpu.* and trace.end messages that this file reads.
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
    "       tracy-report plots FILE [--name TEXT] [--from NS] [--to NS] [--within NAME]\n"
    "       tracy-report tokens FILE [--name ZONE] [--within NAME]    (ZONE: qwen4.vk_token)\n"
    "       tracy-report experts|pool|transfers FILE [--within NAME] [--json]\n"
    "       tracy-report memory FILE [--top N] [--json]\n"
    "       tracy-report summary FILE [--top N] [--by kernel|phase|layer|shape] [--json] [--within NAME]...\n";

struct Options
{
    std::string name, by = "kernel";
    std::vector<std::string> within;
    int64_t from = INT64_MIN, to = INT64_MAX;
    size_t top = 0; // 0: not given
    bool json = false;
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
    }
    return r;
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
            if( z.depth > 0 ) busy.emplace_back( z.rawStart, z.rawEnd );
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
    printf( "index\tstart_ns\tduration_ns\tgpu_busy_ns\tgpu_uncovered_ns\tgpu_idle_ns" );
    for( auto& [plot, _] : sums ) printf( "\tsum(%s)", plot.c_str() );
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
        if( name.rfind( "moe.", 0 ) && name.rfind( "prefetch.", 0 ) && name != "pool.inline_fallbacks" ) return;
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
        const double ready = totals["prefetch.ready_hits"], late = totals["prefetch.late"], wrong = totals["prefetch.wrong"];
        const double scored = ready + late + wrong;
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
            if( scored > 0 ) printf( ",\"prefetch\":{\"ready_share\":%.6f,\"late_share\":%.6f,\"wrong_share\":%.6f,\"wasted_bytes\":%.0f}", ready / scored, late / scored, wrong / scored, totals["prefetch.wrong_bytes"] );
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
            if( scored > 0 ) printf( "prefetch: ready %.1f%%, late %.1f%%, wrong %.1f%% of %.0f; %.0f bytes wasted\n", 100 * ready / scored, 100 * late / scored, 100 * wrong / scored, scored, totals["prefetch.wrong_bytes"] );
            if( quarter ) printf( "token time (%zu samples in each quarter): fewest misses %.2f/token %.3f ms/token, most misses %.2f/token %.3f ms/token\n", quarter, low[0], low[1], high[0], high[1] );
        }
        phases++;
    }
    if( o.json ) printf( "]}\n" );
    else if( !phases ) puts( "No expert plots in the trace (or none in the windows)." );
    Warn( r.worker, r.openZones );
}

struct Span
{
    int64_t start, end;
    uint64_t tid;
};

void Pool( Reader& r, const Options& o )
{
    std::vector<Span> dispatches, joins, own, workers;
    Intervals bench[2]; // prefill, decode
    const auto samples = Samples( r, [&]( const Zone& z ) {
        const Span span { z.rawStart, z.rawEnd, z.tid };
        if( z.name == "pool.dispatch" ) dispatches.push_back( span );
        else if( z.name == "pool.join" ) joins.push_back( span );
        else if( z.name == "pool.job" ) ( z.thread->rfind( "pool.worker.", 0 ) == 0 && z.depth == 0 ? workers : own ).push_back( span );
        else if( z.name == "bench.prefill" ) bench[0].emplace_back( z.rawStart, z.rawEnd );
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
    if( o.json ) printf( "{\"inline_fallbacks_measured\":%s,\"jobs_with_no_dispatch\":%zu,\"phases\":[", plotted ? "true" : "false", lost );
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
    else if( dispatches.empty() ) puts( "No pool.dispatch zones in the trace." );
    else if( lost ) printf( "%zu worker jobs are in no dispatch\n", lost );
    Warn( r.worker, r.openZones );
}

struct Stat
{
    std::string name, group;
    std::vector<int64_t> durations;
    double total = 0, self = 0, attr = 0, bytes = 0, raw = 0;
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
    std::map<std::string, Stat> kernels, cpu;
    std::vector<Context> ctx( r.worker.GetGpuData().size() );
    std::vector<std::vector<Parent>> parents( ctx.size() );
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
        const std::string group = o.by == "phase" ? z.function : o.by == "shape" ? ( z.file.size() > 4 ? z.file.substr( 4 ) : "" )
            : o.by == "layer" && z.layer >= 0 ? std::to_string( z.layer ) : "";
        auto& s = kernels[z.name + '\t' + group];
        s.name = z.name;
        s.group = group;
        s.Add( z.duration );
        const auto bytes = Field( z.file, "bytes" );
        if( !bytes.empty() )
        {
            s.bytes += atof( bytes.c_str() );
            s.raw += z.rawEnd - z.rawStart;
        }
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
        if( !r.windows.empty() ) printf( "\"within\":{\"name\":%s,\"windows\":%zu,\"ms\":%.6f},", Json( within ).c_str(), r.windows.size(), Ms( windowTime ) );
        printf( "\"coverage\":{%s,\"window\":{%s},\"unknown\":[", total.Json().c_str(), window.Json().c_str() );
        for( size_t i = 0; i < unknown.size(); i++ ) printf( "%s%s", i ? "," : "", Json( unknown[i] ).c_str() );
        printf( "],\"lost\":[" );
        size_t n = 0;
        for( auto& l : records.lost ) printf( "%s%s", n++ ? "," : "", Json( l ).c_str() );
        printf( "]},\"contexts\":[" );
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
        printf( "],\"kernels\":[" );
        for( size_t i = 0; i < kn; i++ )
        {
            auto& s = *k[i];
            auto group = o.by == "kernel" ? std::string() : ",\"" + o.by + "\":" + Json( s.group );
            if( o.by == "shape" && s.raw > 0 ) group += ",\"logical_gb_s\":" + std::to_string( s.bytes / s.raw );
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
    if( !r.windows.empty() ) printf( "Within %s: %zu windows, %.3f ms. All times are clipped to them, but not the longest buffer and batch.\n", within.c_str(), r.windows.size(), Ms( windowTime ) );
    else if( cpu.count( "bench.prefill" ) && cpu.count( "bench.decode" ) ) puts( "Add --within bench.prefill or --within bench.decode to see one timed part of bench." );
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
    if( !k.empty() )
    {
        printf( "\nGPU kernels (%zu of %zu, by attr_ms)\nattr_ms\tshare%%\tsum_ms\tcount\tmean_ms\tp50_ms\tp95_ms\tmax_ms\tname%s\n",
            kn, k.size(), o.by == "kernel" ? "" : ( "\t" + o.by + ( o.by == "shape" ? "\tlogical_GB/s" : "" ) ).c_str() );
        for( size_t i = 0; i < kn; i++ )
        {
            auto& s = *k[i];
            printf( "%.3f\t%.1f\t%.3f\t%zu\t%.4f\t%.4f\t%.4f\t%.4f\t%s%s%s", Ms( s.attr ), busy ? 100 * s.attr / busy : 0, Ms( s.total ),
                s.durations.size(), Ms( s.total / s.durations.size() ), Ms( s.Percentile( 50 ) ), Ms( s.Percentile( 95 ) ), Ms( s.durations.back() ),
                s.name.c_str(), o.by == "kernel" ? "" : "\t", s.group.c_str() );
            if( o.by == "shape" && s.raw > 0 ) printf( "\t%.3f", s.bytes / s.raw );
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

bool InPrefill( const std::string& name ) { return name == "bench.prefill" || name == "serve.prefill"; }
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

double MiB( double bytes ) { return bytes / ( 1 << 20 ); }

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

void Transfers( Reader& r, const Options& o )
{
    std::map<std::pair<std::string, std::string>, std::vector<Flow>> flows; // direction, purpose
    Intervals compute, decode;
    size_t decodeZones = 0, noBytes = 0;
    r.Walk( [&]( const Zone& z ) {
        if( z.pieces.empty() ) return;
        if( !z.gpu )
        {
            if( InDecode( z.name ) )
            {
                decode.insert( decode.end(), z.pieces.begin(), z.pieces.end() );
                if( z.name == "serve.decode_token" ) decodeZones++;
            }
            const auto bytes = Field( " " + z.text, "bytes" );
            if( bytes.empty() ) return;
            const char* direction = z.name.compare( 0, 5, "load." ) == 0 || z.name == "io.expert_read" || z.name == "io.ple_read" ? "file->host"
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
    compute = Merge( std::move( compute ) );
    decode = Merge( std::move( decode ) );
    int64_t tokens = 0;
    for( auto& m : Messages( r.worker, "decode.tokens" ) )
    {
        if( !Clip( decode, m.time, m.time ).empty() && !decode.empty() ) tokens += atoll( Field( m.text, "n" ).c_str() );
    }
    if( tokens == 0 ) tokens = decodeZones;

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
        printf( "{\"decode_tokens\":%" PRId64 ",\"gpu_copies_without_bytes\":%zu,\"transfers\":[", tokens, noBytes );
        for( size_t i = 0; i < rows.size(); i++ )
        {
            auto& [key, s] = rows[i];
            printf( "%s{\"direction\":%s,\"purpose\":%s,\"count\":%" PRId64 ",\"bytes\":%" PRId64 ",\"ms\":%.6f,\"gb_s\":%.3f,\"decode_bytes_per_token\":%.0f,\"overlap_ms\":%.6f,\"alone_ms\":%.6f}",
                i ? "," : "", Json( key.first ).c_str(), Json( key.second ).c_str(), s.count, s.bytes, Ms( s.time ), rate( key.second, s ),
                tokens ? double( s.decodeBytes ) / tokens : 0, Ms( s.overlap ), Ms( s.time - s.overlap ) );
        }
        printf( "]}\n" );
        return;
    }
    printf( "Transfers by alone_ms: the time with no GPU compute work, a possible delay. overlap_ms: during compute. decode tokens: %" PRId64 "\n", tokens );
    puts( "direction\tpurpose\tcount\tMiB\tms\tGB/s\tdecode_KiB/token\toverlap_ms\talone_ms" );
    for( auto& [key, s] : rows )
    {
        printf( "%s\t%s\t%" PRId64 "\t%.2f\t%.3f\t", key.first.c_str(), key.second.c_str(), s.count, MiB( s.bytes ), Ms( s.time ) );
        if( const double v = rate( key.second, s ); v > 0 ) printf( "%.3f\t", v ); else printf( "-\t" );
        if( tokens ) printf( "%.1f\t", s.decodeBytes / 1024.0 / tokens ); else printf( "-\t" );
        printf( "%.3f\t%.3f\n", Ms( s.overlap ), Ms( s.time - s.overlap ) );
    }
    if( noBytes ) printf( "%zu GPU copies have no size.\n", noBytes );
}

}

int main( int argc, char** argv )
{
    const std::string command = argc < 3 ? "" : argv[1];
    const bool summary = command == "summary";
    const bool memory = command == "memory";
    const bool report = memory || command == "experts" || command == "pool" || command == "transfers";
    if( !summary && !report && command != "zones" && command != "plots" && command != "tokens" )
    {
        fputs( usage, stderr );
        return 2;
    }
    Options o;
    for( int i = 3; i < argc; i++ )
    {
        const std::string a = argv[i];
        if( ( summary || report ) && a == "--json" ) { o.json = true; continue; }
        const char* v = i + 1 < argc ? argv[++i] : nullptr;
        if( v && !summary && !report && a == "--name" ) o.name = v;
        else if( v && !summary && !report && a == "--from" ) o.from = atoll( v );
        else if( v && !summary && !report && a == "--to" ) o.to = atoll( v );
        else if( v && *v && a == "--within" && !memory && ( summary || o.within.empty() ) ) o.within.push_back( v );
        else if( v && ( summary || memory ) && a == "--top" && atoll( v ) > 0 ) o.top = atoll( v );
        else if( v && summary && a == "--by" && ( !strcmp( v, "kernel" ) || !strcmp( v, "phase" ) || !strcmp( v, "layer" ) || !strcmp( v, "shape" ) ) ) o.by = v;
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
        const bool plots = command == "plots" || command == "tokens" || report;
        const auto events = tracy::EventType::Type( tracy::EventType::Messages | ( plots ? tracy::EventType::Plots : 0 ) | ( memory ? tracy::EventType::Memory : 0 ) );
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
