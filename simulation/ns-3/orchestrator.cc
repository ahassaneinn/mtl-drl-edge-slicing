/*
 * Edge-network orchestration scenario (protocol v3, see PROTOCOL.md).
 *
 * ONE scenario for every method, so every method replays the same rows on the same network:
 *   --agent=baseline        recorded server + slice rule on the recorded values (oracle reference,
 *                           decided inside ns-3)
 *   --agent=static          recorded server + the largest slice of its family for every flow
 *                           (static over-provisioning reference, decided inside ns-3)
 *   --agent=<anything else> decisions come from a Python agent (TCP JSON-lines) on --port
 *                           (Stage 1 MT-EUA / SOTA forecasters, heuristics, DRL agents)
 *
 * Two network models (--net):
 *   abstract  flow-level 5G abstraction: users share a capacity-limited cell per gNB site,
 *             gNB -> backhaul -> UPF -> N6 -> Internet exchange -> server, finite capacities,
 *             strict-priority queues (gaming first) on every hop, calibrated path delays.
 *   nr        5G-LENA RAN (3GPP TR 38.901 UMi, n78, fading/shadowing, inter-cell interference,
 *             OFDMA QoS scheduler). Every slice is a dedicated QoS flow (5QI + GBR) per UE.
 *             The core/transport part (UPF -> N6 -> servers) is the same as in 'abstract'.
 *
 * Inputs (written by edge_slice/prep_replay.py): replay_*.csv, servers.csv, users.csv.
 * Output: <out>/flow_metrics.csv (one row per replayed row) and <out>/run_info.json.
 *
 * Build: copy this file to <ns-3>/scratch/ and run ./ns3 build. The 5G-LENA part is compiled
 * only when the nr module is present (contrib/nr), so the file also builds without it.
 */

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/traffic-control-module.h"

#if __has_include("ns3/nr-module.h")
#define ORCH_HAVE_NR 1
#include "ns3/antenna-module.h"
#include "ns3/nr-module.h"
#else
#define ORCH_HAVE_NR 0
#endif

#include <arpa/inet.h>
#include <execinfo.h>
#include <csignal>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("EdgeOrchestrator");

// ============================================================================
// 1. Constants: slice catalogue (must match config.py)
// ============================================================================
struct SliceDef
{
    const char* name;
    bool video;
    double rateMbps;   // reserved rate (slice GBR / pacing rate)
    double price;      // normalized price (logged only; cost is computed in Python)
    double latencyMs;  // gaming latency class (0 for video)
};

static const SliceDef kSlices[] = {
    {"VIDEO_1MBPS", true, 1.0, 0.03, 0},     {"VIDEO_5MBPS", true, 5.0, 0.06, 0},
    {"VIDEO_10MBPS", true, 10.0, 0.12, 0},   {"VIDEO_20MBPS", true, 20.0, 0.24, 0},
    {"VIDEO_40MBPS", true, 40.0, 0.48, 0},   {"GAMING_50MS", false, 40.0, 0.48, 50},
    {"GAMING_100MS", false, 20.0, 0.24, 100}, {"GAMING_150MS", false, 10.0, 0.12, 150},
};
static const int kNumSlices = 8;
static const uint16_t kSlicePortBase = 20000; // slice s uses ports [20000+1000s, 20000+1000s+999]
static const uint8_t kTosGaming = 0x10;       // -> priority 6 -> PfifoFast band 0
static const uint8_t kTosVideo = 0x00;        // -> band 1
static const double kFiberKmPerMs = 200.0;
static const double kPi = 3.14159265358979323846;

static int
SliceIndex(const std::string& n)
{
    for (int i = 0; i < kNumSlices; ++i)
    {
        if (n == kSlices[i].name)
        {
            return i;
        }
    }
    return -1;
}

static bool
IsVideoService(const std::string& s)
{
    return s == "NETFLIX" || s == "YOUTUBE" || s == "PRIME";
}

static double
GamingThresholdMs(const std::string& s)
{
    if (s == "RG-VAL")
    {
        return 50.0;
    }
    if (s == "RG-LOL")
    {
        return 100.0;
    }
    return 150.0;
}

// Deployed Stage 1 slice rule (identical to drl/common.py::rule_slice)
static int
RuleSlice(bool video, const std::string& service, double demandMbps, double rttMs)
{
    if (video)
    {
        for (int i = 0; i < 5; ++i)
        {
            if (demandMbps <= kSlices[i].rateMbps)
            {
                return i;
            }
        }
        return 4;
    }
    int own = service == "RG-VAL" ? 5 : (service == "RG-LOL" ? 6 : 7);
    int down = service == "RG-VAL" ? 6 : 7;
    if (rttMs < 0 || rttMs <= GamingThresholdMs(service))
    {
        return own;
    }
    return down;
}

static double
HaversineKm(double lat1, double lon1, double lat2, double lon2)
{
    double p = kPi / 180.0;
    double a = std::pow(std::sin((lat2 - lat1) * p / 2), 2) +
               std::cos(lat1 * p) * std::cos(lat2 * p) * std::pow(std::sin((lon2 - lon1) * p / 2), 2);
    return 2 * 6371.0 * std::asin(std::sqrt(std::min(1.0, std::max(0.0, a))));
}

// ============================================================================
// 2. Data
// ============================================================================
struct Row
{
    int role = 0; // 0 replay, 1 history only
    int64_t rowId = 0;
    int user = 0;
    std::string service;
    bool video = true;
    int serverId = -1; // server recorded in the trace (baseline only)
    int timeS = 0;
    uint64_t length = 0; // bytes in the 1-s interval (flow demand)
    double artt = 0;     // trace RTT (baseline + history only)
    double peers = 0;
    double srcBytes = 0;
    bool dl = true;
    bool tcp = false;
    double fUlon = 0, fUlat = 0; // user coordinates in the dataset's (swapped) feature order
    double lat = 0, lon = 0;     // true user coordinates
};

struct Server
{
    int id = -1;
    std::string ip;
    double lat = 0, lon = 0;
    bool inTrain = false;
    std::set<std::string> services;
    double priorRttMs = 40;
    double baseOwdMs = 15;
    Ptr<Node> node;
    Ipv4Address addr;
    Ptr<NetDevice> devServer, devIxp;
    Ptr<RateErrorModel> emServer, emIxp;
    bool down = false;
    double reservedMbps = 0; // sum of reserved rates of active flows
};

struct UserState
{
    int id = 0;
    std::string service;
    bool video = true;
    double lat = 0, lon = 0;
    int cluster = 0;
    int site = 0;
    Ptr<Node> node;
    Ipv4Address addr;
    Ptr<NetDevice> nrDev;
    std::vector<int> historyRows; // indices into g_rows (role 1 or earlier replay rows), oldest first
    bool historySent = false;
    bool hasObs = false;
    double lastLen = 0, lastRtt = 0, lastThr = 0;
    int prevServer = -1;
    std::vector<int> candidates; // server ids sorted by prior RTT (static)
};

struct Flow
{
    int rowIdx = -1;
    int64_t decisionId = 0;
    int serverId = -1;
    int slice = -1;
    bool inCandidates = false;
    double reservedMbps = 0;
    double tStart = 0;
    double decisionMs = 0;
    uint64_t expected = 0; // payload bytes to deliver
    uint64_t sent = 0;
    uint64_t rx = 0;
    double tFirstTx = -1, tLastRx = -1;
    double delayWeighted = 0; // sum(delay_s * bytes)
    double delayBytes = 0;
    double minOwd = 1e9;
    bool done = false;
    bool failed = false;
    bool tcp = false;
    bool dl = true;
    Ptr<Socket> sock;
    EventId sendEv, deadlineEv, drainEv;
    double tokens = 0;
    double lastRefill = 0;
    double rateBps = 1e6;
    Address dst;
    Ptr<Node> src;
    uint8_t tsBuf[8];
    uint64_t rxStream = 0; // TCP stream offset
    std::tuple<uint32_t, uint16_t, uint8_t, uint16_t> key;
};

struct Outcome
{
    int flowIdx;
};

// globals ---------------------------------------------------------------------
static std::vector<Row> g_rows;
static std::vector<int> g_replay; // indices of rows replayed in this run, in time order
static std::unordered_map<int, Server> g_servers;
static std::unordered_map<int, UserState> g_users;
static std::map<std::string, std::vector<int>> g_catalog; // service -> train servers
static std::vector<Flow> g_flows;
static std::map<std::tuple<uint32_t, uint16_t, uint8_t, uint16_t>, int> g_flowByKey;
static std::vector<int> g_pendingOutcomes;
static uint64_t g_active = 0;
static uint64_t g_decided = 0;
static uint64_t g_invalidDecisions = 0;
static uint64_t g_sendErrors = 0;
static uint64_t g_unmatchedRx = 0;
static double g_timeOffset = 0; // sim time = row.timeS - g_timeOffset
static int g_lastRowTime = 0;
static bool g_allScheduled = false;

// parameters ------------------------------------------------------------------
static std::string g_agent = "baseline";
static std::string g_host = "127.0.0.1";
static int g_port = 5057;
static uint32_t g_seed = 11;
static int g_episode = 1;
static bool g_training = false;
static std::string g_net = "abstract";
static std::string g_upf = "central";
static uint32_t g_pkt = 0;        // 0 = default by network: abstract 8900 (jumbo), nr 1400
static uint32_t g_queuePkts = 1000; // PfifoFast limit (packets); 200 with jumbo packets
static int g_maxCandidates = 30;
static double g_failRatio = 0.9;
static double g_reportEvery = 1.0;
static int g_historyLen = 60;
static bool g_verbose = false;

// ============================================================================
// 3. CSV loading
// ============================================================================
static std::vector<std::string>
Split(const std::string& line, char sep = ',')
{
    std::vector<std::string> out;
    std::string cur;
    bool quoted = false;
    for (char c : line)
    {
        if (c == '"')
        {
            quoted = !quoted;
        }
        else if (c == sep && !quoted)
        {
            out.push_back(cur);
            cur.clear();
        }
        else if (c != '\r')
        {
            cur.push_back(c);
        }
    }
    out.push_back(cur);
    return out;
}

static std::map<std::string, int>
CsvHeader(const std::string& line)
{
    std::map<std::string, int> h;
    auto t = Split(line);
    for (size_t i = 0; i < t.size(); ++i)
    {
        h[t[i]] = static_cast<int>(i);
    }
    return h;
}

static int
Col(const std::map<std::string, int>& h, const std::string& n, const std::string& file)
{
    auto it = h.find(n);
    NS_ABORT_MSG_IF(it == h.end(), "column '" << n << "' missing in " << file);
    return it->second;
}

static void
LoadServers(const std::string& path)
{
    std::ifstream f(path);
    NS_ABORT_MSG_IF(!f.is_open(), "cannot open " << path);
    std::string line;
    std::getline(f, line);
    auto h = CsvHeader(line);
    int cId = Col(h, "server_id", path), cIp = Col(h, "ip", path), cLat = Col(h, "lat", path),
        cLon = Col(h, "lon", path), cTr = Col(h, "in_train", path), cSv = Col(h, "services", path),
        cPr = Col(h, "prior_rtt_ms", path), cOwd = Col(h, "base_owd_ms", path);
    while (std::getline(f, line))
    {
        auto t = Split(line);
        if (t.size() < h.size())
        {
            continue;
        }
        Server s;
        s.id = std::stoi(t[cId]);
        s.ip = t[cIp];
        s.lat = std::stod(t[cLat]);
        s.lon = std::stod(t[cLon]);
        s.inTrain = t[cTr] == "1";
        for (auto& sv : Split(t[cSv], ';'))
        {
            if (!sv.empty())
            {
                s.services.insert(sv);
            }
        }
        s.priorRttMs = std::stod(t[cPr]);
        s.baseOwdMs = std::stod(t[cOwd]);
        g_servers[s.id] = s;
        if (s.inTrain)
        {
            for (auto& sv : s.services)
            {
                g_catalog[sv].push_back(s.id);
            }
        }
    }
    std::cout << "servers: " << g_servers.size() << "\n";
}

static void
LoadUsers(const std::string& path, std::map<int, std::tuple<double, double, int>>& out)
{
    std::ifstream f(path);
    NS_ABORT_MSG_IF(!f.is_open(), "cannot open " << path);
    std::string line;
    std::getline(f, line);
    auto h = CsvHeader(line);
    int cU = Col(h, "user", path), cLat = Col(h, "lat", path), cLon = Col(h, "lon", path),
        cC = Col(h, "cluster", path);
    while (std::getline(f, line))
    {
        auto t = Split(line);
        if (t.size() < h.size())
        {
            continue;
        }
        out[std::stoi(t[cU])] = std::make_tuple(std::stod(t[cLat]), std::stod(t[cLon]), std::stoi(t[cC]));
    }
}

static void
LoadRows(const std::string& path)
{
    std::ifstream f(path);
    NS_ABORT_MSG_IF(!f.is_open(), "cannot open " << path);
    std::string line;
    std::getline(f, line);
    auto h = CsvHeader(line);
    int cRole = Col(h, "role", path), cRow = Col(h, "row_id", path), cU = Col(h, "user", path),
        cSvc = Col(h, "service", path), cSrv = Col(h, "server_id", path),
        cT = Col(h, "time_s", path), cLen = Col(h, "length", path), cA = Col(h, "artt", path),
        cP = Col(h, "peers", path), cSb = Col(h, "src_bytes", path), cDl = Col(h, "dl", path),
        cTcp = Col(h, "tcp", path), cFx = Col(h, "f_ulon", path), cFy = Col(h, "f_ulat", path),
        cLat = Col(h, "lat", path), cLon = Col(h, "lon", path);
    g_rows.reserve(400000);
    while (std::getline(f, line))
    {
        auto t = Split(line);
        if (t.size() < h.size())
        {
            continue;
        }
        Row r;
        r.role = std::stoi(t[cRole]);
        r.rowId = std::stoll(t[cRow]);
        r.user = std::stoi(t[cU]);
        r.service = t[cSvc];
        r.video = IsVideoService(r.service);
        r.serverId = std::stoi(t[cSrv]);
        r.timeS = std::stoi(t[cT]);
        r.length = std::max<uint64_t>(8, std::stoull(t[cLen]));
        r.artt = std::stod(t[cA]);
        r.peers = std::stod(t[cP]);
        r.srcBytes = std::stod(t[cSb]);
        r.dl = t[cDl] == "1";
        r.tcp = t[cTcp] == "1";
        r.fUlon = std::stod(t[cFx]);
        r.fUlat = std::stod(t[cFy]);
        r.lat = std::stod(t[cLat]);
        r.lon = std::stod(t[cLon]);
        g_rows.push_back(r);
    }
    std::cout << "rows loaded: " << g_rows.size() << " from " << path << "\n";
}

// Select replay rows in [tStart, tEnd) and build each user's history (last g_historyLen rows
// strictly before the user's first replayed row, whatever their role).
static void
SelectRows(int tStart, int tEnd, int maxRows)
{
    std::map<int, std::vector<int>> byUser; // file order is (user, time, row_id)
    for (size_t i = 0; i < g_rows.size(); ++i)
    {
        byUser[g_rows[i].user].push_back(static_cast<int>(i));
    }
    for (auto& [u, idx] : byUser)
    {
        int first = -1;
        for (size_t k = 0; k < idx.size(); ++k)
        {
            const Row& r = g_rows[idx[k]];
            bool in = r.role == 0 && (tStart < 0 || r.timeS >= tStart) && (tEnd < 0 || r.timeS < tEnd);
            if (in)
            {
                if (first < 0)
                {
                    first = static_cast<int>(k);
                }
                g_replay.push_back(idx[k]);
            }
        }
        if (first >= 0)
        {
            UserState& us = g_users[u];
            us.id = u;
            us.service = g_rows[idx[first]].service;
            us.video = g_rows[idx[first]].video;
            us.lat = g_rows[idx[first]].lat;
            us.lon = g_rows[idx[first]].lon;
            for (int k = std::max(0, first - g_historyLen); k < first; ++k)
            {
                us.historyRows.push_back(idx[k]);
            }
            if (!us.historyRows.empty()) // last past observation = what monitoring knows at the start
            {
                const Row& h = g_rows[us.historyRows.back()];
                us.hasObs = true;
                us.lastLen = static_cast<double>(h.length);
                us.lastRtt = h.artt;
                us.lastThr = h.length * 8.0 / 1e6;
                us.prevServer = h.serverId;
            }
        }
    }
    std::stable_sort(g_replay.begin(), g_replay.end(), [](int a, int b) {
        if (g_rows[a].timeS != g_rows[b].timeS)
        {
            return g_rows[a].timeS < g_rows[b].timeS;
        }
        return g_rows[a].rowId < g_rows[b].rowId;
    });
    if (maxRows > 0 && static_cast<int>(g_replay.size()) > maxRows)
    {
        g_replay.resize(maxRows);
        std::set<int> keep;
        for (int i : g_replay)
        {
            keep.insert(g_rows[i].user);
        }
        for (auto it = g_users.begin(); it != g_users.end();)
        {
            it = keep.count(it->first) ? std::next(it) : g_users.erase(it);
        }
    }
    std::cout << "replay rows: " << g_replay.size() << ", users: " << g_users.size() << "\n";
}

// ============================================================================
// 4. Agent client (blocking TCP, JSON lines)
// ============================================================================
class AgentClient
{
  public:
    bool Connect(const std::string& host, int port, int retries)
    {
        for (int i = 0; i < retries; ++i)
        {
            m_fd = ::socket(AF_INET, SOCK_STREAM, 0);
            sockaddr_in a{};
            a.sin_family = AF_INET;
            a.sin_port = htons(static_cast<uint16_t>(port));
            ::inet_pton(AF_INET, host.c_str(), &a.sin_addr);
            if (::connect(m_fd, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0)
            {
                return true;
            }
            ::close(m_fd);
            m_fd = -1;
            ::sleep(1);
        }
        return false;
    }

    std::string Request(const std::string& json)
    {
        std::string msg = json + "\n";
        size_t off = 0;
        while (off < msg.size())
        {
            ssize_t n = ::send(m_fd, msg.data() + off, msg.size() - off, 0);
            NS_ABORT_MSG_IF(n <= 0, "agent connection lost while sending");
            off += static_cast<size_t>(n);
        }
        while (true)
        {
            size_t nl = m_buf.find('\n');
            if (nl != std::string::npos)
            {
                std::string line = m_buf.substr(0, nl);
                m_buf.erase(0, nl + 1);
                if (line.find("\"ok\": false") != std::string::npos ||
                    line.find("\"ok\":false") != std::string::npos)
                {
                    std::cerr << "AGENT ERROR: " << line << "\nrequest was: " << json.substr(0, 400)
                              << "\n";
                    NS_ABORT_MSG("agent returned an error");
                }
                return line;
            }
            char tmp[65536];
            ssize_t n = ::recv(m_fd, tmp, sizeof(tmp), 0);
            NS_ABORT_MSG_IF(n <= 0, "agent connection lost while receiving");
            m_buf.append(tmp, static_cast<size_t>(n));
        }
    }

    void Close()
    {
        if (m_fd >= 0)
        {
            ::close(m_fd);
        }
        m_fd = -1;
    }

  private:
    int m_fd = -1;
    std::string m_buf;
};

static AgentClient g_agentClient;

// On a crash, write a backtrace to the log (ns3.log) so the cause can be found.
static void
CrashHandler(int sig)
{
    void* frames[64];
    int n = backtrace(frames, 64);
    const char msg[] = "\n*** orchestrator crashed, backtrace:\n";
    (void)!write(2, msg, sizeof(msg) - 1);
    backtrace_symbols_fd(frames, n, 2);
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}
static bool g_useAgent = false;

static std::string
JsonStr(const std::string& s)
{
    std::string o = "\"";
    for (char c : s)
    {
        if (c == '"' || c == '\\')
        {
            o.push_back('\\');
        }
        o.push_back(c);
    }
    return o + "\"";
}

static std::string
Num(double v)
{
    if (!std::isfinite(v))
    {
        v = 0;
    }
    std::ostringstream o;
    o << std::setprecision(7) << v;
    return o.str();
}

static bool
FindValue(const std::string& js, const std::string& key, std::string& raw)
{
    std::string k = "\"" + key + "\"";
    size_t p = js.find(k);
    if (p == std::string::npos)
    {
        return false;
    }
    p = js.find(':', p + k.size());
    if (p == std::string::npos)
    {
        return false;
    }
    ++p;
    while (p < js.size() && std::isspace(static_cast<unsigned char>(js[p])))
    {
        ++p;
    }
    if (p < js.size() && js[p] == '"')
    {
        size_t e = js.find('"', p + 1);
        raw = js.substr(p + 1, e - p - 1);
        return true;
    }
    size_t e = p;
    while (e < js.size() && js[e] != ',' && js[e] != '}')
    {
        ++e;
    }
    raw = js.substr(p, e - p);
    return true;
}

// ============================================================================
// 5. Flow engine: paced UDP / app-limited TCP with in-band send timestamps
// ============================================================================
static uint8_t g_payload[65536];

static void Finalize(int fi, bool timeout);

static std::vector<Ptr<Socket>> g_keepSockets;

static void
KeepSocketUntil(Ptr<Socket>)
{
    // no-op: the scheduled event holds the last reference until it fires
}

static void
StampChunk(uint32_t n)
{
    int64_t ns = Simulator::Now().GetNanoSeconds();
    std::memcpy(g_payload, &ns, 8);
    (void)n;
}

static void
RecordDelay(Flow& f, int64_t sentNs, double bytes)
{
    double d = (Simulator::Now().GetNanoSeconds() - sentNs) * 1e-9;
    if (d < 0)
    {
        return;
    }
    f.delayWeighted += d * bytes;
    f.delayBytes += bytes;
    f.minOwd = std::min(f.minOwd, d);
}

static void
SendUdp(int fi)
{
    Flow& f = g_flows[fi];
    if (f.done || f.sent >= f.expected)
    {
        return;
    }
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(g_pkt, f.expected - f.sent));
    n = std::max<uint32_t>(n, 8);
    StampChunk(n);
    Ptr<Packet> p = Create<Packet>(g_payload, n);
    if (f.sock->Send(p) < 0)
    {
        ++g_sendErrors;
    }
    if (f.tFirstTx < 0)
    {
        f.tFirstTx = Simulator::Now().GetSeconds();
    }
    f.sent += n;
    if (f.sent < f.expected)
    {
        f.sendEv = Simulator::Schedule(Seconds(n * 8.0 / f.rateBps), &SendUdp, fi);
    }
    else
    {
        // wait up to 5 s for queued packets (NR radio queues can hold them > 1 s)
        f.drainEv = Simulator::Schedule(Seconds(5.0), &Finalize, fi, true);
    }
}

static void
TcpPump(int fi)
{
    Flow& f = g_flows[fi];
    if (f.done || !f.sock)
    {
        return;
    }
    // app-limited TCP: token bucket at the slice rate, refilled by elapsed time; one event per
    // chunk at most (no periodic tick)
    double now = Simulator::Now().GetSeconds();
    double cap = std::max(2.0 * g_pkt, f.rateBps / 8 * 0.010);
    f.tokens = std::min(cap, f.tokens + (now - f.lastRefill) * f.rateBps / 8);
    f.lastRefill = now;
    while (f.sent < f.expected)
    {
        uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(g_pkt, f.expected - f.sent));
        if (f.sock->GetTxAvailable() < n)
        {
            break; // TcpSendSpace calls back when the send buffer drains
        }
        if (f.tokens < n)
        {
            if (!f.sendEv.IsPending())
            {
                f.sendEv = Simulator::Schedule(Seconds((n - f.tokens) * 8.0 / f.rateBps + 1e-6), &TcpPump, fi);
            }
            break;
        }
        StampChunk(n);
        int r = f.sock->Send(Create<Packet>(g_payload, n));
        if (r < 0)
        {
            break;
        }
        if (f.tFirstTx < 0)
        {
            f.tFirstTx = now;
        }
        f.sent += n;
        f.tokens -= n;
    }
    if (f.sent >= f.expected)
    {
        f.sock->Close(); // graceful FIN after the data
    }
}

static void
TcpConnected(int fi, Ptr<Socket>)
{
    Flow& f = g_flows[fi];
    f.tokens = 2.0 * g_pkt;
    f.lastRefill = Simulator::Now().GetSeconds();
    TcpPump(fi);
}

static void
TcpConnectFailed(int fi, Ptr<Socket>)
{
    // never close/release a socket inside its own callback (server outages trigger this):
    // finalize in a fresh event instead
    Simulator::ScheduleNow(&Finalize, fi, true);
}

static void
TcpSendSpace(int fi, Ptr<Socket>, uint32_t)
{
    TcpPump(fi);
}

// receive side ---------------------------------------------------------------
struct SinkInfo
{
    uint8_t proto; // 6 tcp, 17 udp
    uint16_t port;
};

static std::vector<SinkInfo> g_sinkInfo;
static std::map<std::tuple<uint32_t, uint8_t, uint16_t>, bool> g_sinkExists;
static std::vector<uint8_t> g_rxScratch;

static void
OnSinkRx(uint32_t sinkId, Ptr<const Packet> p, const Address& from)
{
    if (!InetSocketAddress::IsMatchingType(from))
    {
        return;
    }
    InetSocketAddress a = InetSocketAddress::ConvertFrom(from);
    const SinkInfo& si = g_sinkInfo[sinkId];
    auto it = g_flowByKey.find({a.GetIpv4().Get(), a.GetPort(), si.proto, si.port});
    if (it == g_flowByKey.end())
    {
        ++g_unmatchedRx;
        return;
    }
    Flow& f = g_flows[it->second];
    if (f.done)
    {
        return;
    }
    uint32_t len = p->GetSize();
    g_rxScratch.resize(len);
    p->CopyData(g_rxScratch.data(), len);
    if (si.proto == 17)
    {
        if (len >= 8)
        {
            int64_t ns;
            std::memcpy(&ns, g_rxScratch.data(), 8);
            RecordDelay(f, ns, len);
        }
    }
    else
    {
        // TCP byte stream: a timestamp sits in the first 8 bytes of every g_pkt-byte chunk
        uint64_t pos = f.rxStream, end = f.rxStream + len;
        size_t i = 0;
        while (pos < end)
        {
            uint64_t q = pos % g_pkt;
            if (q < 8)
            {
                uint64_t take = std::min<uint64_t>(8 - q, end - pos);
                std::memcpy(f.tsBuf + q, g_rxScratch.data() + i, take);
                pos += take;
                i += take;
                if (q + take == 8)
                {
                    int64_t ns;
                    std::memcpy(&ns, f.tsBuf, 8);
                    uint64_t chunk = (pos - 1) / g_pkt;
                    double bytes =
                        static_cast<double>(std::min<uint64_t>(g_pkt, f.expected - chunk * g_pkt));
                    RecordDelay(f, ns, bytes);
                }
            }
            else
            {
                uint64_t skip = std::min<uint64_t>(g_pkt - q, end - pos);
                pos += skip;
                i += skip;
            }
        }
        f.rxStream = end;
    }
    f.rx += len;
    f.tLastRx = Simulator::Now().GetSeconds();
    if (f.rx >= f.expected)
    {
        Finalize(it->second, false);
    }
}

static void
EnsureSink(Ptr<Node> node, bool tcp, uint16_t port)
{
    auto key = std::make_tuple(node->GetId(), static_cast<uint8_t>(tcp ? 6 : 17), port);
    if (g_sinkExists.count(key))
    {
        return;
    }
    g_sinkExists[key] = true;
    PacketSinkHelper h(tcp ? "ns3::TcpSocketFactory" : "ns3::UdpSocketFactory",
                       InetSocketAddress(Ipv4Address::GetAny(), port));
    ApplicationContainer app = h.Install(node);
    app.Start(Seconds(0)); // relative to now for applications created during the run
    uint32_t sid = static_cast<uint32_t>(g_sinkInfo.size());
    g_sinkInfo.push_back({static_cast<uint8_t>(tcp ? 6 : 17), port});
    app.Get(0)->TraceConnectWithoutContext("Rx", MakeBoundCallback(&OnSinkRx, sid));
}

// ============================================================================
// 6. Outcomes, logging
// ============================================================================
static std::ofstream g_flowLog;

static void
OpenFlowLog(const std::string& dir)
{
    std::string path = dir + "/flow_metrics.csv";
    g_flowLog.open(path);
    NS_ABORT_MSG_IF(!g_flowLog.is_open(), "cannot write " << path);
    g_flowLog << "row_id,user,service,family,slice,server_id,rec_server_id,in_candidates,dl,tcp,"
                 "demand_bytes,tx_bytes,rx_bytes,throughput_mbps,rtt_ms,owd_mean_ms,owd_min_ms,"
                 "loss_ratio,duration_s,failed,reserved_mbps,time_s,t_sim,decision_ms,trace_artt\n";
}

static void
Metrics(const Flow& f, double& thr, double& rtt, double& owd, double& owdMin, double& loss,
        double& dur)
{
    dur = (f.tLastRx > 0 && f.tFirstTx >= 0) ? std::max(1e-6, f.tLastRx - f.tFirstTx) : 0;
    thr = dur > 0 ? f.rx * 8.0 / dur / 1e6 : 0;
    owd = f.delayBytes > 0 ? f.delayWeighted / f.delayBytes * 1e3 : 0;
    owdMin = f.delayBytes > 0 ? f.minOwd * 1e3 : 0;
    // RTT = mean one-way delay of the data + minimum one-way delay as the (uncongested) return path
    rtt = f.delayBytes > 0 ? owd + owdMin : 300.0;
    loss = f.sent > 0 ? std::max(0.0, 1.0 - static_cast<double>(f.rx) / f.sent) : 1.0;
    if (f.tcp)
    {
        loss = f.rx >= f.expected ? 0.0 : loss;
    }
}

static void
Finalize(int fi, bool timeout)
{
    Flow& f = g_flows[fi];
    if (f.done)
    {
        return;
    }
    f.done = true;
    f.failed = static_cast<double>(f.rx) < g_failRatio * f.expected;
    (void)timeout;
    Simulator::Cancel(f.sendEv);
    Simulator::Cancel(f.deadlineEv);
    Simulator::Cancel(f.drainEv);
    if (f.sock)
    {
        if (!f.tcp || f.rx < f.expected)
        {
            f.sock->Close();
        }
        f.sock->SetSendCallback(MakeNullCallback<void, Ptr<Socket>, uint32_t>());
        // Keep the socket object alive after closing. A flow that did not deliver everything
        // (server outage, deadline) leaves a TCP socket that keeps retransmitting and only gives
        // up minutes later; if it is destroyed at that moment, inside its own timer, ns-3 crashes
        // (-11). Those sockets are kept for the whole run; completed flows close cleanly and are
        // released after 5 s.
        // Every TCP socket is kept until the end of the run: even after a complete transfer the
        // FIN exchange can be lost (outage, radio loss) and TCP gives up minutes later. UDP
        // sockets have no timers and are released after 5 s.
        if (f.tcp)
        {
            g_keepSockets.push_back(f.sock);
        }
        else
        {
            Simulator::Schedule(Seconds(5.0), &KeepSocketUntil, f.sock);
        }
        f.sock = nullptr;
    }
    g_flowByKey.erase(f.key);
    Server& s = g_servers[f.serverId];
    s.reservedMbps = std::max(0.0, s.reservedMbps - f.reservedMbps);
    --g_active;

    const Row& r = g_rows[f.rowIdx];
    double thr, rtt, owd, owdMin, loss, dur;
    Metrics(f, thr, rtt, owd, owdMin, loss, dur);
    UserState& u = g_users[r.user];
    u.hasObs = true;
    u.lastLen = static_cast<double>(r.length);
    u.lastRtt = rtt;
    u.lastThr = thr;

    g_flowLog << r.rowId << "," << r.user << "," << r.service << "," << (r.video ? "video" : "gaming")
              << "," << kSlices[f.slice].name << "," << f.serverId << "," << r.serverId << ","
              << (f.inCandidates ? 1 : 0) << "," << (r.dl ? 1 : 0) << "," << (r.tcp ? 1 : 0) << ","
              << r.length << "," << f.sent << "," << f.rx << "," << Num(thr) << "," << Num(rtt)
              << "," << Num(owd) << "," << Num(owdMin) << "," << Num(loss) << "," << Num(dur)
              << "," << (f.failed ? 1 : 0) << "," << Num(f.reservedMbps) << "," << r.timeS << ","
              << Num(f.tStart) << "," << Num(f.decisionMs) << "," << Num(r.artt) << "\n";
    if (g_useAgent)
    {
        g_pendingOutcomes.push_back(fi);
    }
}

static void
Deadline(int fi)
{
    Finalize(fi, true);
}

static std::string
OutcomeJson(int fi)
{
    const Flow& f = g_flows[fi];
    const Row& r = g_rows[f.rowIdx];
    const Server& s = g_servers[f.serverId];
    double thr, rtt, owd, owdMin, loss, dur;
    Metrics(f, thr, rtt, owd, owdMin, loss, dur);
    std::ostringstream o;
    o << "{\"decision_id\":" << f.decisionId << ",\"throughput_mbps\":" << Num(thr)
      << ",\"rtt_ms\":" << Num(rtt) << ",\"loss_ratio\":" << Num(loss) << ",\"tx_bytes\":" << f.sent
      << ",\"rx_bytes\":" << f.rx << ",\"duration_s\":" << Num(dur)
      << ",\"failed\":" << (f.failed ? "true" : "false") << ",\"demand_bytes\":" << r.length
      << ",\"server_lon\":" << Num(s.lon) << ",\"server_lat\":" << Num(s.lat)
      << ",\"user_lon\":" << Num(r.fUlon) << ",\"user_lat\":" << Num(r.fUlat)
      << ",\"peers\":" << Num(r.peers) << ",\"src_total_bytes\":" << Num(r.srcBytes)
      << ",\"time_s\":" << r.timeS << "}";
    return o.str();
}

static void
FlushOutcomes()
{
    if (!g_useAgent || g_pendingOutcomes.empty())
    {
        return;
    }
    std::ostringstream o;
    o << "{\"type\":\"outcomes\",\"items\":[";
    for (size_t i = 0; i < g_pendingOutcomes.size(); ++i)
    {
        o << (i ? "," : "") << OutcomeJson(g_pendingOutcomes[i]);
    }
    o << "]}";
    g_pendingOutcomes.clear();
    g_agentClient.Request(o.str());
}

static void
ReportTick()
{
    FlushOutcomes();
    if (!(g_allScheduled && g_active == 0))
    {
        Simulator::Schedule(Seconds(g_reportEvery), &ReportTick);
    }
}

static void
EndCheck()
{
    if (g_allScheduled && g_active == 0)
    {
        Simulator::Stop();
        return;
    }
    Simulator::Schedule(Seconds(1.0), &EndCheck);
}

// ============================================================================
// 7. Decisions
// ============================================================================
static std::string
HistoryJson(const UserState& u)
{
    std::ostringstream o;
    o << "{\"type\":\"history\",\"items\":[";
    bool first = true;
    for (int i : u.historyRows)
    {
        const Row& r = g_rows[i];
        auto it = g_servers.find(r.serverId);
        double slon = it != g_servers.end() ? it->second.lon : 0;
        double slat = it != g_servers.end() ? it->second.lat : 0;
        std::string sip = it != g_servers.end() ? it->second.ip : "";
        o << (first ? "" : ",") << "{\"user\":" << r.user << ",\"service\":" << JsonStr(r.service)
          << ",\"len_bytes\":" << r.length << ",\"rtt_ms\":" << Num(r.artt)
          << ",\"thr_mbps\":" << Num(r.length * 8.0 / 1e6) << ",\"server_id\":" << r.serverId
          << ",\"server_ip\":" << JsonStr(sip) << ",\"server_lon\":" << Num(slon)
          << ",\"server_lat\":" << Num(slat) << ",\"user_lon\":" << Num(r.fUlon)
          << ",\"user_lat\":" << Num(r.fUlat) << ",\"peers\":" << Num(r.peers)
          << ",\"src_total_bytes\":" << Num(r.srcBytes) << ",\"time_s\":" << r.timeS << "}";
        first = false;
    }
    o << "]}";
    return o.str();
}

static std::string
ChooseJson(const Row& r, const UserState& u, int64_t did)
{
    std::ostringstream o;
    o << "{\"type\":\"choose\",\"decision_id\":" << did << ",\"user\":" << r.user
      << ",\"service\":" << JsonStr(r.service) << ",\"time_s\":" << r.timeS
      << ",\"user_lon\":" << Num(r.fUlon) << ",\"user_lat\":" << Num(r.fUlat)
      << ",\"prev_server_id\":" << u.prevServer;
    if (u.hasObs)
    {
        o << ",\"observed\":{\"last_len_bytes\":" << Num(u.lastLen) << ",\"last_rtt_ms\":"
          << Num(u.lastRtt) << ",\"last_thr_mbps\":" << Num(u.lastThr) << "}";
    }
    o << ",\"candidates\":[";
    for (size_t k = 0; k < u.candidates.size(); ++k)
    {
        const Server& s = g_servers.at(u.candidates[k]);
        double dkm = HaversineKm(u.lat, u.lon, s.lat, s.lon);
        o << (k ? "," : "") << "{\"server_id\":" << s.id << ",\"server_ip\":" << JsonStr(s.ip)
          << ",\"lon\":" << Num(s.lon) << ",\"lat\":" << Num(s.lat) << ",\"distance_km\":" << Num(dkm)
          << ",\"geo_rtt_ms\":" << Num(s.priorRttMs) << ",\"reserved_mbps\":" << Num(s.reservedMbps)
          << "}";
    }
    o << "]}";
    return o.str();
}

static void
StartFlow(int fi)
{
    Flow& f = g_flows[fi];
    const Row& r = g_rows[f.rowIdx];
    UserState& u = g_users[r.user];
    Server& s = g_servers[f.serverId];
    uint16_t slicePort = static_cast<uint16_t>(kSlicePortBase + 1000 * f.slice);
    f.tcp = r.tcp;
    f.dl = r.dl;
    f.expected = r.length;
    f.rateBps = kSlices[f.slice].rateMbps * 1e6;
    f.reservedMbps = kSlices[f.slice].rateMbps;
    s.reservedMbps += f.reservedMbps;
    ++g_active;

    Ptr<Node> srcNode = r.dl ? s.node : u.node;
    Ptr<Node> dstNode = r.dl ? u.node : s.node;
    Ipv4Address srcIp = r.dl ? s.addr : u.addr;
    Ipv4Address dstIp = r.dl ? u.addr : s.addr;
    EnsureSink(dstNode, f.tcp, slicePort);

    f.sock = Socket::CreateSocket(srcNode, f.tcp ? TcpSocketFactory::GetTypeId()
                                                 : UdpSocketFactory::GetTypeId());
    // ephemeral source port (49152-65535): never inside a slice port range, so the NR QoS
    // rules classify DL packets by the UE port and UL packets by the server port only
    f.sock->Bind(InetSocketAddress(srcIp, 0));
    Address local;
    f.sock->GetSockName(local);
    uint16_t srcPort = InetSocketAddress::ConvertFrom(local).GetPort();
    uint8_t tos = kSlices[f.slice].video ? kTosVideo : kTosGaming;
    f.sock->SetIpTos(tos);
    f.sock->SetPriority(Socket::IpTos2Priority(tos));
    f.key = std::make_tuple(srcIp.Get(), srcPort, static_cast<uint8_t>(f.tcp ? 6 : 17), slicePort);
    g_flowByKey[f.key] = fi;
    f.dst = InetSocketAddress(dstIp, slicePort);

    double tx = f.expected * 8.0 / f.rateBps;
    double timeout = std::min(120.0, std::max(5.0, 3.0 * tx + 2.0));
    f.deadlineEv = Simulator::Schedule(Seconds(timeout), &Deadline, fi);
    if (f.tcp)
    {
        f.sock->SetConnectCallback(MakeBoundCallback(&TcpConnected, fi),
                                   MakeBoundCallback(&TcpConnectFailed, fi));
        f.sock->SetSendCallback(MakeBoundCallback(&TcpSendSpace, fi));
        f.sock->Connect(f.dst);
    }
    else
    {
        f.sock->Connect(f.dst);
        SendUdp(fi);
    }
}

static void
ProcessRow(int rowIdx)
{
    const Row& r = g_rows[rowIdx];
    UserState& u = g_users[r.user];
    int64_t did = static_cast<int64_t>(g_decided);
    int server = -1, slice = -1;
    double decisionMs = 0;
    if (!g_useAgent)
    {
        server = r.serverId; // recorded server
        slice = g_agent == "static" ? (r.video ? 4 : 5) // largest video slice / strictest gaming class
                                    : RuleSlice(r.video, r.service, r.length * 8.0 / 1e6, r.artt);
    }
    else
    {
        auto t0 = std::chrono::steady_clock::now();
        if (!u.historySent)
        {
            u.historySent = true;
            if (!u.historyRows.empty())
            {
                g_agentClient.Request(HistoryJson(u));
            }
        }
        std::string resp = g_agentClient.Request(ChooseJson(r, u, did));
        std::string v;
        if (FindValue(resp, "server_id", v))
        {
            server = std::stoi(v);
        }
        if (FindValue(resp, "slice", v))
        {
            slice = SliceIndex(v);
        }
        decisionMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        bool okSlice = slice >= 0 && kSlices[slice].video == r.video;
        if (!g_servers.count(server) || !okSlice)
        {
            ++g_invalidDecisions;
            if (!g_servers.count(server))
            {
                server = u.candidates.empty() ? r.serverId : u.candidates.front();
            }
            if (!okSlice)
            {
                slice = RuleSlice(r.video, r.service, u.hasObs ? u.lastLen * 8 / 1e6 : 5.0,
                                  u.hasObs ? u.lastRtt : -1);
            }
        }
    }
    ++g_decided;
    Flow f;
    f.rowIdx = rowIdx;
    f.decisionId = did;
    f.serverId = server;
    f.slice = slice;
    f.inCandidates =
        std::find(u.candidates.begin(), u.candidates.end(), server) != u.candidates.end();
    f.tStart = Simulator::Now().GetSeconds();
    f.decisionMs = decisionMs;
    g_flows.push_back(f);
    u.prevServer = server;
    StartFlow(static_cast<int>(g_flows.size() - 1));
    if (g_verbose && g_decided % 5000 == 0)
    {
        std::cout << "t=" << Simulator::Now().GetSeconds() << " decided " << g_decided
                  << " active " << g_active << "\n";
    }
}

static void
MarkAllScheduled()
{
    g_allScheduled = true;
}

// ============================================================================
// 8. Topology helpers
// ============================================================================
static Ipv4AddressHelper g_ip;

struct Link
{
    NetDeviceContainer devs;
    Ipv4InterfaceContainer ifs;
};

static Link
P2P(Ptr<Node> a, Ptr<Node> b, double rateMbpsAtoB, double rateMbpsBtoA, double delayMs,
    bool priorityQueues = true)
{
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(rateMbpsAtoB * 1e6)));
    p2p.SetChannelAttribute("Delay", TimeValue(MicroSeconds(static_cast<int64_t>(delayMs * 1000))));
    p2p.SetDeviceAttribute("Mtu", UintegerValue(9000));
    p2p.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", StringValue("100p"));
    Link l;
    l.devs = p2p.Install(a, b);
    DynamicCast<PointToPointNetDevice>(l.devs.Get(1))->SetDataRate(DataRate(rateMbpsBtoA * 1e6));
    TrafficControlHelper tch;
    if (priorityQueues)
    {
        tch.SetRootQueueDisc("ns3::PfifoFastQueueDisc", "MaxSize",
                             StringValue(std::to_string(g_queuePkts) + "p"));
    }
    else
    {
        tch.SetRootQueueDisc("ns3::FifoQueueDisc", "MaxSize",
                             StringValue(std::to_string(g_queuePkts) + "p"));
    }
    tch.Install(l.devs);
    l.ifs = g_ip.Assign(l.devs);
    g_ip.NewNetwork();
    return l;
}

// hexagonal site layout (metres)
static std::vector<Vector>
HexSites(int n, double isd)
{
    std::vector<Vector> v{Vector(0, 0, 0)};
    for (int ring = 1; static_cast<int>(v.size()) < n; ++ring)
    {
        for (int side = 0; side < 6 && static_cast<int>(v.size()) < n; ++side)
        {
            for (int k = 0; k < ring && static_cast<int>(v.size()) < n; ++k)
            {
                double a0 = kPi / 3 * side, a1 = kPi / 3 * (side + 1);
                double x0 = ring * isd * std::cos(a0), y0 = ring * isd * std::sin(a0);
                double x1 = ring * isd * std::cos(a1), y1 = ring * isd * std::sin(a1);
                double t = static_cast<double>(k) / ring;
                v.emplace_back(x0 + t * (x1 - x0), y0 + t * (y1 - y0), 0);
            }
        }
    }
    return v;
}

// Core: UPF -> N6 -> IXP -> every server; returns the IXP node.
struct CoreParams
{
    double n6Mbps = 10000;
    double serverMbps = 1000;
};

static Ptr<Node> g_ixp;
static Ptr<Node> g_bgServer;
static Ipv4Address g_bgServerAddr;

static void
BuildServers(const CoreParams& cp, bool staticRouting)
{
    InternetStackHelper inet;
    std::set<int> needed;
    for (auto& [uid, u] : g_users)
    {
        for (int sid : u.candidates)
        {
            needed.insert(sid);
        }
    }
    for (int i : g_replay)
    {
        needed.insert(g_rows[i].serverId); // baseline / Stage 1 may use recorded servers
    }
    if (g_useAgent)
    {
        for (auto& [sid, s] : g_servers)
        {
            if (s.inTrain)
            {
                needed.insert(sid); // Stage 1 may pick any trained server of the service
            }
        }
    }
    for (int sid : needed)
    {
        Server& s = g_servers[sid];
        s.node = CreateObject<Node>();
        inet.Install(s.node);
        Link l = P2P(g_ixp, s.node, cp.serverMbps, cp.serverMbps, s.baseOwdMs);
        s.devIxp = l.devs.Get(0);
        s.devServer = l.devs.Get(1);
        s.addr = l.ifs.GetAddress(1);
        s.emServer = CreateObject<RateErrorModel>();
        s.emServer->SetRate(1.0);
        s.emServer->SetUnit(RateErrorModel::ERROR_UNIT_PACKET);
        s.emServer->Disable();
        s.devServer->SetAttribute("ReceiveErrorModel", PointerValue(s.emServer));
        s.emIxp = CreateObject<RateErrorModel>();
        s.emIxp->SetRate(1.0);
        s.emIxp->SetUnit(RateErrorModel::ERROR_UNIT_PACKET);
        s.emIxp->Disable();
        s.devIxp->SetAttribute("ReceiveErrorModel", PointerValue(s.emIxp));
        if (staticRouting)
        {
            Ipv4StaticRoutingHelper sr;
            sr.GetStaticRouting(s.node->GetObject<Ipv4>())->SetDefaultRoute(l.ifs.GetAddress(0), 1);
        }
    }
    // background traffic source (abstract bg load / NR background UEs)
    g_bgServer = CreateObject<Node>();
    inet.Install(g_bgServer);
    Link l = P2P(g_ixp, g_bgServer, 100000, 100000, 0.1);
    g_bgServerAddr = l.ifs.GetAddress(1);
    if (staticRouting)
    {
        Ipv4StaticRoutingHelper sr;
        sr.GetStaticRouting(g_bgServer->GetObject<Ipv4>())->SetDefaultRoute(l.ifs.GetAddress(0), 1);
    }
    std::cout << "server nodes: " << needed.size() << "\n";
}

static void
AssignSites(int nSites, const std::map<int, std::tuple<double, double, int>>& usersFile)
{
    for (auto& [uid, u] : g_users)
    {
        auto it = usersFile.find(uid);
        if (it == usersFile.end())
        {
            it = usersFile.find(uid % 1000); // cloned users (scalability files)
        }
        u.cluster = it != usersFile.end() ? std::get<2>(it->second) : 0;
        u.site = u.cluster % nSites;
        // static candidate list: train servers of the service, lowest prior RTT first
        std::vector<int> c = g_catalog[u.service];
        std::sort(c.begin(), c.end(), [](int a, int b) {
            return g_servers[a].priorRttMs < g_servers[b].priorRttMs;
        });
        if (static_cast<int>(c.size()) > g_maxCandidates)
        {
            c.resize(g_maxCandidates);
        }
        u.candidates = c;
    }
}

// ---------------------------------------------------------------------------
// 8a. Abstract network
// ---------------------------------------------------------------------------
static std::vector<Ptr<PointToPointNetDevice>> g_cellDl, g_cellUl;
static double g_bgLoad = 0, g_cellDlMbps = 200, g_cellUlMbps = 50;
static Ptr<UniformRandomVariable> g_bgRv;

static void
BgLoadStep(int cell)
{
    double load = std::min(0.9, g_bgRv->GetValue(0, 2.0 * g_bgLoad));
    g_cellDl[cell]->SetDataRate(DataRate(g_cellDlMbps * (1 - load) * 1e6));
    g_cellUl[cell]->SetDataRate(DataRate(g_cellUlMbps * (1 - load) * 1e6));
    Simulator::Schedule(Seconds(60.0), &BgLoadStep, cell);
}

struct AbstractParams
{
    int sites = 7;
    double cellDlMbps = 200, cellUlMbps = 50, ranOwdMs = 4;
    double backhaulMbps = 1000, backhaulMs = 2.0;
    double bgLoad = 0;
};

static void
BuildAbstract(const AbstractParams& ap, const CoreParams& cp)
{
    InternetStackHelper inet;
    Ptr<Node> upf = CreateObject<Node>();
    g_ixp = CreateObject<Node>();
    inet.Install(upf);
    inet.Install(g_ixp);
    P2P(upf, g_ixp, cp.n6Mbps, cp.n6Mbps, 0.1);
    std::vector<Ptr<Node>> cellAgg(ap.sites), gnb(ap.sites);
    for (int i = 0; i < ap.sites; ++i)
    {
        gnb[i] = CreateObject<Node>();
        cellAgg[i] = CreateObject<Node>();
        inet.Install(gnb[i]);
        inet.Install(cellAgg[i]);
        P2P(gnb[i], upf, ap.backhaulMbps, ap.backhaulMbps, ap.backhaulMs);
        // the shared radio cell: DL capacity on the gNB side, UL capacity on the UE side
        Link cell = P2P(gnb[i], cellAgg[i], ap.cellDlMbps, ap.cellUlMbps, ap.ranOwdMs);
        g_cellDl.push_back(DynamicCast<PointToPointNetDevice>(cell.devs.Get(0)));
        g_cellUl.push_back(DynamicCast<PointToPointNetDevice>(cell.devs.Get(1)));
    }
    for (auto& [uid, u] : g_users)
    {
        u.node = CreateObject<Node>();
        inet.Install(u.node);
        Link l = P2P(u.node, cellAgg[u.site], 10000, 10000, 0.05);
        u.addr = l.ifs.GetAddress(0);
    }
    BuildServers(cp, false);
    // background load on every cell, flow-level: every 60 s each cell loses a random share
    // U(0, 2*bgLoad) (capped at 90%) of its DL/UL capacity to other users' traffic. (Packet-level
    // background traffic over a whole simulated day was far too slow.)
    if (ap.bgLoad > 0)
    {
        g_bgLoad = ap.bgLoad;
        g_cellDlMbps = ap.cellDlMbps;
        g_cellUlMbps = ap.cellUlMbps;
        g_bgRv = CreateObject<UniformRandomVariable>();
        for (int i = 0; i < ap.sites; ++i)
        {
            BgLoadStep(i);
        }
    }
    Ipv4GlobalRoutingHelper::PopulateRoutingTables();
}

// ---------------------------------------------------------------------------
// 8b. 5G-LENA network
// ---------------------------------------------------------------------------
struct NrParams
{
    int sites = 7;
    double isd = 200;
    double freqGhz = 3.5, bwMhz = 40;
    int numerology = 1;
    double gnbTxDbm = 35, ueTxDbm = 23;
    std::string scheduler = "ns3::NrMacSchedulerOfdmaQos";
    std::string pattern = "DL|DL|DL|F|UL|DL|DL|DL|F|UL|";
    int bgUes = 2;
    double bgRateMbps = 10;
    double ueSpeed = 0;
    int channelUpdateMs = 100;
    double backhaulMbps = 1000, backhaulMs = 2.0;
};

#if ORCH_HAVE_NR
static NrQosFlow
QosFlowFor(int slice)
{
    NrGbrQosInformation g;
    uint64_t bps = static_cast<uint64_t>(kSlices[slice].rateMbps * 1e6);
    g.gbrDl = bps;
    g.gbrUl = bps;
    g.mbrDl = bps;
    g.mbrUl = bps;
    if (kSlices[slice].video)
    {
        return NrQosFlow(NrQosFlow::GBR_NON_CONV_VIDEO, g); // 5QI 4
    }
    if (kSlices[slice].latencyMs <= 50)
    {
        return NrQosFlow(NrQosFlow::GBR_GAMING, g); // 5QI 3, PDB 50 ms
    }
    if (kSlices[slice].latencyMs <= 100)
    {
        return NrQosFlow(NrQosFlow::NGBR_VOICE_VIDEO_GAMING, g); // 5QI 7, PDB 100 ms
    }
    return NrQosFlow(NrQosFlow::NGBR_VIDEO_TCP_DEFAULT, g); // 5QI 9
}

static Ptr<NrHelper> g_nrHelper;     // kept alive for the whole run
static Ptr<NrPointToPointEpcHelper> g_epc;

static void
BuildNr(const NrParams& np, const CoreParams& cp)
{
    Config::SetDefault("ns3::NrRlcUm::MaxTxBufferSize", UintegerValue(10 * 1024 * 1024));
    Config::SetDefault("ns3::ThreeGppChannelModel::UpdatePeriod",
                       TimeValue(MilliSeconds(np.channelUpdateMs)));

    std::vector<Vector> sites = HexSites(np.sites, np.isd);
    NodeContainer gnbNodes, ueNodes, bgNodes;
    gnbNodes.Create(np.sites);
    MobilityHelper mob;
    Ptr<ListPositionAllocator> gpos = CreateObject<ListPositionAllocator>();
    for (auto& s : sites)
    {
        gpos->Add(Vector(s.x, s.y, 10.0));
    }
    mob.SetPositionAllocator(gpos);
    mob.SetMobilityModel("ns3::ConstantPositionMobilityModel");
    mob.Install(gnbNodes);

    Ptr<UniformRandomVariable> rr = CreateObject<UniformRandomVariable>();
    Ptr<UniformRandomVariable> ra = CreateObject<UniformRandomVariable>();
    auto place = [&](int site) {
        double r = 10.0 + std::sqrt(rr->GetValue(0, 1)) * (0.45 * np.isd - 10.0);
        double a = ra->GetValue(0, 2 * kPi);
        return Vector(sites[site].x + r * std::cos(a), sites[site].y + r * std::sin(a), 1.5);
    };
    std::vector<int> ueOrder;
    for (auto& [uid, u] : g_users)
    {
        u.node = CreateObject<Node>();
        ueNodes.Add(u.node);
        ueOrder.push_back(uid);
        Ptr<MobilityModel> mm;
        if (np.ueSpeed > 0)
        {
            Ptr<RandomWalk2dMobilityModel> rw = CreateObject<RandomWalk2dMobilityModel>();
            Vector c = sites[u.site];
            double h = 0.5 * np.isd;
            rw->SetAttribute("Bounds", RectangleValue(Rectangle(c.x - h, c.x + h, c.y - h, c.y + h)));
            std::ostringstream sp;
            sp << "ns3::ConstantRandomVariable[Constant=" << np.ueSpeed << "]";
            rw->SetAttribute("Speed", StringValue(sp.str()));
            mm = rw;
        }
        else
        {
            mm = CreateObject<ConstantPositionMobilityModel>();
        }
        u.node->AggregateObject(mm);
        mm->SetPosition(place(u.site));
    }
    for (int i = 0; i < np.sites; ++i)
    {
        for (int k = 0; k < np.bgUes; ++k)
        {
            Ptr<Node> n = CreateObject<Node>();
            Ptr<ConstantPositionMobilityModel> mm = CreateObject<ConstantPositionMobilityModel>();
            n->AggregateObject(mm);
            mm->SetPosition(place(i));
            bgNodes.Add(n);
        }
    }

    g_epc = CreateObject<NrPointToPointEpcHelper>();
    Ptr<IdealBeamformingHelper> bf = CreateObject<IdealBeamformingHelper>();
    g_nrHelper = CreateObject<NrHelper>();
    g_nrHelper->SetBeamformingHelper(bf);
    g_nrHelper->SetEpcHelper(g_epc);
    g_epc->SetAttribute("S1uLinkDelay", TimeValue(MicroSeconds(static_cast<int64_t>(np.backhaulMs * 1000))));
    g_epc->SetAttributeFailSafe("S1uLinkDataRate", DataRateValue(DataRate(np.backhaulMbps * 1e6)));
    bf->SetAttribute("BeamformingMethod", TypeIdValue(DirectPathBeamforming::GetTypeId()));

    TypeId sched;
    if (!TypeId::LookupByNameFailSafe(np.scheduler, &sched))
    {
        std::cerr << "[warn] scheduler " << np.scheduler << " not found, using NrMacSchedulerOfdmaPF\n";
        sched = TypeId::LookupByName("ns3::NrMacSchedulerOfdmaPF");
    }
    g_nrHelper->SetSchedulerTypeId(sched);

    CcBwpCreator ccBwpCreator;
    CcBwpCreator::SimpleOperationBandConf bandConf(np.freqGhz * 1e9, np.bwMhz * 1e6, 1);
    OperationBandInfo band = ccBwpCreator.CreateOperationBandContiguousCc(bandConf);
    Ptr<NrChannelHelper> ch = CreateObject<NrChannelHelper>();
    ch->ConfigureFactories("UMi", "Default", "ThreeGpp");
    ch->SetChannelConditionModelAttribute("UpdatePeriod", TimeValue(MilliSeconds(0)));
    ch->AssignChannelsToBands({band});
    BandwidthPartInfoPtrVector allBwps = CcBwpCreator::GetAllBwps({band});

    g_nrHelper->SetGnbPhyAttribute("Numerology", UintegerValue(np.numerology));
    g_nrHelper->SetGnbPhyAttribute("TxPower", DoubleValue(np.gnbTxDbm));
    g_nrHelper->SetUePhyAttribute("TxPower", DoubleValue(np.ueTxDbm));
    g_nrHelper->SetGnbAntennaAttribute("NumRows", UintegerValue(4));
    g_nrHelper->SetGnbAntennaAttribute("NumColumns", UintegerValue(4));
    g_nrHelper->SetGnbAntennaAttribute("AntennaElement",
                                       PointerValue(CreateObject<IsotropicAntennaModel>()));
    g_nrHelper->SetUeAntennaAttribute("NumRows", UintegerValue(1));
    g_nrHelper->SetUeAntennaAttribute("NumColumns", UintegerValue(2));
    g_nrHelper->SetUeAntennaAttribute("AntennaElement",
                                      PointerValue(CreateObject<IsotropicAntennaModel>()));

    NetDeviceContainer gnbDevs = g_nrHelper->InstallGnbDevice(gnbNodes, allBwps);
    NetDeviceContainer ueDevs = g_nrHelper->InstallUeDevice(ueNodes, allBwps);
    NetDeviceContainer bgDevs = g_nrHelper->InstallUeDevice(bgNodes, allBwps);
    int64_t stream = 1000;
    stream += g_nrHelper->AssignStreams(gnbDevs, stream);
    stream += g_nrHelper->AssignStreams(ueDevs, stream);
    stream += g_nrHelper->AssignStreams(bgDevs, stream);
    for (uint32_t i = 0; i < gnbDevs.GetN(); ++i)
    {
        NrHelper::GetGnbPhy(gnbDevs.Get(i), 0)->SetPattern(np.pattern);
    }

    InternetStackHelper inet;
    inet.Install(ueNodes);
    inet.Install(bgNodes);
    Ipv4InterfaceContainer ueIfs = g_epc->AssignUeIpv4Address(ueDevs);
    Ipv4InterfaceContainer bgIfs = g_epc->AssignUeIpv4Address(bgDevs);
    Ipv4StaticRoutingHelper sr;
    NodeContainer allUe;
    allUe.Add(ueNodes);
    allUe.Add(bgNodes);
    for (uint32_t i = 0; i < allUe.GetN(); ++i)
    {
        sr.GetStaticRouting(allUe.Get(i)->GetObject<Ipv4>())
            ->SetDefaultRoute(g_epc->GetUeDefaultGatewayAddress(), 1);
    }
    g_nrHelper->AttachToClosestGnb(ueDevs, gnbDevs);
    g_nrHelper->AttachToClosestGnb(bgDevs, gnbDevs);

    for (uint32_t i = 0; i < ueOrder.size(); ++i)
    {
        UserState& u = g_users[ueOrder[i]];
        u.nrDev = ueDevs.Get(i);
        u.addr = ueIfs.GetAddress(i);
        int lo = u.video ? 0 : 5, hi = u.video ? 5 : 8;
        for (int s = lo; s < hi; ++s)
        {
            Ptr<NrQosRule> rule = Create<NrQosRule>();
            uint16_t base = static_cast<uint16_t>(kSlicePortBase + 1000 * s);
            NrQosRule::PacketFilter dlf; // DL: UE-side (local) port in the slice range
            dlf.localPortStart = base;
            dlf.localPortEnd = static_cast<uint16_t>(base + 999);
            rule->Add(dlf);
            NrQosRule::PacketFilter ulf; // UL: server-side (remote) port in the slice range
            ulf.remotePortStart = base;
            ulf.remotePortEnd = static_cast<uint16_t>(base + 999);
            rule->Add(ulf);
            g_nrHelper->ActivateDedicatedQosFlow(u.nrDev, QosFlowFor(s), rule);
        }
    }

    // core: PGW/UPF -> N6 -> IXP -> servers (static routing; global routing is not used with EPC)
    Ptr<Node> pgw = g_epc->GetPgwNode();
    g_ixp = CreateObject<Node>();
    inet.Install(g_ixp);
    Link n6 = P2P(pgw, g_ixp, cp.n6Mbps, cp.n6Mbps, 0.1);
    sr.GetStaticRouting(g_ixp->GetObject<Ipv4>())
        ->AddNetworkRouteTo(Ipv4Address("7.0.0.0"), Ipv4Mask("255.0.0.0"), n6.ifs.GetAddress(0),
                            g_ixp->GetObject<Ipv4>()->GetInterfaceForDevice(n6.devs.Get(1)));
    sr.GetStaticRouting(pgw->GetObject<Ipv4>())
        ->SetDefaultRoute(n6.ifs.GetAddress(1),
                          pgw->GetObject<Ipv4>()->GetInterfaceForDevice(n6.devs.Get(0)));
    BuildServers(cp, true);

    // background UEs: constant-rate DL best-effort traffic (default QoS flow)
    for (uint32_t i = 0; i < bgNodes.GetN() && np.bgRateMbps > 0; ++i)
    {
        PacketSinkHelper ps("ns3::UdpSocketFactory", InetSocketAddress(Ipv4Address::GetAny(), 9));
        ps.Install(bgNodes.Get(i)).Start(Seconds(0));
        OnOffHelper oo("ns3::UdpSocketFactory", InetSocketAddress(bgIfs.GetAddress(i), 9));
        oo.SetConstantRate(DataRate(np.bgRateMbps * 1e6), 1400);
        oo.Install(g_bgServer).Start(Seconds(0.5));
    }
    std::cout << "5G-LENA: " << np.sites << " gNBs, " << ueNodes.GetN() << " UEs, " << bgNodes.GetN()
              << " background UEs, " << np.bwMhz << " MHz @ " << np.freqGhz << " GHz, mu="
              << np.numerology << ", scheduler " << sched.GetName() << "\n";
}
#endif

// ============================================================================
// 9. Dynamic events: server outages
// ============================================================================
static Ptr<ExponentialRandomVariable> g_mtbf, g_mttr;

static void
ToggleOutage(int sid)
{
    Server& s = g_servers[sid];
    s.down = !s.down;
    if (s.down)
    {
        s.emServer->Enable();
        s.emIxp->Enable();
        Simulator::Schedule(Seconds(g_mttr->GetValue()), &ToggleOutage, sid);
    }
    else
    {
        s.emServer->Disable();
        s.emIxp->Disable();
        Simulator::Schedule(Seconds(g_mtbf->GetValue()), &ToggleOutage, sid);
    }
}

// ============================================================================
// 10. main
// ============================================================================
int
main(int argc, char* argv[])
{
    std::string rowsFile, serversFile, usersFile, outDir = ".";
    int tStart = -1, tEnd = -1, maxRows = 0;
    AbstractParams ap;
    NrParams np;
    CoreParams cp;
    double outageMtbf = 0, outageMttr = 120;
    int gnbs = 7;
    double isd = 200;

    CommandLine cmd(__FILE__);
    cmd.AddValue("agent", "baseline (recorded server, oracle), static (recorded server, largest slice) "
                          "or the agent name (Python on --port)", g_agent);
    cmd.AddValue("host", "agent host", g_host);
    cmd.AddValue("port", "agent port", g_port);
    cmd.AddValue("seed", "RNG run number (RngSeedManager::SetRun)", g_seed);
    cmd.AddValue("episode", "episode index (sent to the agent)", g_episode);
    cmd.AddValue("training", "training episode (agent explores and learns)", g_training);
    cmd.AddValue("rows-file", "replay csv from prep_replay.py", rowsFile);
    cmd.AddValue("servers-file", "servers.csv", serversFile);
    cmd.AddValue("users-file", "users.csv", usersFile);
    cmd.AddValue("t-start", "replay rows with time_s >= t-start (-1: all)", tStart);
    cmd.AddValue("t-end", "replay rows with time_s < t-end (-1: all)", tEnd);
    cmd.AddValue("max-rows", "limit the number of replayed rows (smoke tests)", maxRows);
    cmd.AddValue("out", "output directory (flow_metrics.csv, run_info.json)", outDir);
    cmd.AddValue("net", "abstract | nr", g_net);
    cmd.AddValue("upf", "central (regional core, longer backhaul) | edge (local breakout)", g_upf);
    cmd.AddValue("gnbs", "number of gNB sites", gnbs);
    cmd.AddValue("isd", "inter-site distance (m), nr", isd);
    cmd.AddValue("cell-dl-mbps", "abstract: shared DL capacity per cell", ap.cellDlMbps);
    cmd.AddValue("cell-ul-mbps", "abstract: shared UL capacity per cell", ap.cellUlMbps);
    cmd.AddValue("ran-owd-ms", "abstract: one-way radio access delay", ap.ranOwdMs);
    cmd.AddValue("backhaul-mbps", "gNB -> UPF capacity", ap.backhaulMbps);
    cmd.AddValue("n6-mbps", "UPF -> Internet capacity (N6)", cp.n6Mbps);
    cmd.AddValue("server-mbps", "per-server access capacity", cp.serverMbps);
    cmd.AddValue("bg-load", "abstract: mean background load per cell (fraction of DL capacity)", ap.bgLoad);
    cmd.AddValue("outage-mtbf-s", "mean time between server outages (0: no outages)", outageMtbf);
    cmd.AddValue("outage-mttr-s", "mean outage duration", outageMttr);
    cmd.AddValue("bandwidth-mhz", "nr: channel bandwidth", np.bwMhz);
    cmd.AddValue("freq-ghz", "nr: carrier frequency (n78 = 3.5)", np.freqGhz);
    cmd.AddValue("numerology", "nr: numerology", np.numerology);
    cmd.AddValue("gnb-tx-dbm", "nr: gNB transmit power", np.gnbTxDbm);
    cmd.AddValue("scheduler", "nr: MAC scheduler TypeId", np.scheduler);
    cmd.AddValue("tdd-pattern", "nr: TDD pattern", np.pattern);
    cmd.AddValue("bg-ues", "nr: background UEs per cell", np.bgUes);
    cmd.AddValue("bg-rate-mbps", "nr: DL rate per background UE", np.bgRateMbps);
    cmd.AddValue("ue-speed", "nr: UE random-walk speed m/s (0 = stationary)", np.ueSpeed);
    cmd.AddValue("channel-update-ms", "nr: 3GPP channel (fading) update period", np.channelUpdateMs);
    cmd.AddValue("pkt", "payload bytes per packet / TCP chunk (0: 8900 abstract, 1400 nr)", g_pkt);
    cmd.AddValue("max-candidates", "candidate servers sent per decision", g_maxCandidates);
    cmd.AddValue("fail-ratio", "a flow fails if it delivers less than this share of its bytes", g_failRatio);
    cmd.AddValue("report-every", "seconds between outcome batches sent to the agent", g_reportEvery);
    cmd.AddValue("verbose", "progress output", g_verbose);
    cmd.Parse(argc, argv);
    std::signal(SIGSEGV, CrashHandler);
    std::signal(SIGABRT, CrashHandler);

    NS_ABORT_MSG_IF(rowsFile.empty() || serversFile.empty() || usersFile.empty(),
                    "--rows-file, --servers-file and --users-file are required");
    NS_ABORT_MSG_IF(g_net != "abstract" && g_net != "nr", "--net must be abstract or nr");
#if !ORCH_HAVE_NR
    NS_ABORT_MSG_IF(g_net == "nr", "--net=nr needs the 5G-LENA (nr) module in contrib/nr");
#endif
    RngSeedManager::SetSeed(1);
    RngSeedManager::SetRun(g_seed);
    // the abstract network uses jumbo frames (MTU 9000): ~6x fewer packets for the same bytes, with
    // the queue limit scaled so the buffers hold about the same number of bytes
    if (g_pkt == 0)
    {
        g_pkt = g_net == "abstract" ? 8900 : 1400;
    }
    g_queuePkts = g_pkt > 1500 ? 200 : 1000;
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(g_pkt));
    // ns-3.48 TcpSocketBase::PersistTimeout dereferences an empty transmit buffer when the
    // zero-window probe fires on an app-limited socket (crash seen in dynamic and nr runs).
    // Push the probe timer beyond any run length; a stalled flow then ends at its deadline.
    Config::SetDefaultFailSafe("ns3::TcpSocket::PersistTimeout", TimeValue(Seconds(1e6)));
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(4 * 1024 * 1024));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(4 * 1024 * 1024));
    g_useAgent = g_agent != "baseline" && g_agent != "static";
    ap.sites = np.sites = gnbs;
    np.isd = isd;
    np.backhaulMbps = ap.backhaulMbps;
    // backhaul (gNB -> UPF) delay: central UPF in the regional core (Toronto), or local breakout
    double bhMs = g_upf == "edge" ? 0.25
                                  : HaversineKm(45.4215, -75.6972, 43.6532, -79.3832) / kFiberKmPerMs + 0.25;
    ap.backhaulMs = np.backhaulMs = bhMs;

    auto wall0 = std::chrono::steady_clock::now();
    LoadServers(serversFile);
    std::map<int, std::tuple<double, double, int>> usersFileMap;
    LoadUsers(usersFile, usersFileMap);
    LoadRows(rowsFile);
    SelectRows(tStart, tEnd, maxRows);
    NS_ABORT_MSG_IF(g_replay.empty(), "no rows to replay in the selected window");
    AssignSites(gnbs, usersFileMap);

    g_ip.SetBase("172.16.0.0", "255.255.255.252");
    if (g_net == "abstract")
    {
        BuildAbstract(ap, cp);
    }
#if ORCH_HAVE_NR
    else
    {
        BuildNr(np, cp);
    }
#endif

    if (outageMtbf > 0)
    {
        g_mtbf = CreateObject<ExponentialRandomVariable>();
        g_mtbf->SetAttribute("Mean", DoubleValue(outageMtbf));
        g_mttr = CreateObject<ExponentialRandomVariable>();
        g_mttr->SetAttribute("Mean", DoubleValue(outageMttr));
        for (auto& [sid, s] : g_servers)
        {
            if (s.node)
            {
                Simulator::Schedule(Seconds(g_mtbf->GetValue()), &ToggleOutage, sid);
            }
        }
    }

    std::string cmdMk = "mkdir -p '" + outDir + "'";
    NS_ABORT_MSG_IF(std::system(cmdMk.c_str()) != 0, "cannot create " << outDir);
    OpenFlowLog(outDir);

    if (g_useAgent)
    {
        NS_ABORT_MSG_IF(!g_agentClient.Connect(g_host, g_port, 180),
                        "cannot connect to the agent on " << g_host << ":" << g_port);
        std::ostringstream o;
        o << "{\"type\":\"episode_start\",\"episode\":" << g_episode
          << ",\"training\":" << (g_training ? "true" : "false")
          << ",\"expected_decisions\":" << g_replay.size() << ",\"seed\":" << g_seed
          << ",\"net\":" << JsonStr(g_net) << "}";
        g_agentClient.Request(o.str());
    }

    // schedule rows: sim time = time_s - first + 1 s (UE attach / warm-up)
    g_timeOffset = g_rows[g_replay.front()].timeS - 1.0;
    g_lastRowTime = g_rows[g_replay.back()].timeS;
    std::map<int, int> perSecond;
    for (int i : g_replay)
    {
        const Row& r = g_rows[i];
        int k = perSecond[r.timeS]++;
        double t = r.timeS - g_timeOffset + 1e-4 * k;
        Simulator::Schedule(Seconds(t), &ProcessRow, i);
    }
    Simulator::Schedule(Seconds(g_lastRowTime - g_timeOffset + 0.5), &MarkAllScheduled);
    Simulator::Schedule(Seconds(g_lastRowTime - g_timeOffset + 1.0), &EndCheck);
    if (g_useAgent)
    {
        Simulator::Schedule(Seconds(g_reportEvery), &ReportTick);
    }
    Simulator::Stop(Seconds(g_lastRowTime - g_timeOffset + 200.0)); // hard stop (deadlines <= 120 s)
    std::cout << "running " << g_net << " network, agent " << g_agent << ", seed " << g_seed << "\n";
    Simulator::Run();

    for (size_t i = 0; i < g_flows.size(); ++i) // anything still open at the hard stop
    {
        if (!g_flows[i].done)
        {
            Finalize(static_cast<int>(i), true);
        }
    }
    if (g_useAgent)
    {
        FlushOutcomes();
        if (g_training)
        {
            std::string tr = g_agentClient.Request("{\"type\":\"train\",\"steps\":0}");
            std::cout << "train: " << tr.substr(0, 300) << "\n";
        }
        g_agentClient.Request("{\"type\":\"episode_end\"}");
        g_agentClient.Close();
    }
    g_flowLog.close();
    double wall =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    uint64_t failed = 0;
    for (auto& f : g_flows)
    {
        failed += f.failed ? 1 : 0;
    }
    std::ofstream info(outDir + "/run_info.json");
    info << "{\"agent\":" << JsonStr(g_agent) << ",\"net\":" << JsonStr(g_net) << ",\"upf\":"
         << JsonStr(g_upf) << ",\"seed\":" << g_seed << ",\"episode\":" << g_episode
         << ",\"training\":" << (g_training ? "true" : "false") << ",\"rows_file\":" << JsonStr(rowsFile)
         << ",\"t_start\":" << tStart << ",\"t_end\":" << tEnd << ",\"flows\":" << g_flows.size()
         << ",\"failed\":" << failed << ",\"invalid_decisions\":" << g_invalidDecisions
         << ",\"send_errors\":" << g_sendErrors << ",\"unmatched_rx_packets\":" << g_unmatchedRx
         << ",\"users\":" << g_users.size() << ",\"gnbs\":" << gnbs << ",\"backhaul_ms\":" << Num(bhMs)
         << ",\"bg_load\":" << Num(ap.bgLoad) << ",\"outage_mtbf_s\":" << Num(outageMtbf)
         << ",\"sim_seconds\":" << Num(Simulator::Now().GetSeconds()) << ",\"wall_seconds\":" << Num(wall)
         << "}\n";
    info.close();
    std::cout << "done: " << g_flows.size() << " flows (" << failed << " failed), invalid decisions "
              << g_invalidDecisions << ", wall " << wall << " s\n";
    Simulator::Destroy();
    return 0;
}
