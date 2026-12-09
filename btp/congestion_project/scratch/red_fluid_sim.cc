// BTP Semester 1 - Step 1: packet-level ground truth.
//
// Dumbbell: 3 TCP (CUBIC) senders + 1 Pareto ON/OFF UDP sender share one
// 10 Mbps / 20 ms bottleneck guarded by RED (byte mode, 25 KB buffer).
//
// Output files (written to the working directory, one set per run):
//   queue_depth.csv  time,bytes                 RED queue occupancy (every change)
//   drops.csv        time,dropped,reason,proto  reason: early|forced|overflow, proto: tcp|udp
//   cwnd.csv         time,flow,cwnd_bytes       per TCP flow
//   rtt.csv          time,flow,rtt_sec          per TCP flow (smoothed RTT estimate)
//   burst.csv        time,bytes                 every UDP burst packet sent (ground truth B(t))
//   red_stats.txt    QueueDisc statistics (drop counts by reason)
//
// Build:  ./ns3 build red_fluid_sim
// Run:    ./ns3 run "red_fluid_sim --seed=1 --paretoMeanOn=0.6" --cwd=<outdir>

#include "ns3/applications-module.h"
#include "ns3/core-module.h"
#include "ns3/internet-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/traffic-control-module.h"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("RedFluidExperiment");

std::ofstream g_queueLog;
std::ofstream g_dropLog;
std::ofstream g_cwndLog;
std::ofstream g_rttLog;
std::ofstream g_burstLog;

static void
QueueDepthTracer(uint32_t oldVal, uint32_t newVal)
{
    g_queueLog << Simulator::Now().GetSeconds() << "," << newVal << "\n";
}

static void
DropTracer(Ptr<const QueueDiscItem> item, const char* reason)
{
    std::string r(reason);
    std::string tag = "overflow"; // QueueDisc::INTERNAL_QUEUE_DROP: the 25 KB buffer is full
    if (r == RedQueueDisc::UNFORCED_DROP)
    {
        tag = "early"; // RED probabilistic drop, avg between MinTh and 2*MaxTh
    }
    else if (r == RedQueueDisc::FORCED_DROP)
    {
        tag = "forced"; // avg above 2*MaxTh (gentle mode)
    }
    std::string proto = "other";
    Ptr<const Ipv4QueueDiscItem> ipItem = DynamicCast<const Ipv4QueueDiscItem>(item);
    if (ipItem)
    {
        uint8_t p = ipItem->GetHeader().GetProtocol();
        proto = (p == 6) ? "tcp" : (p == 17 ? "udp" : "other");
    }
    g_dropLog << Simulator::Now().GetSeconds() << ",1," << tag << "," << proto << "\n";
}

static void
CwndTracer(uint32_t flow, uint32_t oldVal, uint32_t newVal)
{
    g_cwndLog << Simulator::Now().GetSeconds() << "," << flow << "," << newVal << "\n";
}

static void
RttTracer(uint32_t flow, Time oldVal, Time newVal)
{
    g_rttLog << Simulator::Now().GetSeconds() << "," << flow << "," << newVal.GetSeconds()
             << "\n";
}

static void
BurstTxTracer(Ptr<const Packet> p)
{
    g_burstLog << Simulator::Now().GetSeconds() << "," << p->GetSize() << "\n";
}

// Each TCP source node owns exactly one socket (its BulkSend client), so
// SocketList/0 is the sender. Called just after the application starts.
static void
ConnectSocketTraces(Ptr<Node> node, uint32_t flow)
{
    std::string base =
        "/NodeList/" + std::to_string(node->GetId()) + "/$ns3::TcpL4Protocol/SocketList/0/";
    Config::ConnectWithoutContext(base + "CongestionWindow", MakeBoundCallback(&CwndTracer, flow));
    Config::ConnectWithoutContext(base + "RTT", MakeBoundCallback(&RttTracer, flow));
}

static std::vector<std::string>
SplitCsv(const std::string& s)
{
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ','))
    {
        if (!item.empty())
        {
            out.push_back(item);
        }
    }
    return out;
}

int
main(int argc, char* argv[])
{
    std::string bottleneckBw = "10Mbps";
    std::string bottleneckDelay = "20ms";
    std::string accessDelays = "2ms,10ms,40ms"; // one per TCP flow -> RTTs 48, 64, 124 ms
    double flowStagger = 0.4;                   // seconds between TCP flow starts
    double paretoMeanOn = 0.6;                  // seconds
    double paretoMeanOff = 1.5;                 // seconds
    double paretoShape = 1.5;                   // must be > 1 for a finite mean
    std::string burstBw = "8Mbps";
    double qw = 0.02; // RED EWMA weight (ns-3 default 0.002 is too slow, see notes)
    double simTime = 30.0;
    uint32_t seed = 1;

    CommandLine cmd(__FILE__);
    cmd.AddValue("bottleneckBw", "Bottleneck link bandwidth", bottleneckBw);
    cmd.AddValue("bottleneckDelay", "Bottleneck one-way delay", bottleneckDelay);
    cmd.AddValue("accessDelays", "Comma-separated sender access delays, one per TCP flow",
                 accessDelays);
    cmd.AddValue("flowStagger", "Seconds between TCP flow start times", flowStagger);
    cmd.AddValue("paretoMeanOn", "Mean ON duration (s) for Pareto cross traffic", paretoMeanOn);
    cmd.AddValue("paretoMeanOff", "Mean OFF duration (s) for Pareto cross traffic", paretoMeanOff);
    cmd.AddValue("paretoShape", "Pareto shape parameter (>1)", paretoShape);
    cmd.AddValue("burstBw", "Burst source bandwidth", burstBw);
    cmd.AddValue("qw", "RED queue weight QW", qw);
    cmd.AddValue("simTime", "Simulation duration in seconds", simTime);
    cmd.AddValue("seed", "Random seed / run index", seed);
    cmd.Parse(argc, argv);

    NS_ABORT_MSG_IF(paretoShape <= 1.0, "paretoShape must be > 1");
    std::vector<std::string> delays = SplitCsv(accessDelays);
    NS_ABORT_MSG_IF(delays.empty(), "accessDelays must list at least one delay");
    uint32_t nTcp = delays.size();

    // Independent random streams per seed
    SeedManager::SetSeed(1);
    SeedManager::SetRun(seed);
    Time::SetResolution(Time::NS);

    // 1000-byte segments: on the wire 1000 + 20 IP + 20 TCP + 12 timestamp = 1052 B
    Config::SetDefault("ns3::TcpSocket::SegmentSize", UintegerValue(1000));
    Config::SetDefault("ns3::TcpSocket::SndBufSize", UintegerValue(1 << 20));
    Config::SetDefault("ns3::TcpSocket::RcvBufSize", UintegerValue(1 << 20));

    g_queueLog.open("queue_depth.csv");
    g_dropLog.open("drops.csv");
    g_cwndLog.open("cwnd.csv");
    g_rttLog.open("rtt.csv");
    g_burstLog.open("burst.csv");
    for (std::ofstream* f : {&g_queueLog, &g_dropLog, &g_cwndLog, &g_rttLog, &g_burstLog})
    {
        *f << std::fixed << std::setprecision(6); // microsecond timestamps
    }
    g_queueLog << "time,bytes\n";
    g_dropLog << "time,dropped,reason,proto\n";
    g_cwndLog << "time,flow,cwnd_bytes\n";
    g_rttLog << "time,flow,rtt_sec\n";
    g_burstLog << "time,bytes\n";

    // 1. Nodes: nTcp TCP senders + 1 UDP sender, matching sinks
    uint32_t nSrc = nTcp + 1;
    NodeContainer srcNodes, routerNodes, sinkNodes;
    srcNodes.Create(nSrc);
    routerNodes.Create(2);
    sinkNodes.Create(nSrc);

    // 2. Links
    PointToPointHelper bottleneckLink;
    bottleneckLink.SetDeviceAttribute("DataRate", StringValue(bottleneckBw));
    bottleneckLink.SetChannelAttribute("Delay", StringValue(bottleneckDelay));
    // Keep the NetDevice's own queue at 1 packet so the RED queue disc IS the
    // bottleneck buffer (no hidden second queue below RED).
    bottleneckLink.SetQueue("ns3::DropTailQueue<Packet>", "MaxSize", StringValue("1p"));

    NetDeviceContainer dR0R1 = bottleneckLink.Install(routerNodes.Get(0), routerNodes.Get(1));

    std::vector<NetDeviceContainer> srcDevs, sinkDevs;
    for (uint32_t i = 0; i < nSrc; ++i)
    {
        PointToPointHelper access;
        access.SetDeviceAttribute("DataRate", StringValue("100Mbps"));
        // TCP flow i uses its own sender-side delay; the UDP sender uses 2 ms
        access.SetChannelAttribute("Delay", StringValue(i < nTcp ? delays[i] : "2ms"));
        srcDevs.push_back(access.Install(srcNodes.Get(i), routerNodes.Get(0)));

        PointToPointHelper sinkAccess;
        sinkAccess.SetDeviceAttribute("DataRate", StringValue("100Mbps"));
        sinkAccess.SetChannelAttribute("Delay", StringValue("2ms"));
        sinkDevs.push_back(sinkAccess.Install(routerNodes.Get(1), sinkNodes.Get(i)));
    }

    // 3. Internet stack
    InternetStackHelper stack;
    stack.Install(srcNodes);
    stack.Install(routerNodes);
    stack.Install(sinkNodes);

    // 4. RED in byte mode. Installed before addressing so it replaces the default qdisc.
    TrafficControlHelper tch;
    tch.SetRootQueueDisc("ns3::RedQueueDisc",
                         "MaxSize", QueueSizeValue(QueueSize("25000B")),
                         "MinTh", DoubleValue(5000),
                         "MaxTh", DoubleValue(15000),
                         "QW", DoubleValue(qw),
                         "LInterm", DoubleValue(50), // max_p = 1/50 = 0.02
                         "MeanPktSize", UintegerValue(1000),
                         "LinkBandwidth", DataRateValue(DataRate(bottleneckBw)),
                         "LinkDelay", TimeValue(Time(bottleneckDelay)));
    QueueDiscContainer qd = tch.Install(dR0R1.Get(0));
    qd.Get(0)->TraceConnectWithoutContext("BytesInQueue", MakeCallback(&QueueDepthTracer));
    qd.Get(0)->TraceConnectWithoutContext("DropBeforeEnqueue", MakeCallback(&DropTracer));

    // 5. Addressing
    Ipv4AddressHelper address;
    address.SetBase("10.1.0.0", "255.255.255.0");
    address.Assign(dR0R1);
    std::vector<Ipv4InterfaceContainer> sinkIfs;
    for (uint32_t i = 0; i < nSrc; ++i)
    {
        std::string a = "10.2." + std::to_string(i) + ".0";
        address.SetBase(a.c_str(), "255.255.255.0");
        address.Assign(srcDevs[i]);
        std::string b = "10.3." + std::to_string(i) + ".0";
        address.SetBase(b.c_str(), "255.255.255.0");
        sinkIfs.push_back(address.Assign(sinkDevs[i]));
    }
    Ipv4GlobalRoutingHelper::PopulateRoutingTables();

    // 6. Long-lived TCP flows, staggered so they do not move in lock-step
    uint16_t tcpPort = 50000;
    for (uint32_t i = 0; i < nTcp; ++i)
    {
        PacketSinkHelper sinkHelper("ns3::TcpSocketFactory",
                                    InetSocketAddress(Ipv4Address::GetAny(), tcpPort));
        ApplicationContainer sinkApp = sinkHelper.Install(sinkNodes.Get(i));
        sinkApp.Start(Seconds(0.0));
        sinkApp.Stop(Seconds(simTime));

        BulkSendHelper src("ns3::TcpSocketFactory",
                           InetSocketAddress(sinkIfs[i].GetAddress(1), tcpPort));
        src.SetAttribute("SendSize", UintegerValue(1000));
        src.SetAttribute("MaxBytes", UintegerValue(0));
        ApplicationContainer srcApp = src.Install(srcNodes.Get(i));
        double start = 0.5 + i * flowStagger;
        srcApp.Start(Seconds(start));
        srcApp.Stop(Seconds(simTime));
        Simulator::Schedule(Seconds(start + 0.001), &ConnectSocketTraces, srcNodes.Get(i), i);
    }

    // 7. Pareto ON/OFF UDP bursts (the unresponsive "fire hose")
    uint16_t udpPort = 50001;
    PacketSinkHelper udpSinkHelper("ns3::UdpSocketFactory",
                                   InetSocketAddress(Ipv4Address::GetAny(), udpPort));
    ApplicationContainer udpSinkApp = udpSinkHelper.Install(sinkNodes.Get(nTcp));
    udpSinkApp.Start(Seconds(0.0));
    udpSinkApp.Stop(Seconds(simTime));

    // Pareto mean = Scale * Shape / (Shape - 1)  =>  Scale = Mean * (Shape - 1) / Shape
    double onScale = paretoMeanOn * (paretoShape - 1.0) / paretoShape;
    double offScale = paretoMeanOff * (paretoShape - 1.0) / paretoShape;
    std::string onTimeStr = "ns3::ParetoRandomVariable[Scale=" + std::to_string(onScale) +
                            "|Shape=" + std::to_string(paretoShape) + "]";
    std::string offTimeStr = "ns3::ParetoRandomVariable[Scale=" + std::to_string(offScale) +
                             "|Shape=" + std::to_string(paretoShape) + "]";

    OnOffHelper udpBurstHelper("ns3::UdpSocketFactory",
                               InetSocketAddress(sinkIfs[nTcp].GetAddress(1), udpPort));
    udpBurstHelper.SetAttribute("OnTime", StringValue(onTimeStr));
    udpBurstHelper.SetAttribute("OffTime", StringValue(offTimeStr));
    udpBurstHelper.SetAttribute("DataRate", StringValue(burstBw));
    udpBurstHelper.SetAttribute("PacketSize", UintegerValue(1000));
    ApplicationContainer udpBurstApp = udpBurstHelper.Install(srcNodes.Get(nTcp));
    udpBurstApp.Get(0)->TraceConnectWithoutContext("Tx", MakeCallback(&BurstTxTracer));
    udpBurstApp.Start(Seconds(2.0));
    udpBurstApp.Stop(Seconds(simTime));

    Simulator::Stop(Seconds(simTime));
    Simulator::Run();

    std::ofstream stats("red_stats.txt");
    stats << qd.Get(0)->GetStats() << std::endl;
    stats.close();

    Simulator::Destroy();

    g_queueLog.close();
    g_dropLog.close();
    g_cwndLog.close();
    g_rttLog.close();
    g_burstLog.close();
    return 0;
}
