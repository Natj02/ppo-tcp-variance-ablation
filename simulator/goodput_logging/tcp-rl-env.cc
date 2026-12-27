/* -*-  Mode: C++; c-file-style: "gnu"; indent-tabs-mode:nil; -*- */
/*
 * Copyright (c) 2018 Technische Universität Berlin
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License version 2 as
 * published by the Free Software Foundation;
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
 *
 * Author: Piotr Gawlowicz <gawlowicz@tkn.tu-berlin.de>
 */

#include "tcp-rl-env.h"

#include "ns3/core-module.h"
#include "ns3/log.h"
#include "ns3/object.h"
#include "ns3/simulator.h"
#include "ns3/tcp-header.h"
#include "ns3/tcp-socket-base.h"

#include <numeric>
#include <vector>

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("ns3::TcpGymEnv");
NS_OBJECT_ENSURE_REGISTERED(TcpGymEnv);

TcpGymEnv::TcpGymEnv()
{
    NS_LOG_FUNCTION(this);
    SetOpenGymInterface(OpenGymInterface::Get());
}

TcpGymEnv::~TcpGymEnv()
{
    NS_LOG_FUNCTION(this);
}

TypeId
TcpGymEnv::GetTypeId(void)
{
    static TypeId tid = TypeId("ns3::TcpGymEnv").SetParent<OpenGymEnv>().SetGroupName("OpenGym");

    return tid;
}

void
TcpGymEnv::DoDispose()
{
    NS_LOG_FUNCTION(this);
}

void
TcpGymEnv::SetNodeId(uint32_t id)
{
    NS_LOG_FUNCTION(this);
    m_nodeId = id;
}

void
TcpGymEnv::SetSocketUuid(uint32_t id)
{
    NS_LOG_FUNCTION(this);
    m_socketUuid = id;
}

std::string
TcpGymEnv::GetTcpCongStateName(const TcpSocketState::TcpCongState_t state)
{
    std::string stateName = "UNKNOWN";
    switch (state)
    {
    case TcpSocketState::CA_OPEN:
        stateName = "CA_OPEN";
        break;
    case TcpSocketState::CA_DISORDER:
        stateName = "CA_DISORDER";
        break;
    case TcpSocketState::CA_CWR:
        stateName = "CA_CWR";
        break;
    case TcpSocketState::CA_RECOVERY:
        stateName = "CA_RECOVERY";
        break;
    case TcpSocketState::CA_LOSS:
        stateName = "CA_LOSS";
        break;
    case TcpSocketState::CA_LAST_STATE:
        stateName = "CA_LAST_STATE";
        break;
    default:
        stateName = "UNKNOWN";
        break;
    }
    return stateName;
}

std::string
TcpGymEnv::GetTcpCAEventName(const TcpSocketState::TcpCAEvent_t event)
{
    std::string eventName = "UNKNOWN";
    switch (event)
    {
    case TcpSocketState::CA_EVENT_TX_START:
        eventName = "CA_EVENT_TX_START";
        break;
    case TcpSocketState::CA_EVENT_CWND_RESTART:
        eventName = "CA_EVENT_CWND_RESTART";
        break;
    case TcpSocketState::CA_EVENT_COMPLETE_CWR:
        eventName = "CA_EVENT_COMPLETE_CWR";
        break;
    case TcpSocketState::CA_EVENT_LOSS:
        eventName = "CA_EVENT_LOSS";
        break;
    case TcpSocketState::CA_EVENT_ECN_NO_CE:
        eventName = "CA_EVENT_ECN_NO_CE";
        break;
    case TcpSocketState::CA_EVENT_ECN_IS_CE:
        eventName = "CA_EVENT_ECN_IS_CE";
        break;
    case TcpSocketState::CA_EVENT_DELAYED_ACK:
        eventName = "CA_EVENT_DELAYED_ACK";
        break;
    case TcpSocketState::CA_EVENT_NON_DELAYED_ACK:
        eventName = "CA_EVENT_NON_DELAYED_ACK";
        break;
    default:
        eventName = "UNKNOWN";
        break;
    }
    return eventName;
}

/*
Define action space
*/
Ptr<OpenGymSpace>
TcpGymEnv::GetActionSpace()
{
    // Continuous multiplicative adjustment factor a in [-1, 1] (Section 3.2.1)
    uint32_t parameterNum = 1;
    float low = -1.0;
    float high = 1.0;
    std::vector<uint32_t> shape = {
        parameterNum,
    };
    std::string dtype = TypeNameGet<float>();
    Ptr<OpenGymBoxSpace> box = CreateObject<OpenGymBoxSpace>(low, high, shape, dtype);
    NS_LOG_INFO("MyGetActionSpace: " << box);
    return box;
}

/*
Define game over condition
*/
bool
TcpGymEnv::GetGameOver()
{
    m_isGameOver = false;
    bool test = false;
    static float stepCounter = 0.0;
    stepCounter += 1;
    if (stepCounter == 10 && test)
    {
        m_isGameOver = true;
    }
    NS_LOG_INFO("MyGetGameOver: " << m_isGameOver);
    return m_isGameOver;
}

/*
Define reward function
*/
float
TcpGymEnv::GetReward()
{
    NS_LOG_INFO("MyGetReward: " << m_envReward);
    return m_envReward;
}

/*
Define extra info. Optional
*/
std::string
TcpGymEnv::GetExtraInfo()
{
    NS_LOG_INFO("MyGetExtraInfo: " << m_info);
    return m_info;
}

/*
Execute received actions
*/
bool
TcpGymEnv::ExecuteActions(Ptr<OpenGymDataContainer> action)
{
    Ptr<OpenGymBoxContainer<float>> box = DynamicCast<OpenGymBoxContainer<float>>(action);
    if (!box)
    {
        NS_LOG_WARN("ExecuteActions: action cast failed");
        return true;
    }
    double a = box->GetValue(0);
    if (a > 1.0)
    {
        a = 1.0;
    }
    if (a < -1.0)
    {
        a = -1.0;
    }

    // Store the factor; the actual window update is applied in IncreaseWindow,
    // where the real current tcb->m_cWnd is available (Section 3.2.1).
    m_lastAction = a;

    NS_LOG_INFO("MyExecuteActions: a=" << a);
    return true;
}

NS_OBJECT_ENSURE_REGISTERED(TcpEventGymEnv);

TcpEventGymEnv::TcpEventGymEnv()
    : TcpGymEnv()
{
    NS_LOG_FUNCTION(this);
}

TcpEventGymEnv::~TcpEventGymEnv()
{
    NS_LOG_FUNCTION(this);
}

TypeId
TcpEventGymEnv::GetTypeId(void)
{
    static TypeId tid = TypeId("ns3::TcpEventGymEnv")
                            .SetParent<TcpGymEnv>()
                            .SetGroupName("OpenGym")
                            .AddConstructor<TcpEventGymEnv>();

    return tid;
}

void
TcpEventGymEnv::DoDispose()
{
    NS_LOG_FUNCTION(this);
}

void
TcpEventGymEnv::SetReward(float value)
{
    NS_LOG_FUNCTION(this);
    m_reward = value;
}

void
TcpEventGymEnv::SetPenalty(float value)
{
    NS_LOG_FUNCTION(this);
    m_penalty = value;
}

/*
Define observation space
*/
Ptr<OpenGymSpace>
TcpEventGymEnv::GetObservationSpace()
{
    // socket unique ID
    // tcp env type: event-based = 0 / time-based = 1
    // sim time in us
    // node ID
    // ssThresh
    // cWnd
    // segmentSize
    // segmentsAcked
    // bytesInFlight
    // rtt in us
    // min rtt in us
    // called func
    // congetsion algorithm (CA) state
    // CA event
    // ECN state
    uint32_t parameterNum = 15;
    float low = 0.0;
    float high = 1000000000.0;
    std::vector<uint32_t> shape = {
        parameterNum,
    };
    std::string dtype = TypeNameGet<uint64_t>();

    Ptr<OpenGymBoxSpace> box = CreateObject<OpenGymBoxSpace>(low, high, shape, dtype);
    NS_LOG_INFO("MyGetObservationSpace: " << box);
    return box;
}

/*
Collect observations
*/
Ptr<OpenGymDataContainer>
TcpEventGymEnv::GetObservation()
{
    uint32_t parameterNum = 15;
    std::vector<uint32_t> shape = {
        parameterNum,
    };

    Ptr<OpenGymBoxContainer<uint64_t>> box = CreateObject<OpenGymBoxContainer<uint64_t>>(shape);

    box->AddValue(m_socketUuid);
    box->AddValue(0);
    box->AddValue(Simulator::Now().GetMicroSeconds());
    box->AddValue(m_nodeId);
    box->AddValue(m_tcb->m_ssThresh);
    box->AddValue(m_tcb->m_cWnd);
    box->AddValue(m_tcb->m_segmentSize);
    box->AddValue(m_segmentsAcked);
    box->AddValue(m_bytesInFlight);
    box->AddValue(m_rtt.GetMicroSeconds());
    box->AddValue(m_tcb->m_minRtt.GetMicroSeconds());
    box->AddValue(m_calledFunc);
    box->AddValue(m_tcb->m_congState);
    box->AddValue(m_event);
    box->AddValue(m_tcb->m_ecnState);

    // Print data
    NS_LOG_INFO("MyGetObservation: " << box);
    return box;
}

void
TcpEventGymEnv::TxPktTrace(Ptr<const Packet>, const TcpHeader&, Ptr<const TcpSocketBase>)
{
    NS_LOG_FUNCTION(this);
}

void
TcpEventGymEnv::RxPktTrace(Ptr<const Packet>, const TcpHeader&, Ptr<const TcpSocketBase>)
{
    NS_LOG_FUNCTION(this);
}

uint32_t
TcpEventGymEnv::GetSsThresh(Ptr<const TcpSocketState> tcb, uint32_t bytesInFlight)
{
    NS_LOG_FUNCTION(this);
    m_envReward = m_penalty;
    NS_LOG_INFO(Simulator::Now() << " Node: " << m_nodeId
                                 << " GetSsThresh, BytesInFlight: " << bytesInFlight);
    m_calledFunc = CalledFunc_t::GET_SS_THRESH;
    m_info = "GetSsThresh";
    m_tcb = tcb;
    m_bytesInFlight = bytesInFlight;
    Notify();
    uint32_t segSize = tcb->m_segmentSize;
    uint32_t ssThresh = std::max(2u * segSize, bytesInFlight / 2);
    return ssThresh;
}

void
TcpEventGymEnv::IncreaseWindow(Ptr<TcpSocketState> tcb, uint32_t segmentsAcked)
{
    NS_LOG_FUNCTION(this);
    // pkt was acked, so reward
    m_envReward = m_reward;

    NS_LOG_INFO(Simulator::Now() << " Node: " << m_nodeId
                                 << " IncreaseWindow, SegmentsAcked: " << segmentsAcked);
    m_calledFunc = CalledFunc_t::INCREASE_WINDOW;
    m_info = "IncreaseWindow";
    m_tcb = tcb;
    m_segmentsAcked = segmentsAcked;
    Notify();
    // action: multiplicative update on the REAL current window (Section 3.2.1)
    double a = m_lastAction;
    double factor = (a >= 0.0) ? (1.0 + a) : (1.0 / (1.0 - a));
    uint32_t segSize = tcb->m_segmentSize;
    double newCwnd = tcb->m_cWnd.Get() * factor;
    if (newCwnd < segSize)
    {
        newCwnd = segSize;
    }
    // cap cwnd to prevent runaway growth that poisons the interval target (Section 3.2.1)
    double maxCwnd = 200.0 * segSize;
    if (newCwnd > maxCwnd)
    {
        newCwnd = maxCwnd;
    }
    tcb->m_cWnd = (uint32_t)newCwnd;
    NS_LOG_INFO("ApplyWindow: a=" << a << " factor=" << factor << " cwnd -> " << tcb->m_cWnd);
}

void
TcpEventGymEnv::PktsAcked(Ptr<TcpSocketState> tcb, uint32_t segmentsAcked, const Time& rtt)
{
    NS_LOG_FUNCTION(this);
    NS_LOG_INFO(Simulator::Now() << " Node: " << m_nodeId << " PktsAcked, SegmentsAcked: "
                                 << segmentsAcked << " Rtt: " << rtt);
    m_calledFunc = CalledFunc_t::PKTS_ACKED;
    m_info = "PktsAcked";
    m_tcb = tcb;
    m_segmentsAcked = segmentsAcked;
    m_rtt = rtt;
}

void
TcpEventGymEnv::CongestionStateSet(Ptr<TcpSocketState> tcb,
                                   const TcpSocketState::TcpCongState_t newState)
{
    NS_LOG_FUNCTION(this);
    std::string stateName = GetTcpCongStateName(newState);
    NS_LOG_INFO(Simulator::Now() << " Node: " << m_nodeId << " CongestionStateSet: " << newState
                                 << " " << stateName);

    m_calledFunc = CalledFunc_t::CONGESTION_STATE_SET;
    m_info = "CongestionStateSet";
    m_tcb = tcb;
    m_newState = newState;
}

void
TcpEventGymEnv::CwndEvent(Ptr<TcpSocketState> tcb, const TcpSocketState::TcpCAEvent_t event)
{
    NS_LOG_FUNCTION(this);
    std::string eventName = GetTcpCAEventName(event);
    NS_LOG_INFO(Simulator::Now() << " Node: " << m_nodeId << " CwndEvent: " << event << " "
                                 << eventName);

    m_calledFunc = CalledFunc_t::CWND_EVENT;
    m_info = "CwndEvent";
    m_tcb = tcb;
    m_event = event;
}

NS_OBJECT_ENSURE_REGISTERED(TcpTimeStepGymEnv);

TcpTimeStepGymEnv::TcpTimeStepGymEnv()
    : TcpGymEnv()
{
    NS_LOG_FUNCTION(this);
    m_envReward = 0.0;
}

TcpTimeStepGymEnv::TcpTimeStepGymEnv(Time timeStep)
    : TcpGymEnv()
{
    NS_LOG_FUNCTION(this);
    // timeStep is ignored: interval is now one window of acks (per-RTT), Section 3.2.1
    m_envReward = 0.0;
}

void
TcpTimeStepGymEnv::StartInterval()
{
    NS_LOG_FUNCTION(this);
    m_intervalBytesAcked = 0;
    m_intervalStart = Simulator::Now();
    m_intervalClosed = false;
    uint32_t seg = (m_tcb) ? m_tcb->m_segmentSize : 1;
    uint32_t cwnd = (m_tcb) ? m_tcb->m_cWnd.Get() : seg;
    m_intervalTargetBytes = (cwnd > seg) ? cwnd : seg;
    // safety cap: never require more than N segments' worth of acks to close an interval
    uint64_t maxTarget = (uint64_t)m_cwndCapSegs * seg;
    if (m_intervalTargetBytes > maxTarget)
    {
        m_intervalTargetBytes = maxTarget;
    }
    // arm watchdog: if acks stall, force a step after m_maxInterval
    Simulator::Cancel(m_timeoutEvent);
    m_timeoutEvent = Simulator::Schedule(m_maxInterval, &TcpTimeStepGymEnv::IntervalTimeout, this);
}

void
TcpTimeStepGymEnv::IntervalTimeout()
{
    NS_LOG_FUNCTION(this);
    if (m_intervalClosed || !m_started)
    {
        return;
    }
    m_intervalClosed = true;
    NS_LOG_INFO("IntervalTimeout: acks stalled, forcing step");
    Notify();        // force an observation so the agent isn't blocked
    StartInterval(); // re-arm for the next interval
}

TcpTimeStepGymEnv::~TcpTimeStepGymEnv()
{
    NS_LOG_FUNCTION(this);
}

TypeId
TcpTimeStepGymEnv::GetTypeId(void)
{
    static TypeId tid = TypeId("ns3::TcpTimeStepGymEnv")
                            .SetParent<TcpGymEnv>()
                            .SetGroupName("OpenGym")
                            .AddConstructor<TcpTimeStepGymEnv>()
                            .AddAttribute("CwndCapSegs",
                                          "Maximum congestion window in segments",
                                          UintegerValue(1500),
                                          MakeUintegerAccessor(&TcpTimeStepGymEnv::m_cwndCapSegs),
                                          MakeUintegerChecker<uint32_t>(1, 100000));
    return tid;
}

void
TcpTimeStepGymEnv::DoDispose()
{
    NS_LOG_FUNCTION(this);
}

/*
Define observation space
*/
Ptr<OpenGymSpace>
TcpTimeStepGymEnv::GetObservationSpace()
{
    // RAW telemetry (features computed in Python). Order MUST match features.py:
    // [0] segSizeBytes  [1] intervalSec  [2] rttMeanMs  [3] latencyGradientMsPerSec
    // [4] minRttMs      [5] bytesSent    [6] bytesAcked [7] pktsSent
    // [8] pktsAcked     [9] lossCount    [10] cwndBytes [11] throughputMbps
    uint32_t parameterNum = 12;
    float low = -1000000000.0;
    float high = 1000000000.0;
    std::vector<uint32_t> shape = {
        parameterNum,
    };
    std::string dtype = TypeNameGet<double>();
    Ptr<OpenGymBoxSpace> box = CreateObject<OpenGymBoxSpace>(low, high, shape, dtype);
    NS_LOG_INFO("MyGetObservationSpace: " << box);
    return box;
}

/*
Collect observations
*/
Ptr<OpenGymDataContainer>
TcpTimeStepGymEnv::GetObservation()
{
    uint32_t parameterNum = 12;
    std::vector<uint32_t> shape = {
        parameterNum,
    };
    Ptr<OpenGymBoxContainer<double>> box = CreateObject<OpenGymBoxContainer<double>>(shape);

    double intervalSec = (Simulator::Now() - m_intervalStart).GetSeconds();
    if (intervalSec <= 0.0)
    {
        intervalSec = 1e-6;
    } // guard against div-by-zero
    double segSize = m_tcb->m_segmentSize;

    double rttMeanMs = 0.0;
    if (m_rttSampleNum)
    {
        rttMeanMs = (m_rttSum / m_rttSampleNum).GetMicroSeconds() / 1000.0;
    }
    double minRttMs = m_tcb->m_minRtt.GetMicroSeconds() / 1000.0;

    double bytesAcked = (double)m_intervalBytesAcked;
    double pktsAcked = (segSize > 0.0) ? (bytesAcked / segSize) : 0.0;
    double pktsSent = (double)m_interTxTimeNum;
    double bytesSent = pktsSent * segSize;

    double throughputMbps = (intervalSec > 0.0) ? (bytesAcked * 8.0 / intervalSec / 1e6) : 0.0;
    double cwndBytes = m_tcb->m_cWnd;

    // within-interval latency gradient (Table 3.2.1):
    // least-squares slope of RTT(ms) vs time(s) over all samples in the interval
    double latencyGradient = 0.0;
    if (m_rttSamples.size() >= 2)
    {
        double n = (double)m_rttSamples.size();
        double sumT = 0.0, sumY = 0.0;
        for (auto& s : m_rttSamples)
        {
            sumT += s.first.GetSeconds();
            sumY += s.second.GetMicroSeconds() / 1000.0; // ms
        }
        double meanT = sumT / n;
        double meanY = sumY / n;
        double num = 0.0, den = 0.0;
        for (auto& s : m_rttSamples)
        {
            double dt = s.first.GetSeconds() - meanT;
            double dy = (s.second.GetMicroSeconds() / 1000.0) - meanY;
            num += dt * dy;
            den += dt * dt;
        }
        if (den > 0.0)
        {
            latencyGradient = num / den; // ms per second
        }
    }

    box->AddValue(segSize);             // [0]
    box->AddValue(intervalSec);         // [1]
    box->AddValue(rttMeanMs);           // [2]
    box->AddValue(latencyGradient);     // [3]
    box->AddValue(minRttMs);            // [4]
    box->AddValue(bytesSent);           // [5]
    box->AddValue(bytesAcked);          // [6]
    box->AddValue(pktsSent);            // [7]
    box->AddValue(pktsAcked);           // [8]
    box->AddValue((double)m_lossCount); // [9]
    box->AddValue(cwndBytes);           // [10]
    box->AddValue(throughputMbps);      // [11]

    NS_LOG_INFO("MyGetObservation: " << box);

    m_prevAvgRtt = (m_rttSampleNum) ? (m_rttSum / m_rttSampleNum) : MicroSeconds(0.0);
    m_lossCount = 0;
    m_bytesInFlight.clear();
    m_segmentsAcked.clear();
    m_rttSampleNum = 0;
    m_rttSum = MicroSeconds(0.0);
    m_rttSamples.clear();
    m_interTxTimeNum = 0;
    m_interTxTimeSum = MicroSeconds(0.0);
    m_interRxTimeNum = 0;
    m_interRxTimeSum = MicroSeconds(0.0);
    return box;
}

void
TcpTimeStepGymEnv::TxPktTrace(Ptr<const Packet>, const TcpHeader&, Ptr<const TcpSocketBase>)
{
    NS_LOG_FUNCTION(this);
    if (m_lastPktTxTime > MicroSeconds(0.0))
    {
        Time interTxTime = Simulator::Now() - m_lastPktTxTime;
        m_interTxTimeSum += interTxTime;
        m_interTxTimeNum++;
    }

    m_lastPktTxTime = Simulator::Now();
}

void
TcpTimeStepGymEnv::RxPktTrace(Ptr<const Packet>, const TcpHeader&, Ptr<const TcpSocketBase>)
{
    NS_LOG_FUNCTION(this);
    if (m_lastPktRxTime > MicroSeconds(0.0))
    {
        Time interRxTime = Simulator::Now() - m_lastPktRxTime;
        m_interRxTimeSum += interRxTime;
        m_interRxTimeNum++;
    }

    m_lastPktRxTime = Simulator::Now();
}

uint32_t
TcpTimeStepGymEnv::GetSsThresh(Ptr<const TcpSocketState> tcb, uint32_t bytesInFlight)
{
    NS_LOG_FUNCTION(this);
    NS_LOG_INFO(Simulator::Now() << " Node: " << m_nodeId
                                 << " GetSsThresh, BytesInFlight: " << bytesInFlight);
    m_tcb = tcb;
    m_bytesInFlight.push_back(bytesInFlight);
    // standard multiplicative decrease: new ssThresh = half of flight size,
    // floored at two segments (RFC 5681)
    uint32_t segSize = tcb->m_segmentSize;
    uint32_t ssThresh = std::max(2u * segSize, bytesInFlight / 2);
    return ssThresh;
}

void
TcpTimeStepGymEnv::IncreaseWindow(Ptr<TcpSocketState> tcb, uint32_t segmentsAcked)
{
    NS_LOG_FUNCTION(this);
    NS_LOG_INFO(Simulator::Now() << " Node: " << m_nodeId
                                 << " IncreaseWindow, SegmentsAcked: " << segmentsAcked);
    m_tcb = tcb;
    m_segmentsAcked.push_back(segmentsAcked);
    m_bytesInFlight.push_back(tcb->m_bytesInFlight);

    // action: multiplicative update on the REAL current window (Section 3.2.1)
    double a = m_lastAction;
    double factor = (a >= 0.0) ? (1.0 + a) : (1.0 / (1.0 - a));
    uint32_t segSize = tcb->m_segmentSize;
    double newCwnd = tcb->m_cWnd.Get() * factor;
    if (newCwnd < segSize)
    {
        newCwnd = segSize;
    }
    // cap cwnd to prevent runaway growth that poisons the interval target (Section 3.2.1)
    double maxCwnd = (double)m_cwndCapSegs * segSize;
    if (newCwnd > maxCwnd)
    {
        newCwnd = maxCwnd;
    }
    tcb->m_cWnd = (uint32_t)newCwnd;
    NS_LOG_INFO("ApplyWindow: a=" << a << " factor=" << factor << " cwnd -> " << tcb->m_cWnd);
}

void
TcpTimeStepGymEnv::PktsAcked(Ptr<TcpSocketState> tcb, uint32_t segmentsAcked, const Time& rtt)
{
    NS_LOG_FUNCTION(this);
    m_tcb = tcb;

    if (!m_started)
    {
        m_started = true;
        StartInterval();
    }

    // accumulate AFTER any StartInterval reset
    m_rttSum += rtt;
    m_rttSampleNum++;
    m_rttSamples.emplace_back(Simulator::Now(), rtt);
    m_intervalBytesAcked += (uint64_t)segmentsAcked * tcb->m_segmentSize;

    if (!m_intervalClosed && m_intervalBytesAcked >= m_intervalTargetBytes)
    {
        m_intervalClosed = true;
        Simulator::Cancel(m_timeoutEvent);
        Notify();
        StartInterval();
    }
}

void
TcpTimeStepGymEnv::CongestionStateSet(Ptr<TcpSocketState> tcb,
                                      const TcpSocketState::TcpCongState_t newState)
{
    NS_LOG_FUNCTION(this);
    std::string stateName = GetTcpCongStateName(newState);
    NS_LOG_INFO(Simulator::Now() << " Node: " << m_nodeId << " CongestionStateSet: " << newState
                                 << " " << stateName);
    m_tcb = tcb;
    // loss now counted via CA_EVENT_LOSS in CwndEvent (catches fast-retransmit + timeout)
}

void
TcpTimeStepGymEnv::CwndEvent(Ptr<TcpSocketState> tcb, const TcpSocketState::TcpCAEvent_t event)
{
    NS_LOG_FUNCTION(this);
    std::string eventName = GetTcpCAEventName(event);
    NS_LOG_INFO(Simulator::Now() << " Node: " << m_nodeId << " CwndEvent: " << event << " "
                                 << eventName);
    m_tcb = tcb;
    if (event == TcpSocketState::CA_EVENT_LOSS)
    {
        m_lossCount++;
    }
}

} // namespace ns3
