// include/basalt/core/capture_gate.hpp - graph captures and device-wide synchronization, kept apart.
//
// A CUDA graph capture is invalidated when ANOTHER thread synchronizes the whole device (cudaDeviceSynchronize) or
// works on the legacy default stream while it records: the capture then ends with "operation failed due to a
// previous error during capture". With several slots, one slot's thread recaptures its windows while the serve
// thread grows or shrinks the elastic KV (a memset and a device synchronize), so the two have to take turns.
//
// Every capture goes through capture_begin / capture_end, which hold the gate shared from the beginning of the
// capture to its end; captures on different threads still run together. device_sync and a DeviceGate hold it
// exclusively, so they wait for the captures in flight and keep new ones from starting. A thread that already holds
// the gate (a capture of its own, or a DeviceGate) is not blocked by it again.
#pragma once

#include <cuda_runtime.h>

#include <shared_mutex>

namespace basalt::core {

namespace capture_gate_detail {
inline std::shared_mutex& gate() {
    static std::shared_mutex m;
    return m;
}
inline int& capture_depth() {   // this thread's captures in progress
    thread_local int d = 0;
    return d;
}
inline int& exclusive_depth() {   // this thread's DeviceGates
    thread_local int d = 0;
    return d;
}
inline bool held() { return capture_depth() > 0 || exclusive_depth() > 0; }
}  // namespace capture_gate_detail

/// Holds the gate exclusively for its scope: device-wide synchronization and work on the legacy stream go inside.
class DeviceGate {
public:
    DeviceGate() : own_(!capture_gate_detail::held()) {
        if (own_) capture_gate_detail::gate().lock();
        ++capture_gate_detail::exclusive_depth();
    }
    ~DeviceGate() {
        --capture_gate_detail::exclusive_depth();
        if (own_) capture_gate_detail::gate().unlock();
    }
    DeviceGate(const DeviceGate&) = delete;
    DeviceGate& operator=(const DeviceGate&) = delete;

private:
    bool own_;
};

/// cudaDeviceSynchronize, never during another thread's capture.
inline cudaError_t device_sync() {
    DeviceGate g;
    return cudaDeviceSynchronize();
}

inline void capture_hold() {
    if (capture_gate_detail::capture_depth()++ == 0 && capture_gate_detail::exclusive_depth() == 0)
        capture_gate_detail::gate().lock_shared();
}
inline void capture_release() {
    if (capture_gate_detail::capture_depth() <= 0) return;
    if (--capture_gate_detail::capture_depth() == 0 && capture_gate_detail::exclusive_depth() == 0)
        capture_gate_detail::gate().unlock_shared();
}

/// cudaStreamBeginCapture under the gate (held until the matching capture_end).
inline cudaError_t capture_begin(cudaStream_t s, cudaStreamCaptureMode mode) {
    capture_hold();
    const cudaError_t e = cudaStreamBeginCapture(s, mode);
    if (e != cudaSuccess) capture_release();
    return e;
}

/// cudaStreamBeginCaptureToGraph under the gate (held until the matching capture_end).
inline cudaError_t capture_begin_to_graph(cudaStream_t s, cudaGraph_t graph, const cudaGraphNode_t* deps,
                                          const cudaGraphEdgeData* edges, size_t n, cudaStreamCaptureMode mode) {
    capture_hold();
    const cudaError_t e = cudaStreamBeginCaptureToGraph(s, graph, deps, edges, n, mode);
    if (e != cudaSuccess) capture_release();
    return e;
}

/// cudaStreamEndCapture; releases the gate this thread's capture held.
inline cudaError_t capture_end(cudaStream_t s, cudaGraph_t* graph) {
    const cudaError_t e = cudaStreamEndCapture(s, graph);
    capture_release();
    return e;
}

}  // namespace basalt::core
