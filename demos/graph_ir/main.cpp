// Replay raw Graph IR from a generation_* directory exported by YOLOv8.
// Initialization restores input snapshots, uploads weights and creates the execution instance.
// The graph already contains preprocessing, YOLOv8, NMS and selected collect; no ONNX parsing or engine build is needed.
// Each iteration reuses the same input; --input replaces a named raw tensor at startup.
// Detections are decoded into model coordinates and CSV, without source-image mapping or rendering.

#include <rpp_drv_api.h>
#include "driver_trace.h"
#include "../common/sdk_benchmark_config.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
// Report argument, file and data validation failures through main as a nonzero exit status.
static void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
// Check driver API results; Session still releases resources if an operation throws.
static void check(RPPresult result, const char* operation) {
    require(result == RPP_SUCCESS, std::string(operation) + " failed: " + std::to_string(int(result)));
}
// directory must identify a generation directory containing ir_rpp_graph.json.
// inputs maps tensor names to replacement files; other inputs come from exported snapshots.
struct Options {
    fs::path directory, output;
    int loops = 10, warmup = 1, device = 0;
    bool inspect = false, verify = false, trace = false;
    std::string rgb_d2h="auto",trace_dir="/tmp/rpp";
    std::map<std::string, fs::path> inputs;
};
// Parse the entire integer and check its range before execution, including a positive loop count.
static int number(const std::string& s, bool positive) {
    size_t used = 0;
    const long long value = std::stoll(s, &used);
    require(used == s.size() && value >= (positive ? 1 : 0) && value <= std::numeric_limits<int>::max(), "Invalid integer: " + s);
    return int(value);
}
/// Print the Graph IR command-line interface and input/output conventions.
static void usage() {
    std::cout << "Usage: yolov8_graph_ir_demo --ir-dir GENERATION_DIR [options]\n"
        "  --input NAME=FILE  Replace an input with an exact-size raw tensor (repeatable)\n"
        "  --loops N         Measured full H2D + graph + D2H iterations (default 10)\n"
        "  --warmup N        Warmup iterations (default 1)\n"
        "  --device N        Device ordinal (default 0)\n"
        "  --output DIR      New output directory: tensors, detections.csv, timing.csv\n"
        "  --rgb-d2h MODE    auto (default), early or after; early requires an early-RGB export\n"
        "  --trace on|off    Device trace; default off\n"
        "  --trace-dir DIR   Trace directory; default /tmp/rpp\n"
        "  --verify          Compare each output bitwise with exported output snapshots\n"
        "  --inspect         List tensor metadata and check input/weight files; no device execution\n"
        "Defaults restore all inputs and weights from their exported persist files.\n"
        "Detection coordinates are cx/cy/w/h in model pixels; no host NMS is applied.\n";
}
// Validate paths and option combinations before accessing the driver.
// --verify uses the original exported outputs and cannot be combined with replacement inputs.
static Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--inspect") { o.inspect = true; continue; }
        if (key == "--verify") { o.verify = true; continue; }
        require(i + 1 < argc, "Missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--ir-dir") o.directory = value;
        else if (key == "--output") o.output = value;
        else if (key == "--loops") o.loops = number(value, true);
        else if (key == "--warmup") o.warmup = number(value, false);
        else if (key == "--device") o.device = number(value, false);
        else if (key == "--rgb-d2h") o.rgb_d2h=value;
        else if (key == "--trace-dir") o.trace_dir=value;
        else if (key == "--trace") {
            require(value=="on"||value=="off","trace must be on/off");o.trace=value=="on";
        }
        else if (key == "--input") {
            const auto equal = value.find('=');
            require(equal != std::string::npos && equal > 0 && equal + 1 < value.size(), "Expected NAME=FILE");
            require(o.inputs.emplace(value.substr(0, equal), value.substr(equal + 1)).second, "Duplicate input override");
        } else throw std::runtime_error("Unknown option: " + key);
    }
    require(o.rgb_d2h=="auto"||o.rgb_d2h=="early"||o.rgb_d2h=="after","rgb-d2h must be auto, early or after");
    require(!o.trace_dir.empty(),"trace-dir must not be empty");
#ifndef YOLO_IR_ENABLE_TRACE
    require(!o.trace,"Trace requires a build with rpp_perf support");
#endif
    require(!o.directory.empty(), "--ir-dir is required");
    o.directory = fs::absolute(o.directory);
    require(fs::is_regular_file(o.directory / "ir_rpp_graph.json"), "--ir-dir must identify a generation directory containing ir_rpp_graph.json");
    require(!o.verify || o.inputs.empty(), "--verify compares the exported inputs; remove --input overrides");
    require(o.output.empty() || !fs::exists(o.output), "Output directory already exists; choose a new --output directory");
    return o;
}
// A sidecar may contain several tensors; read the span described by persistOffset and bytes.
// Replacement inputs use exact=true to reject extra or missing bytes; layout remains the caller's responsibility.
static std::vector<unsigned char> readSpan(const fs::path& path, uint64_t offset, uint64_t bytes, bool exact = false) {
    require(fs::is_regular_file(path), "Missing resource: " + path.string());
    const auto size = fs::file_size(path);
    require(offset <= size && bytes <= size - offset && (!exact || size == bytes), "Wrong resource size: " + path.string());
    require(bytes > 0 && bytes <= uint64_t(std::numeric_limits<std::streamsize>::max()), "Unsupported tensor size");
    std::ifstream in(path, std::ios::binary);
    require(bool(in), "Cannot open " + path.string());
    in.seekg(static_cast<std::streamoff>(offset));
    std::vector<unsigned char> data(static_cast<size_t>(bytes));
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(bytes));
    require(bool(in), "Cannot read " + path.string());
    return data;
}
// Resolve relative tensor files from the generation directory; prefer local basenames for absolute paths.
// This handles tensor sidecars only; Graph IR and the driver resolve kernel module paths.
static fs::path resource(const fs::path& folder, const char* name) {
    require(name && *name, "Tensor has no persist file; supply --input NAME=FILE for inputs");
    const fs::path path(name);
    // Raw exports may contain absolute tensor sidecar paths. Permit moving the complete directory.
    if (!path.is_absolute()) return folder / path;
    if (fs::is_regular_file(folder / path.filename())) return folder / path.filename();
    return path;
}
// index is the original Graph IR tensor index, not an index into the filtered vector.
// desc stores name, role, shape, byte size, memory symbol, offset and persistence metadata.
// data/expected hold initial bytes and optional reference bytes; pinned is the host DMA buffer.
// address is the instantiated device allocation base plus desc.memoryOffset.
struct Tensor {
    size_t index;
    RPP_GRAPH_IR_TENSOR_DESC desc{};
    std::vector<unsigned char> data, expected;
    void* pinned = nullptr;
    bool graph_host_output=false;
    RPPdeviceptr address = 0;
};
// RAII ownership: ir holds the description, exec owns instantiated resources, and graph is borrowed from exec.
// Do not destroy graph separately. Null-initialized handles support cleanup after partial initialization.
struct Session {
    RPPgraphIR ir = nullptr;
    RPPgraphIRExec exec = nullptr;
    RPPgraphExec graph = nullptr;
    RPPcontext context = nullptr;
    RPPstream stream = nullptr;
    bool initialized = false;
    ReplayTrace trace;
    std::vector<std::unique_ptr<Tensor>> tensors;
    // Both normal return and exception unwinding wait for device work before releasing referenced resources.
    // Cleanup is best-effort and does not throw, preserving any original execution exception.
    ~Session() {
        // Graph/context resources must be released while their stream and driver are alive.
        if (stream) rppStreamSynchronize(stream);
        if (exec) rppGraphIRExecDestroy(exec);
        if (ir) rppGraphIRDestroy(ir);
        for (auto& t : tensors) if (t->pinned) rppMemFreeHost(t->pinned);
        trace.close();
        if (stream) rppStreamDestroy(stream);
        if (context) rppCtxDestroy(context);
        if (initialized) rppExit(0);
    }
};
// SDK early-RGB exports already carry a parallel D2H branch and its join.
// Rebind its sole RGB-sized HOST symbol before instantiate, rather than baking
// a previous process's pointer into replay or copying RGB again at graph end.
struct EarlyRgb {
    Tensor* tensor=nullptr;
    std::string host_symbol;
};
/// Detect the exported RGB Host-output branch and choose the requested transfer mode.
static EarlyRgb resolveEarlyRgb(Session& s,const Options& o) {
    EarlyRgb result;
    for(auto& t:s.tensors)if(t->desc.role==RPP_GRAPH_IR_TENSOR_ROLE_OUTPUT && std::string(t->desc.name)=="preprocess_rgb")result.tensor=t.get();
    if(!result.tensor) {
        require(o.rgb_d2h!="early","early RGB D2H requires a preprocess_rgb output; export with --rgb-d2h early");
        return result;
    }
    const auto& desc=result.tensor->desc;
    require(desc.dimCount==3 && desc.dims[0]==3 && desc.dims[1]>0 && desc.dims[1]<=1080 &&
            desc.dims[2]>0 && desc.dims[2]<=1920 && desc.bytes==3*desc.dims[1]*desc.dims[2],"Expected original-size RGB CHW UINT8 up to 1920x1080");
    size_t count=0;check(rppGraphIRGetMemoryCount(s.ir,&count),"Memory count");
    std::vector<std::string> candidates;
    size_t host_roots=0;
    for(size_t i=0;i<count;++i) {
        char symbol[RPP_GRAPH_IR_TENSOR_NAME_MAX]{},parent[RPP_GRAPH_IR_TENSOR_NAME_MAX]{};
        RPPmemorytype type{};size_t bytes=0,offset=0;unsigned int hasParent=0;
        check(rppGraphIRGetMemoryDesc(s.ir,i,symbol,sizeof(symbol),&type,&bytes,parent,sizeof(parent),&offset,&hasParent),"Memory descriptor");
        if(type==RPP_MEMORYTYPE_HOST && !hasParent) {
            ++host_roots;
            if(bytes==desc.bytes)candidates.emplace_back(symbol);
        }
    }
    require(candidates.size()<=1,"Ambiguous RGB HOST memories; cannot infer the captured RGB destination");
    if(!candidates.empty()) {
        require(host_roots==1,"Early RGB replay requires one unambiguous HOST allocation");
        result.host_symbol=candidates.front();
    }
    if(o.rgb_d2h=="after") {
        require(result.host_symbol.empty(),"This graph already captures early RGB D2H; use auto/early, or export a separate --rgb-d2h after graph");
    } else if(o.rgb_d2h=="early") {
        require(!result.host_symbol.empty(),"Graph has no captured early RGB D2H branch; re-export with --rgb-d2h early");
    }
    std::cout<<"[RGB D2H] selected="<<(result.host_symbol.empty()?"after":"early")
             <<" bytes="<<desc.bytes<<" host_symbol="<<result.host_symbol<<'\n';
    return result;
}
/// Validate the complete early-RGB branch before rebinding its Host destination.
static void validateEarlyRgbBranch(Session& s,Tensor& rgb) {
    RPPgraph definition=nullptr;
    check(rppGraphIRExecGetRuntimeGraph(s.exec,&definition),"Runtime graph definition");
    size_t count=0;check(rppGraphGetNodes(definition,nullptr,&count),"Graph node count");
    std::vector<RPPgraphNode> nodes(count);
    check(rppGraphGetNodes(definition,nodes.data(),&count),"Graph nodes");
    // This driver getter exposes HOST type but omits dstHost. resolveEarlyRgb
    // therefore requires exactly one root HOST allocation before binding it.
    size_t matches=0;
    for(auto node:nodes) {
        RPPgraphNodeType type{};check(rppGraphNodeGetType(node,&type),"Graph node type");
        if(type!=RPP_GRAPH_NODE_TYPE_MEMCPY)continue;
        RPP_MEMCPY3D copy{};check(rppGraphMemcpyNodeGetParams(node,&copy),"Graph memcpy parameters");
        if(copy.srcMemoryType==RPP_MEMORYTYPE_DEVICE && copy.dstMemoryType==RPP_MEMORYTYPE_HOST &&
           copy.src==rgb.address && copy.WidthInBytes==rgb.desc.bytes &&
           copy.Height==1 && copy.Depth==1 && copy.srcXInBytes==0 && copy.dstXInBytes==0)++matches;
    }
    require(matches==1,"Expected exactly one captured RGB D2H node matching the rebound pinned destination");
    rgb.graph_host_output=true;
    std::cout<<"[RGB D2H] captured branch rebound; graph-end RGB copy disabled\n";
}
// Save the last measured frame after the loop; disk writes are excluded from inference timing.
static void save(const fs::path& path, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    require(bool(out), "Cannot write " + path.string());
}
// BF16 occupies the high 16 bits of FP32; shift and copy the bit pattern to recover its value.
// A numeric cast from uint16_t would convert the encoding as an integer instead.
static float bf16(uint16_t value) {
    uint32_t bits = uint32_t(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
// Use the device collect plugin's mixed 16-byte record layout, not four ordinary INT32 values.
// box[0..3] = BF16(cx, cy, w, h), score = BF16 confidence, reserved = 2 bytes, classId = INT32.
// Decode this protocol even when Graph IR describes selected_records as i32 [capacity, 4].
struct Record { uint16_t box[4], score, reserved; int32_t classId; };
static_assert(sizeof(Record) == 16, "Detection record ABI mismatch");
// New YOLO NMS emits six FLOAT values: xyxy, score and class ID.
static bool floatRecords(const RPP_GRAPH_IR_TENSOR_DESC& desc) {
    return (std::string(desc.dtype)=="f32" || std::string(desc.dtype)=="float32" || std::string(desc.dtype)=="float") &&
           desc.dimCount>0 && desc.dims[desc.dimCount-1]==6;
}
/// Resolve the byte size of one record from the exported output contract.
static size_t recordBytes(const RPP_GRAPH_IR_TENSOR_DESC& desc) {
    return floatRecords(desc)?6*sizeof(float):sizeof(Record);
}
// Read the last frame's count, clamp accesses to the record capacity, and decode BF16 values.
// Coordinates are model pixels. Skip negative-class padding without applying host filtering or NMS.
static void detections(const Session& session, std::ostream& out) {
    const Tensor *count = nullptr, *records = nullptr;
    for (const auto& t : session.tensors) if (t->desc.role == RPP_GRAPH_IR_TENSOR_ROLE_OUTPUT) {
        if (std::string(t->desc.name) == "output_count") count = t.get();
        if (std::string(t->desc.name) == "selected_records") records = t.get();
    }
    require(count && records && count->desc.bytes == 4 && records->desc.bytes % recordBytes(records->desc) == 0,
            "Expected YOLOv8 output_count and selected_records outputs");
    int32_t total;
    std::memcpy(&total, count->pinned, sizeof(total));
    require(total >= 0, "Negative NMS count");
    const size_t capacity = records->desc.bytes / recordBytes(records->desc);
    // Native NMS can count more matches than the bounded collect output holds.
    const size_t selected = std::min(size_t(total), capacity);
    std::cout << "[DETECTIONS] nms_count=" << total << " records=" << selected << " capacity=" << capacity << '\n';
    out << "index,class_id,score,cx_model,cy_model,width_model,height_model\n";
    for (size_t i = 0; i < selected; ++i) {
        if(floatRecords(records->desc)) {
            float row[6];
            std::memcpy(row,static_cast<const unsigned char*>(records->pinned)+i*sizeof(row),sizeof(row));
            for(float v:row)require(std::isfinite(v),"Non-finite YOLO NMS record");
            require(row[5]>=0 && double(row[5])<=std::numeric_limits<int32_t>::max() && std::floor(row[5])==row[5],"Invalid YOLO NMS class ID");
            out<<i<<','<<int32_t(row[5])<<','<<row[4]<<','<<(row[0]+row[2])*0.5f<<','<<(row[1]+row[3])*0.5f
               <<','<<row[2]-row[0]<<','<<row[3]-row[1]<<'\n';
            continue;
        }
        Record r;
        // Copy bytes into the record instead of treating an arbitrary buffer as a Record array.
        std::memcpy(&r, static_cast<const unsigned char*>(records->pinned) + i * sizeof(r), sizeof(r));
        if (r.classId < 0) continue;
        const float score = bf16(r.score);
        require(std::isfinite(score), "Non-finite detection confidence");
        out << i << ',' << r.classId << ',' << score;
        for (auto v : r.box) { const auto f = bf16(v); require(std::isfinite(f), "Non-finite detection box"); out << ',' << f; }
        out << '\n';
    }
    require(bool(out), "Cannot write detections");
}
// Main flow: inspect resources, instantiate, prepare constants and buffers, run frames, then report results.
static int run(const Options& o) {
    // Install a process-local configuration before the first driver call to disable automatic tracing.
    // sdkConfig outlives Session cleanup; the global SDK configuration remains unchanged.
    yolo_demo::SdkBenchmarkConfig sdkConfig;
    std::cout << "[SDK] automatic trace disabled (process-local config)\n";
    Session s;
    // 1. Initialize the driver and load the description; loading does not create a device execution instance.
    check(rppInit(0), "Driver init"); s.initialized = true;
    check(rppGraphIRLoad(&s.ir, (o.directory / "ir_rpp_graph.json").c_str(), 0), "Graph IR load");
    size_t count = 0;
    check(rppGraphIRGetTensorCount(s.ir, &count), "Tensor count");
    size_t inputs = 0, outputs = 0;
    auto overrides = o.inputs;
    // 2. Enumerate original tensors and restore resources by role before device graph instantiation.
    for (size_t i = 0; i < count; ++i) {
        auto t = std::make_unique<Tensor>(); t->index = i;
        check(rppGraphIRGetTensorDescByIndex(s.ir, i, &t->desc), "Tensor descriptor");
        const auto role = t->desc.role;
        // Instantiation handles intermediate workspaces and dependencies; do not upload their snapshots.
        if (role == RPP_GRAPH_IR_TENSOR_ROLE_INTERMEDIATE) continue;
        require(t->desc.bytes > 0 && t->desc.dimCount <= RPP_GRAPH_IR_TENSOR_DIMS_MAX, "Invalid tensor descriptor");
        std::cout << "[TENSOR] " << t->desc.name << " role=" << role << " bytes=" << t->desc.bytes << " dims=";
        for (uint32_t d = 0; d < t->desc.dimCount; ++d) std::cout << (d ? "x" : "") << t->desc.dims[d];
        std::cout << '\n';
        if (role == RPP_GRAPH_IR_TENSOR_ROLE_INPUT || role == RPP_GRAPH_IR_TENSOR_ROLE_WEIGHT) {
            // --input may override INPUT tensors; WEIGHT tensors come from the export. NMS parameters are also inputs.
            auto it = overrides.find(t->desc.name);
            if (role == RPP_GRAPH_IR_TENSOR_ROLE_INPUT && it != overrides.end()) {
                t->data = readSpan(it->second, 0, t->desc.bytes, true); overrides.erase(it);
            } else t->data = readSpan(resource(o.directory, t->desc.persistPath), t->desc.persistOffset, t->desc.bytes);
            if (role == RPP_GRAPH_IR_TENSOR_ROLE_INPUT) ++inputs;
        } else if (role == RPP_GRAPH_IR_TENSOR_ROLE_OUTPUT) {
            ++outputs;
            // Persisted OUTPUT bytes are reference data only; never prefill device outputs with expected results.
            if (o.verify) t->expected = readSpan(resource(o.directory, t->desc.persistPath), t->desc.persistOffset, t->desc.bytes);
        } else throw std::runtime_error("Unsupported tensor role");
        s.tensors.push_back(std::move(t));
    }
    // An unconsumed override names a missing tensor or a non-input tensor and must be rejected.
    require(overrides.empty(), "Unknown input override: " + (overrides.empty() ? std::string() : overrides.begin()->first));
    require(inputs && outputs, "No input/output tensors");
    bool hasCount = false, hasRecords = false;
    for (const auto& t : s.tensors) if (t->desc.role == RPP_GRAPH_IR_TENSOR_ROLE_OUTPUT) {
        if (std::string(t->desc.name) == "output_count") hasCount = t->desc.bytes == sizeof(int32_t);
        if (std::string(t->desc.name) == "selected_records") hasRecords = t->desc.bytes % recordBytes(t->desc) == 0;
    }
    require(hasCount && hasRecords, "Expected YOLOv8 output_count and selected_records tensors");
    const auto early=resolveEarlyRgb(s,o);
    // inspect returns after driver initialization and file checks, without a device context or graph execution.
    if (o.inspect) { std::cout << "[INSPECT] input/weight files checked; no device execution\n"; return 0; }
    // 3. Create the device context and submission stream, then instantiate memory, modules and node dependencies.
    RPPdevice device;
    check(rppDeviceGet(&device, o.device), "Device get");
    check(rppCtxCreate(&s.context, 0, device), "Context create");
    check(rppStreamCreate(&s.stream, 0), "Stream create");
    if(o.trace)s.trace.start(o.trace_dir,o.device);
    if(!early.host_symbol.empty()) {
        check(rppMemAllocHost(&early.tensor->pinned,early.tensor->desc.bytes),"Early RGB pinned allocation");
        check(rppGraphIRBindMemory(s.ir,early.host_symbol.c_str(),reinterpret_cast<RPPdeviceptr>(early.tensor->pinned),early.tensor->desc.bytes),"Early RGB host binding");
    }
    const auto result = rppGraphIRInstantiate(&s.exec, s.ir, s.context, 0);
    if (result != RPP_SUCCESS) {
        int code = 0; char message[1024]{};
        rppGraphIRGetLastError(s.ir, &code, message, sizeof(message));
        throw std::runtime_error("Graph instantiate failed: " + std::to_string(int(result)) + " " + message);
    }
    // Borrow the standard graphExec owned by exec for submission through rppGraphLaunch.
    check(rppGraphIRExecGetRuntimeGraphExec(s.exec, &s.graph), "Runtime graph exec");
    // 4. Upload weights once and allocate reusable pinned host buffers for inputs and outputs.
    uint64_t h2d = 0, d2h = 0;
    for (auto& t : s.tensors) {
        if (t->desc.role == RPP_GRAPH_IR_TENSOR_ROLE_WEIGHT) {
            check(rppGraphIRWriteTensorByIndex(s.exec, t->index, t->data.data(), t->data.size()), "Weight upload");
            t->data.clear(); continue;
        }
        // A tensor may occupy a subrange of an allocation; the allocation base alone is not its tensor address.
        size_t allocation = 0;
        check(rppGraphIRExecGetMemoryAddress(s.exec, t->desc.memory, &t->address, &allocation), "Tensor address");
        require(t->desc.memoryOffset <= allocation && t->desc.bytes <= allocation - t->desc.memoryOffset, "Tensor outside allocation");
        // Check bounds by subtraction before adding the offset, avoiding overflow in offset + bytes.
        t->address += t->desc.memoryOffset;
        if(!t->pinned)check(rppMemAllocHost(&t->pinned, t->desc.bytes), "Pinned buffer allocation");
        if (t->desc.role == RPP_GRAPH_IR_TENSOR_ROLE_INPUT) {
            std::memcpy(t->pinned, t->data.data(), t->data.size()); h2d += t->desc.bytes;
        } else d2h += t->desc.bytes;
    }
    if(!early.host_symbol.empty())validateEarlyRgbBranch(s,*early.tensor);
    // 5. Inputs are already in pinned memory; frame timing excludes disk reads and host input preparation.
    std::vector<double> timings;
    auto frame = [&] {
        // Queue H2D, graph execution and D2H on one stream; access host output only after synchronization.
        // Captured early RGB D2H is joined by the graph itself; do not enqueue a duplicate copy.
        // Internal kernel/DMA nodes and dependencies come from the exported graph, not per-node host calls.
        const auto start = Clock::now();
        for (auto& t : s.tensors) if (t->desc.role == RPP_GRAPH_IR_TENSOR_ROLE_INPUT)
            check(rppMemcpyHtoDAsync(t->address, t->pinned, t->desc.bytes, s.stream), "Input H2D");
        check(rppGraphLaunch(s.graph, s.stream), "Graph launch");
        for (auto& t : s.tensors) if (t->desc.role == RPP_GRAPH_IR_TENSOR_ROLE_OUTPUT && !t->graph_host_output)
            check(rppMemcpyDtoHAsync(t->pinned, t->address, t->desc.bytes, s.stream), "Output D2H");
        check(rppStreamSynchronize(s.stream), "Frame synchronize");
        // Stop timing after output synchronization, covering all input copies, graph execution and output copies.
        const double elapsed = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        // Compare bytes outside timing, including warmup frames. A mismatch throws and triggers Session cleanup.
        if (o.verify) for (auto& t : s.tensors) if (t->desc.role == RPP_GRAPH_IR_TENSOR_ROLE_OUTPUT)
            require(std::memcmp(t->pinned, t->expected.data(), t->expected.size()) == 0, "Exported snapshot mismatch: " + std::string(t->desc.name));
        return elapsed;
    };
    // Exclude warmup from statistics; every iteration reuses one graph instance and repeats complete input/output.
    for (int i = 0; i < o.warmup; ++i) frame();
    for (int i = 0; i < o.loops; ++i) timings.push_back(frame());
    // 6. Summarize measured frames: nearest-rank P50/P95 and FPS from the sum of frame durations.
    // This serial replay metric excludes verification, decoding and disk writes; it is not video-channel capacity.
    double total = 0; for (auto ms : timings) total += ms;
    auto sorted = timings; std::sort(sorted.begin(), sorted.end());
    auto percentile = [&](double p){return sorted[std::min(sorted.size() - 1, size_t(std::ceil(sorted.size() * p)) - 1)];};
    std::cout << std::fixed << std::setprecision(3) << "[REPLAY] frames=" << o.loops << " mean_ms=" << total / o.loops
              << " p50_ms=" << percentile(.5) << " p95_ms=" << percentile(.95) << " fps=" << 1000.0 * o.loops / total
              << " h2d_bytes_per_frame=" << h2d << " d2h_bytes_per_frame=" << d2h << " verify=" << (o.verify ? "pass" : "off") << '\n';
    // 7. Decode the last measured output; optionally save raw tensors, detection CSV and per-frame timing CSV.
    detections(s, std::cout);
    if (!o.output.empty()) {
        require(fs::create_directories(o.output), "Cannot create output directory");
        for (auto& t : s.tensors) if (t->desc.role == RPP_GRAPH_IR_TENSOR_ROLE_OUTPUT) {
            const std::string name = t->desc.name;
            require(name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") == std::string::npos, "Unsafe output tensor name");
            save(o.output / (name + ".bin"), t->pinned, t->desc.bytes);
        }
        std::ofstream csv(o.output / "detections.csv"); detections(s, csv);
        std::ofstream timing(o.output / "timing.csv"); timing << "frame,full_io_ms\n" << std::setprecision(12);
        for (size_t i = 0; i < timings.size(); ++i) timing << i << ',' << timings[i] << '\n';
        require(bool(timing), "Cannot write timing.csv");
    }
    return 0;
}
// Help and invalid CLI arguments do not access the driver; runtime exceptions become nonzero exit codes.
int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--help") { usage(); return 0; }
    try { return run(parse(argc, argv)); }
    catch (const std::exception& e) { std::cerr << "[ERROR] " << e.what() << '\n'; return 1; }
}
