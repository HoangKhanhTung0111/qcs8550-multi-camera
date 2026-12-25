#include "qnn_runner.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#include "QnnBackend.h"
#include "QnnCommon.h"
#include "QnnContext.h"
#include "QnnDevice.h"
#include "QnnGraph.h"
#include "QnnInterface.h"
#include "QnnLog.h"
#include "QnnTypes.h"
#include "System/QnnSystemContext.h"
#include "System/QnnSystemInterface.h"

namespace {

using QnnInterfaceGetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);
using QnnSystemInterfaceGetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnSystemInterface_t***, uint32_t*);

void qnnLogCallback(const char* fmt, QnnLog_Level_t level, uint64_t /*timestamp*/, va_list args) {
    if (level > QNN_LOG_LEVEL_WARN) {
        return;
    }
    const char* tag = (level == QNN_LOG_LEVEL_ERROR) ? "ERROR" : "WARN";
    std::fprintf(stderr, "[QNN %s] ", tag);
    std::vfprintf(stderr, fmt, args);
    std::fprintf(stderr, "\n");
}

inline uint16_t float32ToFloat16(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        int32_t shift = 14 - exp;
        uint32_t sub = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) sub += 1;
        return static_cast<uint16_t>(sign | sub);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    uint16_t h = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    if (mant & 0x1000u) h += 1;
    return h;
}

inline float float16ToFloat32(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3ffu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ffu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

size_t elementByteSize(Qnn_DataType_t dt) {
    switch (dt) {
        case QNN_DATATYPE_FLOAT_32:
        case QNN_DATATYPE_INT_32:
        case QNN_DATATYPE_UINT_32:
        case QNN_DATATYPE_SFIXED_POINT_32:
        case QNN_DATATYPE_UFIXED_POINT_32:
            return 4;
        case QNN_DATATYPE_FLOAT_16:
        case QNN_DATATYPE_INT_16:
        case QNN_DATATYPE_UINT_16:
        case QNN_DATATYPE_SFIXED_POINT_16:
        case QNN_DATATYPE_UFIXED_POINT_16:
            return 2;
        case QNN_DATATYPE_INT_8:
        case QNN_DATATYPE_UINT_8:
        case QNN_DATATYPE_SFIXED_POINT_8:
        case QNN_DATATYPE_UFIXED_POINT_8:
        case QNN_DATATYPE_BOOL_8:
            return 1;
        default:
            return 0;
    }
}

struct ManagedTensor {
    Qnn_Tensor_t tensor;
    std::vector<uint32_t> dims;
    std::string name;
    std::vector<uint8_t> raw_buffer;
    QnnTensorInfo info;
};

void populateManagedTensor(const Qnn_Tensor_t& src, ManagedTensor& dst) {
    std::memset(&dst.info, 0, sizeof(dst.info));
    dst.tensor = QNN_TENSOR_INIT;

    const char* src_name = nullptr;
    Qnn_DataType_t dt = QNN_DATATYPE_UNDEFINED;
    Qnn_QuantizeParams_t qp = QNN_QUANTIZE_PARAMS_INIT;
    uint32_t rank = 0;
    const uint32_t* src_dims = nullptr;
    uint32_t id = 0;
    Qnn_TensorType_t type = QNN_TENSOR_TYPE_UNDEFINED;

    if (src.version == QNN_TENSOR_VERSION_2) {
        id = src.v2.id;
        src_name = src.v2.name;
        type = src.v2.type;
        dt = src.v2.dataType;
        qp = src.v2.quantizeParams;
        rank = src.v2.rank;
        src_dims = src.v2.dimensions;
        dst.tensor.version = QNN_TENSOR_VERSION_2;
        dst.tensor.v2 = src.v2;
        dst.tensor.v2.isDynamicDimensions = nullptr;
    } else {
        id = src.v1.id;
        src_name = src.v1.name;
        type = src.v1.type;
        dt = src.v1.dataType;
        qp = src.v1.quantizeParams;
        rank = src.v1.rank;
        src_dims = src.v1.dimensions;
        dst.tensor.version = QNN_TENSOR_VERSION_1;
        dst.tensor.v1 = src.v1;
    }

    dst.name = src_name ? std::string(src_name) : "";
    std::strncpy(dst.info.name, dst.name.c_str(), sizeof(dst.info.name) - 1);
    dst.dims.assign(src_dims, src_dims + rank);
    dst.info.rank = rank;
    uint64_t numel = 1;
    for (uint32_t d = 0; d < rank && d < 8; ++d) {
        dst.info.dims[d] = dst.dims[d];
        numel *= dst.dims[d];
    }
    dst.info.num_elements = numel;
    dst.info.data_type = static_cast<uint32_t>(dt);
    dst.info.scale = 1.0f;
    dst.info.offset = 0;

    if (qp.quantizationEncoding == QNN_QUANTIZATION_ENCODING_SCALE_OFFSET) {
        dst.info.scale = qp.scaleOffsetEncoding.scale;
        dst.info.offset = qp.scaleOffsetEncoding.offset;
    }

    size_t elem_sz = elementByteSize(dt);
    if (elem_sz == 0) {
        std::fprintf(stderr, "[qnn_runner] Unsupported tensor dataType 0x%x for %s\n", dt, dst.name.c_str());
        elem_sz = 4;
    }
    dst.raw_buffer.assign(numel * elem_sz, 0);

    if (dst.tensor.version == QNN_TENSOR_VERSION_2) {
        dst.tensor.v2.id = id;
        dst.tensor.v2.name = dst.name.c_str();
        dst.tensor.v2.type = type;
        dst.tensor.v2.dimensions = dst.dims.data();
        dst.tensor.v2.memType = QNN_TENSORMEMTYPE_RAW;
        dst.tensor.v2.clientBuf.data = dst.raw_buffer.data();
        dst.tensor.v2.clientBuf.dataSize = static_cast<uint32_t>(dst.raw_buffer.size());
    } else {
        dst.tensor.v1.id = id;
        dst.tensor.v1.name = dst.name.c_str();
        dst.tensor.v1.type = type;
        dst.tensor.v1.dimensions = dst.dims.data();
        dst.tensor.v1.memType = QNN_TENSORMEMTYPE_RAW;
        dst.tensor.v1.clientBuf.data = dst.raw_buffer.data();
        dst.tensor.v1.clientBuf.dataSize = static_cast<uint32_t>(dst.raw_buffer.size());
    }
}

void encodeFloatToBuffer(const float* __restrict__ src, ManagedTensor& dst) {
    const uint64_t n = dst.info.num_elements;
    const auto dt = static_cast<Qnn_DataType_t>(dst.info.data_type);
    const float scale = dst.info.scale;
    const float f_offset = static_cast<float>(dst.info.offset);
    const float inv_scale = (scale != 0.0f) ? (1.0f / scale) : 1.0f;

    switch (dt) {
        case QNN_DATATYPE_FLOAT_32:
            std::memcpy(dst.raw_buffer.data(), src, n * sizeof(float));
            break;
        case QNN_DATATYPE_FLOAT_16: {
            auto* __restrict__ out = reinterpret_cast<uint16_t*>(dst.raw_buffer.data());
            for (uint64_t i = 0; i < n; ++i) out[i] = float32ToFloat16(src[i]);
            break;
        }
        case QNN_DATATYPE_UFIXED_POINT_8: {
            uint8_t* __restrict__ out = dst.raw_buffer.data();
            for (uint64_t i = 0; i < n; ++i) {
                float scaled = src[i] * inv_scale - f_offset;
                float rounded = scaled + (scaled >= 0.0f ? 0.5f : -0.5f);
                float clamped = std::min(255.0f, std::max(0.0f, rounded));
                out[i] = static_cast<uint8_t>(clamped);
            }
            break;
        }
        case QNN_DATATYPE_SFIXED_POINT_8: {
            int8_t* __restrict__ out = reinterpret_cast<int8_t*>(dst.raw_buffer.data());
            for (uint64_t i = 0; i < n; ++i) {
                float scaled = src[i] * inv_scale - f_offset;
                float rounded = scaled + (scaled >= 0.0f ? 0.5f : -0.5f);
                float clamped = std::min(127.0f, std::max(-128.0f, rounded));
                out[i] = static_cast<int8_t>(clamped);
            }
            break;
        }
        case QNN_DATATYPE_UFIXED_POINT_16: {
            uint16_t* __restrict__ out = reinterpret_cast<uint16_t*>(dst.raw_buffer.data());
            for (uint64_t i = 0; i < n; ++i) {
                float scaled = src[i] * inv_scale - f_offset;
                float rounded = scaled + (scaled >= 0.0f ? 0.5f : -0.5f);
                float clamped = std::min(65535.0f, std::max(0.0f, rounded));
                out[i] = static_cast<uint16_t>(clamped);
            }
            break;
        }
        case QNN_DATATYPE_SFIXED_POINT_16: {
            int16_t* __restrict__ out = reinterpret_cast<int16_t*>(dst.raw_buffer.data());
            for (uint64_t i = 0; i < n; ++i) {
                float scaled = src[i] * inv_scale - f_offset;
                float rounded = scaled + (scaled >= 0.0f ? 0.5f : -0.5f);
                float clamped = std::min(32767.0f, std::max(-32768.0f, rounded));
                out[i] = static_cast<int16_t>(clamped);
            }
            break;
        }
        default:
            std::fprintf(stderr, "[qnn_runner] encodeFloatToBuffer unsupported dt=0x%x\n", dt);
            break;
    }
}

void decodeBufferToFloat(const ManagedTensor& src, float* __restrict__ dst) {
    const uint64_t n = src.info.num_elements;
    const auto dt = static_cast<Qnn_DataType_t>(src.info.data_type);
    const float scale = src.info.scale;
    const float f_offset = static_cast<float>(src.info.offset);

    switch (dt) {
        case QNN_DATATYPE_FLOAT_32:
            std::memcpy(dst, src.raw_buffer.data(), n * sizeof(float));
            break;
        case QNN_DATATYPE_FLOAT_16: {
            const uint16_t* __restrict__ in = reinterpret_cast<const uint16_t*>(src.raw_buffer.data());
            for (uint64_t i = 0; i < n; ++i) dst[i] = float16ToFloat32(in[i]);
            break;
        }
        case QNN_DATATYPE_UFIXED_POINT_8: {
            const uint8_t* __restrict__ in = src.raw_buffer.data();
            for (uint64_t i = 0; i < n; ++i) {
                dst[i] = (static_cast<float>(in[i]) + f_offset) * scale;
            }
            break;
        }
        case QNN_DATATYPE_SFIXED_POINT_8: {
            const int8_t* __restrict__ in = reinterpret_cast<const int8_t*>(src.raw_buffer.data());
            for (uint64_t i = 0; i < n; ++i) {
                dst[i] = (static_cast<float>(in[i]) + f_offset) * scale;
            }
            break;
        }
        case QNN_DATATYPE_UFIXED_POINT_16: {
            const uint16_t* __restrict__ in = reinterpret_cast<const uint16_t*>(src.raw_buffer.data());
            for (uint64_t i = 0; i < n; ++i) {
                dst[i] = (static_cast<float>(in[i]) + f_offset) * scale;
            }
            break;
        }
        case QNN_DATATYPE_SFIXED_POINT_16: {
            const int16_t* __restrict__ in = reinterpret_cast<const int16_t*>(src.raw_buffer.data());
            for (uint64_t i = 0; i < n; ++i) {
                dst[i] = (static_cast<float>(in[i]) + f_offset) * scale;
            }
            break;
        }
        default:
            std::fprintf(stderr, "[qnn_runner] decodeBufferToFloat unsupported dt=0x%x\n", dt);
            break;
    }
}

bool extractGraphInfo(
    const QnnSystemContext_BinaryInfo_t* bin_info,
    std::string& out_graph_name,
    const Qnn_Tensor_t*& out_inputs,
    uint32_t& out_num_inputs,
    const Qnn_Tensor_t*& out_outputs,
    uint32_t& out_num_outputs
) {
    uint32_t num_graphs = 0;
    QnnSystemContext_GraphInfo_t* graphs = nullptr;

    if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_1) {
        num_graphs = bin_info->contextBinaryInfoV1.numGraphs;
        graphs = bin_info->contextBinaryInfoV1.graphs;
    } else if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_2) {
        num_graphs = bin_info->contextBinaryInfoV2.numGraphs;
        graphs = bin_info->contextBinaryInfoV2.graphs;
    } else if (bin_info->version == QNN_SYSTEM_CONTEXT_BINARY_INFO_VERSION_3) {
        num_graphs = bin_info->contextBinaryInfoV3.numGraphs;
        graphs = bin_info->contextBinaryInfoV3.graphs;
    } else {
        std::fprintf(stderr, "[qnn_runner] Unsupported BinaryInfo version: %d\n", bin_info->version);
        return false;
    }

    if (num_graphs == 0 || !graphs) {
        std::fprintf(stderr, "[qnn_runner] Context binary contains no graphs.\n");
        return false;
    }

    const auto& g = graphs[0];
    if (g.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_1) {
        out_graph_name = g.graphInfoV1.graphName;
        out_inputs = g.graphInfoV1.graphInputs;
        out_num_inputs = g.graphInfoV1.numGraphInputs;
        out_outputs = g.graphInfoV1.graphOutputs;
        out_num_outputs = g.graphInfoV1.numGraphOutputs;
    } else if (g.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_2) {
        out_graph_name = g.graphInfoV2.graphName;
        out_inputs = g.graphInfoV2.graphInputs;
        out_num_inputs = g.graphInfoV2.numGraphInputs;
        out_outputs = g.graphInfoV2.graphOutputs;
        out_num_outputs = g.graphInfoV2.numGraphOutputs;
    } else if (g.version == QNN_SYSTEM_CONTEXT_GRAPH_INFO_VERSION_3) {
        out_graph_name = g.graphInfoV3.graphName;
        out_inputs = g.graphInfoV3.graphInputs;
        out_num_inputs = g.graphInfoV3.numGraphInputs;
        out_outputs = g.graphInfoV3.graphOutputs;
        out_num_outputs = g.graphInfoV3.numGraphOutputs;
    } else {
        std::fprintf(stderr, "[qnn_runner] Unsupported GraphInfo version: %d\n", g.version);
        return false;
    }
    return true;
}

struct QnnRunnerState {
    void* backend_lib = nullptr;
    void* system_lib = nullptr;
    QNN_INTERFACE_VER_TYPE qnn{};
    QNN_SYSTEM_INTERFACE_VER_TYPE sys{};

    Qnn_LogHandle_t log_handle = nullptr;
    Qnn_BackendHandle_t backend_handle = nullptr;
    Qnn_DeviceHandle_t device_handle = nullptr;
    Qnn_ContextHandle_t context_handle = nullptr;
    Qnn_GraphHandle_t graph_handle = nullptr;

    QnnHtpDevice_PerfInfrastructure_t perf_infra{};
    bool has_power_config = false;
    uint32_t power_config_id = 0;

    std::vector<ManagedTensor> inputs;
    std::vector<ManagedTensor> outputs;
    std::vector<Qnn_Tensor_t> qnn_inputs;
    std::vector<Qnn_Tensor_t> qnn_outputs;

    void enableBurstMode() {
        if (!qnn.deviceGetInfrastructure) return;
        QnnDevice_Infrastructure_t infra = nullptr;
        if (qnn.deviceGetInfrastructure(&infra) != QNN_SUCCESS || !infra) return;
        auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(infra);
        if (htp_infra->infraType != QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) return;
        perf_infra = htp_infra->perfInfra;
        if (!perf_infra.createPowerConfigId || !perf_infra.setPowerConfig) return;

        if (perf_infra.createPowerConfigId(0, 0, &power_config_id) != QNN_SUCCESS) return;
        has_power_config = true;

        QnnHtpPerfInfrastructure_PowerConfig_t dcvs_cfg = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
        dcvs_cfg.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
        dcvs_cfg.dcvsV3Config.contextId = power_config_id;
        dcvs_cfg.dcvsV3Config.setDcvsEnable = 1;
        dcvs_cfg.dcvsV3Config.dcvsEnable = 0;
        dcvs_cfg.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
        dcvs_cfg.dcvsV3Config.setSleepLatency = 1;
        dcvs_cfg.dcvsV3Config.sleepLatency = 40;
        dcvs_cfg.dcvsV3Config.setSleepDisable = 1;
        dcvs_cfg.dcvsV3Config.sleepDisable = 1;
        dcvs_cfg.dcvsV3Config.setBusParams = 1;
        dcvs_cfg.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_TURBO;
        dcvs_cfg.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO;
        dcvs_cfg.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;
        dcvs_cfg.dcvsV3Config.setCoreParams = 1;
        dcvs_cfg.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_TURBO;
        dcvs_cfg.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO;
        dcvs_cfg.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO;

        const QnnHtpPerfInfrastructure_PowerConfig_t* configs[] = {&dcvs_cfg, nullptr};
        if (perf_infra.setPowerConfig(power_config_id, configs) != QNN_SUCCESS) {
            std::fprintf(stderr, "[qnn_runner] Warning: HTP BURST power vote not applied.\n");
        }
    }

    ~QnnRunnerState() {
        if (has_power_config && perf_infra.destroyPowerConfigId) {
            perf_infra.destroyPowerConfigId(power_config_id);
        }
        if (context_handle && qnn.contextFree) {
            qnn.contextFree(context_handle, nullptr);
        }
        if (device_handle && qnn.deviceFree) {
            qnn.deviceFree(device_handle);
        }
        if (backend_handle && qnn.backendFree) {
            qnn.backendFree(backend_handle);
        }
        if (log_handle && qnn.logFree) {
            qnn.logFree(log_handle);
        }
        if (system_lib) dlclose(system_lib);
        if (backend_lib) dlclose(backend_lib);
    }
};

} // namespace

extern "C" {

void* qnn_runner_create(const char* context_bin_path, const char* qnn_lib_dir, int enable_burst) {
    if (!context_bin_path || !qnn_lib_dir) return nullptr;

    std::ifstream ifs(context_bin_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "[qnn_runner] Failed to open context binary: %s\n", context_bin_path);
        return nullptr;
    }
    const std::streamsize bin_size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> bin_data(static_cast<size_t>(bin_size));
    if (!ifs.read(reinterpret_cast<char*>(bin_data.data()), bin_size)) {
        std::fprintf(stderr, "[qnn_runner] Failed to read context binary: %s\n", context_bin_path);
        return nullptr;
    }

    auto state = std::make_unique<QnnRunnerState>();
    std::string lib_dir(qnn_lib_dir);
    std::string htp_so = lib_dir + "/libQnnHtp.so";
    std::string sys_so = lib_dir + "/libQnnSystem.so";

    state->backend_lib = dlopen(htp_so.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!state->backend_lib) {
        std::fprintf(stderr, "[qnn_runner] dlopen failed for %s: %s\n", htp_so.c_str(), dlerror());
        return nullptr;
    }
    state->system_lib = dlopen(sys_so.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!state->system_lib) {
        std::fprintf(stderr, "[qnn_runner] dlopen failed for %s: %s\n", sys_so.c_str(), dlerror());
        return nullptr;
    }

    auto get_qnn = reinterpret_cast<QnnInterfaceGetProvidersFn>(
        dlsym(state->backend_lib, "QnnInterface_getProviders")
    );
    auto get_sys = reinterpret_cast<QnnSystemInterfaceGetProvidersFn>(
        dlsym(state->system_lib, "QnnSystemInterface_getProviders")
    );
    if (!get_qnn || !get_sys) {
        std::fprintf(stderr, "[qnn_runner] Failed to resolve QNN provider symbols.\n");
        return nullptr;
    }

    const QnnInterface_t** qnn_providers = nullptr;
    uint32_t num_qnn_providers = 0;
    if (get_qnn(&qnn_providers, &num_qnn_providers) != QNN_SUCCESS || num_qnn_providers == 0) {
        std::fprintf(stderr, "[qnn_runner] QnnInterface_getProviders failed.\n");
        return nullptr;
    }
    state->qnn = qnn_providers[0]->QNN_INTERFACE_VER_NAME;

    const QnnSystemInterface_t** sys_providers = nullptr;
    uint32_t num_sys_providers = 0;
    if (get_sys(&sys_providers, &num_sys_providers) != QNN_SUCCESS || num_sys_providers == 0) {
        std::fprintf(stderr, "[qnn_runner] QnnSystemInterface_getProviders failed.\n");
        return nullptr;
    }
    state->sys = sys_providers[0]->QNN_SYSTEM_INTERFACE_VER_NAME;

    QnnSystemContext_Handle_t sys_ctx = nullptr;
    if (state->sys.systemContextCreate(&sys_ctx) != QNN_SUCCESS || !sys_ctx) {
        std::fprintf(stderr, "[qnn_runner] systemContextCreate failed.\n");
        return nullptr;
    }
    const QnnSystemContext_BinaryInfo_t* bin_info = nullptr;
    Qnn_ContextBinarySize_t info_size = 0;
    Qnn_ErrorHandle_t err = state->sys.systemContextGetBinaryInfo(
        sys_ctx, bin_data.data(), static_cast<Qnn_ContextBinarySize_t>(bin_data.size()), &bin_info, &info_size
    );
    if (err != QNN_SUCCESS || !bin_info) {
        std::fprintf(stderr, "[qnn_runner] systemContextGetBinaryInfo failed: 0x%lx\n", static_cast<unsigned long>(err));
        state->sys.systemContextFree(sys_ctx);
        return nullptr;
    }

    std::string graph_name;
    const Qnn_Tensor_t* in_tensors = nullptr;
    const Qnn_Tensor_t* out_tensors = nullptr;
    uint32_t num_in = 0, num_out = 0;
    bool ok_info = extractGraphInfo(bin_info, graph_name, in_tensors, num_in, out_tensors, num_out);
    if (!ok_info) {
        state->sys.systemContextFree(sys_ctx);
        return nullptr;
    }

    state->inputs.resize(num_in);
    state->qnn_inputs.resize(num_in);
    for (uint32_t i = 0; i < num_in; ++i) {
        populateManagedTensor(in_tensors[i], state->inputs[i]);
        state->qnn_inputs[i] = state->inputs[i].tensor;
    }

    state->outputs.resize(num_out);
    state->qnn_outputs.resize(num_out);
    for (uint32_t i = 0; i < num_out; ++i) {
        populateManagedTensor(out_tensors[i], state->outputs[i]);
        state->qnn_outputs[i] = state->outputs[i].tensor;
    }

    state->sys.systemContextFree(sys_ctx);

    if (state->qnn.logCreate) {
        state->qnn.logCreate(qnnLogCallback, QNN_LOG_LEVEL_WARN, &state->log_handle);
    }

    err = state->qnn.backendCreate(state->log_handle, nullptr, &state->backend_handle);
    if (err != QNN_SUCCESS) {
        std::fprintf(stderr, "[qnn_runner] backendCreate failed: 0x%lx\n", static_cast<unsigned long>(err));
        return nullptr;
    }

    if (state->qnn.deviceCreate) {
        err = state->qnn.deviceCreate(state->log_handle, nullptr, &state->device_handle);
        if (err != QNN_SUCCESS) {
            std::fprintf(stderr, "[qnn_runner] Warning: deviceCreate returned 0x%lx\n", static_cast<unsigned long>(err));
        }
    }

    if (enable_burst) {
        state->enableBurstMode();
    }

    err = state->qnn.contextCreateFromBinary(
        state->backend_handle,
        state->device_handle,
        nullptr,
        bin_data.data(),
        static_cast<Qnn_ContextBinarySize_t>(bin_data.size()),
        &state->context_handle,
        nullptr
    );
    if (err != QNN_SUCCESS || !state->context_handle) {
        std::fprintf(stderr, "[qnn_runner] contextCreateFromBinary failed: 0x%lx\n", static_cast<unsigned long>(err));
        return nullptr;
    }

    err = state->qnn.graphRetrieve(state->context_handle, graph_name.c_str(), &state->graph_handle);
    if (err != QNN_SUCCESS || !state->graph_handle) {
        std::fprintf(stderr, "[qnn_runner] graphRetrieve('%s') failed: 0x%lx\n", graph_name.c_str(), static_cast<unsigned long>(err));
        return nullptr;
    }

    return state.release();
}

int qnn_runner_num_inputs(void* handle) {
    if (!handle) return -1;
    return static_cast<int>(static_cast<QnnRunnerState*>(handle)->inputs.size());
}

int qnn_runner_num_outputs(void* handle) {
    if (!handle) return -1;
    return static_cast<int>(static_cast<QnnRunnerState*>(handle)->outputs.size());
}

int qnn_runner_get_input_info(void* handle, int idx, QnnTensorInfo* info) {
    if (!handle || !info) return -1;
    auto* state = static_cast<QnnRunnerState*>(handle);
    if (idx < 0 || static_cast<size_t>(idx) >= state->inputs.size()) return -2;
    *info = state->inputs[idx].info;
    return 0;
}

int qnn_runner_get_output_info(void* handle, int idx, QnnTensorInfo* info) {
    if (!handle || !info) return -1;
    auto* state = static_cast<QnnRunnerState*>(handle);
    if (idx < 0 || static_cast<size_t>(idx) >= state->outputs.size()) return -2;
    *info = state->outputs[idx].info;
    return 0;
}

int qnn_runner_infer(
    void* handle,
    const float** inputs,
    int num_inputs,
    float** outputs,
    int num_outputs
) {
    if (!handle || !inputs || !outputs) return -1;
    auto* state = static_cast<QnnRunnerState*>(handle);
    if (static_cast<size_t>(num_inputs) != state->inputs.size() ||
        static_cast<size_t>(num_outputs) != state->outputs.size()) {
        return -2;
    }

    for (size_t i = 0; i < state->inputs.size(); ++i) {
        encodeFloatToBuffer(inputs[i], state->inputs[i]);
    }

    Qnn_ErrorHandle_t err = state->qnn.graphExecute(
        state->graph_handle,
        state->qnn_inputs.data(),
        static_cast<uint32_t>(state->qnn_inputs.size()),
        state->qnn_outputs.data(),
        static_cast<uint32_t>(state->qnn_outputs.size()),
        nullptr,
        nullptr
    );
    if (err != QNN_SUCCESS) {
        std::fprintf(stderr, "[qnn_runner] graphExecute failed: 0x%lx\n", static_cast<unsigned long>(err));
        return -3;
    }

    for (size_t i = 0; i < state->outputs.size(); ++i) {
        decodeBufferToFloat(state->outputs[i], outputs[i]);
    }
    return 0;
}

int qnn_runner_infer_u8(
    void* handle,
    const uint8_t** inputs,
    int num_inputs,
    float** outputs,
    int num_outputs
) {
    if (!handle || !inputs || !outputs) return -1;
    auto* state = static_cast<QnnRunnerState*>(handle);
    if (static_cast<size_t>(num_inputs) != state->inputs.size() ||
        static_cast<size_t>(num_outputs) != state->outputs.size()) {
        return -2;
    }

    for (size_t i = 0; i < state->inputs.size(); ++i) {
        std::memcpy(state->inputs[i].raw_buffer.data(), inputs[i], state->inputs[i].info.num_elements);
    }

    Qnn_ErrorHandle_t err = state->qnn.graphExecute(
        state->graph_handle,
        state->qnn_inputs.data(),
        static_cast<uint32_t>(state->qnn_inputs.size()),
        state->qnn_outputs.data(),
        static_cast<uint32_t>(state->qnn_outputs.size()),
        nullptr,
        nullptr
    );
    if (err != QNN_SUCCESS) {
        std::fprintf(stderr, "[qnn_runner] graphExecute (u8) failed: 0x%lx\n", static_cast<unsigned long>(err));
        return -3;
    }

    for (size_t i = 0; i < state->outputs.size(); ++i) {
        decodeBufferToFloat(state->outputs[i], outputs[i]);
    }
    return 0;
}

void qnn_runner_destroy(void* handle) {
    if (!handle) return;
    delete static_cast<QnnRunnerState*>(handle);
}

} // extern "C"
